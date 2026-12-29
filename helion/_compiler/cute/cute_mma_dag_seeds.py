"""Seed planning for the ``cute_mma_dag`` search surface.

:class:`MmaDagSeedPlanner` turns the matched program's facts into the ranked
seed configs the autotuner starts from (the first seed is the promoted
default on the validated GPU generations).  Every seed is one
:class:`MmaDagSeed` record; a twin is its seed with one knob changed, so the
knobs travel with the record through the later insertions and the ranking
needs no rank-indexed bookkeeping.  The steps run in a fixed order (the tile
seeds of both modes, then the twins behind them, each step's docstring
carrying the measurement that put it there) and
:meth:`MmaDagSeedPlanner.configs` renders the records as configs.  The tile
ladders and ranks themselves live with their modes
(``mma_dag_seed_configs`` in cute_mma_dag.py, ``tcgen05_seed_configs`` in
cute_mma_dag_tcgen05.py).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING
from typing import cast

from ...runtime.config import Config
from .cute_mma_dag import AXIS_LEAD
from .cute_mma_dag import AXIS_LOOP
from .cute_mma_dag import AXIS_ROOT
from .cute_mma_dag import MMA_DAG_AUX_KEY
from .cute_mma_dag import MMA_DAG_AUX_REGISTER
from .cute_mma_dag import MMA_DAG_AUX_RING
from .cute_mma_dag import MMA_DAG_BOUNDARY_PREFETCH_AHEAD_KEY
from .cute_mma_dag import MMA_DAG_BOUNDARY_PREFETCH_COLD_KEY
from .cute_mma_dag import MMA_DAG_BOUNDARY_PREFETCH_KEY
from .cute_mma_dag import MMA_DAG_CLUSTER_KEY
from .cute_mma_dag import MMA_DAG_CLUSTER_MAX
from .cute_mma_dag import MMA_DAG_DEFAULT_WARPS
from .cute_mma_dag import MMA_DAG_DERIVED_EXCHANGE
from .cute_mma_dag import MMA_DAG_DERIVED_KEY
from .cute_mma_dag import MMA_DAG_DERIVED_PASS
from .cute_mma_dag import MMA_DAG_EARLY_TMEM_RETIREMENT_KEY
from .cute_mma_dag import MMA_DAG_EPILOGUE_KEY
from .cute_mma_dag import MMA_DAG_EPILOGUE_ROW
from .cute_mma_dag import MMA_DAG_EPILOGUE_SPLIT
from .cute_mma_dag import MMA_DAG_EPILOGUE_STREAM_COLS
from .cute_mma_dag import MMA_DAG_EPILOGUE_STREAMED
from .cute_mma_dag import MMA_DAG_EXCHANGE_AUTO
from .cute_mma_dag import MMA_DAG_EXCHANGE_KEY
from .cute_mma_dag import MMA_DAG_FIXUP_SETTLE_KEY
from .cute_mma_dag import MMA_DAG_KEY
from .cute_mma_dag import MMA_DAG_KEY_CLIP_BOTH
from .cute_mma_dag import MMA_DAG_KEY_CLIP_KEY
from .cute_mma_dag import MMA_DAG_KEY_CLIP_LEADING
from .cute_mma_dag import MMA_DAG_LOADS_KEY
from .cute_mma_dag import MMA_DAG_LOADS_LANE
from .cute_mma_dag import MMA_DAG_LOADS_TMA
from .cute_mma_dag import MMA_DAG_LOOKAHEAD_KEY
from .cute_mma_dag import MMA_DAG_LOOKAHEAD_OFF
from .cute_mma_dag import MMA_DAG_LOOKAHEAD_ON
from .cute_mma_dag import MMA_DAG_PARTITION_BALANCED
from .cute_mma_dag import MMA_DAG_PARTITION_KEY
from .cute_mma_dag import MMA_DAG_PARTITION_SKEW_KEY
from .cute_mma_dag import MMA_DAG_PASS_WARP_STAGES
from .cute_mma_dag import MMA_DAG_PASS_WARPS_ATTENTION_PAIRED
from .cute_mma_dag import MMA_DAG_PASS_WARPS_ATTENTION_SCOPED
from .cute_mma_dag import MMA_DAG_PASS_WARPS_KEY
from .cute_mma_dag import MMA_DAG_PASS_WARPS_MMA
from .cute_mma_dag import MMA_DAG_PASS_WARPS_OFF
from .cute_mma_dag import MMA_DAG_PASS_WARPS_ON
from .cute_mma_dag import MMA_DAG_PERSISTENT_KEY
from .cute_mma_dag import MMA_DAG_PROBABILITY_SCHEDULE_EARLY
from .cute_mma_dag import MMA_DAG_PROBABILITY_SCHEDULE_KEY
from .cute_mma_dag import MMA_DAG_PROBABILITY_SCHEDULE_SERIAL
from .cute_mma_dag import MMA_DAG_QUERY_TMA_KEY
from .cute_mma_dag import MMA_DAG_RELEASE_LEAD_KEY
from .cute_mma_dag import MMA_DAG_RING_PREFETCH_KEY
from .cute_mma_dag import MMA_DAG_SIDE_GLOBAL
from .cute_mma_dag import MMA_DAG_SIDE_KEY
from .cute_mma_dag import MMA_DAG_SLEEP_WAITS_KEY
from .cute_mma_dag import MMA_DAG_SLOT_RELEASE_BARRIER
from .cute_mma_dag import MMA_DAG_SLOT_RELEASE_KEY
from .cute_mma_dag import MMA_DAG_SLOT_RELEASE_MBARRIER
from .cute_mma_dag import MMA_DAG_SPLIT_CLUSTER
from .cute_mma_dag import MMA_DAG_SPLIT_FIXUP
from .cute_mma_dag import MMA_DAG_SPLIT_KEY
from .cute_mma_dag import MMA_DAG_SPLIT_PAIR
from .cute_mma_dag import MMA_DAG_STAGE_CHOICES
from .cute_mma_dag import MMA_DAG_STAGES_KEY
from .cute_mma_dag import MMA_DAG_STORE_KEY
from .cute_mma_dag import MMA_DAG_STORE_STAGED
from .cute_mma_dag import MMA_DAG_TCGEN05
from .cute_mma_dag import MMA_DAG_TILE_LADDER
from .cute_mma_dag import MMA_DAG_UNROLL_KEY
from .cute_mma_dag import MMA_DAG_V_LAG_KEY
from .cute_mma_dag import MMA_DAG_VALUE_METADATA_READ_OVERLAP_KEY
from .cute_mma_dag import MMA_DAG_VALUE_METADATA_SKIP_KEY
from .cute_mma_dag import MMA_DAG_WARP
from .cute_mma_dag import MMA_DAG_WARP_CHOICES
from .cute_mma_dag import MMA_DAG_WARPS_KEY
from .cute_mma_dag import fixup_admitted
from .cute_mma_dag import mma_dag_config_reason
from .cute_mma_dag import mma_dag_cta_count
from .cute_mma_dag import mma_dag_pass_warps_lead
from .cute_mma_dag import mma_dag_pass_warps_reason
from .cute_mma_dag import mma_dag_seed_configs
from .cute_mma_dag import mma_dag_seed_store
from .cute_mma_dag import mma_dag_seed_variants
from .cute_mma_dag import paged_attention_key_clip_choices
from .cute_mma_dag import paged_attention_page_order_choices
from .cute_mma_dag import paged_attention_partition_look_choices
from .cute_mma_dag import paged_attention_pass_warp_choices
from .cute_mma_dag import paged_attention_probability_choices
from .cute_mma_dag import paged_attention_register_quota_choices
from .cute_mma_dag import paged_attention_v_lag_choices
from .cute_mma_dag import pair_admitted
from .cute_mma_dag import pair_bind_reason
from .cute_mma_dag import pair_row_tiles_reason
from .cute_mma_dag_tcgen05 import TCGEN05_SPLIT_WARPS
from .cute_mma_dag_tcgen05 import tcgen05_corner_seeds
from .cute_mma_dag_tcgen05 import tcgen05_lookahead_stages
from .cute_mma_dag_tcgen05 import tcgen05_persistent_ctas
from .cute_mma_dag_tcgen05 import tcgen05_seed_configs
from .cute_mma_dag_tcgen05 import tcgen05_split_seed
from .cute_mma_dag_tcgen05 import tcgen05_split_twins
from .cute_mma_dag_tcgen05 import tcgen05_wider_fixup_seed
from .cutedsl_compat import hinted_cp_async_available
from .paged_attention_page_order import MMA_DAG_CLIPPED_PAGE_LEAD_KEY
from .paged_attention_page_order import MMA_DAG_PAGE_ORDER_BUCKETED
from .paged_attention_page_order import MMA_DAG_PAGE_ORDER_KEY
from .paged_attention_page_order import MMA_DAG_PAGE_ORDER_REVERSED
from .paged_attention_page_order import PAGE_ORDER_HEAD
from .paged_attention_registers import MMA_DAG_REGISTER_QUOTAS_KEY
from .paged_attention_shared_memory import MMA_DAG_PARTITION_LOOK_KEY
from .paged_attention_shared_memory import MMA_DAG_PARTITION_LOOK_SPARE
from .paged_attention_shared_memory import MMA_DAG_VALUE_RING_KEY
from .paged_attention_shared_memory import MMA_DAG_VALUE_RING_TILES_KEY
from .paged_attention_shared_memory import PAIRED_DEFAULT_VALUE_RING
from .pdl_release import CUTE_PDL_CAPTURE_DEFAULT
from .pdl_release import CUTE_PDL_RELEASE_DEFAULT
from .pdl_release import capture_policy_available

# The prefetch distance the pair seed's twin carries
# (``cute_mma_dag_ring_prefetch``).
RING_PREFETCH_SEED = 4
# The pause ahead of the exchange round's read that another twin of the
# pair seed carries (``cute_mma_dag_fixup_settle``): a pair grid's tiles are
# wide, and the CTAs of its row tiles store further apart than the default
# pause waits (matmul + layer norm at 2048^3, fp16, GB300, eight 128 x 256
# tiles a row tile under the split epilogue: 18.05 us at the default, 17.62
# at 1000 cycles).
FIXUP_SETTLE_SEED = 1000

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping

    from ...autotuner.config_spec import ConfigSpec
    from .cute_mma_dag import CuteMmaDagFacts

# The warp-mode tile ladder's seeds and the leading tensor-memory seeds.
SEED_TILES = 8
SEED_TCGEN05 = 4
# The range skew of the balanced paged-attention seed for kernels without a
# window, in pages.
PARTITION_SEED_SKEW = 8
# The page counts of the boundary-prefetch seeds, beside the default's none:
# what one unit's requests bring into L2 ahead of a unit, by the amount.
BOUNDARY_PREFETCH_SEED_PAGES = (8, 12)
# The depth the prefetching seeds of a windowed one-wave grid take in a cold
# launch, beside the default's none: the one depth measured to gain.
BOUNDARY_PREFETCH_COLD_SEED_PAGES = 2
# The tiles of the raw V ring the range-ahead seeds take, beside the ring
# counted in pages: the one count measured, and the largest a persistent
# CTA of 40 query columns holds on a B200.
VALUE_RING_TILES_SEED = 5
# The lead of the tail-release seed for kernels without a window, in pages,
# beside the release's own four.
RELEASE_LEAD_SEED_PAGES = 16
# The depth of the raw V ring that seed's counterpart takes, in pages per
# head, beside the default's two.
VALUE_RING_SEED_PAGES = 3
# The page count of the boundary-prefetch seed in bucketed page order: the
# pages a unit still streams in source order, its head. A prefetch requests
# a unit's first pages in source order, and behind the head a bucketed
# stream takes other pages first.
PAGE_ORDER_PREFETCH_SEED_PAGES = PAGE_ORDER_HEAD
# The lead of the clipped page that the first of the reversed-order seeds
# takes, beside ``VALUE_RING_SEED_PAGES`` of raw V per head; the second
# keeps the page last and the default ring. The reversed-order seed of the
# balanced partition takes this lead with that partition's default ring.
CLIPPED_PAGE_LEAD_SEED = 8

Tile = tuple["Mapping[int, int]", int, int]
# A ranked ladder entry (``mma_dag_seed_configs``): block sizes by id, warps, stages.
LadderTile = tuple[dict[int, int], int, int]
# The warps of an int8 program's released-ring seed (``int8_register_seed``).
MMA_DAG_INT8_RELEASE_WARPS = 8


@dataclasses.dataclass(frozen=True)
class MmaDagSeed:
    """One seed: a tile (block sizes by block id, warps, ring stages) in a
    mode, and the knobs its twins change.  ``epilogue`` / ``lookahead`` are
    None where the seed leaves the knob to the normalizer's default,
    ``persistent`` is the CTAs per SM (0: one tile per CTA)."""

    mode: str
    sizes: Mapping[int, int]
    warps: int
    stages: int
    exchange: str = MMA_DAG_EXCHANGE_AUTO
    pass_warps: str = MMA_DAG_PASS_WARPS_OFF
    derived: str = MMA_DAG_DERIVED_EXCHANGE
    epilogue: str | None = None
    lookahead: str | None = None
    persistent: int = 0
    aux: str = MMA_DAG_AUX_REGISTER
    hinted: bool = False
    occupancy: bool = False
    loads: str = MMA_DAG_LOADS_TMA
    slot_release: str = MMA_DAG_SLOT_RELEASE_BARRIER
    unroll: int = 1
    # The root grid's fixed dims run first in the flat program id
    # (``fixed_first_orders``).
    fixed_first: bool = False

    @property
    def tile(self) -> Tile:
        return (self.sizes, self.warps, self.stages)

    def same_seed(self, other: MmaDagSeed) -> bool:
        """Whether ``other`` is this tile in this mode at the same exchange
        and pass-warps setting (the identity the twin steps look up)."""
        return (
            self.mode == other.mode
            and self.tile == other.tile
            and self.exchange == other.exchange
            and self.pass_warps == other.pass_warps
        )


def fixed_first_orders(
    facts: CuteMmaDagFacts, spec: ConfigSpec
) -> list[list[int]] | None:
    """``loop_orders`` with every root grid's dims of fixed extent ahead of
    its dims of runtime extent (the first dim of an order is the one a flat
    program id runs through first), for a program whose launch keeps the
    configured order (``CuteMmaDagFacts.owner_only``: one tile per CTA).
    None where that is the default order."""
    if not facts.owner_only:
        return None
    root = facts.root_grid_blocks()
    dynamic = {axis.block_id for axis in facts.axes if axis.dynamic}
    orders = []
    changed = False
    for item in spec.loop_orders:
        default = item._fill_missing()
        order = default
        if set(item.block_ids) <= root:
            order = sorted(default, key=lambda at: item.block_ids[at] in dynamic)
        changed = changed or order != default
        orders.append(order)
    return orders if changed else None


def wide_epilogue_rows(facts: CuteMmaDagFacts, sizes: Mapping[int, object]) -> bool:
    """Whether some epilogue store's fragment row holds more than
    ``MMA_DAG_EPILOGUE_STREAM_COLS`` fp32 columns per thread at ``sizes`` (a
    64-row fragment's lanes hold half rows)."""
    tc = facts.tcgen05
    if tc is None:
        return False
    for slot in tc.root_store_slots:
        rows_axis, cols_axis = facts.frags[slot]
        rows = facts.block_size(rows_axis, sizes) or 0
        cols = facts.block_size(cols_axis, sizes) or 0
        local = cols if rows > 64 else cols // 2
        if local > MMA_DAG_EPILOGUE_STREAM_COLS:
            return True
    return False


def streaming_regions(facts: CuteMmaDagFacts) -> bool:
    """A streaming region program: loops, no root tile axis, and every
    fragment operand of a dot inside a loop a hoisted root exchange (its
    tile written once ahead of the loop) -- the loops' work is a TMA ring
    into tensor-memory accumulators and vectors, nested or not.  A fragment
    exchanged every iteration (a state recurrence's carry, bwd_o_kda's
    per-iteration operand) or a root tile keeps the warp mode first."""
    return (
        bool(facts.loops)
        and all(not edge.in_loop or edge.hoisted for edge in facts.edges)
        and all(axis.kind != AXIS_ROOT for axis in facts.axes)
    )


class MmaDagSeedPlanner:
    """The ranked seeds of one matched program under one config spec.

    ``occupancy_key`` is the launch-bounds knob (``cute_min_blocks_per_mp``)
    whose one-CTA twin follows the first warp seed where the spec searches
    it; the planner takes the name so it depends on no heuristic module.
    """

    def __init__(
        self, facts: CuteMmaDagFacts, spec: ConfigSpec, *, occupancy_key: str
    ) -> None:
        self.facts = facts
        self.spec = spec
        self.occupancy_key = occupancy_key
        # The warp ladder's seeds on its most-CTA tile below one wave
        # (``warp_ladder``); the lane-route twins follow them.
        self.most_cta_ladder: list[LadderTile] = []

    # ----------------------------------------------------------------- ranking

    def ranked(self) -> list[MmaDagSeed]:
        """The seeds in rank order: the tile seeds of both modes, then the
        twins each step inserts behind the seed it varies."""
        ranked, tensor_memory = self.tile_seeds()
        self.int8_register_seed(ranked)
        if tensor_memory:
            top = tensor_memory[0]
            self.pass_warps_seed(ranked, top)
            self.split_seeds(ranked, top)
            self.lookahead_twins(ranked, top)
            self.persistent_variants(ranked, top)
        self.derived_twins(ranked)
        self.mma_warp_twins(ranked)
        self.aux_twin(ranked)
        self.hinted_twin(ranked)
        self.occupancy_twin(ranked)
        self.lane_twins(ranked)
        self.order_twins(ranked)
        return ranked

    def tile_seeds(self) -> tuple[list[MmaDagSeed], list[MmaDagSeed]]:
        """The tile seeds of both modes, and the tensor-memory ones.

        Tensor-memory seeds lead where the kernel admits them (the promoted
        default is the first seed), then the warp-mode ladder.  Region
        programs (many small CTAs, a few iterations each) lead with tensor
        memory only in the measured classes: wy's tf32 chain (332 vs 513 us
        at s2 at four CTAs per SM) and the streaming programs -- loops,
        every loop dot over loaded tiles or a root fragment exchanged once
        ahead of the loop, no root tile -- whose per-CTA work is a TMA ring
        into TMEM accumulators and vectors (dk at s2 148 vs 165 us, s1 48
        vs 53, s0 21 vs 24; wy_dL 301 vs 404, 87 vs 110, 38 vs 46; gated
        wy_dL 435 vs 474; gated dqkw, whose dattn is hoisted ahead of the
        tile_d loop, 695 vs 730 at s2 and 187 vs 200 at s1 -- plain dqkw
        572 vs 558 and 153 vs 147, the warp seeds behind for the search).
        A fragment operand exchanged every iteration (a state recurrence's
        carry: state_du_kda 278 vs 130; bwd_o_kda's per-iteration operand
        127 vs 95) or a root tile (fwd_o_anch 47 vs 35) keeps the warp mode
        first: the tensor-memory chain of commit waits runs behind it
        there.  The ranked tensor-memory seeds, then (region programs) the
        far corner of their tile / warp / stage box
        (``tcgen05_corner_seeds``).  Measured neighbours of the top warp
        seed (CTA-rich programs; ``mma_dag_seed_variants``) follow the warp
        ladder: the first seed stays.  A streamed K-loop program with a
        pass chain on a grid below 128 CTAs at its top tensor-memory tile
        pays the tensor-memory setup (allocation, barriers, the root TMA
        group) and the chain's passes for a few iterations: the warp mode
        leads (se_block at 256x128: dx warp [16, 16, 32] 2.2 us against
        tcgen05 4.4-5.1 over its tiles, dw 3.3 against 5.6).
        """
        facts = self.facts
        tcgen05_ranked = tcgen05_seed_configs(facts)
        tcgen05_top = tcgen05_ranked[:SEED_TCGEN05]
        tensor_memory = [
            MmaDagSeed(MMA_DAG_TCGEN05, *seed)
            for seed in [
                *tcgen05_top,
                *tcgen05_corner_seeds(facts, tcgen05_ranked, tcgen05_top),
            ]
        ]
        ladder, self.most_cta_ladder = self.warp_ladder()
        warp = [MmaDagSeed(MMA_DAG_WARP, *seed) for seed in ladder]
        warp += [
            MmaDagSeed(MMA_DAG_WARP, sizes, warps, stages, exchange)
            for sizes, warps, stages, exchange in mma_dag_seed_variants(facts, ladder)
        ]
        # ... and the programs with a loop the lookahead runs ahead
        # (``region_ahead_loops``: an online softmax, whose scores and
        # weights are two dots an iteration): paged attention at 4 x 2048
        # 0.343 ms against the warp mode's 0.594, the dense loop under a
        # key limit 0.136 against 0.284.
        tensor_memory_first = facts.tcgen05 is not None and (
            not facts.tcgen05.regions
            or facts.tcgen05.tf32
            or streaming_regions(facts)
            or bool(facts.tcgen05.ahead_loops)
        )
        if (
            tensor_memory_first
            and tensor_memory
            and facts.pass_chains
            and facts.tcgen05 is not None
            and bool(facts.loops)
            and facts.tcgen05.streamed_loops == len(facts.loops)
        ):
            resolved = self.resolved(tensor_memory[0].sizes)
            if mma_dag_cta_count(facts, resolved) < 128:
                tensor_memory_first = False
        ranked = tensor_memory + warp if tensor_memory_first else warp + tensor_memory
        return ranked, tensor_memory

    def warp_ladder(self) -> tuple[list[LadderTile], list[LadderTile]]:
        """The top ``SEED_TILES`` of the ranked warp ladder and, for a grid
        short of one wave (the device's SM count) at the top seed's tile, up
        to ``SEED_TILES`` more: the ladder's most-CTA tile, in ladder order.
        An idle SM costs more than a smaller tile there, but the ranked
        order (the largest tile first below one wave) is the measured
        default elsewhere, so those seeds join the list instead of
        displacing it (gdn_fwd_h at (1, 4, 256, 64, 32, 32), B200: eight
        CTAs of a 16-column state tile 2.49 us against four of 32 at 3.07;
        the [16] x 4 warps seeds ranked 10-12 of the ladder).  Returns the
        ladder and its seeds on that most-CTA tile (ranked or appended;
        empty at or beyond one wave)."""
        facts = self.facts
        ranked = mma_dag_seed_configs(facts)
        ladder = ranked[:SEED_TILES]
        if not ladder or facts.sm_count <= 0:
            return ladder, []

        def ctas(seed: LadderTile) -> int:
            return mma_dag_cta_count(facts, self.resolved(seed[0]))

        if ctas(ladder[0]) >= facts.sm_count:
            return ladder, []
        most = max(ctas(seed) for seed in ranked)
        extra = [
            seed
            for seed in ranked[SEED_TILES:]
            if ctas(seed) == most and seed not in ladder
        ][:SEED_TILES]
        ladder = ladder + extra
        return ladder, [seed for seed in ladder if ctas(seed) == most]

    def int8_register_seed(self, ranked: list[MmaDagSeed]) -> None:
        """A program with int8 dots leads with eight warps at two stages
        whose TMA ring hands slots back through mbarriers
        (``MMA_DAG_SLOT_RELEASE_MBARRIER``), on the largest root tile whose
        fragments fit eight warps at two stages, where some ring can be
        released (``mma_dag_release_ring``; behind barriers eight warps at
        two stages are slower), then with four warps at one stage on the
        largest root tile whose fragments fit four warps (the squarer, then
        the wider last root axis first among equal areas).
        Its byte operands convert in registers on top of fragments at the
        register budget: behind a CTA barrier every iteration the larger
        tile's one CTA per SM waits out each block's copies, and at two
        stages four warps spill.  The released ring lets each warp wait for
        its own data only, and the program's square warp grids
        (``mma_dag_square_layout``) keep the fragments in registers; its
        ring-walking loops unroll by two (``MMA_DAG_UNROLL_KEY``) where the
        int8 dots write one accumulator.  RTX
        5080, W4A8 linears at M = 4096 (gs 256): o 128x128 w8 s2 658 us
        (released) against 704 behind barriers and 676 at 64x128 w4 s1 (224
        registers; 754 at s2); qkv 1401 against 1541 and 1493; lm_head
        (M = 1024) 7907 against 8828 at 64x128 w4 s1, and unrolled by two
        651, 1331 and 7796.  Four warps at one
        stage: gate/up 64x64 w4 s1 1664 us (M = 1024; 220 registers) against
        3789 at s2 (254 + 224 B of stack); among equal areas 64x128 676 us
        against 128x64 769 (o).  A tail axis (``tail_root_axes``) also
        offers the ladder tiles that leave a partial last tile, up to the
        smallest one covering the extent; a tile whose padding exceeds
        ``1 / 32`` of the axis weighs its area by the covered fraction (the
        lm_head projection's 202048 columns under 128-wide tiles waste
        0.03%: 8887 against 10339 us on the dividing 128x64, M = 1024).  The
        seeds move to the front; the ladder follows for the search."""
        facts = self.facts
        if not facts.int8_dots:
            return
        candidates: list[dict[int, int]] = []
        for sizes, _warps, _stages in mma_dag_seed_configs(facts):
            options = [dict(sizes)]
            for axis in facts.axes:
                if (
                    axis.kind != AXIS_ROOT
                    or not axis.tail
                    or axis.block_id not in sizes
                ):
                    continue
                cover = next(
                    (t for t in MMA_DAG_TILE_LADDER if t >= axis.extent),
                    MMA_DAG_TILE_LADDER[-1],
                )
                tiles = [t for t in MMA_DAG_TILE_LADDER if axis.tail <= t <= cover]
                options = [
                    {**option, axis.block_id: tile}
                    for option in options
                    for tile in dict.fromkeys([option[axis.block_id], *tiles])
                ]
            candidates.extend(option for option in options if option not in candidates)

        def largest(warps: int, stages: int) -> Mapping[int, int] | None:
            best: (
                tuple[tuple[float, int, tuple[int, ...]], Mapping[int, int]] | None
            ) = None
            for sizes in candidates:
                if mma_dag_config_reason(facts, sizes, warps, stages) is not None:
                    continue
                resolved = self.resolved(sizes)
                roots = []
                area = 1
                covered = 1.0
                for i, axis in enumerate(facts.axes):
                    if axis.kind != AXIS_ROOT:
                        continue
                    tile = resolved[i]
                    roots.append(tile)
                    area *= tile
                    fraction = axis.extent / (-(-axis.extent // tile) * tile)
                    covered *= fraction if fraction < 1 - 1 / 32 else 1.0
                weighted = area * covered
                key = (weighted, -sum(roots), tuple(reversed(roots)))
                if best is None or key > best[0]:
                    best = (key, sizes)
            return None if best is None else best[1]

        seeds: list[MmaDagSeed] = []
        # The released seed unrolls its ring-walking loops by two where the
        # int8 dots write one accumulator; two of them (a fused gate/up pair)
        # spill when unrolled (39936 x 6656: 6688 -> 8843 us at 128x64).
        unroll = 2 if len({d.slot for d in facts.dots if d.elem_bytes == 1}) == 1 else 1
        if facts.release_ring:
            sizes = largest(MMA_DAG_INT8_RELEASE_WARPS, 2)
            if sizes is not None:
                seeds.append(
                    MmaDagSeed(
                        MMA_DAG_WARP,
                        sizes,
                        MMA_DAG_INT8_RELEASE_WARPS,
                        2,
                        slot_release=MMA_DAG_SLOT_RELEASE_MBARRIER,
                        unroll=unroll,
                    )
                )
        sizes = largest(MMA_DAG_DEFAULT_WARPS, 1)
        if sizes is not None:
            seeds.append(MmaDagSeed(MMA_DAG_WARP, sizes, MMA_DAG_DEFAULT_WARPS, 1))
        ranked[:] = [
            *seeds,
            *(
                entry
                for entry in ranked
                if not any(entry.same_seed(seed) for seed in seeds)
            ),
        ]

    def lane_twins(self, ranked: list[MmaDagSeed]) -> None:
        """A grid short of one wave at the first warp seed's tile (fewer CTAs
        than SMs): its rings never reach a steady state, so the TMA ring's
        per-tile issue and barrier round trips stay exposed and the lane
        route (per-thread packets) can lead -- gdn_fwd_h at (1, 4, 256, 64,
        32, 32), B200: [16] x 4 warps x 4 stages 2.49 us against 2.91 with
        the TMA ring pinned, while both cold autotunes of that shape picked
        a TMA-ring config.  Both routes are seeded: the first warp seed and
        every seed on the ladder's most-CTA tile (``warp_ladder``) get a
        lane-route twin behind their other twins; the other seeds keep the
        TMA ring."""
        facts = self.facts
        first_warp = next(
            (i for i, seed in enumerate(ranked) if seed.mode == MMA_DAG_WARP), None
        )
        if first_warp is None or facts.sm_count <= 0:
            return
        if mma_dag_cta_count(facts, self.resolved(ranked[first_warp].sizes)) >= (
            facts.sm_count
        ):
            return
        # The seeds themselves (the first of each ranked identity), not
        # their twins behind them.
        seen: list[MmaDagSeed] = []
        targets: list[int] = []
        for i, seed in enumerate(ranked):
            if seed.mode != MMA_DAG_WARP or any(s.same_seed(seed) for s in seen):
                continue
            seen.append(seed)
            if i == first_warp or seed.tile in self.most_cta_ladder:
                targets.append(i)
        # Behind-to-front: an insertion moves only the later ranks.
        for at in reversed(targets):
            # Behind the seed's own twins (the same identity again: its
            # derived-route, side-load, hint and occupancy twins), ahead of
            # the next seed.  A lane twin of the seed itself, not of the twin
            # ahead of it: it carries the seed's own knobs.
            insert_at = at + 1
            while insert_at < len(ranked) and ranked[insert_at].same_seed(ranked[at]):
                insert_at += 1
            ranked.insert(
                insert_at, dataclasses.replace(ranked[at], loads=MMA_DAG_LOADS_LANE)
            )

    def pass_warps_seed(self, ranked: list[MmaDagSeed], top: MmaDagSeed) -> None:
        """Loop operand passes off the chain: the first tensor-memory seed
        again with warps 4-7 as pass warps and a ring of three slots at
        least (so the next tile lands ahead of its pass).  It leads -- the
        promoted default -- for a one-wave grid whose passes are worth
        MMA_DAG_PASS_WARP_PACKETS per thread (gated fwd_h_delta: 338 -> 270
        us at s2); otherwise it follows the first seed for the autotuner
        (gated dstate's two small passes and the CTA-rich K-loop kernels
        lose with it)."""
        facts = self.facts
        eight = max(MMA_DAG_WARP_CHOICES)
        stages = max(top.stages, MMA_DAG_PASS_WARP_STAGES)
        if (
            mma_dag_pass_warps_reason(facts, eight, stages, MMA_DAG_TCGEN05) is None
            and mma_dag_config_reason(facts, top.sizes, eight, stages, MMA_DAG_TCGEN05)
            is None
        ):
            lead = mma_dag_pass_warps_lead(facts, self.resolved(top.sizes))
            ranked.insert(
                0 if lead else 1,
                MmaDagSeed(
                    MMA_DAG_TCGEN05,
                    top.sizes,
                    eight,
                    stages,
                    pass_warps=MMA_DAG_PASS_WARPS_ON,
                ),
            )

    def split_seeds(self, ranked: list[MmaDagSeed], top: MmaDagSeed) -> None:
        """The split epilogue (``cute_mma_dag_epilogue='split'``, a region
        program without reductions): the largest root tile it admits at
        eight warps, right behind the first tensor-memory seed -- the 128 x
        128 tile the row layout's register budget refuses (the
        sparse-attention indexer's logits: one wave of 128 CTAs, every warp
        over half a row).  Ahead of it, the first tensor-memory seed's
        split twins (``tcgen05_split_twins``: its tile with the rows doubled
        and with the columns doubled at eight warps -- a thread's registers
        of the four-warp row layout over twice the tile; the indexer's 64 x
        128 split at (512, 4096) runs at Triton's 128-column tile's time)."""
        facts = self.facts
        if facts.tcgen05 is None or not facts.tcgen05.regions:
            return
        split_seeds = tcgen05_split_twins(facts, top.tile)
        split_seed = tcgen05_split_seed(facts)
        if split_seed is not None and split_seed not in split_seeds:
            split_seeds.append(split_seed)
        at = self.index(ranked, top) + 1
        for sizes, warps, stages in split_seeds:
            ranked.insert(
                at,
                MmaDagSeed(
                    MMA_DAG_TCGEN05,
                    sizes,
                    warps,
                    stages,
                    epilogue=MMA_DAG_EPILOGUE_SPLIT,
                ),
            )
            at += 1

    def order_twins(self, ranked: list[MmaDagSeed]) -> None:
        """The other order of the root grid's dims in the flat program id
        (``loop_orders``), where the launch keeps it: the first seed of
        each mode again with the fixed dims first, right behind it.  The
        order is the order CTAs start in: with the KV heads first, the
        heads of a paged-attention query tile start together, and a long
        decode's chains at the launch's start (the example's mixed batch at
        [32, 4, 4], B200: 0.143 -> 0.116 ms; 64 decodes beside two
        prefills 0.362 -> 0.332); a batch of equal prefills reads 1-3 %
        better with the sequences first (4 x 2048: 0.278 against 0.285)."""
        if fixed_first_orders(self.facts, self.spec) is None:
            return
        firsts: dict[str, int] = {}
        for at, seed in enumerate(ranked):
            firsts.setdefault(seed.mode, at)
        for at in sorted(firsts.values(), reverse=True):
            ranked.insert(at + 1, dataclasses.replace(ranked[at], fixed_first=True))

    def lookahead_twins(self, ranked: list[MmaDagSeed], top: MmaDagSeed) -> None:
        """The lookahead schedule (``cute_mma_dag_lookahead='on'``: the
        loop's dot one iteration ahead of its epilogue, on a doubled slot):
        the first tensor-memory seed and the split seeds again, right behind
        each, at two stages at least (the next tile lands under the
        epilogue) and three where the tile runs one CTA per SM
        (``tcgen05_lookahead_stages``: nothing else overlaps the refill)."""
        facts = self.facts
        if facts.tcgen05 is None:
            return
        if facts.tcgen05.lookahead_loop < 0:
            # The other schedule of the knob (``region_ahead_loops``: the
            # leading dot issued with the previous iteration's last batch,
            # one commit an iteration instead of two) leads its tiles: every
            # tensor-memory seed runs it where the tile admits it (paged
            # attention 2-6 % ahead of program order on every workload),
            # program order right behind.
            if not facts.tcgen05.ahead_loops:
                return
            for at in reversed(range(len(ranked))):
                seed = ranked[at]
                if seed.mode != MMA_DAG_TCGEN05 or seed.lookahead is not None:
                    continue
                stages = max(seed.stages, 2)
                if (
                    mma_dag_config_reason(
                        facts,
                        seed.sizes,
                        seed.warps,
                        stages,
                        MMA_DAG_TCGEN05,
                        epilogue=seed.epilogue or MMA_DAG_EPILOGUE_ROW,
                        lookahead=MMA_DAG_LOOKAHEAD_ON,
                    )
                    is not None
                ):
                    continue
                ranked.insert(
                    at,
                    dataclasses.replace(
                        seed, stages=stages, lookahead=MMA_DAG_LOOKAHEAD_ON
                    ),
                )
            return
        subjects = {
            self.index(ranked, top),
            *(i for i, seed in enumerate(ranked) if seed.epilogue is not None),
        }
        for at in sorted(subjects, reverse=True):
            seed = ranked[at]
            split = seed.epilogue == MMA_DAG_EPILOGUE_SPLIT
            stages = tcgen05_lookahead_stages(
                facts, seed.sizes, seed.warps, seed.stages, split
            )
            if (
                mma_dag_config_reason(
                    facts,
                    seed.sizes,
                    seed.warps,
                    stages,
                    MMA_DAG_TCGEN05,
                    epilogue=seed.epilogue or MMA_DAG_EPILOGUE_ROW,
                    lookahead=MMA_DAG_LOOKAHEAD_ON,
                )
                is not None
            ):
                continue
            ranked.insert(
                at + 1,
                dataclasses.replace(
                    seed, stages=stages, lookahead=MMA_DAG_LOOKAHEAD_ON
                ),
            )

    def persistent_variants(self, ranked: list[MmaDagSeed], top: MmaDagSeed) -> None:
        """The top tensor-memory seed again as a persistent launch at its
        occupancy (the per-CTA setup paid once and no relaunch between a
        CTA's tiles: b8 h80 mamba2 chunk state 161 -> 154 us), behind it,
        and at one stage, whose occupancy a streaming program may want over
        the ring (that kernel: four CTAs of one 128-deep stage per SM
        against two of two stages).  A region program's tile loop also
        issues the next tile's loads under this tile's epilogue (the
        chunked linear-attention dqkg at (8, 8, 1024, 64, 64): every CTA of
        the flat launch waited ~40 % of its span on its first TMA);
        ``tcgen05_persistent_ctas`` is 0 where its layout does not fit.
        And at one stage over the loop tile doubled (up to the extent)
        where that keeps the CTAs per SM: a persistent CTA walks several
        tiles, so each tile's loop wants the fewest iterations its shared
        memory allows -- one full slot instead of two half slots saves a
        barrier round and a commit wait per tile (dqkg at (8, 8, 1024, 64,
        64): [1, 64, 64] at one stage 19.4 us against [1, 64, 32] at two
        stages 21.7).  (The split / lookahead twins behind the top seed keep
        their places.)"""
        facts = self.facts
        if facts.tcgen05 is None:
            return
        sizes, warps, stages = top.tile
        at = self.index(ranked, top) + 1
        doubled = dict(sizes)
        for axis in facts.axes:
            size = sizes.get(axis.block_id)
            if axis.kind == AXIS_LOOP and type(size) is int and size < axis.extent:
                doubled[axis.block_id] = min(size * 2, axis.extent)
        variants: list[tuple[Mapping[int, int], int]] = [
            (sizes, depth) for depth in dict.fromkeys((stages, 1))
        ]
        if doubled != sizes:
            variants.append((doubled, 1))
        top_ctas = 0
        for variant, depth in variants:
            if (
                mma_dag_config_reason(facts, variant, warps, depth, MMA_DAG_TCGEN05)
                is not None
            ):
                continue
            ctas = tcgen05_persistent_ctas(facts, variant, depth)
            if variant is sizes:
                top_ctas = max(top_ctas, ctas)
            elif ctas < top_ctas:
                continue
            if ctas:
                ranked.insert(
                    at,
                    dataclasses.replace(
                        top, sizes=variant, stages=depth, persistent=ctas
                    ),
                )
                at += 1

    def derived_twins(self, ranked: list[MmaDagSeed]) -> None:
        """Pass chains (a dot operand that is a pointwise chain over loaded
        tiles): the first seed of each mode again with the chain written by
        the derived pass (``cute_mma_dag_derived='pass'``) right behind it,
        so the autotuner compares the two routes at the same tile.  On
        tensor memory the pass route leads where every loop of the program
        streams under it (the K-loop GEMMs with a computed operand: the
        chain's tile is a ring slot and the loop never waits for the
        previous batch; se_block dx at 1024x512 [64, 64, 64] 8w s4: pass
        9.9 us, exchange 12.0; at 4096x1024 [128, 128, 64] 8w s2: 67
        against 72), the exchange route elsewhere."""
        facts = self.facts
        if not facts.pass_chains:
            return
        tc_facts = facts.tcgen05
        pass_leads = (
            tc_facts is not None
            and bool(facts.loops)
            and tc_facts.streamed_loops == len(facts.loops)
        )
        seen_modes: set[str] = set()
        at = 0
        while at < len(ranked):
            seed = ranked[at]
            if seed.mode not in seen_modes:
                seen_modes.add(seed.mode)
                twin = dataclasses.replace(seed, derived=MMA_DAG_DERIVED_PASS)
                if pass_leads and seed.mode == MMA_DAG_TCGEN05:
                    ranked[at] = twin
                    ranked.insert(at + 1, seed)
                else:
                    ranked.insert(at + 1, twin)
                at += 1
            at += 1

    def mma_warp_twins(self, ranked: list[MmaDagSeed]) -> None:
        """The MMA warp (``cute_mma_dag_pass_warps='mma'``): the first
        tensor-memory seed -- and its pass-route twin -- again with the
        streamed K loop warp-specialized (the config's warps run the
        operand passes, one more warp issues the batches and refills; no
        CTA barrier in the loop), right behind each, where the loop's
        passes give the warp a subject at that route (se_block backward at
        4096x1024 on a B200: dx 22.1 -> 21.1 us, dw 39.9 -> 35.9 against
        the exchange-route winners, the cell 69.6 -> 63.4 us graph).  The
        plain seed stays the promoted default; the autotuner measures
        both."""
        facts = self.facts
        if facts.tcgen05 is None or not facts.tcgen05.streamed:
            return
        top_at = next(
            (i for i, seed in enumerate(ranked) if seed.mode == MMA_DAG_TCGEN05),
            None,
        )
        if top_at is None:
            return
        top = ranked[top_at]
        twins = [
            at
            for at in (top_at, top_at + 1)
            if at < len(ranked)
            and ranked[at].mode == MMA_DAG_TCGEN05
            and (
                at == top_at
                or ranked[at].derived == MMA_DAG_DERIVED_PASS
                or top.derived == MMA_DAG_DERIVED_PASS
            )
            and ranked[at].tile == top.tile
        ]
        for at in sorted(twins, reverse=True):
            seed = ranked[at]
            if (
                mma_dag_pass_warps_reason(
                    facts,
                    seed.warps,
                    seed.stages,
                    MMA_DAG_TCGEN05,
                    MMA_DAG_PASS_WARPS_MMA,
                    seed.derived,
                )
                is not None
                or mma_dag_config_reason(
                    facts,
                    seed.sizes,
                    seed.warps,
                    seed.stages,
                    MMA_DAG_TCGEN05,
                    seed.derived,
                    epilogue=seed.epilogue or MMA_DAG_EPILOGUE_ROW,
                    lookahead=seed.lookahead or MMA_DAG_LOOKAHEAD_OFF,
                    persistent=seed.persistent > 0,
                    pass_warps=MMA_DAG_PASS_WARPS_MMA,
                )
                is not None
            ):
                continue
            ranked.insert(
                at + 1, dataclasses.replace(seed, pass_warps=MMA_DAG_PASS_WARPS_MMA)
            )

    def aux_twin(self, ranked: list[MmaDagSeed]) -> None:
        """The first warp seed again with its side loads riding the ring
        (``cute_mma_dag_aux='ring'``), right behind the seed (and its
        derived-route twin, when it has one): a serial chunk loop's decay
        scalar and gate row are first touched from DRAM every iteration,
        which the per-thread loads expose (bwd_dh at (8, 8, 1024, 64, 64):
        19.9 -> 11.1 us on the warp tile; gated fwd_h behind the writer of
        its gates in the mamba2 ssd pipeline).  The plain seed stays the
        promoted default; the autotuner measures both.  No twin without a
        subject (``aux_candidates`` is False when no side load varies with
        a loop whose ring stages a tile for the bound inputs)."""
        if not self.facts.aux_candidates:
            return
        self.insert_warp_twin(
            ranked,
            lambda seed: seed.derived == MMA_DAG_DERIVED_PASS,
            lambda seed: dataclasses.replace(seed, aux=MMA_DAG_AUX_RING),
        )

    def hinted_twin(self, ranked: list[MmaDagSeed]) -> None:
        """The first warp seed again with the staged operand tiles' cp.async
        packets hinted ``L2::evict_last`` (``load_eviction_policies``
        "l2_last" at the staged slots, ``MMA_DAG_L2_HINTS``), right behind
        it and its derived-route / side-load twins: the operand tiles of a
        cold launch stay partly L2-resident across other traffic behind the
        hint (the indexer's decode at s0, B200, campaign protocol: 2.8 ->
        2.5 us against Triton's evict_last kernel's 2.4; s1 7.7 -> 7.5).
        The plain seed stays the promoted default; the autotuner measures
        both.  No twin where the hinted packets cannot be verified
        (``hinted_cp_async_available``: the normalizer pins the slots to ""
        there, so the twin would be the seed again)."""
        facts = self.facts
        if not (
            facts.staged_slots
            and self.spec.load_eviction_policies.length > max(facts.staged_slots)
            and hinted_cp_async_available()
        ):
            return
        self.insert_warp_twin(
            ranked,
            lambda seed: (
                seed.derived == MMA_DAG_DERIVED_PASS or seed.aux == MMA_DAG_AUX_RING
            ),
            lambda seed: dataclasses.replace(seed, hinted=True),
        )

    def occupancy_twin(self, ranked: list[MmaDagSeed]) -> None:
        """The first warp seed again with the one-CTA occupancy hint
        (``cute_min_blocks_per_mp`` 1), behind its other twins: ptxas
        otherwise budgets registers for the CTAs the shared-memory
        footprint admits, and a single-wave kernel gains nothing from that
        occupancy (chunk_scan at s1, 256 CTAs: 4.22 -> 3.95 us with the
        hint on the same tile / warps / stages; the search found it in one
        of three cold draws)."""
        if not self.spec.supports_config_key(self.occupancy_key):
            return
        self.insert_warp_twin(
            ranked,
            lambda seed: (
                seed.derived == MMA_DAG_DERIVED_PASS
                or seed.aux == MMA_DAG_AUX_RING
                or seed.hinted
            ),
            lambda seed: dataclasses.replace(seed, occupancy=True),
        )

    # ----------------------------------------------------------------- helpers

    @staticmethod
    def index(ranked: list[MmaDagSeed], seed: MmaDagSeed) -> int:
        """The rank of the first entry that is ``seed`` (same mode, tile,
        exchange and pass warps; the twins' other knobs do not count)."""
        return next(i for i, entry in enumerate(ranked) if entry.same_seed(seed))

    @staticmethod
    def insert_warp_twin(
        ranked: list[MmaDagSeed],
        behind: Callable[[MmaDagSeed], bool],
        twin: Callable[[MmaDagSeed], MmaDagSeed],
    ) -> None:
        """Insert ``twin`` of the first warp seed behind it and behind the
        twins of it that ``behind`` recognizes."""
        at = next(
            (i for i, seed in enumerate(ranked) if seed.mode == MMA_DAG_WARP), None
        )
        if at is None:
            return
        insert_at = at + 1
        while insert_at < len(ranked) and behind(ranked[insert_at]):
            insert_at += 1
        ranked.insert(insert_at, twin(ranked[at]))

    def resolved(self, sizes: Mapping[int, int]) -> list[int]:
        facts = self.facts
        return [cast("int", facts.block_size(i, sizes)) for i in range(len(facts.axes))]

    # ----------------------------------------------------------------- configs

    def configs(self, ranked: list[MmaDagSeed]) -> list[Config]:
        """The ranked seeds as configs over the spec's default block sizes.

        fp32 snapshots are 8-byte fragment pairs either way: the direct pair
        stores beat the staging round trip (bwd_dh at s2: 255 us against
        263); 16-bit snapshots gain from the 16-byte packets of the staging
        tile (fwd_h: 137 against 180).  Tensor-memory snapshots always go
        through the staging tile: the direct fp32 pair stores from the TMEM
        rows measured 397 us against 176 on bwd_dh at s2.  A thread's row of
        more than two 64-column chunks spills held whole across the
        epilogue: stream it (matmul_layernorm at 2048^3, 256 columns per
        thread: 25.4 -> 23.9 us per call; the 128-column form reads 0.3 us
        better whole).  A seed slicing the cluster-split axis names its
        cluster, and launches as a programmatic dependent: the region
        renderer's prologue (barriers, tensor memory, the cluster sync)
        then overlaps the previous kernel and its epilogue the next one's
        prologue (matmul_layernorm, 16-call per-call us on a B200: 4.10 ->
        3.46 at (128, 256, 256), 7.17 -> 6.67 at (512, 1024, 1024),
        unchanged at 2048^3); both ways of combining the split's rows are
        seeded: the cluster (a portable one) first, the fixup grid behind it
        where the program admits it; a split wider than a cluster is the
        fixup grid alone.
        """
        facts, spec = self.facts, self.spec
        block_ids = spec.block_sizes.valid_block_ids()
        default_sizes = spec.default_config().config.get("block_sizes", [])
        assert isinstance(default_sizes, list)
        store = mma_dag_seed_store(facts)
        eviction_length = spec.load_eviction_policies.length
        streamed_epilogue = (
            spec.cute_mma_dag_epilogue is not None
            and MMA_DAG_EPILOGUE_STREAMED in spec.cute_mma_dag_epilogue.choices
        )
        seeds: list[Config] = []
        wider_fixup_seeds: list[Config] = []
        split_fixup_seeds: list[Config] = []
        pair_seeds: list[Config] = []
        split_exchange = (
            facts.tcgen05 is not None
            and facts.tcgen05.split_exchange
            and spec.cute_mma_dag_epilogue is not None
            and MMA_DAG_EPILOGUE_SPLIT in spec.cute_mma_dag_epilogue.choices
        )
        paired_head: list[Config] = []
        sleeping: list[Config] = []
        late_retirement: list[Config] = []
        key_clip_seeds: list[Config] = []
        partition_seeds: list[Config] = []
        prefetch_seeds: list[Config] = []
        release_lead_seeds: list[Config] = []
        page_order_seeds: list[Config] = []
        store_policy_seeds: list[Config] = []
        cold_prefetch_seeds: list[Config] = []
        range_ahead_seeds: list[Config] = []
        partition_look_seeds: list[Config] = []
        scale_hint_seeds: list[Config] = []
        query_tma: list[Config] = []
        value_metadata: list[Config] = []
        value_metadata_policies: list[Config] = []
        value_metadata_probability: list[Config] = []
        probability_seeds: list[Config] = []
        for seed in ranked:
            block_sizes = list(default_sizes)
            for block_id, size in seed.sizes.items():
                if block_id in block_ids:
                    block_sizes[spec.block_sizes.block_id_to_index(block_id)] = size
            config: dict[str, object] = {
                "block_sizes": block_sizes,
                MMA_DAG_KEY: seed.mode,
                MMA_DAG_WARPS_KEY: seed.warps,
                MMA_DAG_STAGES_KEY: seed.stages,
                MMA_DAG_STORE_KEY: (
                    MMA_DAG_STORE_STAGED if seed.mode == MMA_DAG_TCGEN05 else store
                ),
                MMA_DAG_PASS_WARPS_KEY: seed.pass_warps,
                MMA_DAG_LOADS_KEY: seed.loads,
                MMA_DAG_DERIVED_KEY: seed.derived,
            }
            if seed.fixed_first:
                orders = fixed_first_orders(facts, spec)
                assert orders is not None
                config["loop_orders"] = orders
            if seed.slot_release != MMA_DAG_SLOT_RELEASE_BARRIER:
                config[MMA_DAG_SLOT_RELEASE_KEY] = seed.slot_release
            if seed.unroll != 1:
                config[MMA_DAG_UNROLL_KEY] = seed.unroll
            if seed.exchange != MMA_DAG_EXCHANGE_AUTO:
                config[MMA_DAG_EXCHANGE_KEY] = seed.exchange
            if seed.persistent:
                config[MMA_DAG_PERSISTENT_KEY] = seed.persistent
            if seed.epilogue is not None:
                config[MMA_DAG_EPILOGUE_KEY] = seed.epilogue
            if (
                seed.mode == MMA_DAG_TCGEN05
                and streamed_epilogue
                and wide_epilogue_rows(facts, seed.sizes)
            ):
                config[MMA_DAG_EPILOGUE_KEY] = MMA_DAG_EPILOGUE_STREAMED
            if seed.lookahead is not None:
                config[MMA_DAG_LOOKAHEAD_KEY] = seed.lookahead
            if seed.aux != MMA_DAG_AUX_REGISTER:
                config[MMA_DAG_AUX_KEY] = seed.aux
            if seed.occupancy:
                config[self.occupancy_key] = 1
            if seed.hinted:
                policies = [""] * eviction_length
                for slot in facts.staged_slots:
                    policies[slot] = "l2_last"
                config["load_eviction_policies"] = policies
            cluster = facts.cluster_of(seed.sizes)
            if cluster > 1:
                config[MMA_DAG_CLUSTER_KEY] = cluster
                if seed.mode == MMA_DAG_TCGEN05:
                    config["cute_pdl"] = True
                    if cluster <= MMA_DAG_CLUSTER_MAX:
                        seeds.append(
                            Config.from_dict(
                                {**config, MMA_DAG_SPLIT_KEY: MMA_DAG_SPLIT_CLUSTER}
                            )
                        )
                    if fixup_admitted(facts):
                        seeds.append(
                            Config.from_dict(
                                {**config, MMA_DAG_SPLIT_KEY: MMA_DAG_SPLIT_FIXUP}
                            )
                        )
                        wider = (
                            None
                            if wider_fixup_seeds
                            else tcgen05_wider_fixup_seed(facts, seed.sizes)
                        )
                        if wider is not None:
                            # The first seed's fixup grid at twice the split.
                            wider_sizes, wider_warps, wider_stages = wider
                            wider_config = {
                                **config,
                                MMA_DAG_CLUSTER_KEY: facts.cluster_of(wider_sizes),
                                MMA_DAG_SPLIT_KEY: MMA_DAG_SPLIT_FIXUP,
                                MMA_DAG_WARPS_KEY: wider_warps,
                                MMA_DAG_STAGES_KEY: wider_stages,
                            }
                            if seed.epilogue is None:
                                wider_config.pop(MMA_DAG_EPILOGUE_KEY, None)
                                if streamed_epilogue and wide_epilogue_rows(
                                    facts, wider_sizes
                                ):
                                    wider_config[MMA_DAG_EPILOGUE_KEY] = (
                                        MMA_DAG_EPILOGUE_STREAMED
                                    )
                            if spec.cute_mma_dag_side is not None:
                                # The grid's narrowest tiles read their
                                # side vectors as global packets
                                # (``MMA_DAG_SIDE_KEY``: staging them cost
                                # the kernel of this grid 1.5% at
                                # matmul_layernorm (512, 1024, 1024)).
                                wider_config[MMA_DAG_SIDE_KEY] = MMA_DAG_SIDE_GLOBAL
                            wider_fixup_seeds.append(Config.from_dict(wider_config))
                        if (
                            split_exchange
                            and not split_fixup_seeds
                            and seed.epilogue is None
                            and mma_dag_config_reason(
                                facts,
                                seed.sizes,
                                TCGEN05_SPLIT_WARPS,
                                seed.stages,
                                MMA_DAG_TCGEN05,
                                epilogue=MMA_DAG_EPILOGUE_SPLIT,
                            )
                            is None
                        ):
                            # The first seed's fixup grid under the split
                            # epilogue: two threads per row, the halves of
                            # a reduced row meeting in the grid's round.
                            # A thread's epilogue is serial work over its
                            # columns, so the four warps of the row layout
                            # leave a one-CTA-per-SM grid's epilogue at
                            # half the rate two CTAs per SM give it
                            # (matmul_layernorm at 2048^3, fp16, GB300, 8
                            # x 256 columns, four stages: 21.2 us streamed
                            # on four warps, 19.1 split).
                            split_fixup_seeds.append(
                                Config.from_dict(
                                    {
                                        **config,
                                        MMA_DAG_SPLIT_KEY: MMA_DAG_SPLIT_FIXUP,
                                        MMA_DAG_WARPS_KEY: TCGEN05_SPLIT_WARPS,
                                        MMA_DAG_EPILOGUE_KEY: MMA_DAG_EPILOGUE_SPLIT,
                                    }
                                )
                            )
                        if (
                            not pair_seeds
                            and seed.epilogue is None
                            and not seed.persistent
                            and pair_admitted(facts)
                            and pair_bind_reason(facts) is None
                            and pair_row_tiles_reason(facts, seed.sizes) is None
                        ):
                            # The first seed's grid as two-CTA pairs: a CTA
                            # stages half of the B tile, so the ring takes
                            # the deepest stage count its smaller slots
                            # admit (matmul_layernorm at (4096, 1024, 4096),
                            # fp16, GB300, 4 x 256 columns under the split
                            # epilogue: six 32 KiB slots where the one-CTA
                            # grid holds four of 48 KiB, 30.3 -> 27.7 us).
                            # Under the split epilogue where the program
                            # takes it on the grid (the split seed above).
                            pair_knobs: dict[str, object] = {}
                            if split_exchange:
                                pair_knobs = {
                                    MMA_DAG_WARPS_KEY: TCGEN05_SPLIT_WARPS,
                                    MMA_DAG_EPILOGUE_KEY: MMA_DAG_EPILOGUE_SPLIT,
                                }
                            pair_warps = cast(
                                "int", pair_knobs.get(MMA_DAG_WARPS_KEY, seed.warps)
                            )
                            pair_epilogue = cast(
                                "str",
                                pair_knobs.get(
                                    MMA_DAG_EPILOGUE_KEY,
                                    config.get(
                                        MMA_DAG_EPILOGUE_KEY, MMA_DAG_EPILOGUE_ROW
                                    ),
                                ),
                            )
                            for pair_stages in sorted(
                                MMA_DAG_STAGE_CHOICES, reverse=True
                            ):
                                if (
                                    mma_dag_config_reason(
                                        facts,
                                        seed.sizes,
                                        pair_warps,
                                        pair_stages,
                                        MMA_DAG_TCGEN05,
                                        seed.derived,
                                        epilogue=pair_epilogue,
                                        pair=True,
                                    )
                                    is None
                                ):
                                    pair_config = {
                                        **config,
                                        **pair_knobs,
                                        MMA_DAG_SPLIT_KEY: MMA_DAG_SPLIT_PAIR,
                                        MMA_DAG_STAGES_KEY: pair_stages,
                                    }
                                    pair_seeds.append(Config.from_dict(pair_config))
                                    if spec.cute_mma_dag_ring_prefetch is not None:
                                        # ... and with the K loop's idle
                                        # warps warming L2 a few tiles
                                        # ahead of the ring (inputs that do
                                        # not sit in L2: 26.5 -> 26.0 us of
                                        # kernel time at that shape).
                                        pair_seeds.append(
                                            Config.from_dict(
                                                {
                                                    **pair_config,
                                                    MMA_DAG_RING_PREFETCH_KEY: RING_PREFETCH_SEED,
                                                }
                                            )
                                        )
                                    if spec.cute_mma_dag_fixup_settle is not None:
                                        # ... and with a longer pause ahead
                                        # of the round's speculative read
                                        # (``FIXUP_SETTLE_SEED``).
                                        pair_seeds.append(
                                            Config.from_dict(
                                                {
                                                    **pair_config,
                                                    MMA_DAG_FIXUP_SETTLE_KEY: FIXUP_SETTLE_SEED,
                                                }
                                            )
                                        )
                                    break
                    continue
            seeds.append(Config.from_dict(config))
        if (
            spec.cute_mma_dag_chain_groups is not None
            and facts.tcgen05 is not None
            and facts.tcgen05.vertical_chain is not None
        ):
            from .cute_mma_dag import MMA_DAG_CHAIN_GROUPS_KEY
            from .cute_mma_dag import MMA_DAG_EPILOGUE_CHAIN
            from .cute_mma_dag_tcgen05_vertical import vertical_chain_seed_tuples

            for vc_sizes, vc_stages, vc_groups in vertical_chain_seed_tuples(facts):
                vc_block_sizes = list(default_sizes)
                for block_id in block_ids:
                    if block_id in vc_sizes:
                        vc_block_sizes[spec.block_sizes.block_id_to_index(block_id)] = (
                            vc_sizes[block_id]
                        )
                vc_cfg: dict[str, object] = {
                    "block_sizes": vc_block_sizes,
                    MMA_DAG_KEY: MMA_DAG_TCGEN05,
                    MMA_DAG_WARPS_KEY: 4,
                    MMA_DAG_STAGES_KEY: vc_stages,
                    MMA_DAG_STORE_KEY: MMA_DAG_STORE_STAGED,
                    MMA_DAG_EPILOGUE_KEY: MMA_DAG_EPILOGUE_CHAIN,
                    MMA_DAG_CHAIN_GROUPS_KEY: vc_groups,
                    "pid_type": "flat",
                }
                if spec.supports_config_key("cute_pdl"):
                    vc_cfg["cute_pdl"] = True
                seeds.append(Config.from_dict(vc_cfg))
        attention = facts.attention
        if attention is not None and spec.supports_config_key(self.occupancy_key):
            from .paged_attention_config import paged_attention_config_reason
            from .paged_attention_config import paged_attention_required_knobs

            # Semantic recognition alone implies no default: the explicit
            # topologies follow the ordinary seed ranking. The exception is
            # the paired family, which leads every seed (``paired_head``
            # below).
            sizes = {
                axis.block_id: 1 if axis.kind == AXIS_LEAD else axis.extent
                for axis in facts.axes
            }
            for axis, extent in (
                (attention.query_axis, attention.query_block),
                (attention.key_axis, attention.key_width),
                (attention.dimension_axis, attention.dimension),
            ):
                sizes[facts.axes[axis].block_id] = extent
            block_sizes = list(default_sizes)
            for block_id in block_ids:
                if block_id in sizes:
                    block_sizes[spec.block_sizes.block_id_to_index(block_id)] = sizes[
                        block_id
                    ]
            # The four TMA operands can tune independently. Seed both uniform
            # L2 priorities alongside the unchanged default; no shape selects one.
            priorities = (
                ("", "streaming", "l2_last")
                if any(slot is not None for slot in attention.tma_load_slots)
                else ("",)
            )

            def policy_bundle(policy: str) -> list[str]:
                policies = [""] * eviction_length
                for slot in attention.tma_load_slots:
                    if slot is not None:
                        # The heuristic scatters phase-local seed policies
                        # into the bundle once.
                        policies[slot] = policy
                return policies

            for pass_warps in paged_attention_pass_warp_choices(facts):
                probability_choices = tuple(
                    choice
                    for choice in paged_attention_probability_choices(facts, pass_warps)
                    if choice != MMA_DAG_PROBABILITY_SCHEDULE_SERIAL
                )
                occupancies = attention.min_blocks_per_mp_choices(
                    scoped_registers=pass_warps == MMA_DAG_PASS_WARPS_ATTENTION_SCOPED,
                    paired_items=pass_warps == MMA_DAG_PASS_WARPS_ATTENTION_PAIRED,
                )
                config = {
                    **paged_attention_required_knobs(facts),
                    "block_sizes": block_sizes,
                    MMA_DAG_PASS_WARPS_KEY: pass_warps,
                    self.occupancy_key: occupancies[0],
                    "cute_pdl": False,
                    "pid_type": "flat",
                    "load_eviction_policies": [""] * eviction_length,
                }
                if (
                    pass_warps == MMA_DAG_PASS_WARPS_ATTENTION_PAIRED
                    and capture_policy_available(spec)
                ):
                    # The proved paired kernel's dependent launch is guarded
                    # at capture time (``capture_pdl``): seed what an absent
                    # ``cute_pdl`` normalizes to. Timing one eager launch
                    # cannot rank this policy, so every paired seed has it;
                    # an override that contradicts it declines it at transfer
                    # (``_decline_overridden_capture_policy``).
                    # A search whose benchmark observes the policy gets the
                    # other policies on the leading seed (``paired_head``).
                    config.update(CUTE_PDL_CAPTURE_DEFAULT)
                # Where the kernel's default clips the leading side alone, one
                # counterpart per V lag clips both sides (seeded below).
                key_clips = paged_attention_key_clip_choices(attention, pass_warps)
                seed_both_clips = (
                    key_clips[0] == MMA_DAG_KEY_CLIP_LEADING
                    and MMA_DAG_KEY_CLIP_BOTH in key_clips
                )
                if (
                    paged_attention_config_reason(facts, sizes, config) is None
                    and mma_dag_config_reason(
                        facts,
                        sizes,
                        attention.compute_warps,
                        attention.raw_stages,
                        MMA_DAG_TCGEN05,
                        pass_warps=pass_warps,
                    )
                    is None
                ):
                    if pass_warps == MMA_DAG_PASS_WARPS_ATTENTION_PAIRED:
                        # Rank 0, the autotune-off default of every kernel
                        # with the pair proof: the paired schedule with the
                        # V load two tiles behind K, streaming L2 hints on
                        # the TMA operands and, where proved, the query map
                        # and the early probability schedule. It is the
                        # fastest of the attention seeds on windowed and on
                        # full attention, and the per-key ``attention``
                        # schedule the slowest. Like every paired seed it
                        # carries the schedule's retirement and
                        # dependent-launch defaults and takes the kernel's
                        # default key clip.
                        head = {
                            **config,
                            MMA_DAG_V_LAG_KEY: 2,
                            MMA_DAG_EARLY_TMEM_RETIREMENT_KEY: True,
                            "load_eviction_policies": policy_bundle(
                                "streaming" if "streaming" in priorities else ""
                            ),
                        }
                        if attention.query_tma_available:
                            head[MMA_DAG_QUERY_TMA_KEY] = True
                        if MMA_DAG_PROBABILITY_SCHEDULE_EARLY in probability_choices:
                            head[MMA_DAG_PROBABILITY_SCHEDULE_KEY] = (
                                MMA_DAG_PROBABILITY_SCHEDULE_EARLY
                            )
                        paired_head.append(Config.from_dict(head))
                        if (
                            MMA_DAG_PARTITION_BALANCED in attention.partition_choices
                            and attention.partition_units > spec.num_sm
                        ):
                            # More units than SMs: one unit per CTA runs in
                            # waves, and the last wave leaves SMs idle while
                            # its longest units finish. The leading family
                            # with equal shares of the pages on one wave of
                            # CTAs follows the other seeds (below); with
                            # every unit on an SM of its own the partition
                            # only adds its plan and its merges, and no seed
                            # names it. B200, 148 SMs, us per call, one unit
                            # per CTA against balanced: 320 requests 64.1 /
                            # 59.3 (2047-key window) and 699 / 653 (211
                            # pages); 200 requests 40.0 / 41.1 and 769 /
                            # 757 (391 pages); 128 requests 25.2 / 26.1.
                            balanced = {
                                **head,
                                MMA_DAG_PARTITION_KEY: MMA_DAG_PARTITION_BALANCED,
                            }
                            partition_seeds.append(Config.from_dict(balanced))
                            if (
                                not attention.windowed
                                and PARTITION_SEED_SKEW
                                in attention.partition_skew_choices
                                and spec.cute_mma_dag_partition_skew_searched
                            ):
                                # Shares that fall from the first CTA to the
                                # last, where the search samples the skew:
                                # elsewhere the benchmark cannot rank this
                                # seed against the one above, and it would
                                # only compile and time one more kernel.
                                # B200, no window, us per call without
                                # a skew / 8 / 16 pages: 320 requests of 211
                                # pages 653.0 / 652.4 / 652.7, 200 requests of
                                # 391 pages 756.7 / 753.1 / 757.4 (over six
                                # cases each 0.2% and 0.4% better at 8, 0.3%
                                # and 0.1% worse at 16). A window's few pages
                                # lose to any skew they would apply whole (8
                                # pages on shares of 39 and 25: 7% and 10%
                                # more time), which is why a launch applies
                                # at most a thirty-second of its share: no
                                # seed names a skew there.
                                skewed = {
                                    **balanced,
                                    MMA_DAG_PARTITION_SKEW_KEY: PARTITION_SEED_SKEW,
                                }
                                if spec.cute_pdl_capture_overlap_searched:
                                    # With the skew, releasing the dependents
                                    # at entry beat the loader's tail, the
                                    # default of one wave. Same B200 cases,
                                    # handwritten / Helion over twelve, by the
                                    # means of 3 x 20 samples, in two runs.
                                    # The four configs side by side: balanced
                                    # 0.987, with the skew 0.991, with the
                                    # entry release 0.990, with both 0.993.
                                    # Three of them again: balanced 0.988,
                                    # with the skew 0.990, with both 0.994.
                                    # A cold search of the 320-request kernel
                                    # settled on both. Only a bank cycle
                                    # shows a search the release; elsewhere
                                    # the seed keeps the default.
                                    skewed["cute_pdl_release"] = (
                                        CUTE_PDL_RELEASE_DEFAULT
                                    )
                                partition_seeds.append(Config.from_dict(skewed))
                        # The leading family with each seeded boundary
                        # prefetch: the prefetch seeds, and the families the
                        # reversed-order seeds repeat.
                        prefetch_families: list[dict[str, object]] = []
                        if (
                            spec.cute_mma_dag_boundary_prefetch is not None
                            and spec.cute_mma_dag_boundary_prefetch_searched
                        ):
                            # The benchmark cycles input banks, the regime
                            # in which a boundary prefetch can pay, and the
                            # search samples it: the leading family follows
                            # the other seeds with 8 and with 12 pages per
                            # served unit. No shape selects one: on a B200
                            # with two or three banks, 2047-key window, us
                            # per call against none, 8 / 12 pages took 0.9 /
                            # 1.0 off 128 requests, 0.95 / 1.3 off 200 and
                            # 1.4 / 1.0 off 320, and either added about 3
                            # us to 320 requests of 211 pages; with six
                            # banks or more the gain at 128 requests is a
                            # loss, and with requests of unequal length 12
                            # pages cost about 1 us where 8 kept at most 0.3.
                            # The step from none is too small and too
                            # coupled (the pages, and for a one-wave grid
                            # the release) to be found reliably without a
                            # seed. Elsewhere no seed names the knob.
                            prefetch_families = [
                                {**head, MMA_DAG_BOUNDARY_PREFETCH_KEY: pages}
                                for pages in BOUNDARY_PREFETCH_SEED_PAGES
                            ]
                            prefetch_seeds.extend(
                                Config.from_dict(family) for family in prefetch_families
                            )
                        if (
                            spec.cute_mma_dag_release_lead is not None
                            and spec.cute_pdl_capture_overlap_searched
                            and attention.one_wave_units
                            and not attention.windowed
                        ):
                            # The benchmark times back-to-back captured
                            # calls, the only regime that shows when the
                            # next call may start, and the search samples
                            # the lead of the tail release: the leading
                            # family follows the other seeds with 16 pages
                            # for a kernel without a window, on a grid of
                            # one wave, where the release is the loader's.
                            # B200, two banks, us per call against the
                            # release's four pages: 8 and 16 pages took 1.0
                            # off 128 requests of 211 pages and 2.0 off 128
                            # of 391 at two calls per sample, and 1.9 / 2.4
                            # and 4.25 / 5.4 at six. A window's few pages
                            # lose to it (16 pages added 2.0 to 3.4 us to a
                            # 17-page window at 128 requests), so no seed
                            # names a lead there, and none outside a search
                            # that samples the release.
                            longer_lead = {
                                **head,
                                MMA_DAG_RELEASE_LEAD_KEY: RELEASE_LEAD_SEED_PAGES,
                            }
                            release_lead_seeds.append(Config.from_dict(longer_lead))
                            if (
                                spec.cute_mma_dag_value_ring is not None
                                and VALUE_RING_SEED_PAGES
                                in spec.cute_mma_dag_value_ring.choices
                            ):
                                # Once more with a raw V ring of three pages
                                # per head and V issued with its K. The
                                # deeper ring gains only beside the longer
                                # lead (or a page order that shortens the
                                # stream's period): alone it read within
                                # noise at twelve calls a sample (-0.5 us
                                # over eight cases, +0.8 on one), on top of
                                # the lead 2.0 us less, so a search that
                                # moves one knob at a time from a config
                                # without the lead would drop it. And it
                                # needs the V requests in step with K's:
                                # with V three tiles behind, the pair
                                # gained 1.0 us on one case where it gained
                                # 3.1 with none, which the kernel without
                                # the pair cannot tell apart (264.19
                                # against 264.22 us).
                                release_lead_seeds.append(
                                    Config.from_dict(
                                        {
                                            **longer_lead,
                                            MMA_DAG_VALUE_RING_KEY: VALUE_RING_SEED_PAGES,
                                            MMA_DAG_V_LAG_KEY: 0,
                                        }
                                    )
                                )
                        if (
                            spec.cute_mma_dag_page_order is not None
                            and attention.one_wave_units
                            and not attention.windowed
                        ):
                            # A kernel without a window on a grid of one
                            # wave, whose units can have enough interior
                            # pages: the leading family follows the other
                            # seeds in bucketed page order, in every timing
                            # regime, and where the seeds above name the
                            # longer lead, the last of them once more in
                            # that order: the one with the deeper ring where
                            # the device holds that ring, the lead alone
                            # otherwise. B200, 128 requests of
                            # 211 and 391 pages over two input banks,
                            # handwritten / Helion over twelve cases: the
                            # order alone took 0.9856 to 0.9925, and on top
                            # of the lead and the ring 0.9942 to 0.9999. A
                            # search finds neither reliably on its own: each
                            # of the three moves a call by less than the
                            # benchmark's timer step.
                            bucketed = {
                                MMA_DAG_PAGE_ORDER_KEY: MMA_DAG_PAGE_ORDER_BUCKETED
                            }
                            page_order_seeds.append(
                                Config.from_dict({**head, **bucketed})
                            )
                            if release_lead_seeds:
                                combined = {
                                    **release_lead_seeds[-1].config,
                                    **bucketed,
                                }
                                page_order_seeds.append(Config.from_dict(combined))
                                if (
                                    MMA_DAG_VALUE_RING_KEY in combined
                                    and spec.cute_mma_dag_boundary_prefetch is not None
                                    and spec.cute_mma_dag_boundary_prefetch_searched
                                    and PAGE_ORDER_PREFETCH_SEED_PAGES
                                    in spec.cute_mma_dag_boundary_prefetch.choices
                                ):
                                    # Where the search also samples a
                                    # boundary prefetch and seeds it (above),
                                    # the lead, the ring and the order once
                                    # more on that family, with the pages of
                                    # the order's head: what a prefetch
                                    # requests in source order and a bucketed
                                    # stream still streams first. A search
                                    # does not walk there from the seed
                                    # without a prefetch: of four cold
                                    # searches of 128 requests none timed the
                                    # three with a four-page prefetch, and
                                    # set by hand that form read one timer
                                    # step (1.0 us of 260 and of 480) below
                                    # the returned config on two of the
                                    # cases. (On the other two the hand-set
                                    # config, one with four pages and one
                                    # without a prefetch, read one step
                                    # above.) As a seed the form is timed in
                                    # every such search, and the final
                                    # selection's pinned-seed slot takes it
                                    # where it reads best among the seeds.
                                    page_order_seeds.append(
                                        Config.from_dict(
                                            {
                                                **combined,
                                                MMA_DAG_BOUNDARY_PREFETCH_KEY: (
                                                    PAGE_ORDER_PREFETCH_SEED_PAGES
                                                ),
                                            }
                                        )
                                    )
                        # The balanced seed in reversed page order, where
                        # the planner names one (below).
                        balanced_reversed: dict[str, object] | None = None
                        if (
                            spec.cute_mma_dag_page_order is not None
                            and MMA_DAG_PAGE_ORDER_REVERSED
                            in spec.cute_mma_dag_page_order.choices
                        ):
                            # A kernel with a sliding window that is offered
                            # the reversed walk: the leading family, and
                            # each boundary-prefetch seed where there are
                            # any, follow the other seeds twice in reversed
                            # order, in every timing regime. First with the
                            # clipped page 8 pages ahead of the walk's end
                            # and three pages of raw V per head (where the
                            # device holds them), then with the page last
                            # and the default ring. Both keep the family's
                            # V lag of two: with V issued with its K the
                            # first form lost its gains. Which form gains is
                            # a property of the case, so a search has to
                            # time both, and it does not walk to the first
                            # one knob at a time: where that form gains
                            # most, the order alone and the order beside the
                            # ring read the source order's step. (The
                            # measurements: this package's README.md, under
                            # "Special-purpose emitters", where it describes
                            # ``cute_mma_dag_page_order="reversed"``.)
                            families = [head, *prefetch_families]
                            reversed_order = {
                                MMA_DAG_PAGE_ORDER_KEY: MMA_DAG_PAGE_ORDER_REVERSED
                            }
                            deeper_ring = (
                                spec.cute_mma_dag_clipped_page_lead is not None
                                and CLIPPED_PAGE_LEAD_SEED
                                in spec.cute_mma_dag_clipped_page_lead.choices
                                and spec.cute_mma_dag_value_ring is not None
                                and VALUE_RING_SEED_PAGES
                                in spec.cute_mma_dag_value_ring.choices
                            )
                            for family in families:
                                if deeper_ring:
                                    page_order_seeds.append(
                                        Config.from_dict(
                                            {
                                                **family,
                                                **reversed_order,
                                                MMA_DAG_CLIPPED_PAGE_LEAD_KEY: (
                                                    CLIPPED_PAGE_LEAD_SEED
                                                ),
                                                MMA_DAG_VALUE_RING_KEY: (
                                                    VALUE_RING_SEED_PAGES
                                                ),
                                            }
                                        )
                                    )
                                page_order_seeds.append(
                                    Config.from_dict({**family, **reversed_order})
                                )
                            if (
                                partition_seeds
                                and spec.cute_mma_dag_clipped_page_lead is not None
                                and CLIPPED_PAGE_LEAD_SEED
                                in spec.cute_mma_dag_clipped_page_lead.choices
                                and MMA_DAG_PAGE_ORDER_REVERSED
                                in paged_attention_page_order_choices(
                                    attention,
                                    pass_warps,
                                    False,
                                    MMA_DAG_PARTITION_BALANCED,
                                )
                            ):
                                # More units than SMs, so the seeds above
                                # name the balanced partition, which runs
                                # the walk there: its seed follows once
                                # more in reversed order with the clipped
                                # page 8 pages ahead of a unit's end, in
                                # every timing regime. In source order each
                                # unit of a persistent CTA ends on its
                                # newest page's tile, which raises the
                                # maximum and rescales ahead of the unit's
                                # epilogue. Whether the walk gains is a
                                # property of the case and of its data, so
                                # a search has to time it. B200, 320
                                # requests of a 2047-key window in the SDG
                                # eval harness (zero prompt K and V), steps
                                # of 1.024 us against the source order: one
                                # step less at draft position 512 and 0.5
                                # to 0.7 us less without a step at draft
                                # position 0; one step more at position
                                # 1023, draft and verify, and in half or
                                # more of the legs at verify position 512.
                                # And a search does not walk there one knob
                                # at a time: the order alone, with the page
                                # last, read 0.15 us of that kernel's 0.75.
                                balanced_reversed = {
                                    **partition_seeds[0].config,
                                    **reversed_order,
                                    MMA_DAG_CLIPPED_PAGE_LEAD_KEY: (
                                        CLIPPED_PAGE_LEAD_SEED
                                    ),
                                }
                                page_order_seeds.append(
                                    Config.from_dict(balanced_reversed)
                                )
                        if attention.windowed and spec.supports_config_key(
                            "cute_store_policy"
                        ):
                            # A kernel with a sliding window: the leading
                            # family follows the other seeds once more with
                            # its output stores under the L2 evict-last
                            # hint, and so does its balanced form where the
                            # seeds above name one. Same values at the same
                            # addresses; what the hint changes is how long
                            # the lines of an output stay in L2, which a
                            # search reads only as a fraction of a timer
                            # step, so it does not walk there reliably from
                            # the plain stores. No seed names the hint for a
                            # kernel without a window, whose calls are ten
                            # times longer and read within noise. (The
                            # measurements: this package's README.md, under
                            # "Special-purpose emitters", where it describes
                            # ``cute_store_policy`` on the paired schedule.)
                            evict_last = {"cute_store_policy": "l2_evict_last"}
                            store_policy_seeds.append(
                                Config.from_dict({**head, **evict_last})
                            )
                            if partition_seeds:
                                store_policy_seeds.append(
                                    Config.from_dict(
                                        {**partition_seeds[0].config, **evict_last}
                                    )
                                )
                            if balanced_reversed is not None:
                                # And its reversed-order form, where the
                                # seeds above name one: the walk was
                                # measured on balanced configs that store
                                # under the hint.
                                store_policy_seeds.append(
                                    Config.from_dict(
                                        {**balanced_reversed, **evict_last}
                                    )
                                )
                        if (
                            balanced_reversed is not None
                            and spec.cute_mma_dag_boundary_prefetch_ahead is not None
                            and spec.cute_mma_dag_boundary_prefetch_searched
                            and spec.cute_mma_dag_value_ring_tiles is not None
                            and VALUE_RING_TILES_SEED
                            in spec.cute_mma_dag_value_ring_tiles.choices
                        ):
                            # A windowed kernel on a grid of more units
                            # than SMs, where the search samples the
                            # boundary prefetches: the balanced seed in
                            # reversed order follows once per distance of
                            # the range-ahead prefetch, each with a raw V
                            # ring of five tiles, and each once more with its
                            # output stores under the L2 evict-last hint
                            # where the seeds above name that hint. The
                            # three gain together and not one by one, so a
                            # search that steps one knob at a time from
                            # the walk sees nothing and drops each. B200,
                            # 320 requests of a 2047-key window in the SDG
                            # eval harness, frozen harness, us per call at
                            # two calls a sample against the source order
                            # (4 legs): the walk -0.58 +- 0.08, the walk
                            # with the prefetch -0.51 +- 0.07, the walk
                            # with the ring -0.68 +- 0.09, none of them a
                            # timer step; all three -1.16 +- 0.08, one
                            # step in 11 of 12 legs. Which distance: 48
                            # CTAs -1.11 +- 0.07, 96 CTAs -1.45 +- 0.10, so
                            # a search times both. At 12 calls a sample
                            # the walk's forms read slower than the source
                            # order at 296 and 320 requests on that GPU, so
                            # what a search's bank cycles make of the seed
                            # is the search's to say.
                            evict_last_form = (
                                [{"cute_store_policy": "l2_evict_last"}]
                                if store_policy_seeds
                                else []
                            )
                            triples = [
                                {
                                    **balanced_reversed,
                                    MMA_DAG_BOUNDARY_PREFETCH_AHEAD_KEY: distance,
                                    MMA_DAG_VALUE_RING_TILES_KEY: VALUE_RING_TILES_SEED,
                                }
                                for distance in (
                                    spec.cute_mma_dag_boundary_prefetch_ahead.choices
                                )
                                if distance
                            ]
                            range_ahead_seeds.extend(
                                Config.from_dict({**triple, **form})
                                for form in ({}, *evict_last_form)
                                for triple in triples
                            )
                            if (
                                spec.cute_mma_dag_partition_look is not None
                                and MMA_DAG_PARTITION_LOOK_SPARE
                                in spec.cute_mma_dag_partition_look.choices
                            ):
                                # Each of those seeds once more with the
                                # spare warp's look for a unit's lowest
                                # part. The look is the group's decision
                                # at an earlier time and bit-identical,
                                # and whether it gains is the bind's, so a
                                # search times both. (The measurements:
                                # this package's README.md, under
                                # "Special-purpose emitters", where it
                                # describes ``cute_mma_dag_partition_look``.)
                                # A seed is a legal config: none where the
                                # device does not hold the look's stage
                                # beside the seed's own raw V ring.
                                look_triples = [
                                    triple
                                    for triple in triples
                                    if MMA_DAG_PARTITION_LOOK_SPARE
                                    in paged_attention_partition_look_choices(
                                        attention,
                                        pass_warps,
                                        False,
                                        MMA_DAG_PARTITION_BALANCED,
                                        triple.get(
                                            MMA_DAG_VALUE_RING_KEY,
                                            PAIRED_DEFAULT_VALUE_RING,
                                        ),
                                        triple.get(MMA_DAG_VALUE_RING_TILES_KEY, 0),
                                    )
                                ]
                                look = {
                                    MMA_DAG_PARTITION_LOOK_KEY: (
                                        MMA_DAG_PARTITION_LOOK_SPARE
                                    )
                                }
                                store_forms = ({}, *evict_last_form)
                                partition_look_seeds.extend(
                                    Config.from_dict({**triple, **form, **look})
                                    for form in store_forms
                                    for triple in look_triples
                                )
                                if "streaming" in priorities and None not in (
                                    attention.tma_load_slots
                                ):
                                    # Every attention seed above hints its
                                    # four TMA operands alike, these with
                                    # streaming. Under a window that hint
                                    # costs on the two scale operands (B200,
                                    # 200 and 320 requests of a 2047-key
                                    # window: +0.20 to +0.95 us per call
                                    # against the default policy in twelve of
                                    # twelve cases); without a window the
                                    # default costs (8 to 12 timer steps,
                                    # about 1.5%), so only these seeds name
                                    # it. The look's seeds under the store
                                    # hint (the plain ones where no seed names
                                    # it) follow once more with the scales
                                    # under the default policy and raw K and
                                    # raw V streaming, that form once per
                                    # other admitted register split, and each
                                    # of those once more with both key clips
                                    # where the default clips the leading side
                                    # alone: a split with both clips reads
                                    # about 0.25 us ahead of the form without
                                    # them, which one differs by bind and by
                                    # session, and a final selection does not
                                    # rank them. (The measurements and their
                                    # limits: this package's README.md, under
                                    # "Special-purpose emitters", where it
                                    # describes the look's seeds.)
                                    raw_slots = attention.tma_load_slots[::2]
                                    policies = [
                                        "streaming" if slot in raw_slots else ""
                                        for slot in range(eviction_length)
                                    ]
                                    hinted = [
                                        {
                                            **triple,
                                            **store_forms[-1],
                                            **look,
                                            "load_eviction_policies": policies,
                                        }
                                        for triple in look_triples
                                    ]
                                    splits = [
                                        {},
                                        *(
                                            {MMA_DAG_REGISTER_QUOTAS_KEY: quotas}
                                            for quotas in (
                                                paged_attention_register_quota_choices(
                                                    attention, pass_warps
                                                )[1:]
                                            )
                                        ),
                                    ]
                                    both = {MMA_DAG_KEY_CLIP_KEY: MMA_DAG_KEY_CLIP_BOTH}
                                    clips = ({}, both) if seed_both_clips else ({},)
                                    scale_hint_seeds.extend(
                                        Config.from_dict({**seed, **split, **clip})
                                        for clip in clips
                                        for split in splits
                                        for seed in hinted
                                    )
                        if (
                            attention.windowed
                            and spec.cute_mma_dag_boundary_prefetch_cold is not None
                            and spec.cute_mma_dag_boundary_prefetch_searched
                            and BOUNDARY_PREFETCH_COLD_SEED_PAGES
                            in spec.cute_mma_dag_boundary_prefetch_cold.choices
                        ):
                            # A kernel with a sliding window on a grid of
                            # fewer units than SMs, where the search samples
                            # the sibling prefetch: every seed above that
                            # prefetches follows once more with that
                            # prefetch's depth of two pages in a cold
                            # launch. Its requests pay for a later launch
                            # over the same pages, by 0.1 to 0.4 us of a
                            # 23 us call with three input banks and by
                            # nothing with six: less than the timer step a
                            # search reads, on top of whichever prefetching
                            # form wins, so a search times it on each of
                            # them and does not rely on a step. (The
                            # measurements: ``cute_mma_dag``, at the key.)
                            cold_prefetch_seeds.extend(
                                Config.from_dict(
                                    {
                                        **seed.config,
                                        MMA_DAG_BOUNDARY_PREFETCH_COLD_KEY: (
                                            BOUNDARY_PREFETCH_COLD_SEED_PAGES
                                        ),
                                    }
                                )
                                for seed in (*prefetch_seeds, *page_order_seeds)
                                if seed.config.get(MMA_DAG_BOUNDARY_PREFETCH_KEY)
                            )
                        if spec.cute_pdl_capture_overlap_searched:
                            # The benchmark times back-to-back captured
                            # calls and the search samples the policy: seed
                            # its diagonal on the leading family. The seed
                            # above overlaps and releases from the loader's
                            # tail; these overlap with the automatic release
                            # and launch without dependent launch. The steps
                            # between the three are too small for a search
                            # to walk reliably from one end.
                            off = {
                                key: value
                                for key, value in head.items()
                                if key not in CUTE_PDL_CAPTURE_DEFAULT
                            }
                            paired_head.extend(
                                (
                                    Config.from_dict(
                                        {
                                            **head,
                                            "cute_pdl_release": CUTE_PDL_RELEASE_DEFAULT,
                                        }
                                    ),
                                    Config.from_dict({**off, "cute_pdl": False}),
                                )
                            )
                        # The leading seed runs the default register split
                        # (it names none). One counterpart per other admitted
                        # split follows it: which split is fastest is an
                        # outcome of the assembler's scheduling, so the search
                        # measures each on the leading family instead of
                        # walking to it one mutation at a time.
                        paired_head.extend(
                            Config.from_dict(
                                {**head, MMA_DAG_REGISTER_QUOTAS_KEY: quotas}
                            )
                            for quotas in paged_attention_register_quota_choices(
                                facts.attention, pass_warps
                            )[1:]
                        )
                    for occupancy in occupancies:
                        for v_lag in paged_attention_v_lag_choices(facts, pass_warps):
                            seed = {**config, self.occupancy_key: occupancy}
                            if pass_warps == MMA_DAG_PASS_WARPS_ATTENTION_PAIRED:
                                seed[MMA_DAG_V_LAG_KEY] = v_lag
                                # The schedule's default, spelled out: the
                                # late-retirement counterparts below differ
                                # from these seeds in this key alone.
                                seed[MMA_DAG_EARLY_TMEM_RETIREMENT_KEY] = True
                            for policy in priorities:
                                seed_config = {
                                    **seed,
                                    "load_eviction_policies": policy_bundle(policy),
                                }
                                seeds.append(Config.from_dict(seed_config))
                                if (
                                    pass_warps == MMA_DAG_PASS_WARPS_ATTENTION_PAIRED
                                    and attention.value_metadata_skip_available
                                ):
                                    metadata_seeds = (
                                        value_metadata
                                        if policy == ""
                                        else value_metadata_policies
                                    )
                                    metadata_seeds.append(
                                        Config.from_dict(
                                            {
                                                **seed_config,
                                                MMA_DAG_VALUE_METADATA_SKIP_KEY: True,
                                            }
                                        )
                                    )
                                if (
                                    pass_warps == MMA_DAG_PASS_WARPS_ATTENTION_PAIRED
                                    and policy == ""
                                ):
                                    if attention.query_tma_available:
                                        query_tma.append(
                                            Config.from_dict(
                                                {
                                                    **seed_config,
                                                    MMA_DAG_QUERY_TMA_KEY: True,
                                                }
                                            )
                                        )
                                    late_retirement.append(
                                        Config.from_dict(
                                            {
                                                **seed_config,
                                                MMA_DAG_EARLY_TMEM_RETIREMENT_KEY: False,
                                            }
                                        )
                                    )
                                    if seed_both_clips:
                                        key_clip_seeds.append(
                                            Config.from_dict(
                                                {
                                                    **seed_config,
                                                    MMA_DAG_KEY_CLIP_KEY: MMA_DAG_KEY_CLIP_BOTH,
                                                }
                                            )
                                        )
                                    sleeping.append(
                                        Config.from_dict(
                                            {
                                                **seed_config,
                                                MMA_DAG_SLEEP_WAITS_KEY: True,
                                            }
                                        )
                                    )
                                    for probability_schedule in probability_choices:
                                        probability_config = {
                                            **seed_config,
                                            MMA_DAG_PROBABILITY_SCHEDULE_KEY: probability_schedule,
                                        }
                                        if attention.query_tma_available:
                                            probability_config[
                                                MMA_DAG_QUERY_TMA_KEY
                                            ] = True
                                        probability_seeds.append(
                                            Config.from_dict(probability_config)
                                        )
            if attention.value_metadata_skip_available:
                for probability_seed in probability_seeds:
                    for policy in priorities:
                        value_metadata_probability.append(
                            Config.from_dict(
                                {
                                    **probability_seed.config,
                                    MMA_DAG_VALUE_METADATA_SKIP_KEY: True,
                                    "load_eviction_policies": policy_bundle(policy),
                                }
                            )
                        )
        # Keep existing seed order and cache-policy coverage. One sleeping
        # seed per paired V lag explores the scheduling choice without making
        # every topology/cache seed compile twice.
        seeds.extend(wider_fixup_seeds)
        seeds.extend(split_fixup_seeds)
        seeds.extend(pair_seeds)
        seeds.extend(sleeping)
        # Probe query transport once per paired V lag, after the old prefix.
        seeds.extend(query_tma)
        # One seed per P schedule and V lag, bundled with available query TMA.
        # Keep the topology/cache prefix independent.
        seeds.extend(probability_seeds)
        # Keep the original metadata/default-policy prefix. Seed metadata with
        # the existing TMA policy ladder too: a default-policy metadata seed can
        # lose its search path before a beneficial cache-policy neighbor is tried.
        # Keep these serial anchors intact; joint P anchors follow below.
        seeds.extend(value_metadata)
        seeds.extend(value_metadata_policies)
        # Preserve the prefix and offer both shared-slot wait placements for
        # the existing metadata policy/lag anchors, without a schedule product.
        seeds.extend(
            Config.from_dict(
                {**seed.config, MMA_DAG_VALUE_METADATA_READ_OVERLAP_KEY: True}
            )
            for seed in (*value_metadata, *value_metadata_policies)
        )
        # A profitable early-P schedule can require both metadata transport and
        # a different TMA cache policy. Seed that combination directly instead
        # of relying on two independently unprofitable neighbor moves. Preserve
        # the old prefix and leave the other scheduling knobs uncrossed.
        seeds.extend(value_metadata_probability)
        # Keep every old seed in order. Paired seeds retire the allocation
        # early, the schedule's default; one counterpart per V lag keeps the
        # final join.
        seeds.extend(late_retirement)
        # Every seed above takes the kernel's default key clip, also as the
        # promoted no-config default (``drop_paired_knob_pins``). Where that
        # is the leading clip, one paired counterpart per V lag also clips
        # the trailing side, with the paired seeds' retirement and
        # dependent-launch defaults; the trailing clip alone is left to the
        # search.
        seeds.extend(key_clip_seeds)
        # Every seed above runs one unit per CTA, the default. Where the
        # units outnumber the SMs, the leading family follows on the balanced
        # partition, and for a kernel without a window once more with a range
        # skew where the search samples the skew.
        seeds.extend(partition_seeds)
        # None of them prefetches. Where the benchmark cycles input banks,
        # the leading family follows once per seeded page count.
        seeds.extend(prefetch_seeds)
        # And all of them release with the tail release's own lead. Where the
        # benchmark observes the release, the leading family of a kernel
        # without a window follows once with a longer one.
        seeds.extend(release_lead_seeds)
        # All of them stream their pages in source order. The leading family
        # of a kernel without a window follows in bucketed order, and with
        # it the last of the lead's seeds, once more with a boundary
        # prefetch of the order's head where a prefetch is seeded. The
        # leading family of a kernel offered the reversed walk, and each of
        # its boundary-prefetch seeds, follow twice in reversed order.
        seeds.extend(page_order_seeds)
        # All of them store their outputs with the plain stores. The leading
        # family of a kernel with a sliding window follows under the L2
        # evict-last hint, with one unit per CTA and, where the seeds above
        # name the balanced partition, on it.
        seeds.extend(store_policy_seeds)
        # None of them requests anything in a launch without a head start.
        # On a one-wave grid of a kernel with a sliding window, each seed
        # that prefetches follows with the sibling form's cold depth, where
        # the search samples that prefetch.
        seeds.extend(cold_prefetch_seeds)
        # And none prefetches on a persistent partition or counts its raw V
        # ring in tiles. Where the units of a windowed kernel outnumber the
        # SMs and the search samples the prefetches, the balanced seed in
        # reversed order follows with the range-ahead prefetch at each
        # distance and a ring of five tiles, and again under the store hint.
        seeds.extend(range_ahead_seeds)
        # And in none the spare warp looks for a unit's lowest part. The
        # range-ahead seeds follow once more with that look.
        seeds.extend(partition_look_seeds)
        # And every attention seed hints its four TMA operands alike. The
        # look's seeds under the store hint follow once more with the two
        # scale operands under the default policy, that form once per other
        # admitted register split, and each of those once more with both
        # key clips.
        seeds.extend(scale_hint_seeds)
        # The paired head leads; every other seed keeps its order.
        return [*paired_head, *(seed for seed in seeds if seed not in paired_head)]
