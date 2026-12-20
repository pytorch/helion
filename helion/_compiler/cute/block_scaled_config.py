"""Configuration vocabulary for native packed block-scaled contractions."""

from __future__ import annotations

from math import gcd
from typing import TYPE_CHECKING

import sympy
import torch

from ...exc import InvalidConfig
from .block_scaled_provenance import BLOCK_SCALED_PROVENANCE
from .block_scaled_provenance import BlockScaledProvenance

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...autotuner.config_spec import ConfigSpec
    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR


if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Sequence

BLOCK_SCALED_CHOICES: dict[str, tuple[object, ...]] = {
    "cute_scaled_mma": (False, True),
    # bn=128 with the 2-CTA pair (cute_scaled_cluster_m=2, the first cluster
    # choice) is the default: it halves the B traffic per K step and wins the
    # cold autotunes at 512^3 and 1024^3 against the 256-wide tile.
    "cute_scaled_tile_n": (128, 256, 64),
    "cute_scaled_tile_k": (256, 128, 64),
    "cute_scaled_stages": (4, 2, 3, 5),
    "cute_scaled_cluster_m": (2, 1),
    "cute_scaled_persistent": (True, False),
    # Preparation of a row-contiguous (transposed) packed operand: through a
    # shared-memory tile with coalesced qword and scale stores, or one thread
    # per (row, group) with coalesced byte loads (fewer phases; wins when the
    # problem is a single small wave).
    # ``fused``: no preparation kernel; the consumer reads the packed sides and
    # swizzled scales directly (``block_scaled_fused``), falling back to the
    # tiled preparation where the sources do not allow it.
    # fused_active sizes a direct NVFP4 transform team to its scale tiles.
    "cute_scaled_prepare": ("tiled", "linear", "fused", "fused_active"),
    # Rows of a tiled-preparation tile (``block_scaled_prepare.PREPARE_ROWS_CHOICES``).
    "cute_scaled_prepare_rows": (32, 16),
    # Columns per epilogue chunk of the NVFP4 consumer (TMEM load, convert,
    # shared staging, store): 64 holds a whole 64-wide tile in one chunk, 32
    # halves the register tile and pipelines two chunks (wins at
    # 512x1024x512 and 1024x2048x1024, loses at 128x256x128).
    "cute_scaled_epilogue_n": (64, 32),
}
MXFP8_CONFIG_KEYS = frozenset(
    {
        "cute_scaled_fused_scales",
        "cute_scaled_tile_m",
        "cute_scaled_swap_ab",
        "cute_scaled_compact_m",
        "cute_scaled_sf_tma",
        "cute_scaled_sf_inplace",
        "cute_scaled_epilogue_mode",
    }
)
# The fused consumer with its sign-folding transform team: eight warps, or
# the warps its scale tiles need (one pair per thread).
DIRECT_FOLD_PREPARES = ("fused", "fused_active")
ACCUMULATOR_STAGES = "cute_scaled_accumulator_stages"
RETAIN_RHS_KEY = "cute_scaled_retain_rhs"
# Beside True (the weight payload's TMA loads ask L2 to keep it,
# L2::evict_last): the loads ask L2 to give the payload up first
# (L2::evict_first). A call whose contractions read more weights than L2
# holds finds none of them resident the next time; streaming the weights of
# one contraction leaves those of the others resident from call to call.
RHS_STREAM = "stream"
# Kernels outside the repository write that value only where this reads 1.
BLOCK_SCALED_RHS_STREAM_ABI = 1
# With an integer N, retain weights for products that own at least 1/N
# of the rows in the batch prefix. Stream the rest. At most N nonempty
# products can qualify when the offsets are nondecreasing.
RHS_BATCH_LIMITS = (2, 4, 8, 16)
GATED_LANE_PAIRS_KEY = "cute_scaled_gated_lane_pairs"
ROUTE_WARP_KEY = "cute_scaled_warp_route"
ROW_SCALE_REUSE_KEY = "cute_scaled_reuse_row_scale"
# Beside True (a lane that owns a row loads that row's multiplier once per
# column chunk): the lane loads it, the batch's multiplier and a placement's
# route once per tile, before it waits for the accumulator. No global load
# then follows the tile's stores in the chunk loop, where each one waits
# for them. A placement without multipliers can preload just the shared route.
ROW_SCALE_PER_TILE = "tile"
# One and a half 128-row scale chunks: every other tile starts mid-chunk, as
# every other 64-column tile does. The batched one-CTA direct consumer only.
WIDE_TILE_N = 192
# A batched worker whose first tile lies past its product's live row prefix
# returns before the prologue (no barriers, no tensor memory).
IDLE_EXIT_KEY = "cute_scaled_idle_exit"
# A worker of the batched MXFP8 consumer takes tiles ``first, first +
# workers, ...`` of its batch. The index counts a row tile's column tiles
# first, so the tiles in flight at any moment are a few adjacent row tiles.
# With this option it counts a column tile's live row tiles first, and they
# are every live row tile. A row placement stores each row where its route
# says: rows routed to another device lie in runs, and walked slowly they
# cross the link in bursts it cannot carry, between the runs that leave it
# idle. Not for the pool, which finds a tile's batch from its index.
ROWS_FIRST_KEY = "cute_scaled_rows_first"
# Kernels outside the repository ask for that walk only where this reads 1.
BLOCK_SCALED_ROWS_FIRST_ABI = 1
# ``cute_scaled_persistent``: one pool of workers walks the live tiles of
# every product of a batch in turn (worker ``c`` of ``C`` takes live tiles
# ``c, c + C, ...`` of the products' concatenated prefixes). ``"shared"``
# gives each product a fixed share of the SMs, which idles the share of a
# product with few or no live rows; the pool follows the row counts the
# kernel reads on the device.
POOLED_SCHEDULE = "pooled"
# A worker finds a tile's product by scanning the products' live tile counts.
POOLED_MAX_BATCHES = 16
# The pool also walks a batched MXFP8 contraction whose right operand is read
# along its leading axis (``block_scaled_dot``): it takes the operand planes
# of a tile's product as a worker reaches the tile, whichever axis leads.
# Kernels outside the repository declare the pool for that form only where
# this reads 1.
BLOCK_SCALED_POOLED_LEADING_RHS_ABI = 1


def tile_walk_fits(tiles: int, cluster: int, stride: int) -> bool:
    """Whether a CTA counts ``tiles`` tiles of ``cluster`` CTAs each in 32
    bits, the step behind its last tile too: its walk adds ``stride`` to the
    last tile it takes before it compares. A persistent worker's stride is
    at most the workers of its launch; a launch of one cluster per tile
    strides by its tiles."""
    return tiles * cluster + stride <= 1 << 31


def pooled_batches_fit(batches: int, tiles: int, cluster: int, workers: int) -> bool:
    """Whether one pool of ``workers`` can walk ``batches`` products of
    ``tiles`` tiles each: few enough products to scan, at least one cluster
    of workers, and a pool whose tiles, numbered across all the products,
    stay within the 32 bits a worker counts them in (``_pooled_spans``),
    the step behind its last tile too: a worker's walk adds its stride, at
    most ``workers``, to the last tile it takes before it compares.
    The bound is on the pool's CTAs, ``cluster`` to a tile, as the planner's
    bound of one product is (``tile_count * cluster_m``): it refuses a pool
    of paired tiles from 2**30 tiles on, which their numbers alone would
    still fit."""
    return (
        batches <= POOLED_MAX_BATCHES
        and workers >= cluster
        and tile_walk_fits(batches * tiles, cluster, workers)
    )


# The pool takes a product's row tiles alternately from the first and the
# second half of its live rows instead of in the order of their index. The
# workers are a window of neighbouring pool tiles: where the rows of a
# product cost differently in long runs (a row placement whose first rows
# stay on this device and whose last rows go to another one), the window
# then holds both kinds at any time and the cheap rows run under the time of
# the costly ones. Same tiles and values, another order.
MIXED_ROWS_KEY = "cute_scaled_mixed_rows"
# Kernels outside the repository ask for the mixed row order only where this
# reads 1.
BLOCK_SCALED_MIXED_ROWS_ABI = 1
BATCH_SHARED_SCHEDULES = ("shared", POOLED_SCHEDULE)
# Teams of four warps that drain a tile's accumulator, each every
# ``teams``-th column chunk: the epilogue of a tile runs on the same SM as
# its K loop, on four warps of it unless more teams share the chunks.
EPILOGUE_TEAMS_KEY = "cute_scaled_epilogue_teams"
EPILOGUE_TEAMS = (1, 2, 3, 4)
TMA_OUTPUT_KEY = "cute_scaled_tma_output"
L2_GROUP_M_KEY = "cute_scaled_l2_group_m"
L2_GROUP_M_CHOICES = (1, 4, 8, 16)
# The SM120 W4A8 plan's knobs (``w4a8_sm120``, offered where ``ConfigSpec.cute_sm120_w4a8_shape`` is set), first
# choice the default: every default, the "vec" decode included, is the choice of an RTX 5090 hill-climb.  The plan
# also reads the generic ``cute_pdl``: with it the GEMM launches as a programmatic dependent of the pre-pass
# (``Sm120Schedule.pdl``; the pre-pass triggers it as it starts), as the SM100 block-scaled plans do.
SM120_W4A8_CHOICES: dict[str, tuple[object, ...]] = {
    # The weight pre-pass (``sm120_block_scaled_entry.w4a8_preparation_source``): "vec" decodes a group of 32
    # with two threads (packed f16x2 arithmetic, one 16-byte store each), "vec_gs" is "vec" as a grid-stride
    # loop over at most ``W4A8_GRID_STRIDE_CTAS_PER_SM`` CTAs per SM (offered only where that grid loops),
    # "scalar" one thread per group.
    "cute_w4a8_decode": ("vec", "vec_gs", "scalar"),
    # The GEMM tile scheduler's swizzle size and raster order (True: along M) (``Sm120Schedule``, which every SM120
    # native plan builds its GEMM with): format-neutral names, offered only for the W4A8 plan so far.
    "cute_sm120_swizzle": (1, 2, 4, 8),
    "cute_sm120_raster_m": (True, False),
}
BLOCK_SCALED_CONFIG_KEYS = (
    frozenset(BLOCK_SCALED_CHOICES)
    | MXFP8_CONFIG_KEYS
    | frozenset(SM120_W4A8_CHOICES)
    | {
        ACCUMULATOR_STAGES,
        EPILOGUE_TEAMS_KEY,
        GATED_LANE_PAIRS_KEY,
        IDLE_EXIT_KEY,
        L2_GROUP_M_KEY,
        MIXED_ROWS_KEY,
        RETAIN_RHS_KEY,
        ROW_SCALE_REUSE_KEY,
        ROUTE_WARP_KEY,
        ROWS_FIRST_KEY,
        TMA_OUTPUT_KEY,
    }
)
MXFP8_EPILOGUE_MODES = {
    "default": (1, False, False),
    "tma_staged_2": (2, False, True),
    "tma_prefetch_1": (1, True, True),
    "tma_prefetch_2": (2, True, True),
}
# The SM120 native plans (``sm120_block_scaled_plan``): the CTA tile of the warp-MMA GEMM and its
# epilogue subtile, the best of a sweep on an RTX 5090.
SM120_TILE = (128, 128, 128)
SM120_EPI_TILE = (64, 32)
# The group-scale ratio of the W4A8 weight decode (``w4a8_sm120``): |e2m1 * s16| <= 6 * max(s16 pair) stays within
# E4M3's 448.  The preparation's CuTe decode computes with it, and the planner proves the source decode does too.
W4A8_GROUP_RATIO = 6.0 / 448.0

# The SM120 W4A8 pre-pass: CTAs of ``W4A8_PREPARE_THREADS`` threads; its grid-stride form keeps at most
# ``W4A8_GRID_STRIDE_CTAS_PER_SM`` CTAs per SM, so every CTA is resident at once (and, with PDL, triggers the
# GEMM's launch at its start).
W4A8_PREPARE_THREADS = 256
W4A8_GRID_STRIDE_CTAS_PER_SM = 4


def sm120_nvfp4_tile_k_choices(k: int) -> tuple[int, ...]:
    """The plan's CTA tile K choices (``cute_scaled_tile_k``), the default first.

    A partial last K tile is fine at either size (TMA zero-fills the operands and the scales past K), so 256 is
    offered wherever K spans more than one 128-element tile; at K <= 128 a 256-element tile would only load
    zeros."""
    return (128, 256) if k > 128 else (128,)


def sm120_block_scaled_choices(
    tile_k: tuple[int, ...] = (),
    w4a8_shape: tuple[int, int, int] | None = None,
    *,
    native_only: bool = False,
) -> dict[str, tuple[object, ...]]:
    """The block-scaled knobs of the SM120 native plans, first choice the default.

    ``cute_scaled_mma`` turns the native plan on by default: the generic CuTe ``dot_scaled`` lowering refuses
    the full-K contraction the native proofs accept.  ``native_only`` (``ConfigSpec.cute_sm120_block_scaled_native_only``:
    the proved kernel has no generic lowering on SM120 at all) leaves it True alone, so the search never spends a
    config on a lowering that cannot compile.  The SM100 geometry keys do not apply on SM120.  A format-specific
    SM120 knob joins this table (normalization and the search surface both read it): ``tile_k`` is the proved
    plan's ``cute_scaled_tile_k`` choices (``ConfigSpec.cute_sm120_block_scaled_tile_k``; empty when its CTA tile K
    is fixed); ``w4a8_shape`` (``ConfigSpec.cute_sm120_w4a8_shape``), the (M, N, K) of a proved W4A8 plan, adds
    ``SM120_W4A8_CHOICES`` (the search leaves some out: ``sm120_search_choices``).
    """
    choices: dict[str, tuple[object, ...]] = {
        "cute_scaled_mma": (True,) if native_only else (True, False)
    }
    if tile_k:
        choices["cute_scaled_tile_k"] = tile_k
    if w4a8_shape is not None:
        choices.update(SM120_W4A8_CHOICES)
    return choices


def w4a8_workspace_shape(m: int, n: int, k: int) -> tuple[int, int, int]:
    """The blocked scale-factor extents of the ``w4a8`` plan's workspace (``block_scaled_workspace_shape`` of the
    SM120 CTA tile): ``m`` activation rows, ``n`` weight rows, ``k`` E4M3 elements in groups of 32."""
    return block_scaled_workspace_shape(m, n, k, SM120_TILE[1], SM120_TILE[2])


def w4a8_workspace_layout(m: int, n: int, k: int) -> tuple[int, int, int]:
    """(SFA bytes, SFB bytes, decoded-weight offset) of the ``w4a8`` plan workspace: the blocked UE8M0 activation
    and weight scales, then the decoded E4M3 [N, K] weight at a 128-byte aligned offset."""
    mp, np_, kp = w4a8_workspace_shape(m, n, k)
    lhs_count, rhs_count = mp * kp // 32, np_ * kp // 32
    return lhs_count, rhs_count, (lhs_count + rhs_count + 127) // 128 * 128


def w4a8_preparation_grid(
    m: int, n: int, k: int, decode: str, num_sm: int
) -> tuple[int, int]:
    """(CTAs, iterations per thread) of the W4A8 pre-pass with ``decode`` (``cute_w4a8_decode``) on ``num_sm`` SMs.

    One thread per activation scale byte, then one ("scalar") or two ("vec", "vec_gs") threads per (weight row,
    group of 32) of the ``w4a8_workspace_layout`` extents; "vec_gs" folds the CTAs that exceed
    ``W4A8_GRID_STRIDE_CTAS_PER_SM`` per SM into a grid-stride loop (one iteration where they fit: "vec")."""
    lhs_count, rhs_count, _ = w4a8_workspace_layout(m, n, k)
    threads = lhs_count + (1 if decode == "scalar" else 2) * rhs_count
    ctas = (threads + W4A8_PREPARE_THREADS - 1) // W4A8_PREPARE_THREADS
    resident = W4A8_GRID_STRIDE_CTAS_PER_SM * num_sm
    if decode != "vec_gs" or ctas <= resident:
        return ctas, 1
    iterations = (ctas + resident - 1) // resident
    return (ctas + iterations - 1) // iterations, iterations


def sm120_search_choices(
    w4a8_shape: tuple[int, int, int] | None,
    num_sm: int,
    *,
    w4a8_predecoded: bool = False,
) -> dict[str, tuple[object, ...]]:
    """The ``search_choices`` of the ``sm120_block_scaled_choices`` keys whose search leaves a choice out: for a
    W4A8 plan of ``w4a8_shape`` (M, N, K) on ``num_sm`` SMs, "vec_gs" where its grid-stride loop would not iterate
    (it renders "vec", ``canonicalize_sm120_w4a8_config``), and every decode but the first for a
    ``w4a8_predecoded`` weight (``sm120_prepared_scales``), which the plan does not decode.  A left-out value stays
    valid in a config."""
    decode = SM120_W4A8_CHOICES["cute_w4a8_decode"]
    if w4a8_shape is not None and w4a8_predecoded:
        return {"cute_w4a8_decode": decode[:1]}
    if (
        w4a8_shape is None
        or w4a8_preparation_grid(*w4a8_shape, "vec_gs", num_sm)[1] > 1
    ):
        return {}
    return {"cute_w4a8_decode": tuple(value for value in decode if value != "vec_gs")}


def canonicalize_sm120_w4a8_config(
    config: dict[str, object],
    shape: tuple[int, int, int],
    num_sm: int,
    *,
    predecoded: bool = False,
) -> None:
    """Give the W4A8 knobs of ``config`` (every ``SM120_W4A8_CHOICES`` key, valid values) one value per distinct
    plan, so the autotuner does not benchmark one plan twice: "vec_gs" whose grid does not loop renders "vec", and
    a ``predecoded`` weight takes the first decode (it has none); without swizzle the raster order is moot when the
    output has one CTA tile along M or along N.  The plan reads the canonical values."""
    m, n, k = shape
    if predecoded:
        config["cute_w4a8_decode"] = SM120_W4A8_CHOICES["cute_w4a8_decode"][0]
    elif (
        config["cute_w4a8_decode"] == "vec_gs"
        and w4a8_preparation_grid(m, n, k, "vec_gs", num_sm)[1] == 1
    ):
        config["cute_w4a8_decode"] = "vec"
    tiles = (-(-m // SM120_TILE[0]), -(-n // SM120_TILE[1]))
    if config["cute_sm120_swizzle"] == 1 and min(tiles) == 1:
        config["cute_sm120_raster_m"] = True


def default_scaled_mma(
    capability: tuple[int, int] | None, sm120_available: bool, pid_type: str
) -> bool:
    """``cute_scaled_mma`` of a config that omits it, and on SM120 the only condition under which it may be True.

    Normalization fills this default and drops the key again (an implicit-default key), so every reader falls
    back to it.  True only on SM120 where a native plan is proved (``sm120_available``) for a flat launch (the
    SM120 planners decline persistent pids, which keep the generic lowering); False on SM100, where the native
    plan is opt-in."""
    return (
        capability is not None
        and capability[0] == 12
        and sm120_available
        and pid_type == "flat"
    )


def sm120_native_only_pid_type(
    config: dict[str, object],
    pid_type: str,
    *,
    capability: tuple[int, int] | None,
    sm120_available: bool,
    sm120_native_only: bool,
    fix_invalid: bool,
) -> str:
    """The pid_type ``config`` launches with, checked for a native-only SM120 kernel.

    Such a kernel (``ConfigSpec.cute_sm120_block_scaled_native_only``) has no generic CuTe lowering on SM120, and
    its native plan needs a flat launch (``default_scaled_mma``): under another pid_type no lowering would compile.
    ``fix_invalid`` repairs the config's pid_type to flat; otherwise another pid_type raises ``InvalidConfig``.
    Normalization runs this before it collapses the replaced root's knobs (``search_surface``), which read it.
    """
    if (
        not sm120_native_only
        or not sm120_available
        or capability is None
        or capability[0] != 12
        or pid_type == "flat"
    ):
        return pid_type
    if not fix_invalid:
        raise InvalidConfig(
            f"pid_type={pid_type!r}: this kernel has no generic CuTe lowering on SM120, "
            "and its native block-scaled plan needs pid_type='flat'"
        )
    config["pid_type"] = "flat"
    return "flat"


_NATIVE_ONLY_SUFFIX = " (this kernel has no generic CuTe lowering on SM120)"


def check_sm120_scaled_mma(
    config: dict[str, object],
    pid_type: str,
    *,
    capability: tuple[int, int] | None,
    sm120_available: bool,
    sm120_native_only: bool,
    fix_invalid: bool,
) -> None:
    """Check an explicit ``cute_scaled_mma`` of a config that can take an SM120 native plan (``default_scaled_mma``).

    A value outside ``sm120_block_scaled_choices``' (False for a native-only kernel, or not a bool) raises
    ``InvalidConfig``, or under ``fix_invalid`` becomes the default, True.  Normalization runs this, after
    ``sm120_native_only_pid_type``, before it collapses the replaced root's knobs (``search_surface``), which read the
    value; ``normalize_block_scaled_config`` checks it again with the other knobs.
    """
    if "cute_scaled_mma" not in config or not default_scaled_mma(
        capability, sm120_available, pid_type
    ):
        return
    _validate_choices(
        config,
        {
            "cute_scaled_mma": sm120_block_scaled_choices(
                native_only=sm120_native_only
            )["cute_scaled_mma"]
        },
        fix_invalid=fix_invalid,
        suffix=_NATIVE_ONLY_SUFFIX if sm120_native_only else "",
    )


MXFP8_PIPELINE_STAGES = (4, 2, 3, 5, 6, 8, 10, 12)
# A batched direct NVFP4 consumer reads both operands by TMA straight into
# their K-major stages, so its ring takes any depth its shared memory holds
# (``nvfp4_pipeline_fits``). The first choices are the workspace forms' depths.
NVFP4_MAX_STAGES = 12
NVFP4_BATCHED_STAGES = (4, 2, 3, 5, *range(6, NVFP4_MAX_STAGES + 1))


def batched_block_scaled_grid(spec: ConfigSpec) -> int:
    """A leading grid axis independent of the native MMA's two output axes.

    Zero for any other grid, else the column extent of the batch's products
    (1 when that axis has no size of its own): the tile widths on offer
    divide it. Zero as well for a kernel with a statement of its own beside
    the contraction (``block_scaled_mma.batch_offered``): its binding, its
    seeds and what its configs compile to are those of a kernel without a
    batch. This only opens a search choice. Lowering still proves the actual
    batch index of every matrix, scale, multiplier, row bound and output.
    """
    grid = spec.kernel_grid_fact
    if (
        not spec.cute_scaled_mma_available
        or not spec.tcgen05.batched_scaled_offered
        or spec.cute_mxfp8_mma_available
        or grid is None
        or len(grid.roots) != 1
        or len(spec.matmul_facts) != 1
    ):
        return 0
    axes = grid.roots[0].block_ids
    fact = spec.matmul_facts[0]
    if len(axes) != 3 or axes[1:] != (fact.m_block_id, fact.n_block_id):
        return 0
    columns = axes[2]
    if columns not in spec.block_sizes.valid_block_ids():
        return 1
    return max(1, spec.block_sizes.block_id_lookup(columns).size_hint)


def possible_row_placement(spec: ConfigSpec) -> bool:
    """Open a coordinate for two BF16 destinations and two integer tables.

    The matcher still has to prove the route/inverse relation and both sinks.
    """
    if not batched_block_scaled_grid(spec):
        return False
    stores = [f for f in spec.memory_op_facts if f.kind == "store"]
    tables = {
        f.tensor_name
        for f in spec.memory_op_facts
        if f.kind == "load" and f.ndim == 2 and f.dtype == torch.int32 and f.tensor_name
    }
    return (
        len(stores) == 2
        and len({f.tensor_name for f in stores if f.tensor_name}) == 2
        and all(f.ndim == 2 and f.dtype == torch.bfloat16 for f in stores)
        and len(tables) >= 2
    )


def shared_batch_workers(
    available: int,
    batches: int,
    tiles: int,
    *,
    reserved: int,
    cluster: int = 1,
) -> int | None:
    """Return the per-product plan budget, or decline a broken reservation.

    Each tile consumes one cluster. Budget in whole clusters because
    every product launches its grid even when it has no live rows.
    """
    # A wave consists of complete clusters from a single physical device.
    # Never give an individual batch more than the whole-device budget.
    share = (available // cluster) // batches
    if share == 0 and (reserved or cluster > 1):
        return None
    return max(1, share) * cluster if max(1, share) < tiles else available


# ``cute_scaled_persistent="balanced"``: one row of workers that the device
# divides between the batches by their work (``balanced_worker_shares``).
BALANCED_WORKERS = "balanced"
# Kernels outside the repository write that schedule only where this reads 1.
BLOCK_SCALED_BALANCED_WORKERS_ABI = 1
# A worker scans the work of every batch twice as its CTA starts, a traced
# step a batch each time, like the pool's scan of the live tile counts: the
# same bound. (Tracing the consumer on the CPU takes 1.3 s at 16 batches, 6 s
# at 256 and 111 s at 1,024.)
BALANCED_MAX_BATCHES = POOLED_MAX_BATCHES
# The contraction axis of a plan with a K prefix (``block_scaled_k_prefix``)
# is shorter than this. The consumer rounds a batch's K extent up to prefix
# blocks in 32 bits, as ``extent + block - 1``: the extent is at most K
# rounded up to a K tile (a tile divides 2**30) and the block at most K, so
# below 2**30 elements the sum is at most 2**31 - 2.
K_PREFIX_K_LIMIT = 1 << 30


# What the store of a tile costs a balanced worker, in K tiles. A tile of a
# batch without a K tile (an empty K prefix) still stores its zeros: 0.93 us
# against 0.25 us a K tile at 128 x 128 x 128 (GB300). Counted as one K tile,
# two such batches beside two with eight K tiles got eight workers each for
# as many tiles as the other two with 65, and the launch took 160 us where a
# grid per batch took 65.
BALANCED_STORE_K_TILES = 4


def launch_within_reservation(
    schedule: object,
    batches: int,
    tiles: int,
    cluster: int,
    available: int,
    reserved: int,
) -> bool:
    """Whether a batch's launch under ``schedule`` stays inside ``available``
    SMs where SMs are reserved (``persistent_reserved_sms``): the pool and the
    balanced row share the SMs that are left (the row has a worker for every
    batch), and "shared" and a wave per product give every product a whole
    cluster of them."""
    if schedule == POOLED_SCHEDULE:
        return pooled_batches_fit(batches, tiles, cluster, available)
    if schedule == BALANCED_WORKERS:
        return batches <= available
    return (
        shared_batch_workers(
            available, batches, tiles, reserved=reserved, cluster=cluster
        )
        is not None
    )


def balanced_batch_work(tiles: int, k_tiles: int) -> int:
    """The cost of a batch's tiles to its balanced workers."""
    return tiles * (k_tiles + BALANCED_STORE_K_TILES)


def balanced_worker_grid(available: int, batches: int, tiles: int) -> int:
    """Workers of a balanced launch: the device's, never more than the launch
    has tiles and at least one for every batch."""
    return max(batches, min(tiles * batches, available))


def balanced_worker_shares(
    tiles: Sequence[int], work: Sequence[int], workers: int
) -> list[int]:
    """Workers of each batch of a balanced launch, as its CTAs compute them.

    ``tiles`` are the tiles a batch runs and ``work`` their cost
    (``balanced_batch_work``). Every batch with tiles has a worker; the
    others are divided in proportion to the work, rounded down. Worker ``w``
    of a batch runs its tiles ``w, w + share, ...``; the workers behind the
    last share run nothing.
    """
    busy = sum(count > 0 for count in tiles)
    assert len(tiles) == len(work) and workers >= busy
    spare, total = workers - busy, max(1, sum(work))
    return [
        1 + spare * cost // total if count > 0 else 0
        for count, cost in zip(tiles, work, strict=True)
    ]


def block_scaled_choices(
    *,
    mxfp8: bool = False,
    batched: int = 0,
    gated_lane_pairs: bool = False,
    placement: bool = False,
    single_output: bool = False,
    batched_mxfp8: bool = False,
    k_prefix_block: int = 0,
    gate_window: int = 0,
    flat_store: bool = False,
    direct_2d: bool = False,
    direct_2d_dot: str | None = None,
    dual_b: bool = False,
) -> dict[str, tuple[object, ...]]:
    """Restrict scheduling and preparation to the operand format and batch grid.

    ``batched`` is ``batched_block_scaled_grid``: zero, or the column extent.
    ``batched_mxfp8`` is the batched grid in its MXFP8 form (a whole-K E4M3
    ``hl.dot_scaled`` under a batch index, ``block_scaled_dot``); ``mxfp8``
    stays the single-matrix MXFP8 contraction and its own knobs.
    ``k_prefix_block`` is the K block of that form's operand mask
    (``block_scaled_k_prefix``), 0 without one: it does not walk one pool.
    Nor do rows behind a device offset of a flat destination
    (``flat_store``, ``block_scaled_row_base``).
    ``gate_window`` is the window of a gate quantized again
    (``block_scaled_window_program``): one dense result beside its codes.
    """
    choices = dict(BLOCK_SCALED_CHOICES)
    if batched and not mxfp8 and not placement and batched % WIDE_TILE_N == 0:
        # Between the 128- and the 256-column tile: a product whose 128-wide
        # tiles outnumber its workers by less than two takes one tile per
        # worker here, and each tile reads the row operand once for 192
        # columns. Dense results only (the placed epilogue keeps its widths).
        choices["cute_scaled_tile_n"] = (*choices["cute_scaled_tile_n"], WIDE_TILE_N)
    if batched and not mxfp8:
        choices[RETAIN_RHS_KEY] = (False, True, RHS_STREAM, *RHS_BATCH_LIMITS)
        choices[ROW_SCALE_REUSE_KEY] = (False, True, ROW_SCALE_PER_TILE)
        choices[IDLE_EXIT_KEY] = (False, True)
        choices[EPILOGUE_TEAMS_KEY] = EPILOGUE_TEAMS
        if gated_lane_pairs:
            choices[GATED_LANE_PAIRS_KEY] = (False, True)
        if placement:
            choices[ROUTE_WARP_KEY] = (False, True)
            # Rows placed by a route are where rows of one product cost
            # differently (this device or another one).
            choices[MIXED_ROWS_KEY] = (False, True)
        if single_output or placement or gate_window:
            choices[ACCUMULATOR_STAGES] = (1, 2)
        if gate_window:
            # The lane that owns a row of a chunk holds one whole window.
            choices["cute_scaled_epilogue_n"] = (2 * gate_window,)
        choices["cute_scaled_persistent"] = (True, False, *BATCH_SHARED_SCHEDULES)
        choices["cute_scaled_stages"] = NVFP4_BATCHED_STAGES
    if batched and batched_mxfp8 and not mxfp8:
        # The consumer reads E4M3 rows and E8M0 scale atoms as they are: one
        # preparation, no sign to classify and K tiles of whole 128-element
        # scale chunks. Everything else is the batched consumer's.
        choices["cute_scaled_prepare"] = ("fused",)
        choices["cute_scaled_prepare_rows"] = (32,)
        choices["cute_scaled_tile_k"] = (256, 128)
        # Its batches are bounded on the device: the workers can follow them.
        choices["cute_scaled_persistent"] = (
            *choices["cute_scaled_persistent"],
            BALANCED_WORKERS,
        )
        if placement:
            # Rows stored by their routes: the order of a worker's tiles
            # decides when the rows of one destination are stored.
            choices[ROWS_FIRST_KEY] = (False, True)
        if k_prefix_block:
            # No K tile is partly masked.
            choices["cute_scaled_tile_k"] = tuple(
                bk for bk in (256, 128) if k_prefix_block % bk == 0
            )
        if k_prefix_block or flat_store:
            # The pool of workers does not read these forms
            # (``_POOLED_FORMS`` of ``block_scaled_mma``).
            choices["cute_scaled_persistent"] = tuple(
                value
                for value in choices["cute_scaled_persistent"]
                if value != POOLED_SCHEDULE
            )
    if direct_2d and not batched and not mxfp8:
        choices[ACCUMULATOR_STAGES] = (1, 2)
        choices[TMA_OUTPUT_KEY] = (False, True)
        choices[L2_GROUP_M_KEY] = L2_GROUP_M_CHOICES
        choices["cute_scaled_stages"] = NVFP4_BATCHED_STAGES
        choices["cute_scaled_epilogue_n"] = (64, 32, 16)
        if dual_b:
            choices["cute_scaled_tile_n"] = (128, 64)
            choices["cute_scaled_prepare"] = ("fused",)
            choices["cute_scaled_prepare_rows"] = (32,)
            choices["cute_scaled_tile_k"] = (256, 128)
        elif direct_2d_dot is not None:
            choices["cute_scaled_prepare"] = ("fused",)
            choices["cute_scaled_prepare_rows"] = (32,)
            choices["cute_scaled_tile_k"] = (256, 128)
    if mxfp8:
        choices["cute_scaled_prepare"] = tuple(
            v for v in choices["cute_scaled_prepare"] if v != "fused_active"
        )
        choices["cute_scaled_tile_n"] = (256, 224, 128, 64, 32, 16, 8)
        choices["cute_scaled_stages"] = MXFP8_PIPELINE_STAGES
        choices["cute_scaled_fused_scales"] = (False, True)
        choices["cute_scaled_tile_m"] = (128, 64, 32)
        choices["cute_scaled_swap_ab"] = (False, True)
        choices["cute_scaled_compact_m"] = (False, True)
        choices["cute_scaled_sf_tma"] = (False, True)
        choices["cute_scaled_sf_inplace"] = (False, True)
        choices["cute_scaled_epilogue_mode"] = tuple(MXFP8_EPILOGUE_MODES)
        # The MXFP8 preparation has no tiled transpose and the MXFP8 epilogue
        # modes own their widths: the two NVFP4 knobs collapse to one choice
        # (no inert search dimension; ``normalize`` repairs / rejects others).
        choices["cute_scaled_prepare_rows"] = (32,)
        choices["cute_scaled_epilogue_n"] = (64,)
    return choices


def valid_gate_clamp(value: object) -> bool:
    """Only finite, positive FP32-range (alpha, limit) constants may reach CuTe."""
    return (
        type(value) is tuple
        and len(value) == 2
        and all(
            type(v) is float and 2**-149 <= v <= float.fromhex("0x1.fffffep127")
            for v in value
        )
    )


def direct_scale_threads(bn: int, bk: int) -> int:
    """At most one thread per scale-word pair on either direct operand.

    The one-CTA A tile is exactly 128 rows; B takes one or more such chunks.
    """
    # A 128-row scale atom contains four bytes per row per 64 K elements.
    # Each thread processes two four-byte scale words on each operand.
    return min(256, ((bn + 127) // 128) * bk)


def epilogue_register_cap(scale_threads: int, teams: int) -> int | None:
    """Registers per thread that keep a CTA with extra epilogue teams inside
    an SM's register file (65536): the fixed warps, the scale team and the
    teams launch together. The file is handed out to whole groups of four
    warps, eight registers per thread at a time, which is also the budget
    ptxas works out from a required thread count (640 threads for 576: 96
    registers, where 65536 // 576 would allow 112 and the launch then fails
    for want of resources). None where the teams add no thread."""
    if teams == 1:
        return None
    threads = 192 + scale_threads + 128 * (teams - 1)
    return min(248, 65536 // (-(-threads // 128) * 128) // 8 * 8)


# The accumulator load of a column chunk defines one register per column in
# every thread of its team, and ptxas assembles it with this many more at the
# least (50 for 32 columns and 82 for 64, whatever the epilogue stores).
ACCUMULATOR_LOAD_REGISTERS = 18


def epilogue_teams_fit(
    bn: int, epilogue_n: int, scale_threads: int, teams: int
) -> bool:
    """One team, or teams that each drain whole column chunks of the tile
    and leave every thread the registers of a chunk's accumulator load."""
    chunk = min(bn, epilogue_n)
    cap = epilogue_register_cap(scale_threads, teams)
    return cap is None or (
        bn % chunk == 0
        and teams <= bn // chunk
        and cap >= chunk + ACCUMULATOR_LOAD_REGISTERS
    )


def mxfp8_epilogue_parameters(mode: str) -> tuple[int, bool, bool]:
    """Return accumulator banks, complete register preload and TMA output."""
    return MXFP8_EPILOGUE_MODES[mode]


def mxfp8_epilogue_supported(
    mode: str,
    bn: int,
    bk: int,
    logical_m: int,
    *,
    swap_ab: bool,
    fused_scales: bool,
    tma_output_available: bool,
) -> bool:
    """Keep the output descriptor and all accumulator/scale banks legal."""
    if mode == "default":
        return True
    if type(mode) is not str or mode not in MXFP8_EPILOGUE_MODES:
        return False
    accumulator_stages, prefetch, _tma = mxfp8_epilogue_parameters(mode)
    scale_columns = (1 + (bn + 127) // 128) * bk // 32
    return (
        tma_output_available
        and fused_scales
        and logical_m == 128
        and not swap_ab
        and bn >= 32
        and bn % 32 == 0
        and (not prefetch or bn <= 224)
        and bn * accumulator_stages + scale_columns <= 512
    )


def block_scaled_workspace_shape(
    m: int, n: int, k: int, bn: int, bk: int
) -> tuple[int, int, int]:
    """Return physical M/N/K extents for the packed operands and their scales.

    A scale chunk contains 128 rows. SFB's descriptor must expose at least one
    complete N window: a unit N-chunk extent would otherwise disappear from
    CuTe's coordinate tensor even when the copy atom requests two chunks. The
    preparation kernel writes zeros into these extra rows on every invocation.
    """
    return (
        (m + 127) // 128 * 128,
        max((n + 127) // 128 * 128, bn),
        (k + bk - 1) // bk * bk,
    )


def sm120_nvfp4_workspace_shape(
    m: int, n: int, k: int, *, gate_up: bool
) -> tuple[int, int, int]:
    """The blocked scale-factor extents of the SM120 ``nvfp4`` plan's workspace: ``m`` activation rows, ``n``
    weight rows (both halves of the gate|up weight, ``2 * n``, for ``gate_up``) and ``k`` E2M1 elements, whose
    per-16 scales ``block_scaled_workspace_shape`` counts as the 32-element groups of ``2 * k``."""
    return block_scaled_workspace_shape(
        m, 2 * n if gate_up else n, 2 * k, SM120_TILE[1], SM120_TILE[2]
    )


def mxfp8_shared_memory_bytes(
    runtime_m: int,
    logical_m: int,
    bn: int,
    bk: int,
    stages: int,
    cluster_m: int,
    output_element_size: int,
    *,
    compact_m: bool,
    sf_tma: bool,
    sf_inplace: bool = False,
    epilogue_mode: str = "default",
) -> int:
    """Account for native scales, optional raw words and the aliased A tail."""
    rows = logical_m if compact_m and logical_m < 128 and runtime_m > 1 else 128
    scales = (128 + ((bn + 127) // 128) * 128) * bk // 32
    stage_bytes = (rows + bn // cluster_m) * bk + scales * (
        2 if sf_tma and not sf_inplace else 1
    )
    _accumulator_stages, _prefetch, tma_output = mxfp8_epilogue_parameters(
        epilogue_mode
    )
    output_stages = 2 if tma_output else 1
    epi_n = min(gcd(bn, 64), 32) if tma_output else min(bn, 64)
    return (
        stage_bytes * stages
        + (128 - rows) * 128
        + output_stages * 128 * epi_n * output_element_size
        + 2048
    )


def _is_choice(value: object, choices: Sequence[object]) -> bool:
    """``value`` is one of ``choices``, of the same type (``True`` is not ``1``)."""
    return any(type(value) is type(choice) and value == choice for choice in choices)


def _validate_choices(
    config: dict[str, object],
    choices_by_key: Mapping[str, Sequence[object]],
    *,
    fix_invalid: bool,
    suffix: str = "",
) -> None:
    """Fill each key's default (its first choice) and check its value: one outside its choices is repaired to the
    default under ``fix_invalid`` and raises ``InvalidConfig`` (``suffix`` appended to the message) otherwise."""
    for key, choices in choices_by_key.items():
        value = config.setdefault(key, choices[0])
        if not _is_choice(value, choices):
            if not fix_invalid:
                raise InvalidConfig(f"{key} must be one of {choices}{suffix}")
            config[key] = choices[0]


def tma_output_supported(
    output: torch.Tensor,
    m: int,
    n: int,
    env: CompileEnvironment,
    *,
    resolve: Callable[[int | torch.SymInt], int | None],
    is_fresh: bool,
) -> bool:
    """Whether ``output`` satisfies every 2-D TMA output store layout and
    16-byte alignment invariant required by ``Sm100BlockScaledGemm``."""
    from .flat_gather_lane import base_aligned_for_seed

    out_strides = tuple(map(resolve, output.stride())) if output.ndim == 2 else ()
    out_offset = resolve(output.storage_offset())
    return (
        output.ndim == 2
        and output.dtype == torch.bfloat16
        and m > 1
        and n > 1
        and len(out_strides) == 2
        and out_strides[1] == 1
        and out_strides[0] is not None
        and out_strides[0] >= n
        and out_strides[0] % 8 == 0
        and out_offset is not None
        and out_offset % 8 == 0
        and (is_fresh or base_aligned_for_seed(env, output, 16))
    )


def paired_direct_tiles(m: int, n: int, k: int, bn: int, bk: int) -> bool:
    """Two CTAs split A and B and each load the full tile of B scales: whole
    256-row pairs of 128- or 256-column tiles over whole K tiles of 128 or
    256 elements. The depth of the pair's ring is a matter of its shared
    memory (``nvfp4_pipeline_fits`` with the epilogue the config selects)."""
    return (
        m > 0
        and m % 256 == 0
        and n > 0
        and bn in (128, 256)
        and n % bn == 0
        and k > 0
        and bk in (128, 256)
        and k % bk == 0
    )


def paired_direct_geometry(
    m: int,
    n: int,
    k: int,
    bn: int,
    bk: int,
    stages: int,
    *,
    epilogue_n: int = 64,
    itemsize: int = 2,
    teams: int = 1,
) -> bool:
    """``paired_direct_tiles`` at a depth the pair's shared memory holds
    beside ``teams`` epilogue tiles of ``epilogue_n`` columns and
    ``itemsize`` bytes an element (a start's own, where a seed asks)."""
    return (
        paired_direct_tiles(m, n, k, bn, bk)
        and type(stages) is int
        and 2 <= stages <= nvfp4_max_stages(bn, bk, 2, epilogue_n, itemsize, teams)
    )


# Kernels outside the repository ask for two accumulators of 256-column
# NVFP4 tiles (``nvfp4_accumulator_overlap``), or of a row placement on two
# CTAs a tile, only where this reads 1.
BLOCK_SCALED_NVFP4_ACCUMULATOR_OVERLAP_ABI = 1


def nvfp4_accumulator_overlap(bn: int, bk: int) -> int:
    """``mxfp8_accumulator_overlap`` at one scale column per 16 K elements:
    two slots of 256 columns share the scales' columns, 48 of them under 256
    K elements. A drain reads them in its first chunk of 64 columns, or its
    first two of 32."""
    return max(0, 2 * bn + (1 + (bn + 127) // 128) * (bk // 16) - 512)


def nvfp4_second_accumulator_fits(bn: object, bk: object) -> bool:
    """Each C slot uses BN columns and the A and B scales live above both.
    Slots of 256 columns share the columns that are missing
    (``nvfp4_accumulator_overlap``): at most a chunk of 64, which leaves the
    rest of a drain to run under the next tile's products."""
    return (
        type(bn) is int
        and bn in (64, 128, 256)
        and type(bk) is int
        and bk in (64, 128, 256)
        and nvfp4_accumulator_overlap(bn, bk) <= 64
    )


def dual_b_second_accumulator_fits(fmt: str, bn: object, bk: object) -> bool:
    """Two dual-B accumulator slots (each 2*bn columns) fit beside SFA + 2*SFB,
    sharing at most 64 (NVFP4) or 32 (MXFP4/MXFP8) overlap columns."""
    if (
        type(bn) is not int
        or bn not in (64, 128)
        or type(bk) is not int
        or bk
        not in (
            128,
            256,
        )
    ):
        return False
    scale_vec = 16 if fmt == "nvfp4" else 32
    sf_cols = (1 + 2 * ((bn + 127) // 128)) * (bk // scale_vec)
    overlap = max(0, 4 * bn + sf_cols - 512)
    return overlap <= (64 if fmt == "nvfp4" else 32)


def nvfp4_accumulator_schedule_fits(
    config: dict[str, object],
    *,
    mxfp8: bool = False,
    allow_pdl: bool = False,
    dual_b: bool = False,
) -> bool:
    """The two accumulator slots require a persistent, fused schedule.
    The caller passes allow_pdl for a batched product with one CTA per tile.
    ``mxfp8`` covers formats with one scale per 32 K elements
    (MXFP8 and MXFP4)."""
    fmt = "mxfp8" if mxfp8 else "nvfp4"
    fits = (
        dual_b_second_accumulator_fits(
            fmt, config.get("cute_scaled_tile_n"), config.get("cute_scaled_tile_k")
        )
        if dual_b
        else (
            mxfp8_second_accumulator_fits if mxfp8 else nvfp4_second_accumulator_fits
        )(config.get("cute_scaled_tile_n"), config.get("cute_scaled_tile_k"))
    )
    return (
        config.get("cute_scaled_mma") is True
        and config.get("cute_scaled_prepare") in DIRECT_FOLD_PREPARES
        and config.get("cute_scaled_persistent")
        in (True, *BATCH_SHARED_SCHEDULES, BALANCED_WORKERS)
        and (allow_pdl or not config.get("cute_pdl"))
        and fits
    )


def nvfp4_stage_bytes(bn: int, bk: int, cluster_m: int) -> int:
    """Packed A/B plus replicated native scales per direct input pipeline stage."""
    # CUTLASS stages B scales in whole 128-row chunks, even for 64 columns.
    scale_rows = (bn + 127) // 128 * 128
    return (128 + bn // cluster_m) * bk // 2 + (128 + scale_rows) * bk // 16


def mxfp4_stage_bytes(bn: int, bk: int, cluster_m: int) -> int:
    """Packed E2M1 A/B plus native E8M0 scale chunks (1 per 32 K elements) per
    direct input pipeline stage."""
    scale_rows = (bn + 127) // 128 * 128
    return (128 + bn // cluster_m) * bk // 2 + (128 + scale_rows) * bk // 32


def direct_stage_bytes(
    fmt: str, bn: int, bk: int, cluster_m: int, *, dual_b: bool = False
) -> int:
    """Input pipeline stage bytes for a direct block-scaled format (single- or dual-B)."""
    if not dual_b:
        if fmt == "mxfp8":
            return mxfp8_direct_stage_bytes(bn, bk, cluster_m)
        if fmt == "mxfp4":
            return mxfp4_stage_bytes(bn, bk, cluster_m)
        return nvfp4_stage_bytes(bn, bk, cluster_m)
    scale_rows = (bn + 127) // 128 * 128
    elem_div = 1 if fmt == "mxfp8" else 2
    scale_div = 16 if fmt == "nvfp4" else 32
    return (128 + 2 * (bn // cluster_m)) * bk // elem_div + (
        128 + 2 * scale_rows
    ) * bk // scale_div


def nvfp4_pipeline_fits(
    stage_bytes: int,
    stages: int,
    bn: int,
    epilogue_n: int,
    itemsize: int,
    teams: int = 1,
    *,
    output_stages: int = 1,
    smem_overhead: int = 8192,
) -> bool:
    """Every epilogue team stages its own column chunk (``tma_output_stage_count``
    for TMA output, 1 otherwise)."""
    epilogue = 128 * min(bn, epilogue_n) * itemsize * teams * output_stages
    return stage_bytes * stages + epilogue + smem_overhead <= 232448


def mxfp8_direct_stage_bytes(bn: int, bk: int, cluster_m: int) -> int:
    """E4M3 A/B plus the native E8M0 scale chunks per direct input pipeline
    stage: one byte per K element, one scale per 32 of them, and SFB in whole
    128-row chunks."""
    return (128 + bn // cluster_m) * bk + (128 + (bn + 127) // 128 * 128) * bk // 32


def tma_output_stage_count(
    bn: int,
    epilogue_n: int,
    *,
    direct_unfolded: bool,
    operand_format: str,
    dual_b: bool,
) -> int:
    """TMA output staging ring depth for a ``(128, min(bn, epilogue_n))`` BF16
    epilogue tile: for direct-unfolded dual-B FP4 consumers, 4 stages at width
    32 (32 KiB, buffering all four chunks of a 128-wide tile) and 3 stages at
    width 16 (12 KiB, leaving room for 6 MXFP4 AB stages inside 227 KiB SMEM);
    2 stages otherwise (preserving AB ring depth on single-B direct FP4,
    larger MXFP8 stages, and signed ``fused`` consumers)."""
    if not (direct_unfolded and dual_b and operand_format in ("nvfp4", "mxfp4")):
        return 2
    chunk = min(bn, epilogue_n)
    if chunk == 32:
        return 4
    if chunk == 16:
        return 3
    return 2


def nvfp4_max_stages(
    bn: int,
    bk: int,
    cluster_m: int,
    epilogue_n: int,
    itemsize: int,
    teams: int = 1,
    *,
    mxfp8: bool = False,
    operand_format: str | None = None,
    output_stages: int = 1,
    smem_overhead: int = 8192,
    dual_b: bool = False,
) -> int:
    """The deepest direct operand ring shared memory holds (0 when none
    does); ``operand_format`` selects ``"nvfp4"``, ``"mxfp4"``, or ``"mxfp8"``."""
    fmt = (
        operand_format
        if operand_format is not None
        else ("mxfp8" if mxfp8 else "nvfp4")
    )
    stage_bytes = direct_stage_bytes(fmt, bn, bk, cluster_m, dual_b=dual_b)
    return max(
        (
            stages
            for stages in range(2, NVFP4_MAX_STAGES + 1)
            if nvfp4_pipeline_fits(
                stage_bytes,
                stages,
                bn,
                epilogue_n,
                itemsize,
                teams,
                output_stages=output_stages,
                smem_overhead=smem_overhead,
            )
        ),
        default=0,
    )


# Kernels outside the repository ask for two accumulators of 256-column
# tiles (``mxfp8_accumulator_overlap``) only where this reads 1.
BLOCK_SCALED_ACCUMULATOR_OVERLAP_ABI = 1


def mxfp8_accumulator_overlap(bn: int, bk: int) -> int:
    """Tensor-memory columns the two accumulators of a batched MXFP8 tile share.

    Two C slots and the scales have 512 columns. Slots too wide to stand
    beside the scales share as many columns as are missing: the last of the
    first slot are the first of the second. A drain reads the chunk that
    holds them first and releases its slot behind that chunk, so the next
    tile's products, which go to the other slot, run under the rest of it.
    """
    return max(0, 2 * bn + (1 + (bn + 127) // 128) * (bk // 32) - 512)


def mxfp8_second_accumulator_fits(bn: object, bk: object) -> bool:
    """``nvfp4_second_accumulator_fits`` at one scale column per 32 K
    elements, with slots that may share columns inside one chunk of a drain
    (``mxfp8_accumulator_overlap``)."""
    return (
        type(bn) is int
        and bn in (64, 128, 256)
        and type(bk) is int
        and bk in (128, 256)
        and mxfp8_accumulator_overlap(bn, bk) <= 32
    )


def accumulator_frees_at_load(
    direct_mxfp8: bool, bn: int, epilogue_n: int, teams: int
) -> bool:
    """Every ``epilogue_n``-column chunk of a tile has an epilogue team of
    its own: one load per lane puts the whole tile in registers, and the
    accumulator takes the next tile while this one is rounded, gated and
    stored. The batched direct MXFP8 consumer only; every other form keeps
    its accumulator until its last store, as measured."""
    return direct_mxfp8 and teams * epilogue_n >= bn


def extent_hint(
    env: CompileEnvironment, value: int | torch.SymInt | sympy.Expr, *, exact: bool
) -> int | None:
    """An extent of this binding: its keyed hint where the binding keys the
    exact input metadata (``exact``), else the literal a static-shape program
    already proves."""
    if exact:
        return env.keyed_hint(value)
    if isinstance(value, torch.SymInt):
        value = env.shape_env.replace(value._sympy_())
    return int(value) if isinstance(value, (int, sympy.Integer)) else None


def batched_projection_shape(
    env: CompileEnvironment, device_ir: DeviceIR, *, allow_static: bool = False
) -> tuple[int, int, int, int] | None:
    """Resolve complete output and reduction tiles from this binding's guarded inputs."""
    # Before the heuristic registers its input-metadata key, static-shape
    # programs can already prove literal extents. Do not use trace hints on
    # that path; keyed_hint also rejects unguarded or outer-trace inputs.
    exact = env.exact_input_metadata_holds()
    if not (exact or (allow_static and env.settings.static_shapes)):
        return None

    def hint(value: int | torch.SymInt | sympy.Expr) -> int | None:
        return extent_hint(env, value, exact=exact)

    def extent(block_id: int) -> int | None:
        # A bound that is a device value (``hl.tile(count_tensor)``) leaves
        # its block without a size: such a grid has no extent to resolve.
        block = env.block_sizes[block_id]
        if not isinstance(block.size, (int, torch.SymInt)):
            return None
        return hint(block.numel)

    fact = env.config_spec.matmul_facts[0]
    grid = env.config_spec.kernel_grid_fact
    if grid is None or fact.m_block_id is None or fact.n_block_id is None:
        return None
    batches = extent(grid.roots[0].block_ids[0])
    m = extent(fact.m_block_id)
    n = extent(fact.n_block_id)
    if batches is None or not 1 < batches <= 65535 or m is None or m <= 1:
        return None
    # The packed rewrite can leave the generic dot's k_block_id unset. Use
    # its proved group index rather than a representative, unkeyed shape hint.
    axes = {
        proof.group_axis
        for graph in device_ir.graphs
        for node in graph.graph.nodes
        if isinstance(
            proof := node.meta.get(BLOCK_SCALED_PROVENANCE), BlockScaledProvenance
        )
    }
    if n is None or n <= 0 or n % 128 or len(axes) != 1:
        return None
    (axis,) = axes
    groups = extent(axis)
    if groups is None or groups <= 0 or groups % 4:
        return None
    return batches, m, n, groups * 16


# Kernels outside the repository give a row placement of a batched MXFP8
# contraction two CTAs a tile with a shared route (``wide_owned_schedule``
# under ``cute_scaled_warp_route``) only where this reads 1.
BLOCK_SCALED_MXFP8_PAIRED_PLACEMENT_ABI = 1


def wide_owned_schedule(config: dict[str, object]) -> bool:
    """Two local 128-row output partitions of one checked row placement.

    The two-CTA schedules of the two-destination row placement: the pair's
    tiles (128 or 256 columns and K elements, ``paired_direct_tiles``)
    under the fused preparation and no PDL, with or without one shared
    checked route per row (``cute_scaled_warp_route``).
    Each CTA stages and places its own 128 rows, so the placement proof is
    that of one CTA. Every other placement runs one CTA per tile
    (``repair_owned_row_schedule``).
    """
    return (
        config.get("cute_scaled_cluster_m") == 2
        and config.get("cute_scaled_tile_n") in (128, 256)
        and config.get("cute_scaled_tile_k") in (128, 256)
        and config.get("cute_scaled_prepare") == "fused"
        and config.get("cute_scaled_epilogue_n", 64) in (32, 64)
        and config.get("cute_scaled_persistent") in (True, *BATCH_SHARED_SCHEDULES)
        and not config.get("cute_pdl")
    )


def _repair_in_place_schedule(config: dict[str, object]) -> None:
    """Every batched plan reads both operands in place on a persistent schedule."""
    if config["cute_scaled_prepare"] not in DIRECT_FOLD_PREPARES:
        config["cute_scaled_prepare"] = "fused"
    if config["cute_scaled_persistent"] is False:
        config["cute_scaled_persistent"] = True


def _repair_pipeline_depth(
    config: dict[str, object], *, mxfp8: bool = False, staged: int = 2
) -> None:
    """Keep a depth whose input ring fits shared memory beside the smallest
    epilogue tile (``staged`` bytes an element: two, or none where a window
    program leaves the registers for global memory); otherwise reduce just
    the depth until the emitter's own bound fits. ``mxfp8`` is the batched
    direct consumer on E4M3 rows, whose stages hold twice the operand bytes."""
    bn, bk = config["cute_scaled_tile_n"], config["cute_scaled_tile_k"]
    stages, epilogue = config["cute_scaled_stages"], config["cute_scaled_epilogue_n"]
    cluster = config["cute_scaled_cluster_m"]
    assert (
        isinstance(bn, int)
        and isinstance(bk, int)
        and isinstance(stages, int)
        and isinstance(epilogue, int)
        and isinstance(cluster, int)
    )
    stage_bytes = (mxfp8_direct_stage_bytes if mxfp8 else nvfp4_stage_bytes)(
        bn, bk, cluster
    )
    teams = config.get(EPILOGUE_TEAMS_KEY, 1)
    if type(teams) is not int or teams not in EPILOGUE_TEAMS:
        teams = 1

    def deepest(teams: int, limit: int, tile: int, chunk: int) -> int:
        return max(
            (
                s
                for s in range(2, min(limit, NVFP4_MAX_STAGES) + 1)
                if nvfp4_pipeline_fits(stage_bytes, s, tile, chunk, staged, teams)
            ),
            default=0,
        )

    if not nvfp4_pipeline_fits(stage_bytes, stages, bn, epilogue, staged, teams):
        if not deepest(teams, stages, bn, epilogue):
            # The widest E4M3 tiles leave no ring beside the staging of
            # several teams: one team, whose two stages always fit.
            config.pop(EPILOGUE_TEAMS_KEY, None)
            teams = 1
        config["cute_scaled_stages"] = deepest(teams, stages, bn, epilogue)


def repair_dense_batch_schedule(config: dict[str, object]) -> None:
    """Rewrite a search proposal for a batch with one dense destination to
    what its native plan cannot do without, and leave the rest as proposed.

    These are the conditions of ``_plan_block_scaled`` that no kernel and no
    extent can make up for: in-place reads from a persistent schedule
    and two CTAs only on tiles of 128 or 256 columns and K elements under
    the full scale team. The caller clears PDL if two CTAs remain after
    the shape and worker repairs. It also fits the depth
    (``_repair_pipeline_depth``) once the deep-ring rule has run. A proposal
    that compiles meets all of them and comes back unchanged; a generic
    candidate is never made native. What depends on the extents (complete
    tiles, complete 256-row pairs) is left to the plan.
    """
    _repair_in_place_schedule(config)
    bn, bk = config["cute_scaled_tile_n"], config["cute_scaled_tile_k"]
    assert isinstance(bn, int) and isinstance(bk, int)
    if config["cute_scaled_cluster_m"] == 2 and not (
        config["cute_scaled_prepare"] != "fused_active"
        # The pair's tiles, on extents that are whole tiles of any size.
        and paired_direct_tiles(256, bn, bk, bn, bk)
    ):
        config["cute_scaled_cluster_m"] = 1


def repair_owned_row_schedule(
    config: dict[str, object], *, paired: bool = False, mxfp8: bool = False
) -> None:
    """Repair necessary native-only conditions, never force a generic candidate to native."""
    config["cute_scaled_cluster_m"] = 2 if paired and wide_owned_schedule(config) else 1
    _repair_in_place_schedule(config)
    _repair_pipeline_depth(config, mxfp8=mxfp8)


def normalize_block_scaled_config(
    config: dict[str, object],
    *,
    available: bool,
    capability: tuple[int, int] | None,
    fix_invalid: bool,
    mxfp8: bool = False,
    batched: int = 0,
    gated_lane_pairs: bool = False,
    placement: bool = False,
    owned_rows: bool = False,
    owned_row_extents: tuple[int, int, int] | None = None,
    single_output: bool = False,
    fused_scales_available: bool = False,
    sf_tma_available: bool = False,
    tma_output_available: bool = False,
    sm120_available: bool = False,
    sm120_native_only: bool = False,
    sm120_tile_k: tuple[int, ...] = (),
    sm120_w4a8_shape: tuple[int, int, int] | None = None,
    num_sm: int = 1,
    pid_type: str = "flat",
    sm120_w4a8_predecoded: bool = False,
    batched_mxfp8: bool = False,
    k_prefix_block: int = 0,
    gate_window: int = 0,
    flat_store: bool = False,
    direct_2d: bool = False,
    direct_2d_dot: str | None = None,
    dual_b: bool = False,
) -> None:
    sm120 = capability is not None and capability[0] == 12
    # Where no proved SM120 W4A8 plan can run (another target or format, a persistent pid) the W4A8 knobs are
    # checked against their vocabulary (an outside value raises, or is repaired) and dropped, so a config tuned on
    # an RTX 5090 loads anywhere; where one runs, the SM120 branch below validates them with the other knobs.
    w4a8_runs = (
        available
        and sm120
        and sm120_w4a8_shape is not None
        and default_scaled_mma(capability, sm120_available, pid_type)
    )
    if not w4a8_runs:
        present = {
            key: choices for key, choices in SM120_W4A8_CHOICES.items() if key in config
        }
        _validate_choices(config, present, fix_invalid=fix_invalid)
        for key in present:
            config.pop(key)
    selected = BLOCK_SCALED_CONFIG_KEYS.intersection(config)
    if not available:
        if selected and not fix_invalid:
            raise InvalidConfig(
                "native block scaling requires a proved packed contraction"
            )
        for key in selected:
            config.pop(key)
        return
    if sm120:
        # SM120: only the native warp block-scaled plans' knobs apply, and only where one runs.
        native = default_scaled_mma(capability, sm120_available, pid_type)
        choices_by_key = (
            sm120_block_scaled_choices(
                sm120_tile_k, sm120_w4a8_shape, native_only=sm120_native_only
            )
            if native
            else {"cute_scaled_mma": (False,)}
        )
        if not native:
            unproved = " without a proved SM120 contraction under a flat pid_type"
        elif sm120_native_only:
            unproved = _NATIVE_ONLY_SUFFIX
        else:
            unproved = ""
        # The suffix explains cute_scaled_mma's allowed values alone: the other SM120 knobs are plain choices.
        _validate_choices(
            config,
            {"cute_scaled_mma": choices_by_key["cute_scaled_mma"]},
            fix_invalid=fix_invalid,
            suffix=unproved,
        )
        _validate_choices(
            config,
            {
                key: choices
                for key, choices in choices_by_key.items()
                if key != "cute_scaled_mma"
            },
            fix_invalid=fix_invalid,
        )
        for key in BLOCK_SCALED_CONFIG_KEYS.difference(choices_by_key):
            config.pop(key, None)
        if config["cute_scaled_mma"] is True and sm120_w4a8_shape is not None:
            canonicalize_sm120_w4a8_config(
                config,
                sm120_w4a8_shape,
                num_sm,
                predecoded=sm120_w4a8_predecoded,
            )
        return
    _validate_choices(
        config,
        block_scaled_choices(
            mxfp8=mxfp8,
            batched=batched,
            gated_lane_pairs=gated_lane_pairs,
            placement=placement,
            single_output=single_output,
            batched_mxfp8=batched_mxfp8,
            k_prefix_block=k_prefix_block,
            gate_window=gate_window,
            flat_store=flat_store,
            direct_2d=direct_2d,
            direct_2d_dot=direct_2d_dot,
            dual_b=dual_b,
        ),
        fix_invalid=fix_invalid,
    )
    # Search proposals only, and only native ones: a batched native plan has
    # conditions no proposal can do without, so one outside them is rewritten
    # rather than left to fail. Explicit configs raise or decline as written.
    repair_batch = (
        fix_invalid
        and batched
        and not mxfp8
        and config["cute_scaled_mma"] is True
        and capability is not None
        and capability[0] == 10
    )
    if repair_batch and not placement:
        # First: the checks below read the repaired schedule.
        repair_dense_batch_schedule(config)
    if config["cute_scaled_tile_n"] == WIDE_TILE_N and not (
        config["cute_scaled_cluster_m"] == 1
        and config["cute_scaled_prepare"] in DIRECT_FOLD_PREPARES
    ):
        if not fix_invalid:
            raise InvalidConfig(
                "192-column tiles require the one-CTA direct batched consumer"
            )
        config["cute_scaled_tile_n"] = 128
    if (
        config["cute_scaled_persistent"] == BALANCED_WORKERS
        and config["cute_scaled_cluster_m"] != 1
    ):
        # A balanced worker counts the tiles of its batch alone.
        if not fix_invalid:
            raise InvalidConfig(
                "balanced workers run one CTA per tile (cute_scaled_cluster_m=1)"
            )
        config["cute_scaled_cluster_m"] = 1
    # Decide the batch launch geometry before counting accumulators.
    # A placed row can keep PDL on one CTA. A dense pair keeps the pair.
    if repair_batch and config.get("cute_pdl") and config["cute_scaled_cluster_m"] == 2:
        if owned_rows:
            config["cute_scaled_cluster_m"] = 1
        elif not placement:
            config["cute_pdl"] = False
    if ACCUMULATOR_STAGES in config:
        value = config[ACCUMULATOR_STAGES]
        # A row placement drains each accumulator through the same epilogue
        # as a dense result, one CTA a tile or two (``wide_owned_schedule``).
        # 2-D direct block-scaled plans also support two overlapped/ringed
        # accumulator stages.
        direct_2d_acc = direct_2d and not batched and not mxfp8 and single_output
        offered = (
            batched and not mxfp8 and (single_output or placement or gate_window)
        ) or direct_2d_acc
        scale_vec_32 = batched_mxfp8 or direct_2d_dot in ("mxfp8", "mxfp4")
        valid = offered and nvfp4_accumulator_schedule_fits(
            config,
            mxfp8=scale_vec_32,
            allow_pdl=direct_2d_acc or config["cute_scaled_cluster_m"] == 1,
            dual_b=dual_b,
        )
        if not valid:
            if (type(value) is not int or value != 1) and not fix_invalid:
                raise InvalidConfig(
                    # The whole-K MXFP8 form has one preparation and one
                    # more destination: a gate quantized again in windows.
                    "two accumulator stages require a batched whole-K MXFP8 "
                    "product with one dense destination, a row placement or a "
                    "gate quantized again in windows, cute_scaled_prepare "
                    "'fused', a persistent schedule, cute_pdl only on one "
                    "CTA, and a "
                    "cute_scaled_tile_n of 64, 128 or 256 (two accumulators "
                    "of 256 columns share the columns the scales take)"
                    if batched_mxfp8
                    else "two accumulator stages require a batched NVFP4 "
                    "product with one dense destination or a row placement, "
                    "cute_scaled_prepare 'fused' or 'fused_active', a "
                    "persistent schedule, cute_pdl only on one CTA, and a "
                    "cute_scaled_tile_n of 64, 128 or 256 (two accumulators "
                    "of 256 columns share the columns the scales take)"
                    if batched
                    else "two accumulator stages require a 2-D direct "
                    "block-scaled product with one dense destination, "
                    "cute_scaled_prepare 'fused' or 'fused_active', a "
                    "persistent schedule and a cute_scaled_tile_n of 64, 128 "
                    "or 256 (two accumulators of 256 columns share the "
                    "columns the scales take)"
                )
            if offered:
                config[ACCUMULATOR_STAGES] = 1
            else:
                config.pop(ACCUMULATOR_STAGES)
    if TMA_OUTPUT_KEY in config:
        value = config[TMA_OUTPUT_KEY]
        if not (
            value is True
            and direct_2d
            and not batched
            and not mxfp8
            and single_output
            and config.get("cute_scaled_mma") is True
            and config.get("cute_scaled_epilogue_n", 64) in (16, 32, 64)
            and capability is not None
            and capability[0] == 10
        ):
            if value is not False and not fix_invalid:
                raise InvalidConfig(
                    "cute_scaled_tma_output requires a native 2-D direct "
                    "block-scaled contraction on SM100/SM103"
                )
            config.pop(TMA_OUTPUT_KEY)
    if L2_GROUP_M_KEY in config:
        value = config[L2_GROUP_M_KEY]
        if not (
            type(value) is int
            and value in L2_GROUP_M_CHOICES
            and value > 1
            and direct_2d
            and not batched
            and not mxfp8
            and config.get("cute_scaled_mma") is True
            and config.get("cute_scaled_persistent") is True
            and capability is not None
            and capability[0] == 10
        ):
            if value != 1 and not fix_invalid:
                raise InvalidConfig(
                    "cute_scaled_l2_group_m > 1 requires a persistent native "
                    "2-D direct block-scaled contraction on SM100/SM103"
                )
            config.pop(L2_GROUP_M_KEY)
    # Two CTAs a tile place rows where the placement's extents hold whole
    # pairs of the tile the config asks for.
    tile_n, tile_k = config["cute_scaled_tile_n"], config["cute_scaled_tile_k"]
    paired_owned_rows = (
        owned_row_extents is not None
        and isinstance(tile_n, int)
        and isinstance(tile_k, int)
        and paired_direct_tiles(*owned_row_extents, tile_n, tile_k)
    )
    if repair_batch and owned_rows:
        repair_owned_row_schedule(config, paired=paired_owned_rows, mxfp8=batched_mxfp8)
    # For a non-batched product, name the two supported batched formats.
    batch_format = "NVFP4 or MXFP8"
    if batched:
        batch_format = "MXFP8" if batched_mxfp8 else "NVFP4"
    if ROUTE_WARP_KEY in config:
        value = config[ROUTE_WARP_KEY]
        if not (
            value is True
            and batched
            and placement
            and not mxfp8
            and config.get("cute_scaled_mma") is True
            and (
                config.get("cute_scaled_cluster_m") == 1
                or paired_owned_rows
                and wide_owned_schedule(config)
            )
            and config.get("cute_scaled_prepare") in DIRECT_FOLD_PREPARES
            and capability is not None
            and capability[0] == 10
        ):
            if value is not False and not fix_invalid:
                raise InvalidConfig(
                    f"warp route sharing requires a batched {batch_format} row placement "
                    "with a fused preparation, at cute_scaled_cluster_m=1 or on "
                    "a paired schedule (cute_scaled_cluster_m=2 on complete "
                    "tile pairs of 128 or 256 columns and K elements, M a "
                    "multiple of 256, with "
                    "cute_scaled_prepare='fused', a persistent schedule, no "
                    "cute_pdl, cute_scaled_epilogue_n of 32 or 64 and at "
                    "least two SMs)"
                )
            config.pop(ROUTE_WARP_KEY)
    native_batched_nvfp4 = (
        batched
        and not mxfp8
        and config["cute_scaled_mma"] is True
        and capability is not None
        and capability[0] == 10
    )
    fused_batched_nvfp4 = (
        native_batched_nvfp4 and config["cute_scaled_prepare"] in DIRECT_FOLD_PREPARES
    )
    if RETAIN_RHS_KEY in config:
        value = config[RETAIN_RHS_KEY]
        by_rows = (
            type(value) is int
            and config.get("cute_scaled_persistent") != POOLED_SCHEDULE
        )
        if not (
            (value is True or value == RHS_STREAM or by_rows) and fused_batched_nvfp4
        ):
            if not fix_invalid and value is not False:
                raise InvalidConfig(
                    "RHS TMA retention or streaming requires a native batched "
                    "fused contraction. Row shares require a non-pooled schedule"
                )
            config.pop(RETAIN_RHS_KEY)
    if MIXED_ROWS_KEY in config:
        value = config[MIXED_ROWS_KEY]
        pooled = config.get("cute_scaled_persistent") == POOLED_SCHEDULE
        if not (value is True and pooled and fused_batched_nvfp4):
            if not fix_invalid and value is not False:
                raise InvalidConfig(
                    "a mixed row order requires cute_scaled_persistent='pooled' "
                    "in a native batched contraction"
                )
            config.pop(MIXED_ROWS_KEY)
    if IDLE_EXIT_KEY in config:
        value = config[IDLE_EXIT_KEY]
        if not (value is True and fused_batched_nvfp4):
            if not fix_invalid and value is not False:
                raise InvalidConfig(
                    f"idle workers exit early in a native batched fused {batch_format} "
                    "contraction only"
                )
            config.pop(IDLE_EXIT_KEY)
    if EPILOGUE_TEAMS_KEY in config:
        value = config[EPILOGUE_TEAMS_KEY]
        bn, bk = config["cute_scaled_tile_n"], config["cute_scaled_tile_k"]
        epilogue = config["cute_scaled_epilogue_n"]
        assert isinstance(bn, int) and isinstance(bk, int) and isinstance(epilogue, int)
        # A batched plan reads both operands in place, so ``fused_active``
        # is the reduced scale team. Each CTA of a pair drains its own 128
        # rows with its own teams.
        # The MXFP8 form has no scale team at all.
        scale_threads = (
            0
            if batched_mxfp8
            else direct_scale_threads(bn, bk)
            if config["cute_scaled_prepare"] == "fused_active"
            else 256
        )
        most = max(
            teams
            for teams in EPILOGUE_TEAMS
            if teams == 1
            or (
                fused_batched_nvfp4
                and epilogue_teams_fit(bn, epilogue, scale_threads, teams)
            )
        )
        valid = type(value) is int and value in EPILOGUE_TEAMS and value <= most
        if not valid:
            if not fix_invalid:
                raise InvalidConfig(
                    "epilogue teams drain the column chunks of a native batched "
                    f"fused {batch_format} tile: at most cute_scaled_tile_n / "
                    "cute_scaled_epilogue_n of them, and no more than leave "
                    "every thread of the CTA the registers that load a chunk "
                    f"(cute_scaled_epilogue_n + {ACCUMULATOR_LOAD_REGISTERS} of "
                    "the 65536 its SM divides between them)"
                )
            # A search keeps as many teams as the tile's chunks and the
            # register file allow.
            config[EPILOGUE_TEAMS_KEY] = (
                min(value, most)
                if type(value) is int and value in EPILOGUE_TEAMS
                else 1
            )
        if config[EPILOGUE_TEAMS_KEY] == 1:
            config.pop(EPILOGUE_TEAMS_KEY)
    if ROWS_FIRST_KEY in config:
        value = config[ROWS_FIRST_KEY]
        if not (
            value is True
            and batched
            and batched_mxfp8
            and not mxfp8
            and config.get("cute_scaled_mma") is True
            and config.get("cute_scaled_persistent") != POOLED_SCHEDULE
        ):
            if not fix_invalid and value is not False:
                raise InvalidConfig(
                    "walking the row tiles first requires a batched MXFP8 "
                    "contraction on a schedule other than the pool"
                )
            config.pop(ROWS_FIRST_KEY)
    if GATED_LANE_PAIRS_KEY in config:
        value = config[GATED_LANE_PAIRS_KEY]
        if not (value is True and gated_lane_pairs and fused_batched_nvfp4):
            if not fix_invalid and value is not False:
                raise InvalidConfig(
                    "lane-pair stores require a fused batched NVFP4 paired-column gate"
                )
            config.pop(GATED_LANE_PAIRS_KEY)
    # Leave the old normalized configuration untouched when reuse is off.
    # The plan proves the multipliers or the independent warp-shared route.
    if ROW_SCALE_REUSE_KEY in config:
        value = config[ROW_SCALE_REUSE_KEY]
        if not (
            (value is True or value == ROW_SCALE_PER_TILE) and native_batched_nvfp4
        ):
            if not fix_invalid and value is not False:
                raise InvalidConfig(
                    f"row-scale reuse requires a batched {batch_format} contraction"
                )
            config.pop(ROW_SCALE_REUSE_KEY)
    stages = config["cute_scaled_stages"]
    direct = config["cute_scaled_prepare"] in DIRECT_FOLD_PREPARES
    # A window program stages nothing: its ring has all of shared memory.
    staged = 0 if gate_window else 2
    if (
        config["cute_scaled_mma"] is True
        and not mxfp8
        and isinstance(stages, int)
        and stages > 5
    ):
        # Only a native consumer allocates this ring. Bound a two-byte
        # result here. The planner checks the actual output element size.
        bn, bk = config["cute_scaled_tile_n"], config["cute_scaled_tile_k"]
        cluster, epilogue = (
            config["cute_scaled_cluster_m"],
            config["cute_scaled_epilogue_n"],
        )
        assert (
            isinstance(bn, int)
            and isinstance(bk, int)
            and isinstance(cluster, int)
            and isinstance(epilogue, int)
        )
        teams = config.get(EPILOGUE_TEAMS_KEY, 1)
        assert isinstance(teams, int)
        tma_out = config.get(TMA_OUTPUT_KEY) is True
        fmt = (
            "mxfp8"
            if batched_mxfp8
            else direct_2d_dot
            if direct_2d_dot is not None
            else "nvfp4"
        )
        deepest = (
            min(
                stages,
                nvfp4_max_stages(
                    bn,
                    bk,
                    cluster,
                    epilogue,
                    staged,
                    teams,
                    operand_format=fmt,
                    output_stages=tma_output_stage_count(
                        bn,
                        epilogue,
                        direct_unfolded=direct_2d_dot is not None,
                        operand_format=fmt,
                        dual_b=dual_b,
                    )
                    if tma_out
                    else 1,
                    smem_overhead=4096 if direct_2d_dot is not None else 8192,
                    dual_b=dual_b,
                ),
            )
            if direct
            else 0
        )
        if deepest != stages:
            if not fix_invalid:
                raise InvalidConfig(
                    f"{fmt.upper()} rings deeper than five stages require a direct "
                    "consumer whose stages fit shared memory"
                )
            config["cute_scaled_stages"] = deepest if deepest >= 2 else 4
    if repair_batch and not placement:
        # After the deep-ring rule: a search brings any ring that does not fit
        # down to the deepest that does, instead of sampling a config the
        # planner declines.
        _repair_pipeline_depth(config, mxfp8=batched_mxfp8, staged=staged)
    if not mxfp8 and MXFP8_CONFIG_KEYS.intersection(config):
        if (
            any(
                config.get(key) not in (None, False, 128, "default")
                for key in MXFP8_CONFIG_KEYS
            )
            and not fix_invalid
        ):
            raise InvalidConfig("fused scales require a proved MXFP8 contraction")
        for key in MXFP8_CONFIG_KEYS:
            config.pop(key, None)
    if config["cute_scaled_mma"] is True and (
        capability is None or capability[0] != 10
    ):
        if fix_invalid:
            config["cute_scaled_mma"] = False
        else:
            raise InvalidConfig(
                "native block scaling requires SM100-family or SM120 hardware"
            )
    if mxfp8 and config["cute_scaled_prepare"] == "fused":
        if fix_invalid:
            config["cute_scaled_prepare"] = "tiled"
        else:
            raise InvalidConfig(
                "the dedicated MXFP8 consumer does not support fused preparation"
            )
    if mxfp8 and config["cute_scaled_tile_k"] == 64:
        if fix_invalid:
            config["cute_scaled_tile_k"] = 128
        else:
            raise InvalidConfig("MXFP8 block scaling requires K tiles of 128 or 256")
    if (
        mxfp8
        and config["cute_scaled_tile_n"] == 8
        and config["cute_scaled_cluster_m"] != 1
    ):
        if fix_invalid:
            config["cute_scaled_cluster_m"] = 1
        else:
            raise InvalidConfig("MXFP8 N=8 requires a one-CTA MMA group")
    if config.get("cute_scaled_fused_scales") is True and not fused_scales_available:
        if fix_invalid:
            config["cute_scaled_fused_scales"] = False
        else:
            raise InvalidConfig(
                "fused scale loading requires proved native packed INT32 scales"
            )
    if config.get("cute_scaled_sf_tma") is True and not sf_tma_available:
        if fix_invalid:
            config["cute_scaled_sf_tma"] = False
        else:
            raise InvalidConfig(
                "SF TMA requires proved MN-major packed INT32 scales with legal non-unit tensor-map axes"
            )
    if (
        config.get("cute_scaled_sf_inplace") is True
        and config.get("cute_scaled_sf_tma") is not True
    ):
        if fix_invalid:
            config["cute_scaled_sf_inplace"] = False
        else:
            raise InvalidConfig("in-place scale transpose requires SF TMA")
    if mxfp8 and config.get("cute_scaled_fused_scales") is not True:
        unsupported = (
            config.get("cute_scaled_tile_n") in (8, 16, 32, 224)
            or config.get("cute_scaled_tile_m") != 128
            or config.get("cute_scaled_swap_ab") is True
            or config.get("cute_scaled_compact_m") is True
            or config.get("cute_scaled_sf_tma") is True
            or config.get("cute_scaled_sf_inplace") is True
        )
        if unsupported:
            if not fix_invalid:
                raise InvalidConfig(
                    "small and transposed scaled tiles require fused packed scale loading"
                )
            if config.get("cute_scaled_tile_n") in (8, 16, 32, 224):
                config["cute_scaled_tile_n"] = 128
            config["cute_scaled_tile_m"] = 128
            config["cute_scaled_swap_ab"] = False
            config["cute_scaled_compact_m"] = False
            config["cute_scaled_sf_tma"] = False
            config["cute_scaled_sf_inplace"] = False
    if mxfp8 and config.get("cute_scaled_tile_m") == 128:
        config["cute_scaled_compact_m"] = False
    if mxfp8 and config["cute_scaled_mma"] is not True:
        config["cute_scaled_epilogue_mode"] = "default"
    if mxfp8:
        mode = config["cute_scaled_epilogue_mode"]
        tile_n = config["cute_scaled_tile_n"]
        tile_k = config["cute_scaled_tile_k"]
        logical_m = config["cute_scaled_tile_m"]
        swap_ab = config["cute_scaled_swap_ab"]
        fused_scales = config["cute_scaled_fused_scales"]
        # The typed scalar choices were validated above before any repair.
        assert isinstance(mode, str)
        assert isinstance(tile_n, int)
        assert isinstance(tile_k, int)
        assert isinstance(logical_m, int)
        assert isinstance(swap_ab, bool)
        assert isinstance(fused_scales, bool)
        if not mxfp8_epilogue_supported(
            mode,
            tile_n,
            tile_k,
            logical_m,
            swap_ab=swap_ab,
            fused_scales=fused_scales,
            tma_output_available=tma_output_available,
        ):
            if fix_invalid:
                config["cute_scaled_epilogue_mode"] = "default"
            else:
                raise InvalidConfig(
                    "TMA epilogues require a proved BF16 row-major output, fused "
                    "MXFP8, unswapped logical M128, complete 32-column packets and "
                    "disjoint accumulator/scale TMEM banks within 512 columns"
                )
