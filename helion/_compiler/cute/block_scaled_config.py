"""Configuration vocabulary for native packed block-scaled contractions."""

from __future__ import annotations

from math import gcd
from typing import TYPE_CHECKING

from ...exc import InvalidConfig

if TYPE_CHECKING:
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
    "cute_scaled_prepare": ("tiled", "linear", "fused"),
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
    frozenset(BLOCK_SCALED_CHOICES) | MXFP8_CONFIG_KEYS | frozenset(SM120_W4A8_CHOICES)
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


def block_scaled_choices(*, mxfp8: bool = False) -> dict[str, tuple[object, ...]]:
    """Return format-specific geometry without extending NVFP4's vocabulary."""
    choices = dict(BLOCK_SCALED_CHOICES)
    if mxfp8:
        choices["cute_scaled_tile_n"] = (256, 224, 128, 64, 32, 16, 8)
        choices["cute_scaled_stages"] = (4, 2, 3, 5, 6, 8, 10, 12)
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


def normalize_block_scaled_config(
    config: dict[str, object],
    *,
    available: bool,
    capability: tuple[int, int] | None,
    fix_invalid: bool,
    mxfp8: bool = False,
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
        config, block_scaled_choices(mxfp8=mxfp8), fix_invalid=fix_invalid
    )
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
            raise InvalidConfig("the fused preparation applies to NVFP4 only")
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
