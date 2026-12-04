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
BLOCK_SCALED_CONFIG_KEYS = frozenset(BLOCK_SCALED_CHOICES) | MXFP8_CONFIG_KEYS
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


def sm120_nvfp4_tile_k_choices(k: int) -> tuple[int, ...]:
    """The plan's CTA tile K choices (``cute_scaled_tile_k``), the default first.

    A partial last K tile is fine at either size (TMA zero-fills the operands and the scales past K), so 256 is
    offered wherever K spans more than one 128-element tile; at K <= 128 a 256-element tile would only load
    zeros."""
    return (128, 256) if k > 128 else (128,)


def sm120_block_scaled_choices(
    tile_k: tuple[int, ...] = (), *, native_only: bool = False
) -> dict[str, tuple[object, ...]]:
    """The block-scaled knobs of the SM120 native plans, first choice the default.

    ``cute_scaled_mma`` turns the native plan on by default: the generic CuTe ``dot_scaled`` lowering refuses
    the full-K contraction the native proofs accept.  ``native_only`` (``ConfigSpec.cute_sm120_block_scaled_native_only``:
    the proved kernel has no generic lowering on SM120 at all) leaves it True alone, so the search never spends a
    config on a lowering that cannot compile.  The SM100 geometry keys do not apply on SM120.  A format-specific
    SM120 knob joins this table (normalization and the search surface both read it): ``tile_k`` is the proved
    plan's ``cute_scaled_tile_k`` choices (``ConfigSpec.cute_sm120_block_scaled_tile_k``; empty when its CTA tile K
    is fixed).
    """
    choices: dict[str, tuple[object, ...]] = {
        "cute_scaled_mma": (True,) if native_only else (True, False)
    }
    if tile_k:
        choices["cute_scaled_tile_k"] = tile_k
    return choices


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
    pid_type: str = "flat",
) -> None:
    selected = BLOCK_SCALED_CONFIG_KEYS.intersection(config)
    if not available:
        if selected and not fix_invalid:
            raise InvalidConfig(
                "native block scaling requires a proved packed contraction"
            )
        for key in selected:
            config.pop(key)
        return
    if capability is not None and capability[0] == 12:
        # SM120: only the native warp block-scaled plans' knobs apply, and only where one runs.
        native = default_scaled_mma(capability, sm120_available, pid_type)
        choices_by_key = (
            sm120_block_scaled_choices(sm120_tile_k, native_only=sm120_native_only)
            if native
            else {"cute_scaled_mma": (False,)}
        )
        if not native:
            unproved = " without a proved SM120 contraction under a flat pid_type"
        elif sm120_native_only:
            unproved = _NATIVE_ONLY_SUFFIX
        else:
            unproved = ""
        _validate_choices(
            config, choices_by_key, fix_invalid=fix_invalid, suffix=unproved
        )
        for key in BLOCK_SCALED_CONFIG_KEYS.difference(choices_by_key):
            config.pop(key, None)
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
