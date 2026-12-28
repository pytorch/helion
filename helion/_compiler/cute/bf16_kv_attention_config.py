"""The BF16-KV attention plan's autotuner knobs (``bf16_kv_attention``), in a module of their own.

The planner, the autotuner surface (``autotune.config_keys``, ``autotune.search_surface``), the host wrapper and the
runtime read this one table, and this module imports nothing of the compiler, so none of them imports the planner
for it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

from ...exc import InvalidConfig

if TYPE_CHECKING:
    from collections.abc import Mapping

# Additional targets for BF16 and NVFP4 pool attention with 228 KiB per SM.
SM10X_POOL_CAPABILITIES = ((10, 0), (10, 3))

# The knobs and their choices, the default first:
# - ``cute_bf16_kv_attn_bn``: keys per block. Each CTA stages two blocks of K and V rows, ``bn`` KiB of static shared
#   memory, so at most 48 keys: the CuTe DSL's CUDA 12 assembler refuses more than 48 KiB of static shared memory per
#   kernel (over q4_gs32_zpf16 storage, the packed rows' stages beside the BF16 tiles: ``bf16_kv_attention_shared_kib``);
# - ``cute_bf16_kv_attn_rev``: sweep the newest keys first;
# - ``cute_bf16_kv_attn_warps``: query positions (warps) per CTA, which sweep the union of their key ranges together;
# - ``cute_bf16_kv_attn_ctas``: the CTAs per SM the launch declares to ptxas (``min_blocks_per_mp``), which caps the
#   registers per thread at the register file over ``ctas * 32 * warps`` threads: 3 CTAs of 4 warps (12 warps per
#   SM) at 168 registers, where the runtime would use more without a cap and hold 8 warps per SM. At most
#   ``MAX_WARPS_PER_SM // warps`` and ``shared_kib // bf16_kv_attention_shared_kib(bn, tail, kv_format)``
#   (``normalize_bf16_kv_attention_config``);
# - ``cute_bf16_kv_attn_tail``: the last position groups of each kv head (the lightest positions, scheduled last) that
#   run as one-position CTAs whose 4 warps split the position's keys and merge their softmax states, so the grid's
#   last wave is made of short CTAs; 0 for none. Only with 4 warps per CTA.
BF16_KV_ATTENTION_CHOICES: dict[str, tuple[object, ...]] = {
    "cute_bf16_kv_attn_bn": (32, 16, 48),
    "cute_bf16_kv_attn_rev": (True, False),
    "cute_bf16_kv_attn_warps": (4, 8),
    "cute_bf16_kv_attn_ctas": (3, 2, 1),
    "cute_bf16_kv_attn_tail": (16, 0, 32, 64),
}
BF16_KV_ATTENTION_CONFIG_KEYS = frozenset(BF16_KV_ATTENTION_CHOICES)
# The warps per SM ``cute_bf16_kv_attn_ctas`` may declare: beyond 12 the register cap (at most 128 per thread at 16
# warps) is below what the runtime's accumulators, query fragments and scores need.
MAX_WARPS_PER_SM = 12
# The default shared memory budget per SM: each CTA takes
# ``bf16_kv_attention_shared_kib(bn, tail, kv_format)`` KiB (two blocks of K and V rows, ``4 * bn * 256`` bytes, or the
# tail-split CTAs' slots; more over packed storage, whose rows are staged beside their BF16 decode), and an SM120 SM
# holds at most 100 KiB of shared memory (99 KiB per block).
MAX_SHARED_KIB_PER_SM = 96
# The shared memory a tail-split CTA takes: each of its 4 warps stages blocks of 16 keys' K and V rows on its own.
TAIL_SHARED_KIB = 32
# The pool's storage format (``Bf16KvAttentionMatch.kv_format``): BF16 rows, or a global layer's packed rows that
# the launch decodes into its BF16 tiles.
KV_FORMAT_BF16 = 0
KV_FORMAT_Q4_GS32_ZPF16 = 1
KV_FORMAT_NVFP4 = 2
# Bytes of one token-head row of q4_gs32_zpf16 storage at head dim 128 (``q4_gs32_zpf16.row_bytes``): 64 code bytes,
# then 4 (scale, offset) pairs.
Q4_ROW_BYTES = 80
# The byte offset of such a row's (scale, offset) pairs (``q4_gs32_zpf16.pairs_offset``): its first scale, then its
# first offset 2 bytes on.
Q4_PAIRS_BYTES = 64
# Bytes of one token-head row of NVFP4 storage at head dim 128 (``nvfp4_pool.row_bytes``): 64 bytes of E2M1 codes,
# then 8 E4M3 scales, one per 16 elements.
NVFP4_ROW_BYTES = 72
# The byte offset of such a row's scales (``nvfp4_pool.scales_offset``).
NVFP4_SCALES_BYTES = 64


def attention_shared_budget_kib(
    capability: tuple[int, int] | None, kv_format: int
) -> int:
    """Reserve 4 KiB per SM for CTA overhead on the supported targets."""
    if capability in SM10X_POOL_CAPABILITIES and kv_format in (
        KV_FORMAT_BF16,
        KV_FORMAT_NVFP4,
    ):
        return 224
    return MAX_SHARED_KIB_PER_SM


def packed_row_bytes(kv_format: int) -> int:
    """Bytes of one token-head row of a packed storage format at head dim 128; 0 for BF16 storage."""
    return {
        KV_FORMAT_BF16: 0,
        KV_FORMAT_Q4_GS32_ZPF16: Q4_ROW_BYTES,
        KV_FORMAT_NVFP4: NVFP4_ROW_BYTES,
    }[int(kv_format)]


def q4_bf16_stages(bn: int) -> int:
    """The BF16 tile stages of a packed pool's CTA (q4_gs32_zpf16 or NVFP4): two (the next block decodes while this
    one computes, one barrier per block) while they fit the 48 KiB of static shared memory with the two stages of
    packed rows, else one (two barriers per block)."""
    return 2 if bn <= 32 else 1


def bf16_kv_attention_shared_kib(
    bn: int, tail: int, kv_format: int = KV_FORMAT_BF16
) -> int:
    """The static shared memory of one CTA, in KiB: two stages of ``bn`` keys' K and V rows, and the tail-split
    CTAs' slots when ``tail`` > 0 (the kernel serves both kinds of CTA).  Over packed storage (``kv_format``
    q4_gs32_zpf16 or NVFP4): two stages of the packed rows and ``q4_bf16_stages(bn)`` stages of their BF16 decode, and
    the tail-split CTAs' slots, each of whose 4 warps stages blocks of 16 keys' packed rows and their decode."""
    row = packed_row_bytes(kv_format)
    if row:
        # rounded up: NVFP4's 72-byte rows give stages of half a KiB
        main = -(-(q4_bf16_stages(bn) * bn * 512 + 2 * bn * 2 * row) // 1024)
        tail_kib = -(-4 * (2 * 16 * 256 + 2 * 16 * row) // 1024)
        return max(main, tail_kib if tail > 0 else 0)
    return max(bn, TAIL_SHARED_KIB if tail > 0 else 0)


def normalize_bf16_kv_attention_config(
    config: dict[str, object],
    *,
    available: bool,
    fix_invalid: bool,
    kv_format: int = KV_FORMAT_BF16,
    capability: tuple[int, int] | None = None,
) -> None:
    """Fill the knobs ``config`` omits with their defaults and check the ones it sets.  A knob that depends on others
    (``cute_bf16_kv_attn_tail``, ``cute_bf16_kv_attn_ctas``) and that ``config`` omits takes the best value the others
    allow, so a config that leaves it out means the same thing however often it is normalized (normalization drops
    the knobs it did not receive); a value ``config`` sets that the others rule out is refused, or fixed under
    ``fix_invalid``.  ``kv_format``: the storage the proved kernel reads; a packed one's CTAs take more shared memory
    (``bf16_kv_attention_shared_kib``)."""
    if not available:
        selected = BF16_KV_ATTENTION_CONFIG_KEYS.intersection(config)
        if selected and not fix_invalid:
            raise InvalidConfig(
                f"{', '.join(sorted(selected))}: the BF16-KV attention knobs need a proved attention kernel"
            )
        for key in selected:
            config.pop(key)
        return
    omitted = BF16_KV_ATTENTION_CONFIG_KEYS.difference(config)
    for key, choices in BF16_KV_ATTENTION_CHOICES.items():
        value = config.setdefault(key, choices[0])
        if not any(type(value) is type(c) and value == c for c in choices):
            if not fix_invalid:
                raise InvalidConfig(f"{key} must be one of {choices}")
            config[key] = choices[0]
    warps = cast("int", config["cute_bf16_kv_attn_warps"])
    bn = cast("int", config["cute_bf16_kv_attn_bn"])
    if warps != 4 and config["cute_bf16_kv_attn_tail"] != 0:
        if not fix_invalid and "cute_bf16_kv_attn_tail" not in omitted:
            raise InvalidConfig(
                f"cute_bf16_kv_attn_tail needs cute_bf16_kv_attn_warps=4, not {warps}"
            )
        config["cute_bf16_kv_attn_tail"] = 0
    tail = cast("int", config["cute_bf16_kv_attn_tail"])
    ctas = cast("int", config["cute_bf16_kv_attn_ctas"])
    shared_kib = attention_shared_budget_kib(capability, kv_format)
    most = min(
        MAX_WARPS_PER_SM // warps,
        shared_kib // bf16_kv_attention_shared_kib(bn, tail, kv_format),
    )
    if ctas > most:
        if not fix_invalid and "cute_bf16_kv_attn_ctas" not in omitted:
            raise InvalidConfig(
                f"cute_bf16_kv_attn_ctas={ctas} with cute_bf16_kv_attn_warps={warps}, cute_bf16_kv_attn_bn={bn} and "
                f"cute_bf16_kv_attn_tail={tail} declares more than {MAX_WARPS_PER_SM} warps or "
                f"{shared_kib} KiB of shared memory per SM"
            )
        config["cute_bf16_kv_attn_ctas"] = max(
            cast("int", choice)
            for choice in BF16_KV_ATTENTION_CHOICES["cute_bf16_kv_attn_ctas"]
            if cast("int", choice) <= most
        )


def bf16_kv_attention_knobs(
    config: Mapping[str, object],
    kv_format: int = KV_FORMAT_BF16,
    capability: tuple[int, int] | None = None,
) -> dict[str, object]:
    """The plan's knobs under ``config``: the values it sets, and those it omits as normalization fills them."""
    knobs = {key: config[key] for key in BF16_KV_ATTENTION_CONFIG_KEYS if key in config}
    normalize_bf16_kv_attention_config(
        knobs,
        available=True,
        fix_invalid=True,
        kv_format=kv_format,
        capability=capability,
    )
    return knobs
