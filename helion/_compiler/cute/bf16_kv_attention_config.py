"""The SM120 BF16-KV attention plan's autotuner knobs (``bf16_kv_attention_sm120``), in a module of their own.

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

# The knobs and their choices, the default first:
# - ``cute_bf16_kv_attn_bn``: keys per block. Each CTA stages two blocks of K and V rows, ``bn`` KiB of static shared
#   memory, so at most 48 keys: the CuTe DSL's CUDA 12 assembler refuses more than 48 KiB of static shared memory per
#   kernel;
# - ``cute_bf16_kv_attn_rev``: sweep the newest keys first;
# - ``cute_bf16_kv_attn_warps``: query positions (warps) per CTA, which sweep the union of their key ranges together;
# - ``cute_bf16_kv_attn_ctas``: the CTAs per SM the launch declares to ptxas (``min_blocks_per_mp``), which caps the
#   registers per thread at the register file over ``ctas * 32 * warps`` threads: 3 CTAs of 4 warps (12 warps per
#   SM) at 168 registers, where the runtime would use more without a cap and hold 8 warps per SM. At most
#   ``MAX_WARPS_PER_SM // warps`` and ``MAX_SHARED_KIB_PER_SM // bn`` (``normalize_bf16_kv_attention_config``).
BF16_KV_ATTENTION_CHOICES: dict[str, tuple[object, ...]] = {
    "cute_bf16_kv_attn_bn": (32, 16, 48),
    "cute_bf16_kv_attn_rev": (True, False),
    "cute_bf16_kv_attn_warps": (4, 8),
    "cute_bf16_kv_attn_ctas": (3, 2, 1),
}
BF16_KV_ATTENTION_CONFIG_KEYS = frozenset(BF16_KV_ATTENTION_CHOICES)
# The warps per SM ``cute_bf16_kv_attn_ctas`` may declare: beyond 12 the register cap (at most 128 per thread at 16
# warps) is below what the runtime's accumulators, query fragments and scores need.
MAX_WARPS_PER_SM = 12
# The shared memory per SM ``cute_bf16_kv_attn_ctas`` may declare: each CTA stages two blocks of K and V rows,
# ``bn`` KiB (``4 * bn * 256`` bytes), and an SM120 SM holds at most 100 KiB of shared memory (99 KiB per block).
MAX_SHARED_KIB_PER_SM = 96


def normalize_bf16_kv_attention_config(
    config: dict[str, object], *, available: bool, fix_invalid: bool
) -> None:
    """Fill the knobs ``config`` omits with their defaults and check the ones it sets.  A knob that depends on others
    (``cute_bf16_kv_attn_ctas``) and that ``config`` omits takes the best value the others allow, so a config that
    leaves it out means the same thing however often it is normalized (normalization drops the knobs it did not
    receive); a value ``config`` sets that the others rule out is refused, or fixed under ``fix_invalid``."""
    if not available:
        selected = BF16_KV_ATTENTION_CONFIG_KEYS.intersection(config)
        if selected and not fix_invalid:
            raise InvalidConfig(
                f"{', '.join(sorted(selected))}: the SM120 BF16-KV attention knobs need a proved attention kernel"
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
    ctas = cast("int", config["cute_bf16_kv_attn_ctas"])
    most = min(MAX_WARPS_PER_SM // warps, MAX_SHARED_KIB_PER_SM // bn)
    if ctas > most:
        if not fix_invalid and "cute_bf16_kv_attn_ctas" not in omitted:
            raise InvalidConfig(
                f"cute_bf16_kv_attn_ctas={ctas} with cute_bf16_kv_attn_warps={warps} and cute_bf16_kv_attn_bn={bn} "
                f"declares more than {MAX_WARPS_PER_SM} warps or {MAX_SHARED_KIB_PER_SM} KiB of shared memory per SM"
            )
        config["cute_bf16_kv_attn_ctas"] = max(
            cast("int", choice)
            for choice in BF16_KV_ATTENTION_CHOICES["cute_bf16_kv_attn_ctas"]
            if cast("int", choice) <= most
        )


def bf16_kv_attention_knobs(config: Mapping[str, object]) -> dict[str, object]:
    """The plan's knobs under ``config``: the values it sets, and those it omits as normalization fills them."""
    knobs = {key: config[key] for key in BF16_KV_ATTENTION_CONFIG_KEYS if key in config}
    normalize_bf16_kv_attention_config(knobs, available=True, fix_invalid=True)
    return knobs
