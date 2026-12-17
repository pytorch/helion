"""The SM120 NVFP4-KV attention plan's autotuner knobs (``nvfp4_attention_sm120``), in a module of their own.

The planner, the autotuner surface (``autotune.config_keys``, ``autotune.search_surface``), the host wrapper and the
runtime read this one table, and this module imports nothing of the compiler, so none of them imports the planner
for it.
"""

from __future__ import annotations

from ...exc import InvalidConfig

# The knobs and their choices, the default first (the config a cold full autotune picked on an RTX 5090).
NVFP4_ATTENTION_CHOICES: dict[str, tuple[object, ...]] = {
    "cute_nvfp4_attn_bn": (64, 48, 32, 16),
    "cute_nvfp4_attn_rev": (True, False),
    "cute_nvfp4_attn_warps": (4, 8),
}
NVFP4_ATTENTION_CONFIG_KEYS = frozenset(NVFP4_ATTENTION_CHOICES)


def normalize_nvfp4_attention_config(
    config: dict[str, object], *, available: bool, fix_invalid: bool
) -> None:
    if not available:
        selected = NVFP4_ATTENTION_CONFIG_KEYS.intersection(config)
        if selected and not fix_invalid:
            raise InvalidConfig(
                f"{', '.join(sorted(selected))}: the SM120 NVFP4-KV attention knobs need a proved attention kernel"
            )
        for key in selected:
            config.pop(key)
        return
    for key, choices in NVFP4_ATTENTION_CHOICES.items():
        value = config.setdefault(key, choices[0])
        if not any(type(value) is type(c) and value == c for c in choices):
            if not fix_invalid:
                raise InvalidConfig(f"{key} must be one of {choices}")
            config[key] = choices[0]
