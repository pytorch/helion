from __future__ import annotations

from typing import TYPE_CHECKING

from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic

if TYPE_CHECKING:
    from ....autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR

# (cute_nvfp4_attn_bn, cute_nvfp4_attn_rev, cute_nvfp4_attn_warps): the config a cold full autotune of the SM120
# NVFP4-KV attention picked on an RTX 5090 for an LLM's prefill (Lq 4096, 32 q / 2 kv heads, sliding and global
# layers): BN 64, newest keys first, 4 warps, also the knobs' defaults.  No alternates: on an RTX 5080 it was the
# fastest, or within 1%, of it and BN 16 / 48 newest-first and BN 16 forward at seven prefill and chunked-prefill
# shapes (Lq 64 to 4096).
NVFP4_ATTENTION_SEEDS = ((64, True, 4),)


class CuteNvfp4AttentionHeuristic(AutotunerHeuristic):
    """Seed the whole-root SM120 NVFP4-KV attention plan (``nvfp4_attention_sm120``) knobs."""

    name = "cute_nvfp4_attention_sm120"
    backend = "cute"
    priority = 111
    CACHE_SPECIALIZATION_FACTS = frozenset({"input_tensor_metadata"})

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        return (
            cls.CACHE_SPECIALIZATION_FACTS
            if env.config_spec.cute_nvfp4_attention_available
            else frozenset()
        )

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return env.config_spec.cute_nvfp4_attention_available

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        if not cls.is_eligible(env, device_ir):
            return []
        base = env.config_spec._base_default_config().config
        return [
            Config.from_dict(
                base
                | {
                    "cute_nvfp4_attn_bn": bn,
                    "cute_nvfp4_attn_rev": rev,
                    "cute_nvfp4_attn_warps": warps,
                }
            )
            for bn, rev, warps in NVFP4_ATTENTION_SEEDS
        ]
