"""Offer the in-place tensor-core lowering of a per-group row contraction."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING

from .....autotuner.compiler_coverage import CompilerCoverageGroup
from .....autotuner.compiler_coverage import CoverageWitness
from .....exc import InvalidConfig
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ... import target_facts
from ...ragged_k_gemm_config import RAGGED_K_KEY
from ...ragged_k_gemm_config import STAGES_DEFAULT
from ...ragged_k_gemm_config import STAGES_KEY
from ...ragged_k_gemm_config import STAGES_SHORT
from ...ragged_k_gemm_config import STORE_ROWS_CHOICES
from ...ragged_k_gemm_config import STORE_ROWS_KEY
from ...ragged_k_gemm_config import STORE_STAGES_CHOICES
from ...ragged_k_gemm_config import STORE_STAGES_KEY
from ...ragged_k_gemm_config import ragged_k_facts_of

if TYPE_CHECKING:
    from ....autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


def _carriers(env: CompileEnvironment) -> list[Config]:
    """The lowering's configs with the knob left off: every tile at its
    deepest operand pipeline (the operands of a tile arrive together), then
    at the default depth; then every other epilogue of the tile (larger
    stored boxes, a deeper store ring) at the default depth it leaves; then,
    where the row matrices hold at most one K tile of rows a group
    (``short_tiles``), the largest epilogue at ``STAGES_SHORT``.  The
    reduction of an average group's tile is then one or two stage loads, so
    the launch spends most of its time storing and a deeper operand ring is
    mostly idle.  That is an average: a routing with its rows in few groups
    fills more stages, and the deeper seeds above are in the search for it."""
    spec = env.config_spec
    facts = ragged_k_facts_of(spec)
    if facts is None or not facts.offered:
        return []
    base = spec._base_default_config()

    def carrier(
        tile: tuple[int, int, int], stages: int, epilogue: tuple[int, int]
    ) -> Config:
        block_sizes = [item._fragment(spec).default() for item in spec.block_sizes]
        for index, size in zip(facts.block_indices, tile, strict=True):
            block_sizes[index] = size
        return Config.from_dict(
            base.config
            | {
                "block_sizes": block_sizes,
                STAGES_KEY: stages,
                STORE_ROWS_KEY: epilogue[0],
                STORE_STAGES_KEY: epilogue[1],
                "cute_collective_mma": False,
            }
        )

    default = (STORE_ROWS_CHOICES[0], STORE_STAGES_CHOICES[0])
    result = [
        carrier(tile, stages, default)
        for tile, limit in facts.stage_limits
        for stages in dict.fromkeys((limit, min(STAGES_DEFAULT, limit)))
    ]
    result.extend(
        carrier(tile, min(STAGES_DEFAULT, limit), epilogue)
        for tile, epilogue, limit in facts.epilogue_limits
    )
    largest = (STORE_ROWS_CHOICES[-1], STORE_STAGES_CHOICES[-1])
    result.extend(
        carrier(tile, STAGES_SHORT, epilogue)
        for tile, epilogue, limit in facts.epilogue_limits
        if epilogue == largest
        and tile in facts.short_tiles
        and min(STAGES_DEFAULT, limit) > STAGES_SHORT
    )
    return result


class CuteRaggedKGemmHeuristic(AutotunerHeuristic):
    """``out[g] = lhs[rows_g].T @ rhs[rows_g]`` (``ragged_k_gemm.py``): seed
    the persistent two-CTA grouped GEMM that reads both operands in place."""

    name = "cute_ragged_k_gemm"
    backend = "cute"
    priority = 112

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        from ...ragged_k_gemm import RaggedKRefusal
        from ...ragged_k_gemm import prove_ragged_k_gemm
        from ...ragged_k_gemm import ragged_k_facts
        from ...ragged_k_gemm import tma_alignment_refusal
        from ...ragged_k_gemm import window_can_cut_a_row

        facts = refusal = None
        host = device_ir.host_function
        if host is not None:
            with host:
                proof = prove_ragged_k_gemm(env, device_ir)
            if isinstance(proof, RaggedKRefusal):
                refusal = proof.reason
            elif proof is not None:
                # No config of the lowering renders for tensors off the
                # TensorMap's boundaries: such a binding gets no seed and no
                # search field, and a config that asks is told why.
                refusal = tma_alignment_refusal(env, host, proof)
                if refusal is None:
                    facts = ragged_k_facts(
                        proof,
                        env,
                        capacity_bytes=target_facts.per_cta_smem_capacity_bytes(
                            env.device
                        ),
                    )
                    if facts is not None and window_can_cut_a_row(proof):
                        # A flat buffer whose rows a position can cut: the
                        # lowering reads a cut row as zeros, so it is the
                        # caller's to ask for and not the search's to pick.
                        facts = replace(facts, offered=False)
        env.config_spec.cute_ragged_k_gemm_facts = facts
        env.config_spec.cute_ragged_k_gemm_refusal = refusal
        return frozenset()

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        facts = ragged_k_facts_of(env.config_spec)
        return facts is not None and facts.offered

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
        return [
            Config.from_dict(carrier.config | {RAGGED_K_KEY: True})
            for carrier in _carriers(env)
        ]


def register_ragged_k_coverage(env: CompileEnvironment, device_ir: DeviceIR) -> None:
    """Put the lowering in every initial population: a random population
    samples the knob on a tile the lowering does not have, which
    normalization folds back onto the ordinary lowering."""
    spec = env.config_spec
    carriers = _carriers(env)[:1]
    if not carriers:
        return
    generation = spec.create_config_generation()
    try:
        for carrier in carriers:
            requested = Config.from_dict(
                deepcopy(carrier.config) | {RAGGED_K_KEY: True}
            )
            _, effective = generation.strict_config_pair(requested)
            if effective.config.get(RAGGED_K_KEY) is not True:
                return
    except InvalidConfig:
        return
    spec.register_compiler_coverage_group(
        CompilerCoverageGroup(
            mechanism="cute.ragged_k_gemm",
            version=1,
            key=RAGGED_K_KEY,
            domain=(False, True),
            legacy=False,
            witnesses=tuple(CoverageWitness(carrier, True) for carrier in carriers),
        )
    )
