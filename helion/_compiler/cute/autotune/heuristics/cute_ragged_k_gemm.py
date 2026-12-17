"""Offer the in-place tensor-core lowering of a per-group row contraction."""

from __future__ import annotations

from copy import deepcopy
import math
from typing import TYPE_CHECKING

from .....autotuner.compiler_coverage import CompilerCoverageGroup
from .....autotuner.compiler_coverage import CoverageWitness
from .....exc import InvalidConfig
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ... import target_facts
from ...ragged_k_gemm_config import RAGGED_K_KEY
from ...ragged_k_gemm_config import RAGGED_K_SM100_MODE_KEY
from ...ragged_k_gemm_config import RAGGED_K_SM100_RASTER_M_KEY
from ...ragged_k_gemm_config import RAGGED_K_SM100_SCHEDULER_KEY
from ...ragged_k_gemm_config import RAGGED_K_SM100_SWIZZLE_KEY
from ...ragged_k_gemm_config import RAGGED_K_SM100_TILE_KEY
from ...ragged_k_gemm_config import RAGGED_K_SM100_TILE_SHAPES
from ...ragged_k_gemm_config import STAGES_DEFAULT
from ...ragged_k_gemm_config import STAGES_KEY
from ...ragged_k_gemm_config import STAGES_SHORT
from ...ragged_k_gemm_config import STORE_ROWS_CHOICES
from ...ragged_k_gemm_config import STORE_ROWS_KEY
from ...ragged_k_gemm_config import STORE_STAGES_CHOICES
from ...ragged_k_gemm_config import STORE_STAGES_KEY
from ...ragged_k_gemm_config import ragged_k_facts_of
from ...ragged_k_gemm_config import ragged_k_sm100_facts_of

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
    if facts is None:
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


def _sm100_seeds(env: CompileEnvironment) -> list[Config]:
    """Compact general seed set for the SM100 persistent CLC / K-gather lowering.

    Chooses tiles and L2 swizzle/raster orientation purely from ``(m, n)`` tile
    counts: sweeping along the larger output dimension keeps the smaller
    operand resident in L2 across consecutive tiles, while ``swizzle=1`` avoids
    swizzle overhead when per-group K is short."""
    spec = env.config_spec
    facts = ragged_k_sm100_facts_of(spec)
    if facts is None:
        return []
    base = spec._base_default_config().config
    tiles: list[str] = []
    if facts.m <= 128 and facts.n <= 128:
        tiles.append("128x128")
    if facts.m <= 128 and facts.n > 128:
        tiles.append("128x256")
    tiles.append("256x256")
    if facts.n > 256:
        tiles.append("256x512")
    active_modes = tuple(mode for mode in facts.modes if mode != "off")
    seen: set[tuple[str, str, str, int, bool]] = set()
    seeds: list[Config] = []

    def add(mode: str, tile: str, scheduler: str, swizzle: int, raster_m: bool) -> None:
        key = (mode, tile, scheduler, swizzle, raster_m)
        if key in seen:
            return
        seen.add(key)
        seeds.append(
            Config.from_dict(
                base
                | {
                    "cute_collective_mma": False,
                    RAGGED_K_SM100_MODE_KEY: mode,
                    RAGGED_K_SM100_TILE_KEY: tile,
                    RAGGED_K_SM100_SCHEDULER_KEY: scheduler,
                    RAGGED_K_SM100_SWIZZLE_KEY: swizzle,
                    RAGGED_K_SM100_RASTER_M_KEY: raster_m,
                }
            )
        )

    for tile in tiles:
        bm, bn = RAGGED_K_SM100_TILE_SHAPES[tile]
        m_clusters = math.ceil(facts.m / bm)
        n_tiles = math.ceil(facts.n / bn)
        # Sweep along the larger dimension so the smaller operand stays in L2;
        # also offer the opposite direction when it unlocks a wider L2 swizzle.
        raster_m = m_clusters >= n_tiles
        swz_primary = max(
            s for s in (8, 4, 2, 1) if (n_tiles if raster_m else m_clusters) % s == 0
        )
        swz_alt = max(
            s for s in (8, 4, 2, 1) if (m_clusters if raster_m else n_tiles) % s == 0
        )
        for mode in active_modes:
            add(mode, tile, "clc", swz_primary, raster_m)
            if swz_alt > swz_primary:
                add(mode, tile, "clc", swz_alt, not raster_m)
            if swz_primary > 1 or swz_alt > 1:
                add(mode, tile, "clc", 1, True)
    return seeds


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
        from ...ragged_k_gemm import ragged_k_sm100_facts
        from ...ragged_k_gemm import sm100_fetch_window_refusal
        from ...ragged_k_gemm import tma_alignment_refusal

        facts = sm100_facts = refusal = sm100_refusal = None
        host = device_ir.host_function
        if host is not None:
            with host:
                proof = prove_ragged_k_gemm(env, device_ir)
            if isinstance(proof, RaggedKRefusal):
                refusal = proof.reason
                sm100_refusal = proof.reason
            elif proof is not None:
                # No config of the lowering renders for tensors off the
                # TensorMap's boundaries: such a binding gets no seed and no
                # search field, and a config that asks is told why.
                refusal = tma_alignment_refusal(env, host, proof)
                sm100_refusal = refusal
                if refusal is None:
                    facts = ragged_k_facts(
                        proof,
                        env,
                        capacity_bytes=target_facts.per_cta_smem_capacity_bytes(
                            env.device
                        ),
                    )
                    sm100_refusal = sm100_fetch_window_refusal(proof)
                    if sm100_refusal is None:
                        sm100_facts = ragged_k_sm100_facts(proof)
        env.config_spec.cute_ragged_k_gemm_facts = facts
        env.config_spec.cute_ragged_k_sm100_facts = sm100_facts
        env.config_spec.cute_ragged_k_gemm_refusal = refusal
        env.config_spec.cute_ragged_k_sm100_refusal = sm100_refusal
        return frozenset()

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return (
            ragged_k_facts_of(env.config_spec) is not None
            or ragged_k_sm100_facts_of(env.config_spec) is not None
        )

    @classmethod
    def should_promote(cls, env: CompileEnvironment) -> bool:
        """Promote seed 0 as default on SM100-only ragged-K binds so non-tuned
        runs and autotuner config 0 avoid the scalar fallback."""
        return (
            ragged_k_sm100_facts_of(env.config_spec) is not None
            and ragged_k_facts_of(env.config_spec) is None
        )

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
        legacy = [
            Config.from_dict(carrier.config | {RAGGED_K_KEY: True})
            for carrier in _carriers(env)
        ]
        if legacy:
            return legacy
        return _sm100_seeds(env)


def register_ragged_k_coverage(env: CompileEnvironment, device_ir: DeviceIR) -> None:
    """Put the legacy ragged-K lowering in every initial population: a random
    population samples the knob on a tile the lowering does not have, which
    normalization folds back onto the ordinary lowering.

    SM100-only binds (where legacy ``ragged_k_facts`` is absent) lock
    ``RAGGED_K_SM100_MODE_KEY`` ``search_choices`` to active modes and promote
    seed 0, so they intentionally omit a coverage group that requires ``"off"``
    in the sampling domain."""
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
