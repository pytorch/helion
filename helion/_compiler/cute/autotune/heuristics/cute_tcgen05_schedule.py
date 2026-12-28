"""Register the proved dense tcgen05 schedule families and their seeds.

One native-GEMM analysis feeds full-tile persistent and paired schedules,
the N-edge 2x2 cluster, aligned-N physical tiles and one-CTA FP8 pipelines.
Registration is independent of seed preferences.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ....autotuner_heuristics.registry import AutotunerHeuristic
from ...tcgen05_config import facts
from ...tcgen05_config import seeds
from ...tcgen05_config import surface

if TYPE_CHECKING:
    from .....runtime.config import Config
    from ....autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


class CuteTcgen05ScheduleHeuristic(AutotunerHeuristic):
    name = "cute_tcgen05_dense_schedules"
    backend = "cute"
    priority = 22

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        from ...dense_gemm import prove_dense_gemm_facts
        from ...one_cta_pipeline import prove_one_cta_pipeline_facts
        from ...tcgen05_schedule_facts import analyze_native_gemm
        from ...tcgen05_schedule_facts import prove_full_tile_schedule_facts

        state = env.config_spec._cute_tcgen05_config
        # The preceding TMA registrar owns alignment/metadata specialization.
        # These proofs read only its result and compile-time shape/graph facts.
        gemm = analyze_native_gemm(env, device_ir)
        if state.has_col_reduction_sink:
            state.dense_gemm_facts = prove_dense_gemm_facts(gemm)
            return frozenset()
        schedule_facts = prove_full_tile_schedule_facts(gemm)
        if schedule_facts is not None:
            facts.register_full_tile_schedule_facts(state, schedule_facts)
            facts.register_n_edge_cluster_schedule_facts(state, schedule_facts)
        state.dense_gemm_facts = prove_dense_gemm_facts(gemm)
        facts.register_swapped_dense_gemm_facts(state, gemm, device_ir.graphs)
        surface.widen_swapped_m_pair_n_search(state)
        surface.widen_swapped_n_pair_m_search(state)
        surface.restore_broadcast_edge_pair(state)
        surface.widen_paired_pipeline_k_search(state, env)
        one_cta = prove_one_cta_pipeline_facts(env, gemm)
        if state.one_cta_pipeline_facts is not None:
            assert state.one_cta_pipeline_facts == one_cta
        state.one_cta_pipeline_facts = one_cta
        surface.widen_one_cta_pipeline_k_search(state, env)
        return frozenset()

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        state = env.config_spec._cute_tcgen05_config
        return (
            state.full_tile_schedule_facts is not None
            or state.n_edge_cluster_schedule_facts is not None
            or state.dense_gemm_facts is not None
            or state.one_cta_pipeline_facts is not None
            or state.prologue_active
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
    ) -> list[Config] | None:
        state = env.config_spec._cute_tcgen05_config
        if state.prologue_active:
            pro_seeds = seeds.prologue_seed_configs(state)
            if pro_seeds:
                return seeds.size_row_stats_seeds(state, pro_seeds)
        return seeds.size_row_stats_seeds(
            state,
            [
                *seeds.full_tile_schedule_seed_configs(state),
                *seeds.n_edge_cluster_schedule_seed_configs(state),
                *seeds.dense_aligned_n_seed_configs(state),
                *seeds.dense_aligned_n_search_seed_configs(state),
                *seeds.swapped_dense_aligned_n_seed_configs(state),
                *seeds.one_cta_aligned_n_seed_configs(state),
                *seeds.one_cta_pipeline_seed_configs(state),
            ],
        )
