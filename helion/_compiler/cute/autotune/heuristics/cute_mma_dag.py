"""Admission and seeds of the ``cute_mma_dag`` lowering (the seeds: ``MmaDagSeedPlanner``)."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING
from typing import ClassVar

from ..... import exc
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ....compile_environment import CompileEnvironment
from ...cute_mma_dag import MMA_DAG_KEY
from ...cute_mma_dag import MMA_DAG_OFF
from ...cute_mma_dag import mma_dag_lowers_some_config
from ...cute_mma_dag_seeds import SEED_TCGEN05
from ...cute_mma_dag_seeds import SEED_TILES
from ...cute_mma_dag_seeds import MmaDagSeedPlanner
from ...cute_mma_dag_seeds import streaming_regions
from ...cute_mma_dag_seeds import wide_epilogue_rows
from ...pdl_release import capture_policy_available
from ...phase_load_policies import scatter_load_policies
from ...state import cute_env_state
from ..mma_dag_surface import enable_cute_mma_dag_search
from ..mma_dag_surface import ordinary_smallest_tiles
from ..mma_dag_surface import owner_lowers_nothing
from .cute_launch_bounds import MIN_BLOCKS_KEY

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ....autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ....device_ir import DeviceIR
    from ...cute_mma_dag import CuteMmaDagFacts


def _has_runtime_extent(env: CompileEnvironment) -> bool:
    """Whether the matched program has a root axis of runtime extent
    (``Axis.dynamic``: a dynamic-shape kernel's M)."""
    facts = env.config_spec.cute_mma_dag_facts
    return facts is not None and any(axis.dynamic for axis in facts.axes)


class CuteMmaDagHeuristic(AutotunerHeuristic):
    """Admit and seed the warp-level MMA lowering of serial state recurrences.

    ``register_facts`` runs the config-free matcher (``match_mma_dag``) on
    the device IR; where it matches, the knobs enter the search surface.
    The block-size fragments are left alone (``normalize`` turns tiles the
    mode cannot run into ``InvalidConfig`` / repairs, and the seeds emit
    legal tiles), so admission never changes the search space of the
    ordinary lowering.  The seeds are ``MmaDagSeedPlanner``'s
    (cute_mma_dag_seeds.py): the warp ladder walks the tiles {16, 32, 64,
    128} over the tunable axes, takes the most warps that tile every
    fragment within the register budget (and, ranked first, the most warps
    that feed every fragment operand of the loop from registers when fewer
    warps allow it), ranks by CTA count (>= 128 first), root tile, shared
    memory for two CTAs per SM, loop tile and stages, and emits the top
    eight with their legal stage depths; the tensor-memory seeds and the
    knob twins follow the planner's steps.  Promotion to the autotune-off
    default is limited to the GPU generations the lowering was validated on.
    """

    name = "cute_mma_dag"
    backend = "cute"
    priority = 5
    promote_seed_to_default = True
    PROMOTE_TARGETS = (("cuda", "sm100"), ("cuda", "sm103"))
    # A program of int8 dots otherwise runs the generic lowering (the warp
    # INT8 atom one 16x8x32 instruction per tile step, or the scalar int32
    # sum): its register-MMA seed is the default on the targets with TMA
    # (the seeds' loads) that the lowering was validated on.
    INT8_PROMOTE_TARGETS = (
        ("cuda", "sm90"),
        ("cuda", "sm100"),
        ("cuda", "sm103"),
        ("cuda", "sm120"),
    )
    CACHE_SPECIALIZATION_FACTS = frozenset({"input_tensor_metadata"})
    # A paged-attention kernel's facts also read the SM count
    # (``ConfigSpec.num_sm``): the partitions a persistent launch can run and
    # what follows from them, such as the width of its plan.
    ATTENTION_SPECIALIZATION_FACTS: ClassVar[
        frozenset[CompilerHeuristicSpecializationFact]
    ] = frozenset({"input_tensor_metadata", "config_num_sm"})
    SEED_TILES = SEED_TILES
    SEED_TCGEN05 = SEED_TCGEN05

    @classmethod
    def _facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> CuteMmaDagFacts | None:
        from ...cute_mma_dag import match_mma_dag
        from ...cute_mma_dag import mma_dag_facts

        host_function = device_ir.host_function
        if host_function is None:
            return None
        # The matcher resolves block ids and symbol origins through the
        # compile environment and the host function; the environment is not
        # current when the seeds are regenerated outside a compile.
        with contextlib.ExitStack() as stack:
            if (
                isinstance(env, CompileEnvironment)
                and not CompileEnvironment.has_current()
            ):
                stack.enter_context(env)
            stack.enter_context(host_function)
            graphs = device_ir.graphs
            program = match_mma_dag(graphs)
            phase_index = None
            phase_owned_blocks: frozenset[int] = frozenset()
            if program is None:
                from ...ordered_mma_dag import project_ordered_mma_phase

                phase = project_ordered_mma_phase(device_ir)
                if phase is None:
                    return None
                stage, graphs, phase_index, phase_owned_blocks = phase
                stack.enter_context(stage)
                program = match_mma_dag(graphs)
                if program is None:
                    return None
            # The facts read the bound inputs' alignment (the side tiles of
            # the loops whose cp.async ring stages a tile for them:
            # ``mma_dag_ring_loops``), and seed registration precedes the
            # runtime's storage snapshot: evaluate the registered,
            # metadata-only classifiers here and restore the prior snapshot
            # afterwards (as the tcgen05 facts hook does).  Without a
            # binding (no runtime values) no base is provably aligned and
            # the knob is pinned to the lane loads.
            saved = env.bound_runtime_input_specialization_results
            try:
                if env.runtime_arg_values_by_name:
                    env.snapshot_runtime_input_specialization_results(
                        env.runtime_arg_values_by_name
                    )
                # Schedule facts must see this projection, not a previous
                # registration's phase: paired attention owns a whole root.
                env.config_spec.cute_mma_dag_phase_index = phase_index
                env.config_spec.cute_mma_dag_phase_owned_blocks = phase_owned_blocks
                facts = mma_dag_facts(program)
                env.config_spec.cute_pdl_capture_overlap_available = (
                    len(device_ir.root_ids) == 1
                    and facts.attention is not None
                    and facts.attention.paired_items
                )
                # A bank cycle times the kernel's calls back to back inside
                # one captured graph: the only benchmark that sees a call
                # overlap its predecessor (``pdl_fields``).
                env.config_spec.cute_pdl_capture_overlap_searched = (
                    capture_policy_available(env.config_spec)
                    and env.settings.autotune_benchmark_input_banks > 1
                )
                # The same benchmark resolves the balanced partition's range
                # skew, a few tenths of a percent of a full-attention call.
                env.config_spec.cute_mma_dag_partition_skew_searched = (
                    env.settings.autotune_benchmark_input_banks > 1
                )
                # And only that benchmark shows a boundary prefetch at all:
                # its calls rotate over few inputs, so a call can find the
                # pages an earlier call requested still in L2.
                env.config_spec.cute_mma_dag_boundary_prefetch_searched = (
                    env.settings.autotune_benchmark_input_banks > 1
                )
                if phase_index is not None:
                    from .....language import memory_ops
                    from ....device_ir_analysis import _load_needs_eviction_tunable

                    loads = (
                        node
                        for graph in device_ir.graphs
                        for node in graph.graph.nodes
                        if node.op == "call_function"
                        and node.target is memory_ops.load
                        and _load_needs_eviction_tunable(node)
                    )
                    global_slots = {node: slot for slot, node in enumerate(loads)}
                    # The matcher can merge equivalent loads into one access,
                    # but every original site still occupies a global slot.
                    phase_nodes = {
                        node for graph in graphs for node in graph.graph.nodes
                    }
                    env.config_spec.cute_mma_dag_phase_load_slots = frozenset(
                        slot
                        for node, slot in global_slots.items()
                        if node in phase_nodes
                    )
                    env.config_spec.cute_mma_dag_phase_eviction_map = {
                        access.eviction_slot: global_slots[access.node]
                        for access in program.accesses
                        if access.eviction_slot is not None
                    }
                return facts
            finally:
                env.bound_runtime_input_specialization_results = saved

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        facts = cls._facts(env, device_ir)
        runtime_owner = cute_env_state(env).runtime_owner_only
        if runtime_owner and (
            facts is None
            or not facts.owner_only
            or not any(axis.dynamic for axis in facts.axes)
            or not mma_dag_lowers_some_config(facts)
            or env.config_spec.cute_mma_dag_phase_index is not None
        ):
            # The binding's key was read without the exact input metadata
            # and size residues the ordinary lowering reads, on the word of
            # ``key_runtime_owner_pass``'s trial match, which this match
            # (or the configs the owner lowers of it: its tiles' admission
            # and staging at the bound bases) contradicts: no config may
            # lower the kernel under that key.
            raise exc.InternalError(
                AssertionError(
                    "the trial match of an owner-only MMA dataflow program "
                    "over a runtime extent disagrees with the heuristic's match"
                )
            )
        if facts is None:
            return frozenset()
        enable_cute_mma_dag_search(
            env.config_spec, facts, ordinary_lowering=not runtime_owner
        )
        if facts.attention is not None:
            return cls.ATTENTION_SPECIALIZATION_FACTS
        if _has_runtime_extent(env):
            # Matched at any runtime extent (the matcher reads no size but
            # the extent's hint, which no rendered program reads).
            return frozenset()
        return cls.CACHE_SPECIALIZATION_FACTS

    @classmethod
    def seed_specialization_facts(
        cls, env: CompileEnvironment
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        if _has_runtime_extent(env):
            # A runtime extent (a dynamic-shape kernel's M): the seeds rank
            # tiles at the first binding's size hint, and every config renders
            # the extent as the runtime size, so one binding serves every size
            # (exact input metadata would compile a kernel per size).  The
            # program bakes in only strides every call has (the matcher
            # declines others: ``_Matcher.match``), and the inputs' alignment
            # is keyed apart.
            return cls.CACHE_SPECIALIZATION_FACTS - {"input_tensor_metadata"}
        return cls.CACHE_SPECIALIZATION_FACTS

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return env.config_spec.cute_mma_dag is not None

    @classmethod
    def should_promote(cls, env: CompileEnvironment) -> bool:
        # A kernel another whole-root owner lowers (fused flash or the GDN
        # recurrence's tcgen05 schedule) keeps that owner's default: the dag is
        # one of the search's choices there (its seeds and the
        # ``cute_mma_dag`` knob), not the autotune-off lowering.
        if (
            env.config_spec.cute_gdn_recurrence_stages is not None
            or env.config_spec.cute_flash_search_enabled
        ):
            return False
        facts = env.config_spec.cute_mma_dag_facts
        if facts is not None and owner_lowers_nothing(facts):
            # The seed is the ordinary lowering at the smallest tiles, which
            # the reference config is already (``mma_dag_owner_reference``).
            return False
        if facts is not None and facts.int8_dots:
            from ....autotuner_heuristics.common import matches_hardware

            return matches_hardware(
                env, cls.INT8_PROMOTE_TARGETS
            ) and cls._first_seed_runs(env, facts)
        return super().should_promote(env)

    @classmethod
    def _first_seed_runs(cls, env: CompileEnvironment, facts: CuteMmaDagFacts) -> bool:
        """Whether the seed that would become the default passes
        ``mma_dag_config_reason``: an int8 program whose seeds the mode cannot
        run (a partial K trip no operand pass masks) keeps the generic
        lowering as its default."""
        from ...cute_mma_dag import MMA_DAG_EPILOGUE_ROW
        from ...cute_mma_dag import MMA_DAG_LOOKAHEAD_OFF
        from ...cute_mma_dag import mma_dag_config_reason

        planner = MmaDagSeedPlanner(
            facts, env.config_spec, occupancy_key=MIN_BLOCKS_KEY
        )
        ranked = planner.ranked()
        if not ranked:
            return False
        seed = ranked[0]
        return (
            mma_dag_config_reason(
                facts,
                seed.sizes,
                seed.warps,
                seed.stages,
                seed.mode,
                derived=seed.derived,
                epilogue=(
                    seed.epilogue if seed.epilogue is not None else MMA_DAG_EPILOGUE_ROW
                ),
                lookahead=(
                    seed.lookahead
                    if seed.lookahead is not None
                    else MMA_DAG_LOOKAHEAD_OFF
                ),
                aux=seed.aux,
                persistent=bool(seed.persistent),
                pass_warps=seed.pass_warps,
            )
            is None
        )

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        spec = env.config_spec
        facts = spec.cute_mma_dag_facts
        if facts is None or spec.cute_mma_dag is None:
            return None
        if owner_lowers_nothing(facts):
            # No seed of the owner's modes runs (``owner_lowers_nothing``):
            # the ordinary lowering at the smallest tiles, the reference.
            return [
                Config.from_dict(
                    {
                        "block_sizes": ordinary_smallest_tiles(spec),
                        MMA_DAG_KEY: MMA_DAG_OFF,
                    }
                )
            ]
        planner = MmaDagSeedPlanner(facts, spec, occupancy_key=MIN_BLOCKS_KEY)
        ranked = planner.ranked()
        if spec.cute_mma_dag_phase_index is not None:
            # Global persistence and clustered launches need a separate
            # per-phase projection before they can participate in a bundle.
            ranked = [
                seed
                for seed in ranked
                if not seed.persistent and facts.cluster_of(seed.sizes) == 1
            ]
        configs = planner.configs(ranked)
        if spec.cute_mma_dag_phase_index is not None:
            for config in configs:
                policies = config.config.get("load_eviction_policies")
                if isinstance(policies, list):
                    config.config["load_eviction_policies"] = scatter_load_policies(
                        policies,
                        spec.cute_mma_dag_phase_eviction_map,
                        [""] * len(policies),
                    )
        return configs or None

    @classmethod
    def wide_epilogue_rows(
        cls, facts: CuteMmaDagFacts, sizes: Mapping[int, object]
    ) -> bool:
        return wide_epilogue_rows(facts, sizes)

    @classmethod
    def streaming_regions(cls, facts: CuteMmaDagFacts) -> bool:
        return streaming_regions(facts)

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None
