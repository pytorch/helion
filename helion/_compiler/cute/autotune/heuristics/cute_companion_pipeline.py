"""Offer and seed ``cross_loop_pipeline="companion"`` (``companion_pipeline.py``)."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING
from typing import cast

from ..... import exc
from .....autotuner.config_fragment import EnumFragment
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ...companion_config import CHUNK_DEFAULT
from ...companion_config import CHUNK_KEY
from ...companion_config import CONFIGS_KEY
from ...companion_config import PIPELINE
from ...companion_config import PIPELINE_KEY
from ...companion_config import WARPS_DEFAULT
from ...companion_config import WARPS_KEY
from ...companion_config import companion_offered
from ...companion_config import companion_state_of
from ...companion_config import seed_root_configs

if TYPE_CHECKING:
    from .....runtime.config import Config
    from ....autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


def _asked_for(env: CompileEnvironment) -> bool:
    """Whether the kernel's settings name the pipeline
    (``autotune_config_overrides``)."""
    overrides = env.settings.autotune_config_overrides
    return isinstance(overrides, dict) and overrides.get(PIPELINE_KEY) == PIPELINE


class CuteCompanionPipelineHeuristic(AutotunerHeuristic):
    """Row-mover loops ahead of a grouped tcgen05 worklist loop, or a batched
    MXFP8 contraction, that reads the rows of one: offer the one-launch
    pipeline and seed it from the roots' own seeds."""

    name = "cute_companion_pipeline"
    backend = "cute"
    priority = 113

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        # The pipeline modules read the compiler's typed AST: resolve them
        # here.
        from ... import companion_block_scaled as block_scaled
        from ...block_scaled_dot import batched_dot_row_operand
        from ...block_scaled_dot import batched_dot_shape
        from ...block_scaled_dot import row_operand_base_is_aligned
        from ...companion_codegen import worklist_refusal
        from ...companion_pipeline import CompanionState
        from ...companion_pipeline import analyze_companion_roots
        from ...companion_pipeline import bind_companion_roots
        from ...companion_pipeline import entered

        spec = env.config_spec
        host = device_ir.host_function
        facts = None
        # The key is the generic one: where it is unavailable (a target
        # without the cross-loop pipelines), so is this choice.
        if host is not None and spec.supports_config_key(PIPELINE_KEY):
            with entered(env), host:
                facts = analyze_companion_roots(env, host)
        if facts is None:
            spec.cute_companion_pipeline = None
            return frozenset()
        state = companion_state_of(spec)
        if state is None or state.facts != facts:
            state = CompanionState(facts)
            assert host is not None
            try:
                with entered(env):
                    roots = bind_companion_roots(env, host, facts)
            except exc.Base as error:
                # A root that does not compile on its own: no pipeline.
                state.declined = f"{type(error).__name__}: {error}"
            else:
                worklist = roots.consumer.config_spec._cute_tcgen05_config
                if (
                    worklist.grouped_device_worklist_supported
                    and worklist.grouped_device_worklist_tma_provable
                ):
                    state.declined = worklist_refusal(facts)
                elif worklist.batched_mxfp8_available:
                    # The native batched MXFP8 contraction: its template takes
                    # the pipeline, on the knobs it leaves
                    # (``companion_block_scaled.py``).  What the consumer's
                    # binding shows without a config is checked here: a
                    # kernel refused for it gets no choice and no seeds.
                    consumer = roots.consumer
                    assert consumer.host_function is not None
                    shape = batched_dot_shape(
                        consumer.env,
                        consumer.host_function.device_ir,
                        allow_static=True,
                    )
                    state.declined = block_scaled.block_scaled_refusal(
                        facts,
                        k_prefix=worklist.batched_mxfp8_k_block != 0,
                        row_base=worklist.batched_mxfp8_flat_store,
                        shape=None if shape is None else (shape[0], shape[1], shape[3]),
                        operand=batched_dot_row_operand(consumer.host_function),
                    )
                    if state.declined is None and shape is None:
                        state.declined = block_scaled.UNRESOLVED_SHAPE
                    if state.declined is None and not row_operand_base_is_aligned(
                        env, host, batched_dot_row_operand(consumer.host_function)
                    ):
                        state.declined = block_scaled.UNALIGNED_ROWS
                    state.warps_max = block_scaled.WARPS_MAX
                else:
                    state.declined = (
                        "the consumer is neither a grouped tcgen05 worklist nor a "
                        "batched MXFP8 contraction"
                    )
                if state.declined is None:
                    state.roots = roots
            spec.cute_companion_pipeline = state
        # Where a producer reads at addresses it loads and another root
        # stores into the caller's tensors, nothing but the launch's
        # comparison of those addresses with the stored tensors keeps the
        # two apart (``companion_device.py``, Alias guard), and it compares
        # virtual addresses: one buffer the caller mapped at two of them
        # compares apart.  Every launch with the guard, that of two roots'
        # windows of one tensor too, waits for all of its blocks before a
        # root stores, so two of them at once on a device may wait for each
        # other.  The barrier form is right for such calls too, so a search
        # keeps it unless the kernel's settings name the pipeline; a config
        # that names it is taken as given.
        # Nor does a search for the original AOT bundle take it: that
        # bundle's standalone module asks no call which of its tensors
        # share memory, and the join is refused there
        # (``generate_companion_pipeline``).
        guarded = bool(facts.addresses or facts.windows)
        state.unsearched = spec.unversioned_aot_bundle or (
            guarded and not _asked_for(env)
        )
        if state.roots is not None:
            fragment = spec.cross_loop_pipeline
            choices, searched = cast(
                "tuple[tuple[str, ...], tuple[str, ...]]",
                (("barrier",), ("barrier",))
                if fragment is None
                else (fragment.choices, fragment._active_choices()),
            )
            if PIPELINE not in choices:
                spec.enable_cross_loop_pipeline(choices=(*choices, PIPELINE))
                if state.unsearched or not seed_root_configs(state):
                    # Without a seed the roots' default configs are not
                    # known to join, and a launch under an alias guard is
                    # the caller's to ask for: valid in an explicit config,
                    # and out of the search.
                    spec.cross_loop_pipeline = EnumFragment(
                        (*choices, PIPELINE), search_choices=searched
                    )
                elif searched != choices:
                    spec.cross_loop_pipeline = EnumFragment(
                        (*choices, PIPELINE), search_choices=(*searched, PIPELINE)
                    )
        return frozenset()

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return companion_offered(env.config_spec)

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
        spec = env.config_spec
        state = companion_state_of(spec)
        if state is None or state.unsearched:
            return []
        return [
            spec.normalized_config(
                {
                    PIPELINE_KEY: PIPELINE,
                    WARPS_KEY: min(WARPS_DEFAULT, state.warps_max),
                    CHUNK_KEY: CHUNK_DEFAULT,
                    CONFIGS_KEY: copy.deepcopy(seed),
                }
            )
            for seed in seed_root_configs(state)
        ]
