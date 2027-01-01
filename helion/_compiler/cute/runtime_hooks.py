"""Host-side runtime hooks of the CuTe backend (host launcher / planner glue).

``CuteBackend`` forwards the runtime hooks of :class:`helion._compiler.backend.Backend`
here, so :mod:`helion.runtime.kernel` stays backend-neutral:

* :func:`plan_bound_kernel` (``Backend.on_bind``): bind-time planning of the
  structural passes that rewrite a kernel into several CuTe launches
  (materialized operands, region fission).
* :func:`record_host_structural_facts` (``Backend.host_structural_facts``): the
  tcgen05 auxiliary-tensor proofs the compiler seeds and the search surface
  read off the traced host function.
* :func:`begin_codegen` / :func:`finish_codegen` / :func:`register_compiled`
  (``Backend.before_codegen`` / ``after_codegen`` / ``after_compile``): the
  input-value specializations generated code depends on -- the M/N tails of a
  grouped static-persistent GEMM layout and the power-of-2 bucket of every
  hint-sized dynamic reduction extent.
* :func:`decorator_settings`, :func:`structural_policy_type`: the repro
  decorator parts and the structural policy class.

Tests patch ``host_function_matmul_has_non_tcgen05_operand`` on this module and the
grouped static-tail key helpers on :mod:`.grouped_static_tail`; every use below
resolves them through their module at call time.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING
from typing import Any
from typing import Hashable
from typing import NamedTuple
from typing import cast

import sympy
from torch._dynamo.source import TensorProperty
from torch._dynamo.source import TensorPropertySource

from ..._utils import next_power_of_2
from ...autotuner.benchmark_provider import _SEARCHING_CANDIDATES
from ...autotuner.benchmark_provider import _MultiShapeAutotuneArgs
from ...language.atomic_ops import ATOMIC_OPS
from ...runtime.cute.structural_policy import CuteStructuralPolicy
from ...runtime.kernel import PreparedMetadataSpecializationExtractor
from ...runtime.kernel import evaluate_sympy_expr
from ...runtime.kernel import maybe_skip_dtype_check_in_meta_registrations
from ...runtime.kernel import tensor_property_value
from ..compile_environment import CompileEnvironment
from ..compile_environment import shape_env_var_hints
from ..inductor_lowering_extra import patch_inductor_lowerings
from . import grouped_static_tail
from .aux_tensor import _tcgen05_aux_detector_mma_nodes
from .aux_tensor import host_function_has_tcgen05_aux_kernel_pattern
from .aux_tensor import host_function_has_tcgen05_col_reduction_sink
from .aux_tensor import host_function_has_tcgen05_exact_shape_aux_kernel_pattern
from .aux_tensor import host_function_has_tcgen05_non_broadcast_aux_load
from .aux_tensor import host_function_matmul_has_non_tcgen05_operand
from .aux_tensor import host_function_tcgen05_aux_loads_on_every_store
from .aux_tensor import host_function_tcgen05_col_reduction_sink_count
from .aux_tensor import host_function_tcgen05_rowvec_aux_facts
from .block_scaled_config import batched_projection_shape
from .block_scaled_config import possible_row_placement
from .block_scaled_dot import batched_dot_shape
from .split_k_exchange import host_function_has_plain_store_body
from .state import cute_env_state
from .tcgen05.row_scatter import tcgen05_row_scatter_owned_atomics
from .tcgen05_config import facts as tcgen05_facts

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from ...autotuner.config_spec import ConfigSpec
    from ...runtime.config import Config
    from ...runtime.kernel import BoundKernel
    from ...runtime.settings import Settings
    from ..host_function import HostFunction


def plan_bound_kernel(
    bound: BoundKernel[Any], args: tuple[object, ...], *, rewrite_ast: bool
) -> None:
    """Plan the operand-materialization / region-fission rewrite of a bind."""
    settings = bound.settings
    if rewrite_ast and (
        settings.cute_region_fission or settings.cute_materialize_transformed_operands
    ):
        from .dependent_sweep_fission import plan_dependent_sweep_fission
        from .materialize_operand import plan_operand_materialization
        from .materialized_fission import plan_materialized_fission
        from .row_stats_fission import plan_row_stats_fission

        env = bound.env
        env_state = cute_env_state(env)
        with (
            maybe_skip_dtype_check_in_meta_registrations(),
            patch_inductor_lowerings(),
        ):
            if settings.cute_materialize_transformed_operands:
                env_state.fission_plan = plan_operand_materialization(
                    bound.kernel, args, env
                )
            if settings.cute_region_fission and env_state.fission_plan is None:
                env_state.fission_plan = plan_materialized_fission(
                    bound.kernel, args, env
                )
            if env_state.fission_plan is None:
                env_state.fission_plan = plan_row_stats_fission(bound.kernel, args, env)
            if env_state.fission_plan is None:
                env_state.dependent_sweep_fission = plan_dependent_sweep_fission(
                    bound.kernel, args, env
                )


def record_host_structural_facts(
    host_function: HostFunction, config_spec: ConfigSpec
) -> None:
    """Record the tcgen05 auxiliary-tensor proofs of the traced host function.

    Detect kernels whose tcgen05 matmul is followed by an aux-fused store
    (``out[tile] = (acc + residual[tile]).to(...)`` and variants -- see
    ``host_function_has_tcgen05_aux_kernel_pattern`` for the accepted
    shapes). When detected, the autotune surface widens to admit
    ``tcgen05_strategy=ROLE_LOCAL_WITH_SCHEDULER`` +
    ``tcgen05_warp_spec_c_input_warps=1`` so the productive C-input warp lift
    is reachable from the normal autotune path. For pure-matmul kernels the
    detector returns False and the autotune surface keeps the narrow
    ``MONOLITHIC + c_input_warps=0`` shape so autotune cannot sample the
    strictly-worse inert C-input warp configuration.  The exact-shape detector
    is narrower: it gates the ``tcgen05_aux_load_mode=tma`` seed/search axis.
    The compiler seeds read these facts (the FFI direct-entry gate consults the
    non-tcgen05 operand flag, the cluster_m=2 seeds and the search projection
    the aux facts), so they are recorded before ``compiler_seed_configs``
    runs; they depend only on the traced host function, not on the runtime
    arguments.

    A batched block-scaled root with two routed destinations also records
    whether its stores are proved row placements (``cute_scaled_owned_rows``)
    and the extents the binding proves for them: config normalization
    repairs a sampled native schedule to one the placement supports (two CTAs
    only where the extents hold whole pairs of the tile it asks for), and
    the seeds add the wide cooperative tile. The extents are the binding's
    under the key of its exact input metadata, as the planner reads them:
    the literal ones of a static-shape program, and the keyed sizes of a
    binding with dynamic shapes.
    """
    if possible_row_placement(config_spec):
        # The planner and the seeds import the code generator: resolve them
        # here.
        from .autotune.heuristics.cute_block_scaled import CuteBlockScaledMmaHeuristic
        from .block_scaled_mma import proved_owned_rows

        env = CompileEnvironment.current()
        config_spec.cute_scaled_owned_rows = proved_owned_rows(host_function, env)
        # ``compiler_seed_configs`` runs right after this hook and registers,
        # for every binding, the facts its block-scaled seeds key: the exact
        # input metadata among them. The extents are read under the facts as
        # they will be, or a binding with dynamic shapes would have none here
        # and its config would be normalized without them.
        registered = env.compiler_fact_specialization_facts
        env.compiler_fact_specialization_facts = (
            registered
            | CuteBlockScaledMmaHeuristic.register_facts(env, host_function.device_ir)
        )
        if config_spec.cute_scaled_owned_rows:
            # The packed NVFP4 projection, or the batched MXFP8 contraction.
            device_ir = host_function.device_ir
            shape = batched_projection_shape(
                env, device_ir, allow_static=True
            ) or batched_dot_shape(env, device_ir, allow_static=True)
            config_spec.cute_scaled_owned_row_extents = (
                None if shape is None else shape[1:]
            )
        env.compiler_fact_specialization_facts = registered
    config_spec.tcgen05.aux_kernel_detected = (
        host_function_has_tcgen05_aux_kernel_pattern(host_function)
    )
    # ``tcgen05_split_k`` guards only the tcgen05 tile store with its
    # last-arriver check; the knob needs a body whose only side effect is
    # that store.  In a loop of the tile loop, a CTA that is done with a pass
    # would write the next partial sum over one that is not added up yet.
    # A staged epilogue stores outside the check. For
    # ``acc - acc.mean(-1)[:, None]`` a CTA with only its part of the K sum
    # would store, too:
    #     tcgen05_st_p2 = tcgen05_st_acc2 - tcgen05_st_r0
    #     cute.copy(tcgen05_tma_store_atom, ...)
    # The values are wrong. With pid_type="flat" the launch never finishes:
    # every CTA but the last releases its accumulator twice, after it has
    # shared its part and in the epilogue:
    #     tcgen05_acc_pipeline.consumer_release(tcgen05_acc_consumer_state)
    tc = config_spec.tcgen05
    tc.split_k_plain_body = (
        not tc.staged_epilogue
        and not tc.product_in_a_loop
        and host_function_has_plain_store_body(
            host_function, allowed_stores=tc.dual_b_allowed_stores
        )
    )
    # Split K's partial tiles store through the flat-edge TMA path only
    # (``split_k_tiles_supported``).
    config_spec.tcgen05.split_k_flat_edge_tma = (
        CompileEnvironment.current().settings.cute_flat_edge_tma
    )
    config_spec.tcgen05.flat_edge_tma = (
        CompileEnvironment.current().settings.cute_flat_edge_tma
    )
    config_spec.tcgen05.split_k_reduction = (
        CompileEnvironment.current().settings.split_k_reduction
    )
    # Codegen refuses an atomic beside the warp roles
    # (``reject_atomics_beside_warp_roles``), except relaxed ``hl.atomic_add``
    # row-scatter sinks and row-reduction sinks owned by the epilogue role.
    if host_function.device_ir.has_atomic_ops():
        from .cute_mma import _host_function_tma_proof_scope
        from .tcgen05.row_reduction import tcgen05_row_reduction_atomic_nodes

        graphs = host_function.device_ir.graphs
        owned_atomic_sinks: set[torch.fx.Node] = set(
            tcgen05_row_scatter_owned_atomics(graphs)
        )
        mma_nodes = list(_tcgen05_aux_detector_mma_nodes(graphs))
        if len(mma_nodes) == 1:
            with _host_function_tma_proof_scope(
                CompileEnvironment.current(), host_function
            ):
                owned_atomic_sinks.update(
                    tcgen05_row_reduction_atomic_nodes(graphs, mma_nodes)
                )
        config_spec.tcgen05.kernel_has_atomics = any(
            node.op == "call_function"
            and node.target in ATOMIC_OPS
            and node not in owned_atomic_sinks
            for graph in graphs
            for node in graph.graph.nodes
        )
    else:
        config_spec.tcgen05.kernel_has_atomics = False
    config_spec.tcgen05.exact_shape_aux_kernel_detected = (
        host_function_has_tcgen05_exact_shape_aux_kernel_pattern(host_function)
    )
    config_spec.tcgen05.non_broadcast_aux_kernel_detected = (
        host_function_has_tcgen05_non_broadcast_aux_load(host_function)
    )
    # ``pre_acc_wait`` renders only where every store chain has per-subtile
    # auxiliary loads (or the shared fanout epilogue merges the chains); the
    # strict normalizer and the seeds read this proof so a two-output kernel
    # whose first output is aux-free never samples the placement into a
    # codegen refusal.
    config_spec.tcgen05.aux_loads_on_every_store = (
        host_function_tcgen05_aux_loads_on_every_store(host_function)
    )
    config_spec.tcgen05.matmul_has_non_tcgen05_operand = (
        host_function_matmul_has_non_tcgen05_operand(host_function)
    )
    config_spec.tcgen05.rowvec_aux_facts = host_function_tcgen05_rowvec_aux_facts(
        host_function
    )
    config_spec.tcgen05.has_col_reduction_sink = (
        host_function_has_tcgen05_col_reduction_sink(host_function)
    )
    config_spec.tcgen05.col_reduction_sink_count = (
        host_function_tcgen05_col_reduction_sink_count(host_function)
    )
    tc_pro = config_spec.tcgen05
    if tc_pro.simt_gemv_admitted:
        from .cute_simt_gemv import SIMT_GEMV_MIN_BM
        from .cute_simt_gemv import SIMT_GEMV_MIN_BN
        from .cute_simt_gemv import host_function_has_plain_simt_gemv_epilogue

        env_cur = CompileEnvironment.current()
        grid_bids = host_function.device_ir.grid_block_ids
        root_mn_ok = False
        if (
            len(host_function.device_ir.root_ids) == 1
            and len(grid_bids) == 1
            and len(grid_bids[0]) == 2
            and tc_pro.matmul_block_ids is not None
        ):
            b0, b1, _k_bid = tc_pro.matmul_block_ids
            m_bid_chk, n_bid_chk = (b1, b0) if tc_pro.swap_ab else (b0, b1)
            root_mn_ok = (
                env_cur.canonical_block_id(grid_bids[0][0]),
                env_cur.canonical_block_id(grid_bids[0][1]),
            ) == (
                env_cur.canonical_block_id(m_bid_chk),
                env_cur.canonical_block_id(n_bid_chk),
            )
        if (
            not root_mn_ok
            or tc_pro.aux_kernel_detected
            or not tc_pro.split_k_plain_body
            or tc_pro.has_col_reduction_sink
            or tc_pro.kernel_has_atomics
            or not host_function_has_plain_simt_gemv_epilogue(host_function)
        ):
            tc_pro.simt_gemv_admitted = False
        elif tc_pro.matmul_block_ids is not None:
            # Widen M/N floors only after final admission so declined kernels
            # (e.g. bias/activation epilogues) never have tcgen05 floors lowered.
            # Swapped prologues record matmul_block_ids as (n_bid, m_bid, k_bid).
            b0, b1, _k_bid = tc_pro.matmul_block_ids
            m_bid, n_bid = (b1, b0) if tc_pro.swap_ab else (b0, b1)
            for bid, min_sz in (
                (m_bid, SIMT_GEMV_MIN_BM),
                (n_bid, SIMT_GEMV_MIN_BN),
            ):
                try:
                    block_spec = config_spec.block_sizes.block_id_lookup(bid)
                except KeyError:
                    continue
                if min_sz >= block_spec.min_size:
                    continue
                if block_spec.default_size is None:
                    block_spec.default_size = block_spec._fragment(
                        config_spec
                    ).default()
                block_spec.min_size = min_sz
                block_spec.autotuner_min = min(block_spec.autotuner_min, min_sz)
    _narrow_prologue_pid_types(host_function, config_spec)
    if (
        config_spec.tcgen05.has_col_reduction_sink
        and config_spec.tcgen05.matmul_fixed_block_sizes[0] == 128
    ):
        config_spec.tcgen05.cluster_m2_search_constraints = None


def _narrow_prologue_pid_types(
    host_function: HostFunction,
    config_spec: ConfigSpec,
    *,
    inputs_aligned: bool = False,
) -> None:
    tc_pro = config_spec.tcgen05
    if (
        tc_pro.prologue_active
        and not (tc_pro.prologue_raw_mode == "tma_shifted" and tc_pro.warp_mma_admitted)
        and len(host_function.device_ir.root_ids) == 1
        and not tc_pro.kernel_has_atomics
        and not tc_pro.has_col_reduction_sink
        and not tc_pro.contraction_under_device_if
        and tcgen05_facts.prologue_tile_bounds_admit_persistent(tc_pro)
    ):
        if not any(pid.startswith("persistent") for pid in tc_pro.allowed_pid_types):
            # On a small grid the pair schedule may be absent. Once the
            # input TensorMaps are proven, one CTA can clip the same boxes.
            # With only flat left, relu(a) @ b emits dot_acc = dot_acc + ...
            # for each k instead of cute.gemm(...).
            if not inputs_aligned or not tcgen05_facts.one_cta_prologue_edges(tc_pro):
                return
            restored = tcgen05_facts._two_cta_restorable_persistent_pids(tc_pro)
            if not restored:
                return
            tcgen05_facts._apply_restored_pid_types(tc_pro, restored)
        # Unified operand prologues and side K-reductions lower through
        # tcgen05 only on persistent schedules; disallowing flat (after
        # multi-root, atomic, and block-bound checks) keeps the autotuner's
        # fragment default and random samples off slow scalar SIMT fallbacks.
        # When simt_gemv is also admitted (pure B-side fp32->fp16/bf16 cast
        # GEMV), keep flat allowed for simt_gemv while repair keeps tcgen05
        # prologue configs persistent.
        if not tc_pro.simt_gemv_admitted:
            config_spec.disallow_pid_type(
                "flat",
                reason=tcgen05_facts.PROLOGUE_PERSISTENT_PID_REASON,
            )
        config_spec.disallow_pid_type(
            "xyz",
            reason=tcgen05_facts.PROLOGUE_PERSISTENT_PID_REASON,
        )


def begin_codegen(bound: BoundKernel[Any]) -> None:
    cute_env_state(bound.env).hint_sized_reduction_extents.clear()


def finish_codegen(bound: BoundKernel[Any], config: Config) -> None:
    register_grouped_static_tail_specializations(bound)
    bound._cute_reduction_extents[config] = _cute_reduction_extent_descriptors(
        bound.env
    )


def register_compiled(bound: BoundKernel[Any], config: Config) -> None:
    if _SEARCHING_CANDIDATES.get():
        # A config of the search that runs on the binding: its reference
        # config or a candidate, compiled now or by an earlier search.
        cute_env_state(bound.env).searched_reduction_extents.extend(
            bound._cute_reduction_extents.get(bound._normalized_config_copy(config), ())
        )
    register_reduction_extent_specializations(bound, config)


def begin_search(bound: BoundKernel[Any], args: Sequence[object]) -> None:
    """A search starts on ``bound``: forget the configs of the last one
    (``register_outgrown_reduction_extents``).

    A search over several inputs starts from the seeds of the first one, and
    launches them on every other.  The seeds of a reduction of integers are known to
    be right only for an input that matches
    (``CuteStridedReductionHeuristic.strided_reduction``): such a search ranks the
    seeds again without them, and the next search of ``bound`` alone with them."""
    state = cute_env_state(bound.env)
    first = None
    state.searched_reduction_extents.clear()
    if isinstance(args, _MultiShapeAutotuneArgs):
        first = args.cases[0][1]
        for case, _ in args.cases:
            cute_env_state(case.env).searched_reduction_extents.clear()
    if state.joint_search == (first is not None):
        return
    state.joint_search = first is not None
    if bound.config_spec.cute_strided_integer_sites:
        bound._rank_compiler_seeds_again(args if first is None else first)


def render_record(bound: BoundKernel[Any], config: Config) -> object:
    """What a render worker hands over with the source of ``config``: the
    reduction extents that its code generation recorded (``finish_codegen``)
    on the worker's copy of ``bound``."""
    return bound._cute_reduction_extents.get(bound._normalized_config_copy(config))


def adopt_render_record(
    bound: BoundKernel[Any], config: Config, record: object
) -> None:
    bound._cute_reduction_extents[bound._normalized_config_copy(config)] = cast(
        "tuple[Hashable, ...]", record
    )


def register_grouped_static_tail_specializations(bound: BoundKernel[Any]) -> None:
    """Key the M/N tails of a grouped static-persistent GEMM's layout tensors."""
    if not bound._cache_managed:
        return
    bound._extend_descriptor_specializations(
        bound.kernel._cute_grouped_static_tail_extra_descriptors,
        grouped_static_tail.tail_descriptors(
            cute_env_state(bound.env).resolved_wrapper_plans
        ),
        grouped_static_tail.make_tail_extractor,
    )


def register_reduction_extent_specializations(
    bound: BoundKernel[Any], config: Config
) -> None:
    """Key the power-of-2 bucket of each hint-sized dynamic reduction extent.

    A CuTe persistent reduction sizes its thread layout (and the CTA) from
    the extent's size hint, while one dynamic-shape bound kernel serves
    every size: a later call with a larger extent would launch too few
    threads along that axis and skip the rest of each row.  Every config
    compiled to run is keyed, whether by set_config or directly through
    compile_config (whose callable a later bind() would otherwise hand
    back for any size), but not the configs the autotuner only measures
    (its reference baseline and candidates), so a looped winner keeps one
    bound kernel across sizes.
    """
    if not bound._cache_managed or _SEARCHING_CANDIDATES.get():
        return
    param_names = tuple(bound.kernel.signature.parameters)
    bound._extend_descriptor_specializations(
        bound.kernel._cute_reduction_extent_descriptors,
        bound._cute_reduction_extents.get(bound._normalized_config_copy(config), ()),
        lambda descriptor: PreparedMetadataSpecializationExtractor(
            _CuteReductionExtentExtractor(descriptor, param_names)
        ),
    )


def register_outgrown_reduction_extents(
    bound: BoundKernel[Any], args: Sequence[object]
) -> None:
    """Key the hint-sized reduction extents of a failed search's configs
    whose layout ``args`` outgrow.

    The configs that a search compiles key no bucket
    (``register_reduction_extent_specializations``), so a binding made at
    one size also takes the search of a first call at another.  Where that
    call is in a larger bucket, every config with a hint-sized layout
    raises its guard on the arguments (``emit_hint_bucket_guard``), and a
    search whose configs all have one ends without a config: its reference
    config fails, or each of its candidates does.  What code generation
    recorded for those configs says the same without the error: ``args``
    give the extent a larger bucket than the hints that its layout was
    sized from.  Keying such an extent sets the binding of ``args`` apart
    from this one, and the search runs there (``BoundKernel.autotune``).

    Only the configs that the failed search itself compiled are read
    (``register_compiled`` since ``begin_search``), wherever their code was
    generated (``render_record``): the search of a binding that rendered
    such a layout before and fails for another reason keys nothing.
    """
    param_names = tuple(bound.kernel.signature.parameters)

    def outgrown(descriptor: _CuteReductionExtent) -> bool:
        extractor = _CuteReductionExtentExtractor(descriptor, param_names)
        bucket = extractor(args)
        laid_out = extractor.bound_value(bound.env)
        return (
            isinstance(bucket, int) and isinstance(laid_out, int) and bucket > laid_out
        )

    bound._extend_descriptor_specializations(
        bound.kernel._cute_reduction_extent_descriptors,
        [
            descriptor
            for descriptor in dict.fromkeys(
                cast(
                    "list[_CuteReductionExtent]",
                    cute_env_state(bound.env).searched_reduction_extents,
                )
            )
            if outgrown(descriptor)
        ],
        lambda descriptor: PreparedMetadataSpecializationExtractor(
            _CuteReductionExtentExtractor(descriptor, param_names)
        ),
    )


def decorator_settings(settings: Settings) -> list[str]:
    """The CuTe parts of the ``@helion.kernel`` repro decorator."""
    # Structural settings determine the config's axis schema at binding.
    # Record opt-outs too, independent of the replay process's environment.
    # The graph CSE pass belongs here as well: the merged and the traced
    # device IR roll different reduction sweeps, so their configs carry a
    # different number of ``load_eviction_policies`` slots; a repro
    # printed under HELION_CUTE_GRAPH_CSE=0 must replay the traced graph.
    parts = [
        "backend='cute'",
        f"cute_region_fission={settings.cute_region_fission}",
        f"cute_full_slice_matmul_tiling={settings.cute_full_slice_matmul_tiling}",
        f"cute_segmented_matmul_tiling={settings.cute_segmented_matmul_tiling}",
        f"cute_flatten_nested_reductions={settings.cute_flatten_nested_reductions}",
        f"cute_materialize_transformed_operands={settings.cute_materialize_transformed_operands}",
        f"cute_graph_cse={settings.cute_graph_cse}",
        f"cute_rng_stream={settings.cute_rng_stream!r}",
    ]
    if not settings.cute_stage_unaligned_operands:
        # Non-default only: the pass changes the host code, not configs.
        parts.append("cute_stage_unaligned_operands=False")
    if not settings.cute_flat_edge_tma:
        parts.append("cute_flat_edge_tma=False")
    return parts


def structural_policy_type() -> type[CuteStructuralPolicy]:
    return CuteStructuralPolicy


class _CuteReductionExtent(NamedTuple):
    """A dynamic reduction extent and the input size behind each of its symbols."""

    extent: sympy.Expr
    symbols: tuple[sympy.Symbol, ...]
    sizes: tuple[TensorPropertySource, ...]


def _input_size_of(
    env: CompileEnvironment, symbol: sympy.Symbol
) -> TensorPropertySource | None:
    for source in env.shape_env.var_to_sources.get(symbol, ()):
        if (
            isinstance(source, TensorPropertySource)
            and source.prop == TensorProperty.SIZE
            and source.idx is not None
        ):
            return source
    return None


def _cute_reduction_extent_descriptors(
    env: CompileEnvironment,
) -> tuple[_CuteReductionExtent, ...]:
    """Describe each recorded reduction extent by the input sizes it reads."""
    descriptors: list[_CuteReductionExtent] = []
    for extent in cute_env_state(env).hint_sized_reduction_extents:
        symbols = tuple(
            sorted(
                (s for s in extent.free_symbols if isinstance(s, sympy.Symbol)),
                key=str,
            )
        )
        sizes = [_input_size_of(env, symbol) for symbol in symbols]
        # A block-size symbol leaves no input size: the config fixes it.
        if all(size is not None for size in sizes):
            descriptors.append(
                _CuteReductionExtent(
                    extent,
                    symbols,
                    tuple(size for size in sizes if size is not None),
                )
            )
    return tuple(sorted(descriptors, key=repr))


@dataclasses.dataclass(frozen=True)
class _CuteReductionExtentExtractor:
    """Power-of-2 bucket of a dynamic reduction extent read from input sizes."""

    descriptor: _CuteReductionExtent
    param_names: tuple[str, ...]

    def __call__(self, args: Sequence[object]) -> Hashable:
        root_values = dict(zip(self.param_names, args, strict=False))
        values: dict[sympy.Symbol, int] = {}
        for symbol, source in zip(
            self.descriptor.symbols, self.descriptor.sizes, strict=True
        ):
            if (value := tensor_property_value(source, root_values)) is None:
                return None
            values[symbol] = value
        return next_power_of_2(evaluate_sympy_expr(self.descriptor.extent, values))

    def bound_value(self, env: CompileEnvironment) -> Hashable:
        """The bucket that the binding's thread layout was sized for: the
        extent at the bind-time hints (``plan_hint_bucket``), whatever the
        inputs of the call that compiles the config."""
        hints = shape_env_var_hints(env.shape_env)
        if any(symbol not in hints for symbol in self.descriptor.symbols):
            return None
        return next_power_of_2(
            evaluate_sympy_expr(
                self.descriptor.extent,
                {symbol: int(hints[symbol]) for symbol in self.descriptor.symbols},
            )
        )
