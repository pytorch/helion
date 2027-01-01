"""Whole-kernel generators and the regeneration policy of the CuTe backend.

``KERNEL_GENERATORS`` is the ordered tuple ``CuteBackend.kernel_generators``
returns: ``_generate_ast`` runs the first generator that applies to the config
and whose transform policy honors the call; a generator that applies but does
not honor the call declines as its family always did (``InvalidConfig``,
``BackendUnsupported``, or stripping / rewriting its knobs so the later
generators and the ordinary pass continue with that config).  First match wins,
so the order is part of the semantics.

``REGENERATION`` is the ``RetryPolicy`` for the CuTe decisions made before the
tile body exists and revisited once it does, each by generating the kernel again
(see ``CuteRegeneration``).
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import logging
from typing import TYPE_CHECKING
from typing import cast

from ... import exc
from ...runtime.config import Config
from ..compile_environment import CompileEnvironment
from ..emitter_protocols import KernelGenerator
from ..emitter_protocols import KernelTransforms
from ..emitter_protocols import RetryPolicy
from ..emitter_protocols import TransformPolicy
from . import target_facts
from ._ast_pass_utils import HELPER_DOUBT
from ._ast_pass_utils import HelperDoubt
from .autotune.config_keys import COMPACT_ROWS_KEY
from .execution_plans import VloopSinkLayoutRefused
from .fragment_dot import WholeTileProductsTooLarge
from .fragment_mma_dot import FragmentMmaNotApplied
from .fragment_mma_dot import fragment_mma_off_config
from .fragment_registers import register_layout_off_config
from .fragment_reshape import PhysicalViewRequired
from .idle_threads import LaterThreadAxes
from .lane_loops.barriers import LaterBarriersRefused
from .lane_loops.barriers import MasksBesideDimsRefused
from .lane_loops.row_copies import LanesTurned
from .lane_loops.row_copies import ScanViewsUnplaced
from .lane_loops.split import _indexes_by_a_static_size
from .loop_launch_config import CONFIGS_KEY as LOOP_CONFIGS_KEY
from .loop_launch_config import one_launch_config
from .packet_scans import PacketScanRefused
from .register_layout import RegisterLayoutRefused
from .register_tile_admission import RegisterTileUnsupported
from .ring_mma_dot import RingMmaNotApplied
from .ring_mma_dot import ring_mma_off_config
from .sink_vector_loops import VloopSinkNotApplied
from .sink_vector_loops import vloop_sink_off_config
from .state import collect_lane_reduces
from .state import cute_env_state
from .state import lane_reduce_lists
from .tcgen05.merged_phase_sync import build_stage_sync_plans
from .tcgen05_constants import TCGEN05_MERGE_ROOTS_CONFIG_KEY
from .tcgen05_constants import TCGEN05_PROLOGUE_PRECOPY_CONFIG_KEY
from .tcgen05_constants import TCGEN05_REGION_SPLIT_K_CONFIG_KEY
from .tcgen05_flat_grouped_config import CONFIG_KEYS as GROUPED_CONFIG_KEYS
from .tcgen05_flat_grouped_config import K_KEY as GROUPED_RNA_K_KEY
from .tcgen05_flat_grouped_config import K_STAGES
from .tcgen05_flat_grouped_config import STAGES_KEY as GROUPED_RNA_STAGES_KEY
from .tcgen05_flat_grouped_config import WARPS_KEY as GROUPED_RNA_WARPS_KEY
from .unroll_lane_loads import LaneUnrollNotApplied
from .unroll_lane_loads import lane_unroll_off_config

if TYPE_CHECKING:
    import ast
    from collections.abc import Callable
    from collections.abc import Iterator

    from ..host_function import HostFunction

log: logging.Logger = logging.getLogger(__name__)

_ALL_TRANSFORMS = frozenset(
    (
        "store_transform",
        "load_transform",
        "extra_params",
        "codegen_graphs",
        "memory_counters",
        "host_prefix",
        "bounded_cache_request",
    )
)
_ALL_BUT_BOUNDED_CACHE = _ALL_TRANSFORMS - {"bounded_cache_request"}
_MEMORY_TRANSFORMS = frozenset(("store_transform", "load_transform", "extra_params"))


def _refusing(error: Callable[[], Exception]) -> Callable[[Config], Config]:
    def decline(config: Config) -> Config:
        raise error()

    return decline


def _without_keys(keys: frozenset[str]) -> Callable[[Config], Config]:
    def decline(config: Config) -> Config:
        return Config.from_dict(
            {key: value for key, value in config.config.items() if key not in keys}
        )

    return decline


def _one_launch(config: Config) -> Config:
    """The starting config of one launch for all loops."""
    shared = one_launch_config(CompileEnvironment.current().config_spec)
    if shared is None:
        raise exc.BackendUnsupported(
            "cute", f"{LOOP_CONFIGS_KEY}: a part of the kernel, or one with transforms"
        )
    return shared


def _scalar_reduction_sequence(config: Config) -> Config:
    # Unsupported external transforms keep the ordinary lowering.
    return type(config).from_dict(
        {**config.config, "cute_reduction_sequence": "scalar"}
    )


def _complete_kernel_only(message: str) -> TransformPolicy:
    return TransformPolicy(
        excluded=_ALL_TRANSFORMS,
        decline=_refusing(lambda: exc.InvalidConfig(message)),
    )


def _unsupported_transforms(excluded: frozenset[str], detail: str) -> TransformPolicy:
    return TransformPolicy(
        excluded=excluded,
        decline=_refusing(lambda: exc.BackendUnsupported("cute", detail)),
    )


def _plain_generator(
    module: str, name: str
) -> Callable[[HostFunction, Config, bool, KernelTransforms], ast.Module]:
    """``generate_*(func, config, emit_repro_caller)`` of
    ``helion._compiler.cute.<module>``, imported when it runs."""

    def generate(
        func: HostFunction,
        config: Config,
        emit_repro_caller: bool,
        transforms: KernelTransforms,
    ) -> ast.Module:
        entry = getattr(
            importlib.import_module(f"helion._compiler.cute.{module}"), name
        )
        return entry(func, config, emit_repro_caller)

    return generate


def _generate_grouped_warp_tf32(
    func: HostFunction,
    config: Config,
    emit_repro_caller: bool,
    transforms: KernelTransforms,
) -> ast.Module:
    from .tcgen05_flat_grouped_codegen import generate_grouped_warp_tf32_candidate

    return generate_grouped_warp_tf32_candidate(
        func,
        config,
        emit_repro_caller,
        shared_capacity=target_facts.per_cta_smem_capacity_bytes(
            CompileEnvironment.current().device
        ),
    )


def _generate_flat_grouped_native(
    func: HostFunction,
    config: Config,
    emit_repro_caller: bool,
    transforms: KernelTransforms,
) -> ast.Module:
    from .tcgen05_flat_grouped_codegen import generate_flat_grouped_native_candidate

    block_k = config[GROUPED_RNA_K_KEY]
    converter_warps = config.get(GROUPED_RNA_WARPS_KEY, 0)
    assert isinstance(block_k, int)
    assert isinstance(converter_warps, int)
    return generate_flat_grouped_native_candidate(
        func,
        config,
        emit_repro_caller,
        converter_warps=converter_warps,
        block_k=block_k,
        ab_stages=cast("int", config.get(GROUPED_RNA_STAGES_KEY, K_STAGES[block_k])),
        shared_capacity=target_facts.per_cta_smem_capacity_bytes(
            CompileEnvironment.current().device
        ),
    )


def _generate_materialized_fission(
    func: HostFunction,
    config: Config,
    emit_repro_caller: bool,
    transforms: KernelTransforms,
) -> ast.Module:
    from .materialized_fission_codegen import generate_materialized_fission

    plan = cute_env_state(CompileEnvironment.current()).fission_plan
    assert plan is not None
    return generate_materialized_fission(
        func,
        config,
        emit_repro_caller,
        plan,
        store_transform=transforms.store_transform,
        load_transform=transforms.load_transform,
        extra_params=transforms.extra_params,
    )


def _independent_gemm_roots(func: HostFunction) -> bool:
    """Independent roots whose GEMMs were planned per launch
    (``enable_phase_mma_search``): they lower as ordered launches."""
    from .ordered_phases import independent_roots

    state = CompileEnvironment.current().config_spec._cute_tcgen05_config
    return independent_roots(func.device_ir) and bool(
        state.materialized_matmul_region_indices
    )


def _mergeable_gemm_roots(func: HostFunction) -> bool:
    """Roots whose GEMMs were planned per launch (``enable_phase_mma_search``)
    and proved mergeable (independent roots or all-GEMM ``hl.barrier()``
    phases with proved ``region_phase_deps``)."""
    state = CompileEnvironment.current().config_spec._cute_tcgen05_config
    return state.region_merge_search_enabled and bool(
        state.materialized_matmul_region_indices
    )


def _generate_ordered_phases(
    func: HostFunction,
    config: Config,
    emit_repro_caller: bool,
    transforms: KernelTransforms,
) -> ast.Module:
    from .merged_roots import merge_stage_launches
    from .ordered_phases import generate_ordered_phases

    state = CompileEnvironment.current().config_spec._cute_tcgen05_config
    merging = config.get(
        TCGEN05_MERGE_ROOTS_CONFIG_KEY
    ) is True and _mergeable_gemm_roots(func)
    phase_deps = state.region_phase_deps if merging else ()
    sync_plans = (
        build_stage_sync_plans(
            len(func.device_ir.root_ids),
            phase_deps,
            part_counts=state.materialized_matmul_k_parts or None,
        )
        if phase_deps
        else None
    )
    module = generate_ordered_phases(
        func,
        config,
        emit_repro_caller,
        store_transform=transforms.store_transform,
        load_transform=transforms.load_transform,
        extra_params=transforms.extra_params,
        merged_phase_sync_plans=sync_plans,
    )
    if merging:
        # One persistent launch over the tiles of every root instead of one
        # launch per root (``merged_roots``).
        splits = config.get(TCGEN05_REGION_SPLIT_K_CONFIG_KEY)
        module, plans = merge_stage_launches(
            module,
            func,
            splits=cast("list[int]", splits) if isinstance(splits, list) else None,
            phase_deps=phase_deps,
        )
        cute_env_state(CompileEnvironment.current()).resolved_wrapper_plans = plans
    return module


KERNEL_GENERATORS: tuple[KernelGenerator, ...] = (
    # (Ahead of the others, none of which reads this config.)
    KernelGenerator(
        "loop_launches",
        applies=lambda func, config, transforms: (
            config.get(LOOP_CONFIGS_KEY) is not None
        ),
        generate=_plain_generator("loop_launches", "generate_loop_launches"),
        transform_policy=TransformPolicy(
            excluded=_ALL_TRANSFORMS,
            decline=_one_launch,
        ),
    ),
    KernelGenerator(
        "dependent_phases",
        applies=lambda func, config, transforms: (
            cute_env_state(CompileEnvironment.current()).dependent_phase_plan
            is not None
            and len(func.device_ir.root_ids) > 1
        ),
        generate=_plain_generator("dependent_phases", "generate_dependent_phases"),
        transform_policy=_complete_kernel_only(
            "dependent phases require their complete ordered-launch owner"
        ),
    ),
    KernelGenerator(
        "precopied_gemm",
        applies=lambda func, config, transforms: (
            config.get(TCGEN05_PROLOGUE_PRECOPY_CONFIG_KEY) is True
        ),
        generate=_plain_generator("stage_aligned_operands", "generate_precopied_gemm"),
        transform_policy=_complete_kernel_only(
            "an operand copy needs the complete host program"
        ),
    ),
    KernelGenerator(
        "grouped_prefix_adaptive_n",
        applies=lambda func, config, transforms: bool(
            config.get("tcgen05_grouped_prefix_adaptive_n", False)
        ),
        generate=_plain_generator(
            "grouped_prefix_adaptive_n_codegen",
            "generate_grouped_prefix_adaptive_n_candidate",
        ),
        transform_policy=_complete_kernel_only(
            "grouped prefix-adaptive N requires complete ordinary codegen"
        ),
    ),
    KernelGenerator(
        "packed_operand",
        applies=lambda func, config, transforms: (
            config.get("cute_materialized_operand_schedule", "off") != "off"
        ),
        generate=_plain_generator("packed_operand_codegen", "generate_packed_operand"),
        transform_policy=TransformPolicy(
            excluded=_ALL_TRANSFORMS,
            config_conflict=lambda config: (
                config.get("cute_materialized_schedule", "off") != "off"
            ),
            decline=_refusing(
                lambda: exc.InvalidConfig(
                    "packed-operand schedule requires complete ordinary codegen"
                )
            ),
        ),
    ),
    KernelGenerator(
        "row_resident",
        applies=lambda func, config, transforms: (
            config.get("cute_materialized_schedule", "off") != "off"
        ),
        generate=_plain_generator("row_resident_codegen", "generate_row_resident"),
        transform_policy=_complete_kernel_only(
            "row-resident schedule does not support external transforms or partial codegen"
        ),
    ),
    KernelGenerator(
        "grouped_warp_tf32",
        applies=lambda func, config, transforms: (
            config.get("cute_mma_f32_conversion") == "warp_raw"
        ),
        generate=_generate_grouped_warp_tf32,
        transform_policy=TransformPolicy(
            excluded=_ALL_TRANSFORMS, decline=_without_keys(GROUPED_CONFIG_KEYS)
        ),
    ),
    KernelGenerator(
        "flat_grouped_native",
        applies=lambda func, config, transforms: bool(
            config.get("cute_grouped_rna_warps", 0)
            or config.get("cute_mma_f32_conversion") == "tma_rn"
        ),
        generate=_generate_flat_grouped_native,
        transform_policy=TransformPolicy(
            excluded=_ALL_TRANSFORMS, decline=_without_keys(GROUPED_CONFIG_KEYS)
        ),
    ),
    KernelGenerator(
        "bounded_cache",
        applies=lambda func, config, transforms: (
            config.get("cute_reduction_sequence") in {"bounded", "bounded_layout"}
        ),
        generate=_plain_generator("bounded_cache_codegen", "generate_bounded_cache"),
        transform_policy=TransformPolicy(
            excluded=_ALL_BUT_BOUNDED_CACHE, decline=_scalar_reduction_sequence
        ),
    ),
    KernelGenerator(
        "split_k_cluster",
        applies=lambda func, config, transforms: (
            config.get("cute_split_k_schedule") == "cluster8_k4"
        ),
        generate=_plain_generator(
            "split_k_cluster_codegen", "generate_split_k_cluster"
        ),
        transform_policy=_unsupported_transforms(
            _ALL_BUT_BOUNDED_CACHE,
            "cluster split-K excludes external lowering transforms",
        ),
    ),
    KernelGenerator(
        "ragged_k_sm100",
        applies=lambda func, config, transforms: (
            config.get("cute_ragged_k_sm100_mode", "off") != "off"
        ),
        generate=_plain_generator("ragged_k_sm100_codegen", "generate_ragged_k_sm100"),
        transform_policy=_complete_kernel_only(
            "SM100 ragged-K grouped GEMM requires complete ordinary codegen"
        ),
    ),
    KernelGenerator(
        "ragged_k_gemm",
        applies=lambda func, config, transforms: bool(
            config.get("cute_ragged_k_gemm", False)
        ),
        generate=_plain_generator("ragged_k_gemm_codegen", "generate_ragged_k_gemm"),
        transform_policy=_complete_kernel_only(
            "ragged-K grouped GEMM requires complete ordinary codegen"
        ),
    ),
    KernelGenerator(
        "companion_pipeline",
        applies=lambda func, config, transforms: (
            config.get("cross_loop_pipeline") == "companion"
        ),
        generate=_plain_generator("companion_codegen", "generate_companion_pipeline"),
        transform_policy=_complete_kernel_only(
            "the companion pipeline joins complete kernels"
        ),
    ),
    KernelGenerator(
        "split_k_workspace",
        applies=lambda func, config, transforms: bool(
            config.get("cute_split_k_workspace", False)
            and transforms.codegen_graphs is None
        ),
        generate=_plain_generator(
            "split_k_workspace_codegen", "generate_split_k_workspace"
        ),
        transform_policy=_unsupported_transforms(
            _MEMORY_TRANSFORMS,
            "split-K workspace does not support external memory transforms",
        ),
    ),
    KernelGenerator(
        "materialized_fission",
        applies=lambda func, config, transforms: (
            cute_env_state(CompileEnvironment.current()).fission_plan is not None
            and len(func.device_ir.root_ids) > 1
        ),
        generate=_generate_materialized_fission,
    ),
    KernelGenerator(
        "ordered_phases",
        applies=lambda func, config, transforms: (
            (len(func.device_ir.phases) > 1 or _independent_gemm_roots(func))
            and config.pid_type == "flat"
        ),
        generate=_generate_ordered_phases,
    ),
    KernelGenerator(
        "compact_carry_rows",
        applies=lambda func, config, transforms: bool(config.get(COMPACT_ROWS_KEY)),
        generate=_plain_generator("row_carry_stripes", "generate_striped_rows"),
        transform_policy=_complete_kernel_only(
            "compact carry rows require an entire shared launch"
        ),
    ),
)


class FragmentLayoutDeclined(exc.InvalidConfig):
    """The scalar lowering refused a root after the fragment owner declined."""


def _is_refusal(error: Exception) -> bool:
    """Whether ``error`` refuses the kernel, rather than an option that it does not take.
    (``CuteBackend.explain_root_failure`` makes an ``InvalidConfig`` of some.)"""
    return any(
        isinstance(cause, exc.BackendUnsupported) for cause in (error, error.__cause__)
    )


@dataclasses.dataclass(frozen=True)
class CuteRegeneration(RetryPolicy):
    """Generate the kernel again when a before-the-body decision is revisited.

    - A persistent reduction chooses its register-tile lane nesting from the
      device IR; when the generated body then holds a statement the two-pass
      register-tile schedule cannot place (``register_tile_admission.py``,
      ``RegisterTileUnsupported``), or the copy of a row that its loop stores to
      (``scan_ops.cute_reread``), the kernel is generated again without the
      register tile.  The register tile was the only reason normalization kept
      a reduction thread count below the extent persistent, so the retry
      re-normalizes ``config`` with register tiles withheld: the looped
      reduction when the remaining threads cannot cover the extent, otherwise
      the same config with the rolled lane nesting the strategy used before
      register tiles existed.  Caller-built codegen graphs were rolled for
      ``config`` as given, so that retry keeps the config and only the lane
      nesting changes.
    - ``cute_vloop_sink`` shapes the code before anything is sunk: the
      thread layout during layout planning, and a flattened tile's element
      index and mask at codegen (``record_flattened_vloop_wrapper``); when no
      vector loop is sunk after all (``VloopSinkNotApplied``), the kernel is
      generated again with the knob off and the requested lane unroll
      (``vloop_sink_off_config``) so the knob alone never changes the code.
      Layout planning annotated a caller's graphs in place, so a caller that
      supplied them rebuilds them for the knob-off run itself (the signal
      propagates).
    - ``cute_lane_unroll`` without sinking asks the last kernel-body pass to
      unroll the grid lane loops loads-first; when no loop takes it
      (``LaneUnrollNotApplied``) the kernel is generated again with the
      unroll off (``lane_unroll_off_config``), for the same reason.  The
      unroll is a late AST pass that touches no graph, so the knob-off run
      reuses the caller's graphs as they are.
    - ``cute_dot_fragment_mma`` / ``cute_dot_ring_mma`` rewrite a GEMV dot
      onto ``mma.sync`` fragments (through a cp.async ring for the latter) in
      the same late position; when no dot takes the rewrite
      (``FragmentMmaNotApplied`` / ``RingMmaNotApplied``) the kernel is
      generated again with that knob off (``fragment_mma_off_config`` /
      ``ring_mma_off_config``), reusing the caller's graphs.
    - ``cute_vloop_sink`` lays a threaded reduction out tile-first
      (``_plan_vloop_sink_reduction_execution``); when codegen refuses that
      layout (``VloopSinkLayoutRefused``: a lane combine the interleaved
      threads defeat), the kernel is generated again with the
      default layout (``CuteEnvState.vloop_sink_reduction_layout_disabled``)
      and the knob still on, as before the layout existed.  A caller's graphs
      carry the plan, so a caller that supplied them rebuilds them with the
      layout disabled itself (the signal propagates).
    - A computed fragment contracts the whole tiles of a loop on the tensor
      cores, which read padded copies of operands that the scalar loop reads in
      place; when the copies push a root past the shared memory of a CTA
      (``WholeTileProductsTooLarge``), the kernel is generated again with these
      products of that root in the scalar loop
      (``CuteEnvState.scalar_whole_tile_roots``).  The names of the abandoned
      pass must not survive it: ties in the reuse and the placement of shared
      buffers go by name.  The config and a caller's graphs stay as they are.
    - A sort, a top-k or a scan of a stored row copies the row unless the lanes of a
      thread, run upward, still find it in memory; when a later reverse scan runs them
      downward (``LanesTurned``), the kernel is generated again with these lanes
      turned from the first one on (``CuteEnvState.turned_lane_loops``), which copies
      the row if it now has to.  The config and a caller's graphs stay as they are.
    - The barriers of a loop depend on all thread axes of the launch.  When a
      later loop claims one after an earlier loop had its barriers, and the
      threads along it can race and stay in the loop (``LaterThreadAxes``,
      ``idle_threads.py``), the kernel is generated again with the axis known
      from the start (``CuteEnvState.later_thread_axes``).  Another signal can
      change the launch, so its repair forgets them.  A loop that is refused
      with these barriers (``LaterBarriersRefused``) goes without them, and
      all loops do if one gives up ordering a scan with them
      (``ScanViewsUnplaced``).
    - A thread without an element of a tile gets the mask of the tile at a store that has no
      dim for it (``loop_lengths.elements_beside_dims``).  In a loop in a branch the barrier
      pass can take that for a race and refuse the kernel, which compiles without these
      masks.  Then the root loop that is refused goes without
      (``CuteEnvState.masks_beside_dims_refused``), and each that has some if none is
      known.  So does one in which such a mask needs a barrier that cannot be placed
      (``MasksBesideDimsRefused``).  The barriers for later axes go first, and get another
      chance without the masks.
    - A computed full slice may need a different number of lanes on each
      call. When the lane split cannot prove a multi-pass schedule (e.g.
      possibly aliasing writes), keep a previously legal fixed layout and
      guard its capacity. An optional fragment owner can have declined
      this root earlier. Its packing or capacity error also permits the
      fixed-layout retry. Rollable overrides get their normal rolled retry.
    - When the lane passes cannot order all of a root's serial scan
      inputs against writes through other arguments (``ScanViewsUnplaced``),
      leave that root's accesses as they were. The config stays the same.
    - ``cute_fragment_register_lanes=-1`` holds the values of a computed fragment in
      registers where a layout of its axes does; where none does, or another lowering
      has a plan for the root (``RegisterLayoutRefused``), the kernel is generated
      again without the option (``register_layout_off_config``).
    - A config gives a scanned row to its threads in runs of packets
      (``cute/packet_scans.py``); where the lowering refuses the kernel with such a
      row (a lane loop over several elements, where the lanes of the other scans may
      need none), it is generated again with these lanes
      (``CuteEnvState.packet_scans_disabled``).
    - A reshape of a padded fragment may have no provable logical layout.
      Regenerate with that view and the views it meets in physical order,
      including any operand already emitted before the proof failed.

    The retries compose: the register tile is admitted afresh on the knob-off
    pass, and the sink pass runs on the rolled body of a rejected register
    tile.  Each fires at most once per generation (its repair switches off what raised
    it), that of the whole tiles once per root, that of the turned lanes once per loop
    of a layout and that of a view once per site.  A root can give up ordering through
    other arguments only once.  ``LaterThreadAxes`` fires at most once per root and axis
    after each of the others, and ``LaterBarriersRefused`` once per root.  A root loses its
    masks beside dims once.

    ``run`` starts all of this over, from the first config, where it ends in a refusal
    and an access got a packet that plain arithmetic does not prove, or a top-1 is stored
    into every column that its store names, and may generate a kernel twice.
    """

    explicit_signals = (
        RegisterTileUnsupported,
        VloopSinkNotApplied,
        FragmentMmaNotApplied,
        RingMmaNotApplied,
        LaneUnrollNotApplied,
        VloopSinkLayoutRefused,
        WholeTileProductsTooLarge,
        RegisterLayoutRefused,
        PacketScanRefused,
        LanesTurned,
        PhysicalViewRequired,
        ScanViewsUnplaced,
        LaterThreadAxes,
        LaterBarriersRefused,
        MasksBesideDimsRefused,
    )
    # A computed row may still admit a fixed-layout scalar lowering
    # after the fragment owner declined. Preserve the configuration
    # error if no retry applies or the fixed layout fails too.
    signals: tuple[type[BaseException], ...] = (
        *explicit_signals,
        exc.BackendUnsupported,
        FragmentLayoutDeclined,
        # (Any other is final, but for the barriers of ``LaterThreadAxes``.)
        exc.InvalidConfig,
    )

    def _run_without_refused_packets(
        self, generate: Callable[[], ast.Module]
    ) -> ast.Module:
        """``generate()``, and where that is refused after a packet that only
        ``chunk_lanes`` proves (``memory_ops.note_proven_packet``), once more without
        such packets.  One can lead a later pass into a form that it refuses, where
        the elements compile.  One thread sums a tile here whose row is loaded,
        ``x[64 * idx[y] + tile_x.index]``::

            for lane_0 in range(8):
                load = idx[y]  # the packet's address needs it ahead of its lanes
                vec = cute.arch.load(x[load * 64 + lane_base_0], <4 x f32>)
                for vec_lane_0 in cutlass.range_constexpr(4):
                    sum_1 = <the sum over both loops>(vec[vec_lane_0])

        A pass makes one loop of these two, and takes no load ahead of the inner
        one.  Any pass may be the one that refuses, with ``BackendUnsupported``.  (An
        ``InvalidConfig`` that no such refusal caused is about an option that the
        kernel does not take, and is final.)  The second generation loads every tensor
        as one that the kernel writes, and its refusal has the first one as its
        context."""
        env_state = cute_env_state(CompileEnvironment.current())
        noted = env_state.proven_packets_noted
        try:
            return generate()
        except (exc.BackendUnsupported, exc.InvalidConfig) as refusal:
            if env_state.proven_packets_noted == noted or not _is_refusal(refusal):
                raise
            log.debug("generating without the packets of chunk_lanes: %s", refusal)
            # A caller that generates this kernel as a part of its own has no such
            # packet of it to go without.
            env_state.proven_packets_noted = noted
            disabled = env_state.proven_packets_disabled
            env_state.proven_packets_disabled = True
            try:
                return generate()
            finally:
                env_state.proven_packets_disabled = disabled

    def run(self, generate: Callable[[], ast.Module], func: HostFunction) -> ast.Module:
        """``_run_judged(generate, func)``, and where that is refused with top-1s in every
        column that their stores name (``top_1s_fill_their_columns``), once more with each
        in one column, as a kernel may compile then::

            value, index = torch.topk(x[tile, :], 1)
            hl.store(out, [tile, hl.arange(4)], value, extra_mask=flags[tile, :])

        With symbolic shapes the range is not known to have the lanes of the flags."""
        env_state = cute_env_state(CompileEnvironment.current())
        outer = env_state.top_1s_fill_their_columns
        env_state.top_1s_fill_their_columns = None
        try:
            return self._run_judged(generate, func)
        except (exc.BackendUnsupported, exc.InvalidConfig) as refusal:
            if not env_state.top_1s_fill_their_columns or not _is_refusal(refusal):
                raise
            log.debug("generating with each top-1 in one column: %s", refusal)
            env_state.top_1s_fill_their_columns = False
            return self._run_judged(generate, func)
        finally:
            env_state.top_1s_fill_their_columns = outer

    def _run_judged(
        self, generate: Callable[[], ast.Module], func: HostFunction
    ) -> ast.Module:
        """``generate()``, but refused where only the purity of torch.fmax, torch.fmin
        or the exact GELU (``DOUBTED_HELPERS``) gets a kernel through that indexes by a
        static size.

        The split of a lane loop would let such a row's sum add what lies past the row
        (``KNOWN_GAPS.md``, ``cute-row-at-an-index-of-static-size-without-its-mask``).
        With 34 values on 32 threads of 2 lanes::

            v = flat[hl.arange(34) + 64 * row]
            out[s, r, :] = v - v.sum(-1, keepdim=True)
            acc = acc + torch.fmax(v, 0.5 * v).sum(1)

            for lane in range_constexpr(2):
                v = (flat.iterator + thread_idx()[0] * 2 + lane + ...).load()
                sum_1_lane_acc = sum_1_lane_acc + v

        It refuses this loop if the call of the helper has unknown effects for it.  So
        the kernel is generated that way first, only to see if it is refused.  The code
        is that of a second generation, in which the helpers are pure, since the first
        one can place a store otherwise and be wrong for it.  Without a proof that asks
        for a helper the two are the same, and the first one is the code."""
        if HELPER_DOUBT.get() is not None:
            # A part of a kernel that is judged as a whole.
            return self._run_without_refused_packets(generate)
        with func:
            if not _indexes_by_a_static_size():
                return self._run_without_refused_packets(generate)
        doubt = HelperDoubt()
        token = HELPER_DOUBT.set(doubt)
        try:
            module = self._run_without_refused_packets(generate)
            if doubt.asked:
                doubt.held = False
                module = self._run_without_refused_packets(generate)
            return module
        finally:
            HELPER_DOUBT.reset(token)

    @contextlib.contextmanager
    def scope(self) -> Iterator[None]:
        env_state = cute_env_state(CompileEnvironment.current())
        register_tiles_disabled = env_state.register_tile_disabled
        layout_planned = env_state.vloop_sink_reduction_layout_planned
        layout_disabled = env_state.vloop_sink_reduction_layout_disabled
        # The ids are those of this kernel's roots; a stage's are its own.
        scalar_roots = env_state.scalar_whole_tile_roots
        turned_loops = env_state.turned_lane_loops
        env_state.scalar_whole_tile_roots = frozenset()
        env_state.turned_lane_loops = frozenset()
        runtime_lanes = env_state.runtime_reduction_lanes
        env_state.runtime_reduction_lanes = None
        unplaced = env_state.unplaced_scan_views
        env_state.unplaced_scan_views = frozenset()
        packet_scans_disabled = env_state.packet_scans_disabled
        physical_views = env_state.physical_view_sites
        env_state.physical_view_sites = frozenset()
        later_thread_axes = env_state.later_thread_axes
        env_state.later_thread_axes = {}
        later_barriers_refused = env_state.later_barriers_refused
        env_state.later_barriers_refused = frozenset()
        masks_beside_dims = env_state.masks_beside_dims
        env_state.masks_beside_dims = {}
        masks_beside_dims_refused = env_state.masks_beside_dims_refused
        env_state.masks_beside_dims_refused = frozenset()
        try:
            with collect_lane_reduces() as functions:
                yield
            # The device functions of a call that returns are its caller's.
            if lists := lane_reduce_lists():
                lists[-1].extend(functions)
        finally:
            env_state.register_tile_disabled = register_tiles_disabled
            env_state.vloop_sink_reduction_layout_planned = layout_planned
            env_state.vloop_sink_reduction_layout_disabled = layout_disabled
            env_state.scalar_whole_tile_roots = scalar_roots
            env_state.turned_lane_loops = turned_loops
            env_state.runtime_reduction_lanes = runtime_lanes
            env_state.unplaced_scan_views = unplaced
            env_state.packet_scans_disabled = packet_scans_disabled
            env_state.physical_view_sites = physical_views
            env_state.later_thread_axes = later_thread_axes
            env_state.later_barriers_refused = later_barriers_refused
            env_state.masks_beside_dims = masks_beside_dims
            env_state.masks_beside_dims_refused = masks_beside_dims_refused

    def repair(
        self, signal: BaseException, config: Config, *, caller_graphs: bool
    ) -> Config | None:
        env_state = cute_env_state(CompileEnvironment.current())
        env_state.vloop_sink_reduction_layout_planned = False
        # (the pass that raised is no part of the kernel)
        lane_reduce_lists()[-1].clear()
        masked = env_state.masks_beside_dims
        env_state.masks_beside_dims = {}
        later = env_state.later_thread_axes
        if isinstance(signal, LaterThreadAxes):
            env_state.later_thread_axes = {
                root: {**later.get(root, {}), **signal.axes.get(root, {})}
                for root in later.keys() | signal.axes.keys()
            }
            return config
        if isinstance(signal, LaterBarriersRefused):
            return self._drop_later_barriers(signal, signal.roots, config)
        if later and isinstance(signal, ScanViewsUnplaced):
            # One of these barriers can stand in the way of an order that the loop has
            # without it: ``separate_scan_stores`` does not move a store ahead of a scan
            # past it.
            return self._drop_later_barriers(signal, frozenset(later), config)
        repaired = self._repair_config(signal, config, caller_graphs=caller_graphs)
        if repaired is None:
            # The signal may come from these barriers, or from the masks.
            if later and not isinstance(signal, MasksBesideDimsRefused):
                return self._drop_later_barriers(signal, frozenset(later), config)
            # (Any other signal has a repair of its own, or is final.)
            if not masked or type(signal) not in (
                exc.BackendUnsupported,
                FragmentLayoutDeclined,
                MasksBesideDimsRefused,
            ):
                return None
            log.debug("regenerating without masks of tiles beside dims: %s", signal)
            env_state.masks_beside_dims_refused |= masked.keys()
            repaired = config
        if not isinstance(signal, (LanesTurned, ScanViewsUnplaced)):
            # Another layout may have other lanes.
            env_state.turned_lane_loops = frozenset()
        env_state.later_thread_axes = {}
        env_state.later_barriers_refused = frozenset()
        return repaired

    def _drop_later_barriers(
        self, signal: BaseException, roots: frozenset[int], config: Config
    ) -> Config:
        log.debug("regenerating without barriers for later axes: %s", signal)
        env_state = cute_env_state(CompileEnvironment.current())
        env_state.later_barriers_refused |= roots
        env_state.later_thread_axes = {
            root: axes
            for root, axes in env_state.later_thread_axes.items()
            if root not in roots
        }
        return config

    def _repair_config(
        self, signal: BaseException, config: Config, *, caller_graphs: bool
    ) -> Config | None:
        """``repair`` for the signals that a knob or a plan raised."""
        env = CompileEnvironment.current()
        env_state = cute_env_state(env)
        if isinstance(signal, ScanViewsUnplaced):
            if signal.root_id in env_state.unplaced_scan_views:
                return None
            env_state.unplaced_scan_views |= {signal.root_id}
            return config
        if isinstance(signal, LanesTurned):
            if signal.loops <= env_state.turned_lane_loops:
                return None
            env_state.turned_lane_loops |= signal.loops
            return config
        if type(signal) in (exc.BackendUnsupported, FragmentLayoutDeclined):
            if caller_graphs or env_state.runtime_reduction_lanes is not True:
                return None
            if any(
                slot.runtime_extent and slot.override_persistent and chunk is None
                for slot, chunk in zip(
                    env.config_spec.reduction_loops,
                    config.reduction_loops,
                    strict=False,
                )
            ):
                return None
            log.debug("regenerating with guarded reduction lanes: %s", signal)
            env_state.runtime_reduction_lanes = False
            return config
        if isinstance(signal, RegisterTileUnsupported):
            if env_state.register_tile_disabled:
                return None
            log.debug("regenerating with the rolled reduction lane: %s", signal)
            if not caller_graphs:
                retried = env.config_spec.normalized_config(
                    config, _cute_register_tiles=False
                )
                if retried.config != config.config:
                    log.debug(
                        "the retry loops the reduction: reduction_loops=%s",
                        retried.reduction_loops,
                    )
                    config = retried
            env_state.register_tile_disabled = True
            return config
        if isinstance(signal, VloopSinkNotApplied):
            if caller_graphs:
                return None
            return vloop_sink_off_config(config)
        if isinstance(signal, FragmentMmaNotApplied):
            # The fragment rewrite is a late AST pass like the unroll: the
            # knob-off run reuses the caller's graphs.
            return fragment_mma_off_config(config)
        if isinstance(signal, RingMmaNotApplied):
            # The ring rewrite is a late AST pass like the fragment one.
            return ring_mma_off_config(config)
        if isinstance(signal, LaneUnrollNotApplied):
            return lane_unroll_off_config(config)
        if isinstance(signal, WholeTileProductsTooLarge):
            env_state.scalar_whole_tile_roots |= {signal.root_id}
            return config
        if isinstance(signal, RegisterLayoutRefused):
            log.debug("regenerating with staged values: %s", signal.__cause__)
            return register_layout_off_config(config)
        if isinstance(signal, PacketScanRefused):
            log.debug("regenerating with the lanes of the other scans: %s", signal)
            env_state.packet_scans_disabled = True
            return config
        if isinstance(signal, PhysicalViewRequired):
            if signal.site in env_state.physical_view_sites:
                return None
            env_state.physical_view_sites |= {signal.site}
            return config
        if not isinstance(signal, VloopSinkLayoutRefused):
            return None
        if caller_graphs or env_state.vloop_sink_reduction_layout_disabled:
            return None
        log.debug("regenerating with the default thread layout: %s", signal)
        env_state.vloop_sink_reduction_layout_disabled = True
        return config


REGENERATION = CuteRegeneration()
