"""The root-exit lane pipeline of a CuTe device loop (``Backend.lower_owned_lane_loop``).

Role: device-body pass (the root-exit pipeline).  ``GenerateAST`` leaves a root loop with the rendered
body in ``codegen.device_function.body``; this runs, in order, the resident
materializations, the lifting of row copies, the pruned-owner resolution, the
lane-loop sinking into uniform branches, the nested-reduction normalization, the owner validation,
the lane / serial-loop interchange, the two-pass lane split, the marker
restore, the chunk-recurrence hoist and the grid vector-loop sink; a lane
loop kept whole by the interchange or split, including a loop around a
nested reduction, is checked right after it (``place_kept_lane_loops``).  The
order is a compatibility invariant (each pass recognizes the shapes the
previous ones leave behind); the pipeline replaces the
``backend.name == "cute"`` block ``GenerateAST.visit_For`` used to hold.
``sink_root_vector_loops`` is the grid vector-loop sink (the vloop-sink
tests patch it on this module); ``reject_lane_reads_without_lane_loops`` is
the end-of-codegen check of a root whose lane loops a collective matmul
suppressed (``CuteBackend.after_device_codegen``).
"""

from __future__ import annotations

import dataclasses
import itertools
from typing import TYPE_CHECKING
from typing import cast

from ...ast_extension import clone_ast
from ...ast_read_writes import ReadWrites
from ...ast_read_writes import dead_assignment_elimination
from ...ast_read_writes import dead_expression_elimination
from ...compile_environment import CompileEnvironment
from ...device_function import TensorArg
from ...host_function import HostFunction
from ...runtime_tensor_guards import tensors_have_proven_disjoint_storage
from ...tile_strategy import _rename_groups
from .. import target_facts
from .._ast_pass_utils import helpers_trusted
from ..passes.hoist_chunk_recurrence import hoist_lane_invariant_chunk_recurrence
from ..passes.pipeline import _reload_modes
from ..register_tile_admission import RegisterTileOptions
from ..tile_bounds import SerialRangeFacts
from .defer_tile_reductions import defer_tile_reductions
from .markers import has_lane_reduce_markers
from .markers import restore_unprocessed_lane_reduce_markers
from .markers import validate_lane_reduce_owners
from .nest_check import launch_grid
from .nest_check import thread_axis_sizes
from .nest_check import waits_for_threads
from .owner_guards import _scalar_uniform_names
from .owner_guards import block_dim_definitions
from .placement import place_kept_lane_loops
from .placement import place_register_tile_accesses
from .row_copies import check_row_copies
from .row_copies import lift_row_copies
from .row_copies import separate_scan_stores
from .row_copies import with_copies_apart
from .split import interchange_lane_outside_serial_reductions
from .split import sink_lane_loops_into_uniform_branches
from .split import split_atomic_sweeps
from .split import split_lane_loop_reductions
from .tile_trips import serialize_tile_lane_trips

if TYPE_CHECKING:
    import ast

    from ...backend import Backend
    from ...device_function import DeviceFunction
    from ...generate_ast import GenerateAST


def _observed_disjoint_pairs(fn: DeviceFunction) -> set[frozenset[str]]:
    """Prove the read and write sweeps of a computed row independent.

    A subscript or reshape observes a view of its base or an independent
    copy. For disjointness either may use a proof about the base. A host
    factory has the allocation itself as its base. Neither its representative
    strides nor the proxy's synthetic storage prove anything here.
    """
    env = CompileEnvironment.current()
    if not env.host_layout_bases or env.host_changed_tensor_storage:
        return set()
    host = HostFunction.current()
    roots = {}
    bases = {}
    observed = set()
    for arg in fn.arguments:
        if not isinstance(arg, TensorArg):
            continue
        value = arg.fake_value
        origin = host.tensor_to_origin.get(value)
        if origin is None or (root := origin.root_rw_name()) is None:
            continue
        roots[arg.name] = root
        if (base := env.host_layout_bases.get(value.untyped_storage())) is not None:
            observed.add(arg.name)
            value = base
        bases[arg.name] = value
    return {
        frozenset((left, right))
        for left, right in itertools.combinations(bases, 2)
        if (left in observed or right in observed)
        and roots[left] != roots[right]
        and tensors_have_proven_disjoint_storage(env, bases[left], bases[right])
    }


def run_root_lane_passes(codegen: GenerateAST) -> None:
    """Lower the owned lane loops of ``codegen.device_function.body`` in place."""

    # First interchange any ``for LANE: ... for MB: ...`` nest
    # whose inner serial loop carries lane-reduce markers into a
    # lane-outside-mb accumulator nest plus a lane-inside-mb
    # reduction nest; then split the (now inner) lane loops into
    # the two-pass accumulate/finalize/consume structure.
    proven_disjoint_pairs = codegen.device_function.proven_disjoint_tensor_pairs()
    fn = codegen.device_function
    if (
        fn.cute_state.lanes.resident_sequence_regions
        or fn.cute_state.lanes.resident_reduction_layouts
    ):
        from ..resident_reductions import ResidentPassContext

        resident_context = ResidentPassContext.for_device_function(
            fn,
            extra_params=codegen._extra_params,
            disjoint_pairs=proven_disjoint_pairs,
        )
        if fn.cute_state.lanes.resident_sequence_regions:
            from ..resident_sequence import materialize_resident_sequences

            fn.body = materialize_resident_sequences(
                list(fn.body),
                regions=fn.cute_state.lanes.resident_sequence_regions,
                context=resident_context,
                resident=fn.config.config.get("cute_reduction_sequence") == "resident",
            )
        if fn.cute_state.lanes.resident_reduction_layouts:
            from ..resident_reductions import ResidentReductionOptions
            from ..resident_reductions import materialize_resident_reductions
            from ..thread_budget import shared_memory_budget_bytes

            modes = _reload_modes(fn, CompileEnvironment.current())
            options = dataclasses.replace(
                ResidentReductionOptions.from_config(fn.config),
                reload_blocks=frozenset(
                    block_id for block_id, mode in modes.items() if mode == "gmem"
                ),
                stage_once_blocks=frozenset(
                    block_id
                    for block_id, mode in modes.items()
                    if mode in ("auto", "gmem")
                ),
            )
            if options.pipelined:
                capability = (
                    CompileEnvironment.current().config_spec.target_device_capability
                )
                options = dataclasses.replace(
                    options,
                    shared_memory_budget=shared_memory_budget_bytes(),
                    static_memory_limit=target_facts.static_smem_limit(capability),
                )
            # It runs no lane past a row.
            with helpers_trusted():
                fn.body = materialize_resident_reductions(
                    list(fn.body),
                    layouts=fn.cute_state.lanes.resident_reduction_layouts,
                    context=resident_context.with_reduction_facts(fn),
                    options=options,
                    require_proof=True,
                )
    from ..nested_lane_reductions import normalize_nested_lane_reductions
    from ..nested_lane_reductions import resolve_pruned_lane_owners
    from ..reduction_threads import note_warp_reductions

    lane_rename_groups = {
        name: aliases[0]
        for name, aliases in codegen.device_function._variable_renames.items()
    }
    # The kernel arguments are uniform across the CTA, and so are the
    # scalars the preamble computes from them and the block's index (the
    # bounds of a persistent grid loop).  The passes below copy the set
    # before extending it, and it seeds the scalar rule that alone proves
    # a loop's iterator (``_uniform_names_within``).
    lane_argument_names = {
        *(argument.name for argument in codegen.device_function.arguments),
        *codegen._extra_params,
    }
    lane_uniform_names = _scalar_uniform_names(
        codegen.device_function.preamble, lane_argument_names, lane_rename_groups
    )
    split_atomic_sweeps(
        fn.body,
        lane_rename_groups,
        fn.cute_state.uniform_comparison_marker,
        uniform_names=lane_uniform_names,
    )
    # The passes below rewrite, validate or restore
    # ``_helion_lane_reduce`` markers and leave a body without
    # any unchanged: scan for them once instead of in each.
    lane_markers = has_lane_reduce_markers(codegen.device_function.body)
    block_dims = block_dim_definitions(codegen.launch_thread_axis_sizes())
    if lane_markers:
        codegen.device_function.body = lift_row_copies(
            codegen.device_function,
            _rename_groups(codegen.device_function),
            proven_disjoint_pairs,
        )
        proven_disjoint_pairs.update(_observed_disjoint_pairs(fn))
        resolve_pruned_lane_owners(
            list(codegen.device_function.body),
            codegen.device_function.cute_state.lanes.reshape_lane_fallbacks,
            physical_fallbacks=codegen.device_function.cute_state.lanes.reshape_physical_fallbacks,
            uniform_names=lane_uniform_names,
            rename_groups=lane_rename_groups,
        )
        note_warp_reductions(codegen.device_function.body, fn.cute_state.lanes)
        codegen.device_function.body = sink_lane_loops_into_uniform_branches(
            list(codegen.device_function.body),
            uniform_names=lane_uniform_names,
            rename_groups=lane_rename_groups,
            proven_disjoint_tensor_pairs=proven_disjoint_pairs,
        )
        codegen.device_function.body = normalize_nested_lane_reductions(
            list(codegen.device_function.body),
            uniform_names=lane_uniform_names,
            proven_disjoint_tensor_pairs=proven_disjoint_pairs,
            proven_tensor_stride_values=codegen.device_function.proven_tensor_stride_values(),
            rename_groups=lane_rename_groups,
            scalar_definitions=block_dims,
        )
        # A one-thread tile's lane loop holding a vector row's reductions
        # becomes a serial loop of rows: the validation refuses the lane loop.
        serialize_tile_lane_trips(
            list(codegen.device_function.body),
            constexpr_value=codegen.device_function.resolved_int_constexpr,
            rename_groups=lane_rename_groups,
            new_var=codegen.device_function.new_var,
        )
        validate_lane_reduce_owners(list(codegen.device_function.body))
    codegen.device_function.body = interchange_lane_outside_serial_reductions(
        list(codegen.device_function.body),
        proven_disjoint_tensor_pairs=proven_disjoint_pairs,
        protected_names={
            alias
            for name, aliases in codegen.device_function._variable_renames.items()
            if any(alias != name for alias in aliases)
            for alias in (name, *aliases)
        },
        proven_tensor_stride_values=(
            codegen.device_function.proven_tensor_stride_values()
        ),
        range_facts=SerialRangeFacts.for_device_function(codegen.device_function)
        if lane_markers
        else None,
        rename_groups=lane_rename_groups,
        new_var=codegen.device_function.new_var,
    )
    # The interchange only moves markers that already exist
    # (``_interchange_one_lane_loop`` keeps a nest without
    # one as is), so the scan above still decides.
    if lane_markers:
        # Reading a tile mask skips a statement in the lanes past the tile's
        # end without making its values depend on the lane
        # (``LaneScope.masks``).
        tile_masks = frozenset[str]().union(
            *(
                strategy.tile_mask_names()
                for strategy in codegen.device_function.tile_strategy.strategies
            )
        )
        # A lane loop the interchange kept whole, ahead of the split, which
        # may clone it into the branches of a guard.  Like the nest check
        # of a body under construction, the check keys memory on the
        # argument that owns the storage: a load through one view of it
        # meets a store through another.
        codegen.device_function.body = place_kept_lane_loops(
            list(codegen.device_function.body),
            rename_groups=_rename_groups(codegen.device_function),
            masks=tile_masks,
        )
        validate_lane_reduce_owners(list(codegen.device_function.body))
        knobs = codegen.device_function.config.config
        codegen.device_function.body = split_lane_loop_reductions(
            list(codegen.device_function.body),
            uniform_names=lane_uniform_names,
            proven_disjoint_tensor_pairs=proven_disjoint_pairs,
            proven_tensor_stride_values=(
                codegen.device_function.proven_tensor_stride_values()
            ),
            rename_groups={
                name: aliases[0]
                for name, aliases in codegen.device_function._variable_renames.items()
            },
            running_sums=codegen.device_function.cute_state.lanes.matmul_running_sums,
            register_tile_options=RegisterTileOptions(
                warp_fold=knobs.get("cute_register_tile_warp_fold") is True,
                cooperative_fold=(
                    knobs.get("cute_register_tile_cooperative_fold") is True
                ),
                store_first=knobs.get("cute_register_tile_store_first") is True,
            ),
            scalar_definitions=block_dims,
            # The barrier proof does not follow the persistent grid loops
            # (``_every_thread_scope``): it starts from the arguments alone.
            every_thread_names=lane_argument_names,
        )
        # Reject any owned marker without a proved lowering, so an
        # incomplete per-lane input cannot stand in for a reduction.
        codegen.device_function.body = restore_unprocessed_lane_reduce_markers(
            list(codegen.device_function.body)
        )
        # Check what else a loop kept by the split repeats, including
        # loops around reductions the split lowered in an inner loop.
        codegen.device_function.body = place_kept_lane_loops(
            list(codegen.device_function.body),
            rename_groups=_rename_groups(codegen.device_function),
            masks=tile_masks,
            proven_disjoint_tensor_pairs=with_copies_apart(
                list(codegen.device_function.body),
                _rename_groups(codegen.device_function),
                proven_disjoint_pairs,
            ),
        )
        if knobs.get("cute_defer_tile_reduce") is True:
            # Combine a carried tile sum across the threads once, after its
            # device loop, instead of once per tile.
            codegen.device_function.body = defer_tile_reductions(
                list(codegen.device_function.body),
                lane_rename_groups,
                constexpr_values=static_constexpr_values(codegen),
                new_var=codegen.device_function.new_var,
            )
    if fn.cute_state.lanes.stores_before_scan:
        separate_scan_stores(fn, _rename_groups(fn), proven_disjoint_pairs)
    check_row_copies(list(fn.body), _rename_groups(fn))
    if slices := fn.cute_state.lanes.full_slice_lanes:
        fn.body = place_register_tile_accesses(
            list(fn.body),
            slices.keys(),
            _rename_groups(fn),
            proven_disjoint_pairs,
            thread_axis_sizes(fn),
            waits=waits_for_threads(),
            grid=launch_grid(),
        )
    # Restructure chunked-recurrence ``for chunk: for lane:``
    # nests whose matmul ``dot_acc`` running-sum needs the
    # lane-invariant rescale / chunk-entry stores / final combine
    # hoisted to run once per chunk (gdn_fwd_h).
    codegen.device_function.body = hoist_lane_invariant_chunk_recurrence(
        list(codegen.device_function.body),
        rename_groups={
            name: aliases[0]
            for name, aliases in codegen.device_function._variable_renames.items()
        },
        running_sums=codegen.device_function.cute_state.lanes.matmul_running_sums,
        required=codegen.device_function.cute_state.lanes.chunk_recurrence_running_sums,
    )
    # Interchange a grid constexpr vector loop into the serial
    # reduction nest it wraps (column sums): one vector load
    # per row, V register accumulators, one grouped combine.
    if codegen.device_function.config.config.get("cute_vloop_sink") is True:
        sink_root_vector_loops(codegen)


def static_constexpr_values(codegen: GenerateAST) -> dict[str, int]:
    """The device function's constexprs that are static ints, as its block
    sizes are, by name."""
    return {
        name: value
        for name in codegen.device_function._constexpr_args
        if (value := codegen.device_function.resolved_int_constexpr(name)) is not None
    }


def sink_root_vector_loops(codegen: GenerateAST) -> None:
    """Interchange a grid constexpr vector loop into the serial reduction nest
    it wraps (``cute_vloop_sink``); raises ``VloopSinkNotApplied`` when the knob
    shaped the code (``vloop_sink_shaped_code``) but nothing was sunk."""
    from ..sink_vector_loops import VloopSinkNotApplied

    cute_state = codegen.device_function.cute_state
    fired = False
    unrolled = False
    if cute_state.lanes.vloop_sink_wrappers:
        from ..promote_output_axis import launches_traced_tensors
        from ..sink_vector_loops import sink_grid_vector_loops

        codegen.device_function.body, fired, unrolled = sink_grid_vector_loops(
            list(codegen.device_function.body),
            wrappers=cute_state.lanes.vloop_sink_wrappers,
            loads=cute_state.lanes.vloop_sink_loads,
            rename_groups={
                name: aliases[0]
                for name, aliases in codegen.device_function._variable_renames.items()
            },
            lane_unroll=cast(
                "int",
                codegen.device_function.config.config.get("cute_lane_unroll", 1),
            ),
            new_var=codegen.device_function.new_var,
            tensor_dtypes={
                arg.name: arg.fake_value.dtype
                for arg in codegen.device_function.arguments
                if isinstance(arg, TensorArg)
            },
            proven_disjoint_tensor_pairs=(
                codegen.device_function.proven_disjoint_tensor_pairs()
            ),
            stores=cute_state.lanes.vloop_sink_stores,
            wide_packet_hints=codegen.device_function.config.cute_wide_packet_hints,
            # The static block sizes: the chunk-base proofs read their
            # factors.
            constexpr_values=static_constexpr_values(codegen),
            traced_tensors=launches_traced_tensors(codegen.device_function),
        )
        cute_state.lanes.vloop_sink_unrolled = unrolled
    if not fired and cute_state.lanes.vloop_sink_shaped_code:
        # The knob shaped the code but nothing was sunk.  The
        # knob must not change the code by itself, so start over with it
        # off (``generate_ast`` or the owner of the codegen graphs
        # regenerates the knob-off code).
        raise VloopSinkNotApplied


def reject_lane_reads_without_lane_loops(
    body: list[ast.AST], lane_names: set[str], dce_vars: list[str], *, backend: Backend
) -> None:
    """Refuse a kernel that reads a lane-loop definition of a root whose lane
    loops a collective matmul suppressed.

    That root's body is emitted once per thread, so only statements over
    values uniform across the tile can stay: a per-element load or store
    beside the matmul (``out2[tile_m, tile_n] = x[tile_m, tile_n]``) would read
    an index that nothing defines any more.  Dead compiler temporaries are
    dropped first, as the kernel's dead-code elimination will.  Runs once
    codegen is done, after the checks the epilogue chains defer.
    """
    live = cast("list[ast.AST]", clone_ast(body))
    dead_assignment_elimination(live, dce_vars)
    dead_expression_elimination(live)
    read = set(ReadWrites.from_list(live).reads)
    if missing := sorted(read & lane_names):
        raise backend.unsupported(
            "statements beside a collective matmul read per-element tile "
            f"coordinates ({', '.join(missing)}) that only the root lane loops "
            "the collective path removes define; only values uniform across "
            "the tile can be read or written there",
        )
