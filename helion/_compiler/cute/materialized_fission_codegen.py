"""Code generation for proven materialized regions of one BoundKernel.

Every region gets a single-root DeviceFunction, but all regions keep the owning
environment and guards. Proven pointwise regions can override the owning PID
schedule and omit the native-matmul-only compile option. Graph IDs and
memory-hint positions stay global.
Generated stage modules are loaded once through PyCodeCache; the outer source
contains their full source and allocates shared outputs once before launching.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import hashlib
from typing import TYPE_CHECKING
from typing import cast

import torch

from ...exc import InvalidConfig
from ...language import _tracing_ops
from ...language.reduce_ops import _reduce
from ...language.scan_ops import _associative_scan
from ..active_blocks import active_block_ids
from ..ast_extension import ExtendedAST
from ..ast_extension import LoopType
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..device_ir import KernelPhase
from ..device_ir import RootGraphInfo
from ..host_function import HostFunction
from ..inductor_lowering import ReductionLowering
from ..output_header import get_needed_import_lines
from .hoist_warp_reduce import refuse_reductions_left_in_a_kernel
from .host_zero_fills import lower_host_zero_fills
from .phase_load_policies import project_load_policies
from .state import cute_env_state
from .state import rendered_lane_reduces
from .tcgen05_config import facts
from .tcgen05_constants import TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY
from .tcgen05_constants import TCGEN05_AUX_LOAD_MODE_CONFIG_KEY
from .tcgen05_constants import TCGEN05_AUX_LOAD_MODES_STAGED
from .tcgen05_constants import TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY
from .tcgen05_constants import TCGEN05_REGION_PID_TYPES_CONFIG_KEY
from .tcgen05_constants import TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from ...runtime.config import Config
    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo
    from .materialized_fission import MaterializedFissionPlan
    from .tcgen05.merged_phase_sync import MergedPhaseSyncPlan
    from .tcgen05_config import CuteTcgen05Config


_MEMORY_COUNTERS = (
    "atomic_op_index",
    "device_load_index",
    "device_load_cache_modifier_index",
    "device_store_index",
    "device_store_cache_modifier_index",
    "device_memory_op_index",
)


_WARP_ROLE_SELECTOR = "cute.arch.make_warp_uniform(cute.arch.warp_idx())"


def _is_griddepcontrol_wait(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and ast.unparse(stmt.value.func) == "cute.arch.griddepcontrol_wait"
    )


def _loads_through_atom(node: ast.AST, atom: str) -> bool:
    """Whether ``node`` issues a TMA load through ``atom``.

    ``cute.copy(atom, ...)`` is the one statement that reads operand memory
    through a TMA atom; ``tma_partition`` and ``prefetch_descriptor`` also
    name the atom but read layout and descriptor metadata only.
    """
    return any(
        isinstance(call, ast.Call)
        and ast.unparse(call.func) == "cute.copy"
        and bool(call.args)
        and isinstance(call.args[0], ast.Name)
        and call.args[0].id == atom
        for call in ast.walk(node)
    )


def _dependent_load_before_wait(body: list[ast.stmt], atom: str) -> bool:
    """Whether a load through ``atom`` in ``body`` runs before any wait.

    Statements execute in source order, so a ``griddepcontrol_wait`` at the
    top level of ``body`` covers every later statement of that body.  A wait
    nested in a branch or loop body covers only the rest of that body: a load
    after the nested block still needs a wait of its own.  Any other compound
    statement holding a load fails closed.
    """
    for stmt in body:
        if _is_griddepcontrol_wait(stmt):
            return False
        if isinstance(stmt, (ast.If, ast.While, ast.For)):
            if any(
                _dependent_load_before_wait(nested, atom)
                for nested in (stmt.body, stmt.orelse)
            ):
                return True
            continue
        if _loads_through_atom(stmt, atom):
            return True
    return False


def _tma_role_waits_before_dependent_loads(device: ast.FunctionDef, atom: str) -> bool:
    """Whether the TMA-load role waits on the producer grid ahead of ``atom``.

    Every load through the dependent operand's atom must sit in one warp-role
    block ``if <warp selector> == <n>:`` of the device function, and inside
    it, in the one-shot and the ``while ... is_valid_tile`` layouts alike, a
    ``griddepcontrol_wait`` must dominate the first such load.
    """
    roles = [stmt for stmt in device.body if _loads_through_atom(stmt, atom)]
    if len(roles) != 1:
        return False
    role = roles[0]
    if not (
        isinstance(role, ast.If)
        and not role.orelse
        and isinstance(role.test, ast.Compare)
        and ast.unparse(role.test.left) == _WARP_ROLE_SELECTOR
        and len(role.test.ops) == 1
        and isinstance(role.test.ops[0], ast.Eq)
    ):
        return False
    return not _dependent_load_before_wait(role.body, atom)


def project_flat_stage_pid(config: Config) -> None:
    """Project a validated resident launch onto ConfigSpec's flat PID policy."""
    config.config["pid_type"] = "flat"
    config.config.pop("num_sm_multiplier", None)
    config.config.pop("maxnreg", None)


def _restore_row_stats_stage0_seed(
    result: Config, state: CuteTcgen05Config | None
) -> None:
    """Restore ``row_stats_reduction_seed``'s Stage-0 vector width and thread
    count when ``ConfigGeneration.flatten -> unflatten`` stripped them to
    unsearched defaults (``1`` / ``0`` or absent), clamping cleanly against any
    explicit rolled ``reduction_loops`` value."""
    tc_state = (
        state
        if state is not None
        else CompileEnvironment.current().config_spec._cute_tcgen05_config
    )
    red_seed = tc_state.row_stats_reduction_seed
    if red_seed is None:
        return
    (
        rl_len,
        rl_idx,
        nt_len,
        nt_idx,
        seed_threads,
        vw_len,
        vw_idx,
        seed_vec,
        _seed_rl,
    ) = red_seed
    rls = result.config.get("reduction_loops")
    cur_rl = (
        rls[rl_idx]
        if (isinstance(rls, list) and len(rls) == rl_len and 0 <= rl_idx < rl_len)
        else None
    )
    eff_vec = seed_vec
    if isinstance(cur_rl, int) and cur_rl > 0 and cur_rl % eff_vec != 0:
        eff_vec = 1
    if vw_idx >= 0 and eff_vec > 1:
        raw_vw = result.config.get("cute_vector_widths")
        if raw_vw is None:
            vw_list = [1] * vw_len
            vw_list[vw_idx] = eff_vec
            result.config["cute_vector_widths"] = vw_list
        elif isinstance(raw_vw, list) and len(raw_vw) == vw_len and raw_vw[vw_idx] == 1:
            vw_list = list(raw_vw)
            vw_list[vw_idx] = eff_vec
            result.config["cute_vector_widths"] = vw_list
    if nt_idx >= 0 and seed_threads > 0:
        eff_threads = seed_threads
        if isinstance(cur_rl, int) and cur_rl > 0:
            eff_threads = min(eff_threads, max(1, cur_rl // eff_vec))
            while eff_threads > 32 and cur_rl % (eff_threads * eff_vec) != 0:
                eff_threads //= 2
            if cur_rl % (eff_threads * eff_vec) != 0:
                eff_threads = 0
        if eff_threads > 0:
            raw_nt = result.config.get("num_threads")
            if raw_nt is None:
                nt_list = [0] * nt_len
                nt_list[nt_idx] = eff_threads
                result.config["num_threads"] = nt_list
            elif (
                isinstance(raw_nt, list)
                and len(raw_nt) == nt_len
                and raw_nt[nt_idx] == 0
            ):
                nt_list = list(raw_nt)
                nt_list[nt_idx] = eff_threads
                result.config["num_threads"] = nt_list


def _stage_config(
    config: Config,
    plan: MaterializedFissionPlan,
    stage_index: int,
    stage: HostFunction | None = None,
    *,
    releases_dependents_at_entry: bool = False,
) -> Config:
    from .cute_mma_dag import MMA_DAG_KEYS

    # Ordinary materialized stages need no MMA owner or ambient environment.
    # Even inactive MMA fields are projected when present, so siblings never
    # inherit another phase's ownership-specific options.
    if any(key in config.config for key in MMA_DAG_KEYS):
        spec = CompileEnvironment.current().config_spec
        mma_phase = spec.cute_mma_dag_phase_index
        if mma_phase is not None:
            from .autotune.mma_dag_surface import _normalize_mma_dag_owned_fields

            config = copy.deepcopy(config)
            if stage_index != mma_phase:
                for key in MMA_DAG_KEYS:
                    config.config.pop(key, None)
            elif config.get("cute_mma_dag", "off") != "off":
                policies = config.get("load_eviction_policies")
                if isinstance(policies, list):
                    config.config["load_eviction_policies"] = project_load_policies(
                        policies, spec.cute_mma_dag_phase_eviction_map
                    )
                _normalize_mma_dag_owned_fields(spec, config.config)
    pointwise = stage_index in plan.pointwise_region_indices
    row_stats = stage_index in plan.row_stats_region_indices
    project_ffi = (pointwise or row_stats) and (
        config.get(TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY) is True
    )
    has_region_stages = any(
        key in config.config
        for key in (
            "tcgen05_region_ab_stages",
            "tcgen05_region_c_stages",
            "tcgen05_region_split_k",
        )
    )
    fanout = config.get("tcgen05_epilogue_fanout") == "shared"
    # The stage that releases its dependents at entry (the materialized-PDL
    # producer) has to stay an ordinary launch.  Launched as a programmatic
    # dependent itself it would start, and release the consumer, while the
    # kernels ahead of it still run, and the consumer's TMA role loads the
    # ordinary operand ahead of its own wait.  ``cute_pdl`` never reaches it.
    drop_pdl = releases_dependents_at_entry and config.get("cute_pdl") is True
    region_pid_types = config.get(TCGEN05_REGION_PID_TYPES_CONFIG_KEY)
    # The exact-shape auxiliary mechanisms are projected per GEMM launch of a
    # materialized chain (``region_launch_config``: inert on a launch without
    # such an operand); a bundle without them, region keys or the shared
    # fanout renders the whole-kernel config as is.
    aux_mechanisms = (
        config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY) in TCGEN05_AUX_LOAD_MODES_STAGED
        or bool(config.get(TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY))
        or config.get(TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY) is True
    )
    state: CuteTcgen05Config | None = None
    positions: tuple[int, ...] = ()
    if region_pid_types is not None or has_region_stages or fanout or aux_mechanisms:
        state = CompileEnvironment.current().config_spec._cute_tcgen05_config
        # One entry per GEMM launch; launches without a native MMA (plain
        # barrier phases) have no entry.
        if state.materialized_matmul_block_ids:
            positions = state.materialized_matmul_region_indices
    gemm_launch = stage_index in positions
    if (
        not gemm_launch
        and not row_stats
        and "cute_pointwise_pid_type" not in config.config
        and not project_ffi
        and not has_region_stages
        and not fanout
        and not drop_pdl
        and region_pid_types is None
    ):
        return config
    result = copy.deepcopy(config)
    if drop_pdl:
        result.config.pop("cute_pdl")
    if region_pid_types is not None:
        # An ordered barrier chain: normalization admitted the knob only with
        # a complete region schedule, two-CTA or one-CTA.  A persistent GEMM
        # launch runs that schedule's static persistent pipeline under its
        # entry (clustered on the CTA pair); every other launch (the SIMT
        # phases, a GEMM left ``inherit``) stays the flat one-CTA launch the
        # chain's ``pid_type`` names and sheds the cluster coordinates, which
        # only the clustered launches own.
        assert config.pid_type == "flat", config.pid_type
        assert isinstance(region_pid_types, list) and len(region_pid_types) == len(
            positions
        )
    for kind in ("ab", "c"):
        region_stages = config.get(f"tcgen05_region_{kind}_stages")
        if region_stages is not None:
            assert isinstance(region_stages, list) and len(region_stages) == len(
                positions
            )
            assert all(
                type(count) is int and 0 <= count <= 16 for count in region_stages
            )
    owns_pair: bool | None = None
    if fanout:
        assert stage is not None and state is not None
        active = stage.device_ir.codegen_active_block_ids
        assert active is not None
        owns_pair = any(
            set(pair.block_ids).issubset(active) for pair in state.epilogue_fanout_plans
        )
    if gemm_launch:
        # A native GEMM launch of a materialized chain renders the config the
        # normalizer judged for it: its region's pid type, cluster and ring
        # depths, its share of the shared fanout, and the exact-shape
        # auxiliary mechanisms only where it has such an operand.
        assert state is not None
        result.config = facts.region_launch_config(
            state,
            result.config,
            positions.index(stage_index),
            owns_fanout_pair=owns_pair,
        )
    else:
        result.config.pop(TCGEN05_REGION_PID_TYPES_CONFIG_KEY, None)
        if region_pid_types is not None:
            result.config["tcgen05_cluster_m"] = 1
            result.config["tcgen05_cluster_n"] = 1
            result.config["tcgen05_cta_group"] = "auto"
        for kind in ("ab", "c"):
            # Launches without an entry keep the shared knobs.
            result.config.pop(f"tcgen05_region_{kind}_stages", None)
        result.config.pop("tcgen05_region_split_k", None)
        if fanout and not owns_pair:
            result.config.pop("tcgen05_epilogue_fanout")
            result.config.pop("tcgen05_aux_load_placement", None)
            if result.config.get("tcgen05_c_acquire_placement") == "before_store":
                result.config.pop("tcgen05_c_acquire_placement")
    # This option belongs to the bundle, not either emitted stage. In
    # particular, the native consumer keeps its original scheduling config.
    pid_type = result.config.pop("cute_pointwise_pid_type", "inherit")
    if row_stats or (pointwise and pid_type == "flat"):
        project_flat_stage_pid(result)
    if row_stats and result.get("tcgen05_tile_n", 0) != 0:
        result.config["tcgen05_tile_n"] = 0
    if row_stats:
        _restore_row_stats_stage0_seed(result, state)
    if project_ffi:
        result.config[TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY] = False
    return result


def _region_graph_ids(
    graphs: list[GraphInfo], root_id: int, *, allow_conditionals: bool = False
) -> frozenset[int]:
    pending = [root_id]
    result: set[int] = set()
    while pending:
        graph_id = pending.pop()
        assert graph_id not in result, "fission regions cannot share nested graphs"
        result.add(graph_id)
        for node in graphs[graph_id].graph.nodes:
            if node.target is _tracing_ops._if:
                assert allow_conditionals, "unproved conditional fission region"
                for child_id, slot in ((node.args[1], 3), (node.args[2], 4)):
                    assert isinstance(child_id, int)
                    captures = node.args[slot]
                    assert isinstance(captures, (tuple, list))
                    assert len(captures) == len(
                        list(graphs[child_id].graph.find_nodes(op="placeholder"))
                    ), "conditional capture arity changed"
                    pending.append(child_id)
            if _tracing_ops.is_for_loop_target(node.target) or node.target in (
                _reduce,
                _associative_scan,
            ):
                child = node.args[0]
                assert isinstance(child, int)
                pending.append(child)
    return frozenset(result)


def stage1_graphs_and_reduction_block_ids(
    device_ir: DeviceIR,
    plan: MaterializedFissionPlan,
) -> tuple[list[GraphInfo], set[int]] | None:
    """Return ``(stage1_graphs, stage1_reduction_block_ids)`` for the single
    non-row-stats consumer stage of a ``row_stats_fission`` plan, or ``None``."""
    row_stats_roots = set(plan.row_stats_region_indices)
    stage1_roots = [
        root_gid
        for idx, root_gid in enumerate(device_ir.root_ids)
        if idx not in row_stats_roots
    ]
    if len(stage1_roots) != 1:
        return None
    stage1_gids = _region_graph_ids(device_ir.graphs, stage1_roots[0])
    target_graphs = [g for g in device_ir.graphs if g.graph_id in stage1_gids]
    stage1_red_bids = {
        lw.block_index
        for gi in target_graphs
        for n in gi.graph.nodes
        if isinstance((lw := n.meta.get("lowering")), ReductionLowering)
        and lw.block_index is not None
    }
    return target_graphs, stage1_red_bids


def is_single_consumer_row_stats_fission(
    device_ir: DeviceIR | None,
    plan: MaterializedFissionPlan | None,
    *,
    graph: torch.fx.Graph | None = None,
) -> bool:
    """Whether ``device_ir`` is a ``row_stats_fission`` plan with one
    separately-launched Stage-1 consumer root (and optionally whether ``graph``
    belongs to that Stage-1 root)."""
    if device_ir is None or plan is None or not plan.row_stats_region_indices:
        return False
    stage1 = stage1_graphs_and_reduction_block_ids(device_ir, plan)
    if stage1 is None:
        return False
    if graph is None:
        return True
    return any(g.graph is graph for g in stage1[0])


def _empty_graph(graph_id: int) -> RootGraphInfo:
    graph = torch.fx.Graph()
    graph.output(None)
    return RootGraphInfo(graph_id, graph)


def _stage_graphs(
    graphs: list[GraphInfo], graph_ids: frozenset[int], root_id: int
) -> list[GraphInfo]:
    """``graphs`` with only those of ``graph_ids`` left, their root in phase 0."""
    result = [
        graph if graph.graph_id in graph_ids else _empty_graph(graph.graph_id)
        for graph in graphs
    ]
    root = result[root_id]
    assert isinstance(root, RootGraphInfo)
    result[root_id] = dataclasses.replace(root, phase_index=0)
    return result


def _stage_host(
    host: HostFunction,
    root: ast.For,
    stage_index: int,
    graphs: list[GraphInfo],
    graph_ids: frozenset[int],
    plan: MaterializedFissionPlan,
) -> HostFunction:
    assert isinstance(root, ExtendedAST)
    copied_root = root.copy()
    copied_root._root_id = 0
    definition = dataclasses.replace(
        host.definition,
        name=f"{host.name}__region_{stage_index}",
        body=[
            *host.body[: plan.root_index],
            cast("ast.For", copied_root),
            *host.body[plan.root_index + plan.region_count :],
        ],
    )
    stage = HostFunction(definition, host.location)
    stage.compiler_state = host.compiler_state
    stage.local_types = host.local_types
    # The next stage reads what this one materializes: not scratch, and the
    # wrapper's to fill (``zero_fill_launches_apply``).
    stage.partial_program = True
    ir = copy.copy(host.device_ir)
    stage.device_ir = ir
    ir.host_function = stage
    ir.root_ids = [host.device_ir.root_ids[stage_index]]
    ir.grid_block_ids = [host.device_ir.grid_block_ids[stage_index]]
    ir.task_families = [host.device_ir.task_families[stage_index]]
    ir.phases = [KernelPhase([0], [cast("ast.For", copied_root)])]
    ir.implicit_dependency_starts = frozenset()
    ir.tile_dependency_graph = None
    root_id = ir.root_ids[0]
    ir.graphs = _stage_graphs(graphs, graph_ids, root_id)
    # A computed fragment reduces whole axes: it starts from the graphs of the
    # kernel, not from the chunks that ``graphs`` may have rolled them into.
    unrolled = host.device_ir.graphs
    ir.unrolled_graphs = _stage_graphs(
        unrolled,
        _region_graph_ids(unrolled, root_id, allow_conditionals=True),
        root_id,
    )
    with stage:
        ir.codegen_active_block_ids = active_block_ids(
            ir.graphs,
            ir.grid_block_ids[0],
            CompileEnvironment.current(),
            include_literal_slices=True,
        )
    return stage


def _capture_allocations(host_def: ast.FunctionDef, names: tuple[str, ...]) -> None:
    """Replace generated stage allocations with required keyword captures."""
    captures = set(names)
    host_def.body = [
        stmt
        for stmt in host_def.body
        if not (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id in captures
        )
    ]
    for stmt in host_def.body:
        if isinstance(stmt, ast.Return):
            stmt.value = None
    host_def.args.kwonlyargs.extend(ast.arg(arg=name) for name in names)
    host_def.args.kw_defaults.extend(None for name in names)


def _module_source(module: ast.Module) -> str:
    # Unparse strips compiler-owned AST metadata without copying FakeTensors.
    return (
        "from __future__ import annotations\n\n"
        + ast.unparse(ast.fix_missing_locations(module))
        + "\n"
    )


def generate_materialized_fission(
    func: HostFunction,
    config: Config,
    emit_repro_caller: bool,
    plan: MaterializedFissionPlan,
    *,
    store_transform: Callable[..., ast.AST] | None = None,
    load_transform: Callable[..., ast.AST] | None = None,
    extra_params: list[str] | None = None,
    allow_conditionals: bool = False,
    merged_phase_sync_plans: Sequence[object] | None = None,
) -> ast.Module:
    from ..generate_ast import emit_main_def
    from ..generate_ast import generate_ast
    from .execution_plans import VloopSinkLayoutRefused
    from .sink_vector_loops import VloopSinkNotApplied
    from .sink_vector_loops import vloop_sink_off_config

    env = CompileEnvironment.current()
    env_state = cute_env_state(env)
    roots = func.body[plan.root_index : plan.root_index + plan.region_count]
    assert len(func.device_ir.root_ids) == len(roots) == plan.region_count
    assert all(
        isinstance(root, ast.For)
        and isinstance(root, ExtendedAST)
        and root._loop_type is LoopType.GRID
        for root in roots
    )
    graphs = func.device_ir.build_codegen_graphs(config)
    memory_counters = dict.fromkeys(_MEMORY_COUNTERS, 0)
    prefix: list[ast.AST] = []
    resolved_plans: list[dict[str, object]] = []
    module_loads: list[ast.stmt] = []
    calls: list[ast.AST] = []
    kernels: list[ast.expr] = []
    generated_return: ast.Return | None = None
    claimed_graphs: set[int] = set()
    used_names = {
        node.id
        for stmt in func.body
        for node in ast.walk(stmt)
        if isinstance(node, ast.Name)
    }
    used_names.update(arg.arg for arg in func.args.args)
    used_names.update(extra_params or ())

    pdl_roots = env.config_spec._cute_tcgen05_config.materialized_operand_pdl_roots
    if not config.get("tcgen05_materialized_pdl", False):
        pdl_roots = None

    tcgen05_state = env.config_spec._cute_tcgen05_config

    def generate_stage(
        stage: HostFunction,
        stage_config: Config,
        stage_index: int,
        *,
        releases_dependents_at_entry: bool,
    ) -> ast.Module:
        # A GEMM launch's codegen reads that launch's facts where it asks for
        # "the" GEMM's (``CuteTcgen05Config.render_region``).
        positions = tcgen05_state.materialized_matmul_region_indices
        previous = tcgen05_state.render_region
        previous_sync = env_state.active_merged_phase_sync
        tcgen05_state.render_region = (
            positions.index(stage_index) if stage_index in positions else None
        )
        env_state.active_merged_phase_sync = (
            cast("MergedPhaseSyncPlan", merged_phase_sync_plans[stage_index])
            if merged_phase_sync_plans is not None
            and stage_index < len(merged_phase_sync_plans)
            else None
        )
        try:
            return generate_ast(
                stage,
                _stage_config(
                    stage_config,
                    plan,
                    stage_index,
                    stage,
                    releases_dependents_at_entry=releases_dependents_at_entry,
                ),
                False,
                store_transform=store_transform,
                load_transform=load_transform,
                extra_params=extra_params,
                _codegen_graphs=stage.device_ir.graphs,
                _memory_counters=memory_counters,
                _host_prefix=prefix if stage_index == 0 else None,
            )
        finally:
            tcgen05_state.render_region = previous
            env_state.active_merged_phase_sync = previous_sync

    for stage_index, root in enumerate(roots):
        assert isinstance(root, ast.For)
        graph_ids = _region_graph_ids(
            graphs,
            func.device_ir.root_ids[stage_index],
            allow_conditionals=allow_conditionals,
        )
        assert not claimed_graphs.intersection(graph_ids)
        claimed_graphs.update(graph_ids)
        stage = _stage_host(func, root, stage_index, graphs, graph_ids, plan)
        root_id = func.device_ir.root_ids[stage_index]
        releases_at_entry = pdl_roots is not None and root_id == pdl_roots[0]
        stage_config = config
        layout_disabled = env_state.vloop_sink_reduction_layout_disabled
        try:
            while True:
                try:
                    module = generate_stage(
                        stage,
                        stage_config,
                        stage_index,
                        releases_dependents_at_entry=releases_at_entry,
                    )
                    break
                except VloopSinkNotApplied:
                    # ``cute_vloop_sink`` shaped this stage's code (its thread
                    # layout, a flattened tile's index) but sank nothing.  The
                    # knob must not change the code by itself, so regenerate
                    # exactly the knob-off stage.
                    if not stage_config.get("cute_vloop_sink", False):
                        raise
                    stage_config = vloop_sink_off_config(stage_config)
                except VloopSinkLayoutRefused:
                    # Codegen refused the tile-first layout the knob laid this
                    # stage's reduction out in: regenerate the stage with the
                    # default layout and the knob still on.
                    if env_state.vloop_sink_reduction_layout_disabled:
                        raise
                    env_state.vloop_sink_reduction_layout_disabled = True
                # From graphs the knob-on layout planning has not annotated.
                stage = _stage_host(
                    func,
                    root,
                    stage_index,
                    func.device_ir.build_codegen_graphs(stage_config),
                    graph_ids,
                    plan,
                )
        finally:
            env_state.vloop_sink_reduction_layout_disabled = layout_disabled
        # The stages so far are device functions of one kernel.
        refuse_reductions_left_in_a_kernel(rendered_lane_reduces())
        if (
            stage_index == env.config_spec.cute_mma_dag_phase_index
            and config.get("cute_mma_dag", "off") != "off"
        ):
            # MMA-DAG emits its loads directly, bypassing the ordinary
            # lowering that advances this global counter. Reserve its slots
            # so later SIMT stages read their own cache policies. The other
            # memory counters have no consumers in CuTe's load/store lowering.
            memory_counters["device_load_index"] += len(
                env.config_spec.cute_mma_dag_phase_load_slots
            )
        if releases_at_entry:
            # Every launched CTA must release the dependent grid, including
            # persistent CTAs with no work. Keep this ahead of all entry guards.
            device = next(
                stmt
                for stmt in module.body
                if isinstance(stmt, ast.FunctionDef)
                and stmt.name == f"_helion_{stage.name}"
            )
            device.body.insert(
                0, statement_from_string("cute.arch.griddepcontrol_launch_dependents()")
            )
            # Releasing ahead of everything else is only sound for an
            # ordinary launch, one that started after its predecessors
            # completed; ``_stage_config`` keeps ``cute_pdl`` away from this
            # stage and no native plan of a pointwise stage launches with it.
            assert not any(
                isinstance(stmt, ast.Assign)
                and ast.unparse(stmt.targets[0])
                == f"{device.name}._helion_cute_use_pdl"
                for stmt in module.body
            )
        if pdl_roots is not None and root_id == pdl_roots[1]:
            ab_plans = [
                item
                for item in env_state.resolved_wrapper_plans
                if item["kind"] == "tcgen05_ab_tma"
            ]
            device = next(
                stmt
                for stmt in module.body
                if isinstance(stmt, ast.FunctionDef)
                and stmt.name == f"_helion_{stage.name}"
            )
            # The consumer must launch with the programmatic dependency AND its
            # TMA role must wait on it before its first load of the
            # materialized operand (the ordinary operand's initial loads may
            # precede the wait); the static persistent role-local builder
            # emits that wait for the paired TWO family and, on request, for
            # the plain one-CTA family.
            consumer_ok = False
            if len(ab_plans) == 1:
                ab_plan = ab_plans[0]
                atom_a, _tensor_a, atom_b, _tensor_b = cast(
                    "list[str]", ab_plan["kernel_args"]
                )
                dependent_atom = atom_b if pdl_roots.dependent_side == "rhs" else atom_a
                consumer_ok = (
                    ab_plan.get("use_pdl") is True
                    and ab_plan["cluster_n"] == 1
                    and (
                        (
                            ab_plan.get("use_2cta_instrs", ab_plan["bm"] == 256)
                            and ab_plan["cluster_m"] == 2
                        )
                        or (
                            not ab_plan.get("use_2cta_instrs", False)
                            and ab_plan["cluster_m"] == 1
                        )
                    )
                    and _tma_role_waits_before_dependent_loads(device, dependent_atom)
                )
            if not consumer_ok:
                raise InvalidConfig(
                    "materialized operand PDL requires the emitted native TMA "
                    "consumer whose TMA role waits on the dependency before its "
                    "first load of the materialized operand"
                )
        resolved_plans.extend(env_state.resolved_wrapper_plans)
        host_def = next(
            stmt
            for stmt in module.body
            if isinstance(stmt, ast.FunctionDef) and stmt.name == stage.name
        )
        # Retain the exact generated return expression before captures are
        # removed. All stage host functions originally saw the same return.
        returns = [stmt for stmt in host_def.body if isinstance(stmt, ast.Return)]
        assert len(returns) == 1
        if generated_return is None:
            assert isinstance(returns[0], ExtendedAST)
            generated_return = cast("ast.Return", returns[0].copy())
        _capture_allocations(host_def, plan.materialized_names)
        module_name = f"_helion_cute_region_{stage_index}_module"
        while module_name in used_names:
            module_name += "_"
        used_names.add(module_name)
        stage_source = _module_source(module)
        load_statement = ast.Assign(
            targets=[ast.Name(id=module_name, ctx=ast.Store())],
            value=ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id="PyCodeCache", ctx=ast.Load()),
                    attr="load",
                    ctx=ast.Load(),
                ),
                args=[ast.Constant(value=stage_source)],
                keywords=[],
            ),
        )
        calls.append(
            ast.Expr(
                value=ast.Call(
                    func=ast.Attribute(
                        value=ast.Name(id=module_name, ctx=ast.Load()),
                        attr=stage.name,
                        ctx=ast.Load(),
                    ),
                    args=[
                        ast.Name(id=arg.arg, ctx=ast.Load())
                        for arg in host_def.args.args
                    ],
                    keywords=[
                        ast.keyword(arg=name, value=ast.Name(id=name, ctx=ast.Load()))
                        for name in ("_launcher", *plan.materialized_names)
                    ],
                )
            )
        )
        kernels.append(
            ast.Attribute(
                value=ast.Name(id=module_name, ctx=ast.Load()),
                attr=f"_helion_{stage.name}",
                ctx=ast.Load(),
            )
        )
        source_hash_statement = ast.Assign(
            targets=[
                ast.Attribute(
                    value=kernels[-1],
                    attr="_helion_cute_source_hash",
                    ctx=ast.Store(),
                )
            ],
            value=ast.Constant(value=hashlib.sha256(stage_source.encode()).hexdigest()),
        )
        module_loads.extend((load_statement, source_hash_statement))
    env_state.resolved_wrapper_plans = resolved_plans
    assert generated_return is not None
    # The stages saw one root each, so the wrapper's shared allocations are
    # proven against the whole kernel: a zero-filled workspace one phase
    # stores completely and a later phase reads needs no memset.
    prefix = lower_host_zero_fills(func, prefix, env, config)
    for name in plan.materialized_names:
        assert (
            sum(
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and stmt.targets[0].id == name
                for stmt in prefix
            )
            == 1
        ), f"shared allocation {name} must be emitted exactly once"
    host_def = func.codegen_function_def(
        [*prefix, *calls, generated_return], extra_params=extra_params
    )
    metadata = ast.Assign(
        targets=[
            ast.Attribute(
                value=ast.Name(id=func.name, ctx=ast.Load()),
                attr="_helion_cute_kernels",
                ctx=ast.Store(),
            )
        ],
        value=ast.Tuple(elts=kernels, ctx=ast.Load()),
    )
    # Every stage launches its kernel on every call (the benchmark timers read
    # the count: ``benchmarking._launches_several_kernels``). A generator that
    # merges the stage launches into one drops it (``drop_launch_count``).
    launches = ast.Assign(
        targets=[
            ast.Attribute(
                value=ast.Name(id=func.name, ctx=ast.Load()),
                attr="_helion_cute_launches",
                ctx=ast.Store(),
            )
        ],
        value=ast.Constant(value=len(kernels)),
    )
    result = ast.Module(
        body=[
            *func.codegen_imports(),
            statement_from_string("from torch._inductor.codecache import PyCodeCache"),
            *module_loads,
            host_def,
            metadata,
            launches,
            *(
                [func.codegen_call_function(), emit_main_def()]
                if emit_repro_caller
                else []
            ),
        ],
        type_ignores=[],
    )
    prepend_missing_imports(result)
    return result


def drop_launch_count(module: ast.Module, host_name: str) -> None:
    """Drop the ``_helion_cute_launches`` assignment that
    ``generate_materialized_fission`` gives the host function ``host_name``,
    for a generator that replaces the stage launches of ``module`` with one
    launch: a host without the count makes one launch per call."""
    module.body = [
        stmt
        for stmt in module.body
        if not (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Attribute)
            and isinstance(stmt.targets[0].value, ast.Name)
            and stmt.targets[0].value.id == host_name
            and stmt.targets[0].attr == "_helion_cute_launches"
        )
    ]


def prepend_missing_imports(module: ast.Module) -> None:
    """Prepend the library imports ``module`` reads but does not already
    import (the generated wrapper modules of the multi-kernel generators)."""
    existing = {
        ast.unparse(statement)
        for statement in module.body
        if isinstance(statement, (ast.Import, ast.ImportFrom))
    }
    module.body[:0] = [
        statement_from_string(line)
        for line in get_needed_import_lines(module)
        if line not in existing
    ]
