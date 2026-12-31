"""Prove and schedule a whole contiguous int32 prefix (one CTA per row)."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch.fx import Node

from ...language import _tracing_ops
from ...language import memory_ops
from ...language import scan_ops
from ...runtime.config import Config
from ..compile_environment import CompileEnvironment
from ..emitter_protocols import RootEmitter
from ..runtime_tensor_guards import tensor_pairs_with_proven_disjoint_storage
from ..variable_origin import GridOrigin
from .lane_memory_order import unversioned_aot_holds_the_code

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo
    from ..generate_ast import GenerateAST

THREADS = (128, 256)
# Bound the number of live prefix values in registers on either seed.
MAX_ITEMS = 16


@dataclass(frozen=True)
class _Scan:
    source: torch.Tensor
    destination: torch.Tensor
    axis: int
    grid_axis: int
    rows: int
    width: int
    exclusive: bool


def _match(
    env: CompileEnvironment,
    ir: DeviceIR,
    graphs: Sequence[GraphInfo],
    *,
    allow_unbound: bool,
) -> _Scan | None:
    from ..device_ir import HelperFunctionGraphInfo
    from .input_view_layout import pointer_preserving_views
    from .scan_analysis import additive_scan_helper

    if (
        not env.settings.static_shapes
        or len(ir.root_ids) != 1
        or len(ir.grid_block_ids[0]) != 1
    ):
        return None
    (grid,) = ir.grid_block_ids[0]
    if grid in ir.noncanonical_task_origin_block_ids:
        return None
    nodes = list(graphs[ir.root_ids[0]].graph.nodes)
    stores = [n for n in nodes if n.target is memory_ops.store]
    if len(stores) != 1 or stores[0] is not nodes[-2] or nodes[-1].args != (None,):
        return None
    store = stores[0]
    if store.kwargs or any(arg is not None for arg in store.args[3:]):
        return None
    dest, indices, value = store.args[:3]
    if not isinstance(value, Node):
        return None
    exclusive = value.target is torch.ops.aten.sub.Tensor
    if exclusive:
        if len(value.args) != 2 or value.kwargs:
            return None
        scan = value.args[0]
    else:
        scan = value
    if (
        not isinstance(scan, Node)
        or scan.target is not scan_ops._associative_scan
        or scan.kwargs
    ):
        return None
    helper_id, load, dim, reverse, tuple_input = scan.args
    if (
        dim not in (0, -1)
        or reverse
        or tuple_input
        or not isinstance(helper_id, int)
        or not isinstance(helper := graphs[helper_id], HelperFunctionGraphInfo)
        or not additive_scan_helper(helper)
        or not isinstance(load, Node)
        or load.target is not memory_ops.load
        or load.kwargs
        or any(arg is not None for arg in load.args[2:])
        or (exclusive and value.args[1] is not load)
        or load.args[1] != indices
    ):
        return None
    src = load.args[0]
    if not (
        isinstance(src, Node)
        and isinstance(dest, Node)
        and src.target is dest.target is _tracing_ops._host_tensor
        and isinstance(x := src.meta.get("val"), torch.Tensor)
        and isinstance(y := dest.meta.get("val"), torch.Tensor)
        and x.dtype is y.dtype is torch.int32
        and x.ndim == y.ndim
        and x.ndim in (1, 2)
        and isinstance(indices, (tuple, list))
        and len(indices) == x.ndim
        and indices[-1] == slice(None)
        and isinstance(tile := load.meta.get("val"), torch.Tensor)
        and tile.ndim == 1
        and (axis := env.get_block_id(tile.size(0))) is not None
        and env.traced_strides_hold(x)
        and env.traced_strides_hold(y)
    ):
        return None
    known = env.static_kernel_tensor_extent
    width = known(x.size(-1))
    if (
        width is None
        or not min(THREADS) <= width <= max(THREADS) * MAX_ITEMS
        or known(y.size(-1)) != width
    ):
        return None
    if known(x.stride(-1)) != 1 or known(y.stride(-1)) != 1:
        return None
    size = env.block_sizes[grid].size
    grid_size = known(size) if isinstance(size, (int, torch.SymInt)) else None
    allowed = {src, dest, load, scan, value, store, nodes[-1]}
    if x.ndim == 2:
        row = indices[0]
        if not (
            isinstance(row, Node)
            and row.target is _tracing_ops._get_symnode
            and isinstance(idx := row.meta.get("val"), torch.SymInt)
            and ir.host_function is not None
            and (origin := ir.host_function.expr_to_origin.get(idx._sympy_()))
            is not None
            and type(origin.origin) is GridOrigin
            and origin.origin.block_id == grid
            and grid_size is not None
            and 0 < grid_size < 2**31
            and grid_size == known(x.size(0)) == known(y.size(0))
            and isinstance(pitch := known(y.stride(0)), int)
            and pitch >= width
        ):
            return None
        allowed.add(row)
    elif grid_size != 1:
        return None
    # The width, grid and non-overlapping rows were proved on fake tensors.
    # A dynamic host view or metadata mutation can change them before launch.
    if (
        set(nodes) != allowed
        or pointer_preserving_views(require_keyed_geometry=True) is None
        or not tensor_pairs_with_proven_disjoint_storage(
            env, {src: x, dest: y}, allow_unbound=allow_unbound
        )
    ):
        return None
    return _Scan(x, y, axis, grid, grid_size, width, exclusive)


def _packet_aligned(
    env: CompileEnvironment, tensor: torch.Tensor, *, bound: bool
) -> bool:
    from .gathered_softmax import aligned_packets
    from .input_view_layout import pointer_preserving_input_base

    if not aligned_packets(
        env, tensor, 16, require_bound_pointer=bound, dtype=torch.int32
    ):
        return False
    # Static input fakes may start at storage offset zero. Their alignment
    # only transfers to an input view when the host view path preserves the
    # pointer (an absolute as_strided offset can change it).
    origins = env.tensor_storage_provenance(tensor)
    return (
        env.tensor_input_source(tensor) is not None
        or (origins is not None and len(origins) == 1 and origins[0][1])
        or pointer_preserving_input_base(env, tensor) is not None
    )


def add_blocked_scan_seeds(
    env: CompileEnvironment, ir: DeviceIR, seeds: list[Config]
) -> list[Config]:
    spec = env.config_spec
    if (
        not spec.cute_scan_sites
        or spec.unversioned_aot_bundle
        or not ir.root_ids
        or ir.host_function is None
    ):
        return seeds
    with contextlib.ExitStack() as stack:
        # Seeds are made under the binding's environment and outside any
        # (``compiler_seed_configs`` called directly); the proofs read the
        # current one.
        if CompileEnvironment.has_current():
            assert CompileEnvironment.current() is env
        else:
            stack.enter_context(env)
        stack.enter_context(ir.host_function)
        plan = _match(env, ir, ir.graphs, allow_unbound=True)
        if plan is None or plan.axis not in spec.num_threads.valid_block_ids():
            return seeds
        packet = (
            4
            if all(
                _packet_aligned(env, t, bound=False)
                for t in (plan.source, plan.destination)
            )
            else 1
        )
    result = []
    for threads in THREADS:
        if threads <= plan.width <= threads * MAX_ITEMS:
            result.append(
                Config(
                    num_threads=[
                        threads if plan.axis in item.block_ids else 1
                        for item in spec.num_threads
                    ],
                    cute_lane_layouts=["blocked"] * len(spec.cute_lane_layouts),
                    cute_vector_widths=[
                        packet if plan.axis in item.block_ids else 1
                        for item in spec.cute_vector_widths
                    ],
                    pid_type="flat",
                )
            )
    return [*seeds[:1], *result, *seeds[1:]]


@dataclass(frozen=True)
class BlockedScanEmitter(RootEmitter):
    name: str = "blocked_scan"

    def plan(self, codegen: GenerateAST) -> _Scan | None:
        cfg = codegen.device_function.config
        if (
            cfg.pid_type != "flat"
            or cfg.get("cute_tiles_per_block", 1) != 1
            or cfg.get("cute_scan_warp_totals") is False
            or any(cfg.load_eviction_policies)
            or cfg.get("cute_store_policy", "default") != "default"
            or not any(n in THREADS for n in cfg.num_threads)
            or codegen.store_transform is not None
            or codegen.load_transform is not None
            or (root := codegen.current_root_graph_info) is None
        ):
            return None
        env = CompileEnvironment.current()
        if not env.config_spec.cute_scan_sites or unversioned_aot_holds_the_code(env):
            return None
        ir = codegen.host_function.device_ir
        if ir.root_ids != [root.graph_id]:
            return None
        return _match(env, ir, codegen.codegen_graphs, allow_unbound=False)

    def emit(self, codegen: GenerateAST, plan: object) -> bool:
        scan = cast("_Scan", plan)
        fn = codegen.device_function
        cfg = fn.config
        env = CompileEnvironment.current()
        spec = env.config_spec
        threads = spec.num_threads.config_get(cfg.num_threads, scan.axis, 0)
        layout = spec.cute_lane_layouts.config_get(
            cast("list[str]", cfg.config.get("cute_lane_layouts", [])),
            scan.axis,
            "blocked",
        )
        vec = spec.cute_vector_widths.config_get(
            cast("list[int]", cfg.config.get("cute_vector_widths", [])), scan.axis, 1
        )
        grid = codegen.current_grid_state
        if (
            threads not in THREADS
            or not threads <= scan.width <= threads * MAX_ITEMS
            or layout != "blocked"
            or grid is None
            or fn.resolved_block_size(scan.grid_axis) != 1
        ):
            return False
        packet = (
            4
            if vec >= 4
            and all(
                _packet_aligned(env, t, bound=True)
                for t in (scan.source, scan.destination)
            )
            else 1
        )
        row = (
            grid.strategy.grid_origin_var(scan.grid_axis)
            if scan.source.ndim == 2
            else 0
        )
        src = fn.tensor_arg(scan.source).name
        dst = fn.tensor_arg(scan.destination).name
        # The helper copies Int32 elements whatever the launched tensors
        # hold. A raw launch of the compiled host function takes new tensors
        # without a rebind; the launcher holds both to the compiled type.
        fn.cute_state.tcgen05.compiled_dtypes[src] = "cutlass.Int32"
        fn.cute_state.tcgen05.compiled_dtypes[dst] = "cutlass.Int32"
        helper = fn.module_helper_name(
            "_helion_blocked_prefix", "_helion_blocked_prefix_sum"
        )
        codegen.ensure_module_statements(
            f"from helion._compiler.cute.device.blocked_prefix import blocked_prefix as {helper}"
        )
        fn.cute_state.lanes.owned_root_block_dims = (threads, 1, 1)
        codegen.add_statement(
            f"{helper}({src}, {dst}, {row}, {scan.source.ndim}, {scan.rows}, {scan.width}, {threads}, {packet}, {scan.exclusive})"
        )
        return True

    def decline(self, codegen: GenerateAST, plan: object) -> None:
        return None
