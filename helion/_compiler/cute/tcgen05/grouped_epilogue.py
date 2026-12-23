"""Grouped tcgen05 worklist pointwise epilogues and scatter-add sinks.

Composes arbitrary pure-pointwise FX DAGs over the tcgen05 accumulator(s),
per-group/per-column row vectors (``b[group, col]`` / ``b[col]``), and per-row
scalars (``rw[row]``) directly onto ``pointwise_epilogue.lower_fx_dag_to_tensorssa``
and ``emit_fx_dag``. Supports both:
- TMA-stored grouped epilogues (single-B and dual-B shared-A), and
- D-less vectorized ``red.global.add.v4.f32`` scatter-add sinks
  (``hl.atomic_add(out, [tok[row], col], torch.where(valid[:, None], ..., 0.0))``),
  whose T2R epilogue walk is emitted in ``store_epilogue.py``.
"""

from __future__ import annotations

import ast
import dataclasses
import math
from typing import TYPE_CHECKING
from typing import Literal

import torch
from torch.fx import Node

from ....language import _tracing_ops
from ....language import atomic_ops
from ....language import memory_ops
from ....language import view_ops
from ....language._gelu_tanh_approx import _gelu_erf
from ....language._gelu_tanh_approx import _gelu_tanh_approx
from ...ast_extension import statement_from_string
from ...compile_environment import CompileEnvironment
from ...inductor_lowering import PointwiseLowering
from ..cute_fx_walk import build_inner_outputs_index_from_graphs
from ..cute_fx_walk import walk_carrier_to_tcgen05_matmul
from ..device_state import Tcgen05Orientation
from ..register_loads import host_storages_may_alias
from .pointwise_epilogue import LoweredFxDag
from .pointwise_epilogue import PointwiseInputSpec
from .pointwise_epilogue import emit_fx_dag
from .pointwise_epilogue import is_tensorssa_dtype
from .pointwise_epilogue import lower_fx_dag_to_tensorssa

if TYPE_CHECKING:
    from collections.abc import Callable

    from ...device_function import DeviceFunction
    from ...generate_ast import GenerateAST
    from ..device_state import CuteTcgen05GroupedPlan
    from ..device_state import CuteTcgen05StoreValue

GROUPED_EPILOGUE_RUNTIME = "_helion_tc_gepi"
_GROUPED_EPILOGUE_RUNTIME_IMPORT = (
    "import helion._compiler.cute._tcgen05_grouped_epilogue_runtime as "
    f"{GROUPED_EPILOGUE_RUNTIME}"
)


@dataclasses.dataclass(frozen=True, eq=False)
class GroupedAuxLoadSpec:
    """One auxiliary global load entering a grouped worklist epilogue."""

    node: Node
    tensor: torch.Tensor
    kind: Literal["group_rowvec", "rowvec", "row_scalar"]


@dataclasses.dataclass(frozen=True, eq=False)
class GroupedWorklistEpiloguePlan:
    """Validated grouped worklist pointwise epilogue (TMA store or scatter-add)."""

    sink_node: Node
    sink_kind: Literal["store", "scatter_add"]
    output_tensor: torch.Tensor
    aux_loads: tuple[GroupedAuxLoadSpec, ...]
    mn_dag: LoweredFxDag
    nm_dag: LoweredFxDag
    dag_root: Node
    owned_nodes: frozenset[Node]
    carrier_node: Node
    second_carrier_node: Node | None = None
    scatter_index_node: Node | None = None
    scatter_index_tensor: torch.Tensor | None = None


def _is_positive_zero_literal(node: object) -> bool:
    """Whether ``node`` is a literal exact ``+0.0`` (matching ``atomic_ops``)."""
    if isinstance(node, (int, float)) and not isinstance(node, bool):
        return node == 0 and math.copysign(1.0, float(node)) > 0
    if (
        isinstance(node, Node)
        and node.op == "call_function"
        and node.target is torch.ops.aten.scalar_tensor.default
        and node.args
    ):
        val = node.args[0]
        return (
            isinstance(val, (int, float))
            and not isinstance(val, bool)
            and val == 0
            and math.copysign(1.0, float(val)) > 0
        )
    return False


def _is_broadcast_2d_view(node: Node, *, axis: Literal["row", "col"]) -> Node | None:
    """Unwrap ``x[None, :]`` / ``x.unsqueeze(0)`` (``col``) or
    ``x[:, None]`` / ``x.unsqueeze(1)`` (``row``) or ``expand``."""
    if node.op != "call_function":
        return None
    if node.target is view_ops.subscript and len(node.args) == 2:
        src, idx = node.args
        if isinstance(src, Node) and isinstance(idx, list | tuple) and len(idx) == 2:
            if (
                axis == "col"
                and idx[0] is None
                and isinstance(idx[1], slice)
                and idx[1] == slice(None)
            ):
                return src
            if (
                axis == "row"
                and isinstance(idx[0], slice)
                and idx[0] == slice(None)
                and idx[1] is None
            ):
                return src
    if node.target is torch.ops.aten.unsqueeze.default and len(node.args) == 2:
        src, dim = node.args
        if isinstance(src, Node) and type(dim) is int:
            if axis == "col" and dim in (0, -2):
                return src
            if axis == "row" and dim in (1, -1):
                return src
    if node.target is torch.ops.aten.expand.default and node.args:
        src = node.args[0]
        if isinstance(src, Node):
            return src
    return None


def _matches_valid_2d(mask: object, valid_m: Node) -> bool:
    if not isinstance(mask, Node):
        return False
    # Unwrap any ``expand`` chain and require an explicit row broadcast
    # (``valid[:, None]`` or ``unsqueeze(1)``) at its base so neither a bare
    # ``valid.expand(...)`` nor nested ``valid.expand(...).expand_as(...)``
    # (column broadcasts) can match.
    while mask.op == "call_function" and mask.target is torch.ops.aten.expand.default:
        if not mask.args or not isinstance(mask.args[0], Node):
            return False
        mask = mask.args[0]
    return _is_broadcast_2d_view(mask, axis="row") is valid_m


def _add_owned_valid_2d_nodes(
    mask: object, valid_m: Node, extra_owned: set[Node]
) -> None:
    cur: object = mask
    while isinstance(cur, Node) and cur is not valid_m:
        extra_owned.add(cur)
        if (
            cur.op == "call_function"
            and cur.target is torch.ops.aten.expand.default
            and cur.args
            and isinstance(cur.args[0], Node)
        ):
            cur = cur.args[0]
        else:
            break


def _matches_block_index(
    index_arg: object,
    block_id: int,
    *,
    exact_block_id_fn: Callable[[object], int | None],
) -> bool:
    env = CompileEnvironment.current()
    found = exact_block_id_fn(index_arg)
    return found is not None and env.canonical_block_id(
        found
    ) == env.canonical_block_id(block_id)


def _classify_aux_load(
    node: Node,
    *,
    group_index: Node,
    group_count: int,
    row_index: Node,
    valid_m: Node,
    m_size: int | torch.SymInt,
    n_size: int | torch.SymInt,
    n_block_id: int,
    exact_block_id_fn: Callable[[object], int | None],
) -> GroupedAuxLoadSpec | None:
    if node.op != "call_function" or node.target is not memory_ops.load:
        return None
    if len(node.args) < 2 or not isinstance(node.args[0], Node):
        return None
    tensor = node.args[0].meta.get("val")
    subscripts = node.args[1]
    extra_mask = node.args[2] if len(node.args) > 2 else None
    eviction_policy = node.args[3] if len(node.args) > 3 else None
    if (
        not isinstance(tensor, torch.Tensor)
        or eviction_policy is not None
        or not isinstance(subscripts, list | tuple)
        or not is_tensorssa_dtype(tensor.dtype)
        or not all(isinstance(s, int) for s in tensor.stride())
    ):
        return None
    env = CompileEnvironment.current()
    # Per-group rowvec: b[group, col_tile].
    if (
        len(subscripts) == 2
        and tensor.ndim == 2
        and extra_mask is None
        and subscripts[0] is group_index
        and _matches_block_index(
            subscripts[1], n_block_id, exact_block_id_fn=exact_block_id_fn
        )
        and env.known_equal(tensor.shape[0], group_count)
        and env.known_equal(tensor.shape[1], n_size)
        and tensor.stride(1) == 1
    ):
        return GroupedAuxLoadSpec(node=node, tensor=tensor, kind="group_rowvec")
    # Ungrouped rowvec: b[col_tile].
    if (
        len(subscripts) == 1
        and tensor.ndim == 1
        and extra_mask is None
        and _matches_block_index(
            subscripts[0], n_block_id, exact_block_id_fn=exact_block_id_fn
        )
        and env.known_equal(tensor.shape[0], n_size)
        and tensor.stride(0) == 1
    ):
        return GroupedAuxLoadSpec(node=node, tensor=tensor, kind="rowvec")
    # Per-row scalar: rw[row_index] (with extra_mask=valid_m).
    if (
        len(subscripts) == 1
        and tensor.ndim == 1
        and subscripts[0] is row_index
        and extra_mask is valid_m
        and env.known_equal(tensor.shape[0], m_size)
        and tensor.stride(0) == 1
    ):
        return GroupedAuxLoadSpec(node=node, tensor=tensor, kind="row_scalar")
    return None


def _classify_scatter_index_load(
    node: object,
    *,
    row_index: Node,
    valid_m: Node,
    m_size: int | torch.SymInt,
) -> tuple[Node, torch.Tensor] | None:
    if (
        not isinstance(node, Node)
        or node.op != "call_function"
        or node.target is not memory_ops.load
        or len(node.args) < 3
        or not isinstance(node.args[0], Node)
    ):
        return None
    tensor = node.args[0].meta.get("val")
    subscripts = node.args[1]
    extra_mask = node.args[2]
    eviction_policy = node.args[3] if len(node.args) > 3 else None
    env = CompileEnvironment.current()
    if (
        isinstance(tensor, torch.Tensor)
        and tensor.ndim == 1
        and tensor.dtype in (torch.int32, torch.int64)
        and eviction_policy is None
        and isinstance(subscripts, list | tuple)
        and len(subscripts) == 1
        and subscripts[0] is row_index
        and extra_mask is valid_m
        and env.known_equal(tensor.shape[0], m_size)
        and tensor.stride(0) == 1
    ):
        return node, tensor
    return None


def _validate_broadcast_domains(
    root: Node,
    *,
    carrier_nodes: set[Node],
    aux_by_node: dict[Node, GroupedAuxLoadSpec],
) -> bool:
    """Verify every aux broadcast matches its true axis: ``row_1d`` must enter
    2-D via ``[:, None]`` (never bare trailing 1-D), ``col_1d`` via ``[None, :]``
    or trailing 1-D, and ``expand`` only over already 2-D values."""
    domains: dict[Node, Literal["2d", "col_1d", "row_1d", "scalar"]] = dict.fromkeys(
        carrier_nodes, "2d"
    )
    for aux_node, spec in aux_by_node.items():
        domains[aux_node] = "row_1d" if spec.kind == "row_scalar" else "col_1d"
    visiting: set[Node] = set()

    def visit(node: Node) -> Literal["2d", "col_1d", "row_1d", "scalar"] | None:
        if node in domains:
            return domains[node]
        if node in visiting or node.op != "call_function":
            return None
        visiting.add(node)
        try:
            if node.target is torch.ops.aten.scalar_tensor.default:
                domains[node] = "scalar"
                return "scalar"
            if (
                node.target is _tracing_ops._new_var
                and len(node.args) == 1
                and isinstance(node.args[0], Node)
            ):
                dom = visit(node.args[0])
                if dom is None:
                    return None
                domains[node] = dom
                return dom
            for axis in ("col", "row"):
                inner = _is_broadcast_2d_view(node, axis=axis)
                if inner is not None:
                    dom = visit(inner)
                    if dom is None:
                        return None
                    if node.target is torch.ops.aten.expand.default:
                        if dom != "2d":
                            return None
                    elif (axis == "col" and dom != "col_1d") or (
                        axis == "row" and dom != "row_1d"
                    ):
                        return None
                    domains[node] = "2d"
                    return "2d"
            child_doms: list[Literal["2d", "col_1d", "row_1d", "scalar"]] = []
            for inp in node.all_input_nodes:
                d = visit(inp)
                if d is None:
                    return None
                child_doms.append(d)
            non_scalar = {d for d in child_doms if d != "scalar"}
            if "row_1d" in non_scalar and (
                "2d" in non_scalar or "col_1d" in non_scalar
            ):
                return None
            out_dom: Literal["2d", "col_1d", "row_1d", "scalar"]
            if "2d" in non_scalar:
                out_dom = "2d"
            elif "col_1d" in non_scalar:
                out_dom = "col_1d"
            elif "row_1d" in non_scalar:
                out_dom = "row_1d"
            else:
                out_dom = "scalar"
            domains[node] = out_dom
            return out_dom
        finally:
            visiting.discard(node)

    return visit(root) == "2d"


def _lower_grouped_dag(
    dag_root: Node,
    *,
    carrier_node: Node,
    second_carrier_node: Node | None,
    aux_by_node: dict[Node, GroupedAuxLoadSpec],
    orientation: Literal["mn", "nm"],
) -> LoweredFxDag | None:
    leaf_specs: dict[Node, PointwiseInputSpec] = {
        carrier_node: PointwiseInputSpec(
            name=carrier_node.name,
            fx_dtype=torch.float32,
            actual_dtype=torch.float32,
            is_tensor=True,
            operand_index=0,
        ),
    }
    op_idx = 1
    if second_carrier_node is not None:
        leaf_specs[second_carrier_node] = PointwiseInputSpec(
            name=second_carrier_node.name,
            fx_dtype=torch.float32,
            actual_dtype=torch.float32,
            is_tensor=True,
            operand_index=op_idx,
        )
        op_idx += 1
    for aux_node, spec in aux_by_node.items():
        # In M,N orientation each lane owns one row, so row_scalar is a scalar;
        # in N,M orientation 16x256b T2R spans rows and cols, so all aux loads
        # are loaded per-element into matching TensorSSA fragments.
        is_tensor = (
            True if orientation == "nm" else spec.kind in ("group_rowvec", "rowvec")
        )
        leaf_specs[aux_node] = PointwiseInputSpec(
            name=aux_node.name,
            fx_dtype=spec.tensor.dtype,
            actual_dtype=spec.tensor.dtype,
            is_tensor=is_tensor,
            operand_index=op_idx,
        )
        op_idx += 1
    node_aliases: dict[Node, Node] = {}
    seen_alias: set[Node] = set()
    stack: list[Node] = [dag_root]
    while stack:
        cur = stack.pop()
        if cur in seen_alias or cur in leaf_specs:
            continue
        seen_alias.add(cur)
        if (
            cur.op == "call_function"
            and cur.target is _tracing_ops._new_var
            and len(cur.args) == 1
            and isinstance(cur.args[0], Node)
        ):
            node_aliases[cur] = cur.args[0]
        stack.extend(cur.all_input_nodes)
    return lower_fx_dag_to_tensorssa(
        [dag_root], leaf_specs, node_aliases=node_aliases or None
    )


def analyze_grouped_worklist_epilogue(
    cg: GenerateAST,
    mma_node: Node,
    *,
    group_index: Node,
    group_count: int,
    row_index: Node,
    valid_m: Node,
    n_block_id: int,
    packed: torch.Tensor,
    weights: torch.Tensor,
    layout: torch.Tensor,
    exact_block_id_fn: Callable[[object], int | None],
    second_mma_node: Node | None = None,
    second_weights: torch.Tensor | None = None,
    expected_m: int | None = None,
    logical_n: int | None = None,
) -> GroupedWorklistEpiloguePlan | None:
    """Match a device-offset grouped worklist epilogue backed directly by
    ``pointwise_epilogue.lower_fx_dag_to_tensorssa`` (store or scatter-add)."""
    env = CompileEnvironment.current()
    if second_mma_node is None and (
        not env.settings.static_shapes or not isinstance(packed.shape[0], int)
    ):
        return None
    m_size: int | torch.SymInt = (
        expected_m if expected_m is not None else packed.shape[0]
    )

    graphs = cg.codegen_graphs
    inner_outputs = build_inner_outputs_index_from_graphs(graphs)

    carrier_node: Node | None = None
    second_carrier_node: Node | None = None
    for gi in graphs:
        for n in gi.graph.nodes:
            if n.op != "call_function" or n.target is not _tracing_ops._phi:
                continue
            if (
                carrier_node is None
                and walk_carrier_to_tcgen05_matmul(n, {mma_node}, inner_outputs)
                is mma_node
            ):
                carrier_node = n
            elif (
                second_mma_node is not None
                and second_carrier_node is None
                and walk_carrier_to_tcgen05_matmul(n, {second_mma_node}, inner_outputs)
                is second_mma_node
            ):
                second_carrier_node = n
    if carrier_node is None:
        return None
    if second_mma_node is not None and (
        second_carrier_node is None
        or second_carrier_node is carrier_node
        or second_carrier_node.graph is not carrier_node.graph
    ):
        return None

    outer_graph = carrier_node.graph
    carrier_set: set[Node] = {carrier_node}
    if second_carrier_node is not None:
        carrier_set.add(second_carrier_node)
    reachable: set[Node] = set(carrier_set)
    work = list(carrier_set)
    sinks: list[Node] = []
    while work:
        cur = work.pop()
        for user in cur.users:
            if user.graph is not outer_graph:
                return None
            if user.op == "call_function" and user.target in (
                memory_ops.store,
                atomic_ops.atomic_add,
            ):
                if user not in sinks:
                    sinks.append(user)
                continue
            if user not in reachable:
                reachable.add(user)
                work.append(user)

    if len(sinks) != 1:
        return None
    sink_node = sinks[0]
    if second_carrier_node is not None and sink_node.target is not memory_ops.store:
        return None

    sink_kind: Literal["store", "scatter_add"]
    scatter_index_node: Node | None = None
    scatter_index_tensor: torch.Tensor | None = None
    extra_owned: set[Node] = {sink_node}

    if sink_node.target is memory_ops.store:
        if len(sink_node.args) < 4 or not isinstance(sink_node.args[0], Node):
            return None
        out_tensor = sink_node.args[0].meta.get("val")
        subscripts = sink_node.args[1]
        val_node = sink_node.args[2]
        mask_node = sink_node.args[3]
        allowed_out_dtypes = (
            (torch.float16, torch.bfloat16, torch.float32)
            if second_mma_node is not None
            else (packed.dtype, torch.float32)
        )
        if (
            not isinstance(out_tensor, torch.Tensor)
            or out_tensor.ndim != 2
            or (second_mma_node is None and not isinstance(out_tensor.shape[1], int))
            or out_tensor.dtype not in allowed_out_dtypes
            or not env.known_equal(out_tensor.shape[0], m_size)
            or (
                logical_n is not None
                and not env.known_equal(out_tensor.shape[1], logical_n)
            )
            or not (
                env.known_equal(out_tensor.stride(0), out_tensor.shape[1])
                and env.known_equal(out_tensor.stride(1), 1)
            )
            or not isinstance(subscripts, list | tuple)
            or len(subscripts) != 2
            or subscripts[0] is not row_index
            or not _matches_block_index(
                subscripts[1], n_block_id, exact_block_id_fn=exact_block_id_fn
            )
            or not isinstance(val_node, Node)
            or not _matches_valid_2d(mask_node, valid_m)
        ):
            return None
        _add_owned_valid_2d_nodes(mask_node, valid_m, extra_owned)
        sink_kind = "store"
        value_root = val_node
    else:
        assert sink_node.target is atomic_ops.atomic_add
        if len(sink_node.args) < 4 or not isinstance(sink_node.args[0], Node):
            return None
        out_tensor = sink_node.args[0].meta.get("val")
        subscripts = sink_node.args[1]
        val_node = sink_node.args[2]
        sem = atomic_ops.atomic_sem(sink_node.args)
        if (
            sem != "relaxed"
            # The epilogue scatters every live row; a masked atomic is not this sink.
            or atomic_ops.atomic_extra_mask(sink_node.args) is not None
            or bool(sink_node.users)
            or not isinstance(out_tensor, torch.Tensor)
            or out_tensor.ndim != 2
            or not isinstance(out_tensor.shape[1], int)
            or out_tensor.dtype is not torch.float32
            or (
                logical_n is not None
                and not env.known_equal(out_tensor.shape[1], logical_n)
            )
            or out_tensor.stride(1) != 1
            or not isinstance(subscripts, list | tuple)
            or len(subscripts) != 2
            or not _matches_block_index(
                subscripts[1], n_block_id, exact_block_id_fn=exact_block_id_fn
            )
            or not isinstance(val_node, Node)
        ):
            return None
        tok_match = _classify_scatter_index_load(
            subscripts[0], row_index=row_index, valid_m=valid_m, m_size=m_size
        )
        if tok_match is None:
            return None
        scatter_index_node, scatter_index_tensor = tok_match
        extra_owned.add(scatter_index_node)
        if (
            val_node.op != "call_function"
            or val_node.target is not torch.ops.aten.where.self
            or len(val_node.args) != 3
            or not _matches_valid_2d(val_node.args[0], valid_m)
            or not isinstance(val_node.args[1], Node)
            or not _is_positive_zero_literal(val_node.args[2])
        ):
            return None
        extra_owned.add(val_node)
        _add_owned_valid_2d_nodes(val_node.args[0], valid_m, extra_owned)
        if isinstance(val_node.args[2], Node):
            extra_owned.add(val_node.args[2])
        sink_kind = "scatter_add"
        value_root = val_node.args[1]

    n_size: int | torch.SymInt = out_tensor.shape[1]
    aux_by_node: dict[Node, GroupedAuxLoadSpec] = {}
    dag_nodes: set[Node] = set()
    used_carriers: set[Node] = set()

    def collect(node: Node) -> bool:
        if node in carrier_set:
            used_carriers.add(node)
            return True
        if node in dag_nodes or node in aux_by_node:
            return True
        if node.graph is not outer_graph or node.op != "call_function":
            return False
        if node.target is torch.ops.aten.scalar_tensor.default:
            dag_nodes.add(node)
            return True
        if node.target is memory_ops.load:
            spec = _classify_aux_load(
                node,
                group_index=group_index,
                group_count=group_count,
                row_index=row_index,
                valid_m=valid_m,
                m_size=m_size,
                n_size=n_size,
                n_block_id=n_block_id,
                exact_block_id_fn=exact_block_id_fn,
            )
            if spec is None:
                return False
            aux_by_node[node] = spec
            return True
        bcast_src = _is_broadcast_2d_view(node, axis="col") or _is_broadcast_2d_view(
            node, axis="row"
        )
        if bcast_src is not None:
            dag_nodes.add(node)
            return collect(bcast_src)
        if node.target not in (
            _gelu_erf,
            _gelu_tanh_approx,
            _tracing_ops._new_var,
            torch.ops.aten.where.self,
        ) and not isinstance(node.meta.get("lowering"), PointwiseLowering):
            return False
        dag_nodes.add(node)
        return all(collect(inp) for inp in node.all_input_nodes)

    if not collect(value_root) or used_carriers != carrier_set:
        return None
    if aux_by_node and not isinstance(out_tensor.shape[1], int):
        # Aux-load emitters materialize static ``n_size`` bounds; symbolic N
        # stays restricted to dual-B stores without aux loads.
        return None
    if sink_kind == "store" and not aux_by_node and second_carrier_node is None:
        return None

    owned_nodes = frozenset(dag_nodes | set(aux_by_node.keys()) | extra_owned)
    if not (reachable - carrier_set).issubset(owned_nodes):
        return None
    for owned in owned_nodes:
        if owned is not sink_node and any(
            user not in owned_nodes for user in owned.users
        ):
            return None

    read_tensors: list[torch.Tensor] = [packed, weights, layout]
    if second_weights is not None:
        read_tensors.append(second_weights)
    if scatter_index_tensor is not None:
        read_tensors.append(scatter_index_tensor)
    read_tensors.extend(spec.tensor for spec in aux_by_node.values())
    if any(
        host_storages_may_alias(env, out_tensor, rd, allow_unbound=True)
        for rd in read_tensors
    ):
        return None

    if not _validate_broadcast_domains(
        value_root, carrier_nodes=carrier_set, aux_by_node=aux_by_node
    ):
        return None

    expected_out_dtype = (
        torch.float32 if sink_kind == "scatter_add" else out_tensor.dtype
    )
    val_meta = value_root.meta.get("val")
    if not isinstance(val_meta, torch.Tensor) or val_meta.dtype != expected_out_dtype:
        return None

    # Elide a redundant terminal 16-bit cast matching the TMA store dtype so
    # codegen emits one ``.to(target_dtype)`` instead of ``.to(bf16).to(f32).to(bf16)``.
    dag_root = value_root
    if (
        sink_kind == "store"
        and expected_out_dtype in (torch.bfloat16, torch.float16)
        and value_root.op == "call_function"
        and value_root.target
        in (
            torch.ops.aten._to_copy.default,
            torch.ops.prims.convert_element_type.default,
        )
        and value_root.args
        and isinstance(value_root.args[0], Node)
    ):
        inner_meta = value_root.args[0].meta.get("val")
        if isinstance(inner_meta, torch.Tensor) and inner_meta.dtype is torch.float32:
            dag_root = value_root.args[0]

    mn_dag = _lower_grouped_dag(
        dag_root,
        carrier_node=carrier_node,
        second_carrier_node=second_carrier_node,
        aux_by_node=aux_by_node,
        orientation="mn",
    )
    nm_dag = _lower_grouped_dag(
        dag_root,
        carrier_node=carrier_node,
        second_carrier_node=second_carrier_node,
        aux_by_node=aux_by_node,
        orientation="nm",
    )
    if mn_dag is None or nm_dag is None:
        return None
    if not (
        mn_dag.output_specs[dag_root].is_tensor
        and nm_dag.output_specs[dag_root].is_tensor
    ):
        return None

    return GroupedWorklistEpiloguePlan(
        sink_node=sink_node,
        sink_kind=sink_kind,
        output_tensor=out_tensor,
        aux_loads=tuple(aux_by_node.values()),
        mn_dag=mn_dag,
        nm_dag=nm_dag,
        dag_root=dag_root,
        owned_nodes=owned_nodes,
        carrier_node=carrier_node,
        second_carrier_node=second_carrier_node,
        scatter_index_node=scatter_index_node,
        scatter_index_tensor=scatter_index_tensor,
    )


def ensure_grouped_epilogue_preamble(df: DeviceFunction) -> None:
    """Import ``_tcgen05_grouped_epilogue_runtime`` at module level so
    ``referenced_helper_sources`` tracks it (and its transitive imports) in
    the disk-cache key."""
    statements = df.codegen.module_statements
    if not any(
        ast.unparse(stmt) == _GROUPED_EPILOGUE_RUNTIME_IMPORT for stmt in statements
    ):
        statements.append(statement_from_string(_GROUPED_EPILOGUE_RUNTIME_IMPORT))


def emit_grouped_epilogue_aux_and_dag(
    *,
    plan: GroupedWorklistEpiloguePlan,
    df: DeviceFunction,
    grouped: CuteTcgen05GroupedPlan,
    orientation: Tcgen05Orientation,
    bm: int,
    bn: int,
    epi_tile: str,
    thr_mma: str,
    tiled_mma: str,
    tiled_copy: str,
    epi_tidx: str,
    ttr_racc: str,
    is_two_cta: bool,
    subtile_var: str,
    indent: str,
    shared_coords: tuple[str, str, str, str, str] | None = None,
    ttr_racc_2: str | None = None,
    n_subtile_count: int = 1,
) -> tuple[list[str], list[str], str]:
    """Emit tile-setup lines, per-subtile aux loads + ``emit_fx_dag``, and final
    TensorSSA variable name matching the sink's output dtype."""
    env = CompileEnvironment.current()
    ensure_grouped_epilogue_preamble(df)
    transform = "cutlass.utils.gemm.sm100.transform_partitioned_tensor_layout"
    n_size = int(plan.output_tensor.shape[1]) if plan.aux_loads else 0
    is_mn = orientation is Tcgen05Orientation.MN

    def var(prefix: str) -> str:
        return df.new_var(f"tcgen05_gepi_{prefix}")

    if shared_coords is not None:
        coordinates, lane_m0, lane_n0, sub_m, sub_n = shared_coords
        tile_setup: list[str] = []
    elif not plan.aux_loads:
        coordinates = lane_m0 = lane_n0 = sub_m = sub_n = ""
        tile_setup = []
    else:
        coordinates = var("coords")
        lane_m0 = var("lane_m0")
        lane_n0 = var("lane_n0")
        sub_m = var("sub_m")
        sub_n = var("sub_n")
        tile_setup = []
        if is_mn:
            tile_setup.append(
                f"assert {GROUPED_EPILOGUE_RUNTIME}.lanes_own_rows({tiled_mma}, "
                f"{tiled_copy}, ({bm}, {bn}), {epi_tile}, {2 if is_two_cta else 1}, 1)"
            )
        tile_setup.append(
            f"{coordinates} = cute.flat_divide({transform}("
            f"{thr_mma}.partition_C(cute.make_identity_tensor(({bm}, {bn})))), "
            f"{epi_tile})"
        )
        if is_mn:
            tile_setup.append(
                f"{lane_m0}, {lane_n0} = {GROUPED_EPILOGUE_RUNTIME}.lane_subtile_origin("
                f"{tiled_copy}, {coordinates}, {epi_tidx}, cutlass.Int32(0))"
            )

    tile_rows = f"{grouped.cta_tile_idx_m} * cutlass.Int32({bm if is_mn else bn})"
    if is_mn and n_subtile_count > 1:
        tile_cols = (
            f"({grouped.cta_tile_idx_n} * cutlass.Int32({n_subtile_count}) + "
            f"cutlass.Int32(_tcgen05_msub)) * cutlass.Int32({bn})"
        )
    else:
        tile_cols = f"{grouped.cta_tile_idx_n} * cutlass.Int32({bn if is_mn else bm})"

    acc_loaded = var("acc")
    leaf_vars: dict[Node, str] = {plan.carrier_node: acc_loaded}
    subtile_lines: list[str] = [f"{indent}{acc_loaded} = {ttr_racc}.load()"]
    if plan.second_carrier_node is not None:
        assert ttr_racc_2 is not None
        acc2_loaded = var("acc2")
        leaf_vars[plan.second_carrier_node] = acc2_loaded
        subtile_lines.append(f"{indent}{acc2_loaded} = {ttr_racc_2}.load()")

    need_subtile_origin = False
    for aux in plan.aux_loads:
        tensor_name = df.tensor_arg(aux.tensor).name
        df.placeholder_args.add(tensor_name)
        aux_dtype = env.backend.dtype_str(aux.tensor.dtype)
        if is_mn:
            if aux.kind == "row_scalar":
                aux_val = var("rw")
                lane_row = f"{tile_rows} + {lane_m0}"
                g_row = f"{grouped.global_m_start} + {lane_row}"
                tile_setup.extend(
                    [
                        f"{aux_val} = {aux_dtype}(0)",
                        f"if {lane_row} < {grouped.problem_m}:",
                        (
                            f"    {aux_val} = ({tensor_name}.iterator + "
                            f"cutlass.Int64({g_row}) * "
                            f"cutlass.Int64({tensor_name}.layout.stride[0])).load()"
                        ),
                    ]
                )
                leaf_vars[aux.node] = aux_val
            else:
                need_subtile_origin = True
                aux_rmem = var("b_rmem")
                aux_ssa = var("b_ssa")
                tile_setup.append(
                    f"{aux_rmem} = cute.make_rmem_tensor({ttr_racc}.shape, {aux_dtype})"
                )
                subtile_lines.extend(
                    [
                        (
                            f"{indent}{GROUPED_EPILOGUE_RUNTIME}.load_rowvec_slice("
                            f"{tensor_name}, {grouped.group_idx}, {tile_cols} + {sub_n}, "
                            f"{n_size}, {aux_rmem}, {aux.kind == 'group_rowvec'!s})"
                        ),
                        f"{indent}{aux_ssa} = {aux_rmem}.load()",
                    ]
                )
                leaf_vars[aux.node] = aux_ssa
        else:
            aux_rmem = var("nm_aux_rmem")
            aux_ssa = var("nm_aux_ssa")
            tile_setup.append(
                f"{aux_rmem} = cute.make_rmem_tensor({ttr_racc}.shape, {aux_dtype})"
            )
            subtile_lines.extend(
                [
                    (
                        f"{indent}{GROUPED_EPILOGUE_RUNTIME}.load_grouped_aux_by_coords("
                        f"{tensor_name}, {tiled_copy}, {coordinates}, {epi_tidx}, "
                        f"cutlass.Int32({subtile_var}), {tile_rows}, {tile_cols}, "
                        f"{grouped.group_idx}, {grouped.global_m_start}, "
                        f"{grouped.problem_m}, {n_size}, {aux_rmem}, {aux.kind!r}, True)"
                    ),
                    f"{indent}{aux_ssa} = {aux_rmem}.load()",
                ]
            )
            leaf_vars[aux.node] = aux_ssa

    if need_subtile_origin and shared_coords is None:
        subtile_lines.insert(
            0,
            f"{indent}{sub_m}, {sub_n} = {GROUPED_EPILOGUE_RUNTIME}.lane_subtile_origin("
            f"{tiled_copy}, {coordinates}, {epi_tidx}, cutlass.Int32({subtile_var}))",
        )

    dag = plan.mn_dag if is_mn else plan.nm_dag
    root_vars = emit_fx_dag(
        dag,
        leaf_vars,
        df.new_var,
        subtile_lines,
        indent=indent,
        prefix="tcgen05_gpw",
    )
    result_var = root_vars[plan.dag_root]
    target_out_dtype = (
        torch.float32 if plan.sink_kind == "scatter_add" else plan.output_tensor.dtype
    )
    if dag.output_specs[plan.dag_root].actual_dtype != target_out_dtype:
        cast_var = var("out_cast")
        subtile_lines.append(
            f"{indent}{cast_var} = {result_var}.to({env.backend.dtype_str(target_out_dtype)})"
        )
        result_var = cast_var
    return tile_setup, subtile_lines, result_var


def render_grouped_store_epilogue_splice(
    *,
    plan: GroupedWorklistEpiloguePlan,
    df: DeviceFunction,
    grouped: CuteTcgen05GroupedPlan,
    value: CuteTcgen05StoreValue,
    tiled_copy: str,
    ttr_racc: str,
    epi_tile: str,
    epi_tidx: str,
    indent: str,
    ttr_racc_2: str | None = None,
    n_subtile_count: int = 1,
) -> tuple[list[str], str, str]:
    """Return ``(tile_setup_lines, subtile_prelude_src, result_var)`` for a
    TMA-stored grouped worklist pointwise epilogue."""
    assert plan.sink_kind == "store"
    tile_setup, subtile_lines, result_var = emit_grouped_epilogue_aux_and_dag(
        plan=plan,
        df=df,
        grouped=grouped,
        orientation=value.orientation,
        bm=value.bm,
        bn=value.source_tile_n if value.grouped_dual_b else value.bn,
        epi_tile=epi_tile,
        thr_mma=value.thr_mma,
        tiled_mma=(
            value.grouped_dual_b_tiled_mma if value.grouped_dual_b else value.tiled_mma
        ),
        tiled_copy=tiled_copy,
        epi_tidx=epi_tidx,
        ttr_racc=ttr_racc,
        is_two_cta=value.lifecycle_context.is_two_cta,
        subtile_var="_tcgen05_subtile",
        indent=indent,
        ttr_racc_2=ttr_racc_2,
        n_subtile_count=n_subtile_count,
    )
    prelude = "".join(f"{line}\n" for line in subtile_lines)
    return tile_setup, prelude, result_var
