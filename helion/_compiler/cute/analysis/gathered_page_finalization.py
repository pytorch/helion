"""Prove a complete single-page numerator can be finalized into its global sink."""

from __future__ import annotations

from dataclasses import dataclass
import math
import operator
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch.fx import Node

from ....language import _tracing_ops as ops
from ....language import creation_ops
from ....language import memory_ops
from ....language import tile_ops
from ....language import view_ops
from ...device_ir import ForLoopGraphInfo
from ...device_ir import IfGraphInfo
from ...fx_side_effects import is_impure_node
from ..memory_ops import tensor_proven_base_alignment
from ..register_loads import host_storages_may_alias
from .gathered_bf16_mma import unmasked_host_load
from .gathered_softmax import GatheredSoftmax
from .gathered_softmax import prove_gathered_softmax
from .match_common import MatchFailure
from .match_common import host_tensor_name
from .match_common import input_closure
from .match_common import is_call
from .match_common import match_args
from .match_common import node_tensor
from .match_common import require_match as require
from .match_common import scalar_value
from .match_common import strip_new_var

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...compile_environment import CompileEnvironment
    from ...device_ir import GraphInfo


@dataclass(frozen=True)
class GatheredPageFinalization:
    loop: Node
    body: ForLoopGraphInfo
    page: GatheredSoftmax
    output: Node
    split_axis: int
    maximum: Node
    denominator: Node
    tail: Node | None


def _axis(node: object, env: CompileEnvironment) -> int | None:
    if not isinstance(node, Node) or not is_call(node, ops._get_symnode):
        return None
    sym = node.meta.get("val")
    if not isinstance(sym, torch.SymInt):
        return None
    axis = env.resolve_block_id(sym)
    if axis is None or sym._sympy_() != env.block_sizes[axis].var._sympy_():
        return None
    return axis


def _column(value: object) -> object:
    vector, ix = match_args(value, view_ops.subscript, 2)
    require(ix == [slice(None), None])
    return vector


def prove_gathered_page_finalization(
    graph: torch.fx.Graph, graphs: Sequence[GraphInfo], env: CompileEnvironment
) -> GatheredPageFinalization | None:
    """Only the normalized FP32 store consumes the numerator. Row stats may feed a later conditional."""
    try:
        # The matched page loop is the only control-flow loop this path lowers.
        # A tail capture with its own loop needs the ordinary graph scope.
        loops = [
            node
            for node in graph.nodes
            if ops.is_for_loop_target(node.target) or node.target is ops._while_loop
        ]
        stores = graph.find_nodes(op="call_function", target=memory_ops.store)
        if len(loops) != 1 or len(stores) != 1:
            return None
        owner = next((info for info in graphs if info.graph is graph), None)
        if not isinstance(owner, IfGraphInfo) or owner.branches_outputs != []:
            return None
        loop, store = loops[0], stores[0]
        gid, starts, stops, args = match_args(loop, ops._for_loop, 4)
        require(isinstance(gid, int) and 0 <= gid < len(graphs))
        body = graphs[cast("int", gid)]
        require(isinstance(body, ForLoopGraphInfo) and len(body.block_ids) == 1)
        body = cast("ForLoopGraphInfo", body)
        page = prove_gathered_softmax(body.graph, graphs, env)
        if page is None:
            return None
        if not isinstance(starts, (list, tuple)) or len(starts) != 1:
            return None
        if not isinstance(stops, (list, tuple)) or len(stops) != 1:
            return None
        for limit in (starts[0], stops[0]):
            node = strip_new_var(limit)
            t = node_tensor(node)
            require(isinstance(node, Node) and node.op == "placeholder")
            require(
                t is not None and t.ndim == 0 and t.dtype in (torch.int32, torch.int64)
            )
        table = unmasked_host_load(page.qk.page)
        if table is None or len(table[1]) != 2:
            return None
        table_row = table[1][0]
        table_tensor = node_tensor(table[0])
        require(type(table_row) is int and table_row >= 0)
        require(
            table_tensor is not None
            and table_tensor.ndim == 2
            and table_tensor.dtype in (torch.int32, torch.int64)
        )
        (logical,) = match_args(page.logical, tile_ops.tile_begin, 1)
        require(_axis(logical, env) == body.block_ids[0])
        slots = list(body.graph.find_nodes(op="placeholder"))
        if not isinstance(args, (list, tuple)) or len(args) != len(slots):
            return None
        require(all(isinstance(arg, Node) for arg in args))
        evaluated = {starts[0], stops[0], args[slots.index(page.limit)]}
        phis = []
        for index, (param, value) in enumerate(
            (
                (page.previous_maximum, -float("inf")),
                (page.previous_denominator, 0.0),
                (page.previous_numerator, 0.0),
            )
        ):
            seed = args[slots.index(param)]
            evaluated.add(seed)
            shape, initial, dtype, device = match_args(seed, creation_ops.full, 4)
            require(initial == value and dtype == torch.float32 and device is None)
            if value == 0:
                require(
                    type(initial) in (int, float)
                    and math.copysign(1.0, cast("float", initial)) > 0
                )
            if not isinstance(shape, (list, tuple)):
                return None
            require(
                shape == [page.qk.rows]
                if index < 2
                else len(shape) == 2
                and shape[0] == page.qk.rows
                and _axis(shape[1], env) == page.value_bid
            )
            matches = [
                n
                for n in loop.users
                if is_call(n, operator.getitem) and n.args == (loop, index)
            ]
            require(len(matches) == 1)
            merged = [
                n
                for n in matches[0].users
                if is_call(n, ops._phi) and n.args == (seed, matches[0])
            ]
            require(len(merged) == 1)
            phis.append(merged[0])
        # A capture can have observable evaluation even when its placeholder
        # is unused in the page body. Never discard a separate capture recipe.
        require(all(arg in evaluated for arg in args))
        maximum, denominator, numerator = phis
        target, ix, value, mask = match_args(store, memory_ops.store, 4)
        require(
            mask is None
            and isinstance(target, Node)
            and host_tensor_name(target) is not None
        )
        if not isinstance(ix, (list, tuple)) or len(ix) != 3:
            return None
        require(ix[1] == slice(None) and _axis(ix[2], env) == page.value_bid)
        (split_symbol,) = match_args(ix[0], tile_ops.tile_begin, 1)
        split_axis = _axis(split_symbol, env)
        require(split_axis is not None and split_axis != page.value_bid)
        test, zero, quotient = match_args(value, torch.ops.aten.where.self, 3)
        empty = _column(test)
        require(match_args(empty, torch.ops.aten.eq.Scalar, 2) == (denominator, 0))
        zero_value = scalar_value(zero)
        require(
            zero_value is not None
            and zero_value == 0.0
            and math.copysign(1.0, zero_value) > 0
        )
        n, safe_col = match_args(quotient, torch.ops.aten.div.Tensor, 2)
        pred, one, carry = match_args(_column(safe_col), torch.ops.aten.where.self, 3)
        require(
            n is numerator
            and pred is empty
            and scalar_value(one) == 1.0
            and carry is denominator
        )
        output = node_tensor(target)
        require(
            output is not None and output.dtype == torch.float32 and output.ndim == 3
        )
        output = cast("torch.Tensor", output)
        require(
            env.tensor_storage_provenance(output) == ((output.untyped_storage(), True),)
        )
        require(
            env.traced_strides_hold(output)
            and all(type(v) is int for v in (*output.shape, *output.stride()))
        )
        require(
            output.is_contiguous()
            and not output.is_neg()
            and output.shape[1] == page.qk.rows
            and output.shape[2] == env.block_sizes[page.value_bid].size
        )
        require(
            output.stride(0) % 2 == 0
            and output.stride(1) % 2 == 0
            and tensor_proven_base_alignment(env, output, (8,)) == 8
        )
        tails = graph.find_nodes(op="call_function", target=ops._if)
        require(len(tails) <= 1)
        tail = tails[0] if tails else None
        live = input_closure(store)
        if tail is not None:
            require(store < tail and not tail.users)
            # Rows may publish their statistics after the partial store. Preserve
            # the original conditional; its input recipes must not need the
            # numerator or the old loop after the two scalar-vector replacements.
            stack = [tail]
            seen = set()
            while stack:
                node = stack.pop()
                if node not in seen and node not in (maximum, denominator):
                    require(node is not loop and node is not store)
                    # The fast path evaluates these captures after writing the
                    # partial. An earlier load must still see its old value.
                    if node < store and node.op == "call_function":
                        if is_call(node, memory_ops.load):
                            source = node.args[0]
                            tensor = node_tensor(source)
                            require(
                                host_tensor_name(source) is not None
                                and tensor is not None
                                and not host_storages_may_alias(env, output, tensor)
                            )
                        else:
                            require(not is_impure_node(node))
                    stack.extend(node.all_input_nodes)
                seen.add(node)
            live |= input_closure(tail)
        # No independent effect in the branch may disappear or be reordered.
        require(
            all(n.op in ("placeholder", "output") or n in live for n in graph.nodes)
        )
        return GatheredPageFinalization(
            loop,
            body,
            page,
            cast("Node", target),
            cast("int", split_axis),
            maximum,
            denominator,
            tail,
        )
    except MatchFailure:
        return None
