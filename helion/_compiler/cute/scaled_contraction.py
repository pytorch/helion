"""Expose exactly representable scaled low-precision contractions to MMA.

A decoded E2M1 value is an integer of magnitude at most 12 divided by two.
Multiplying it by an E4M3FN scale requires at most eight significant bits and
fits in BF16's normal range. A sum of two E2M1 products requires at most nine
bits; applying two E4M3FN scales requires at most seventeen, so distributing
those scales is exact in FP32. No arbitrary FP32 tensor is narrowed here.

A BF16 or FP16 operand widened to FP32 is exact as well, and goes to the
contraction unchanged; a scale may only attach to a decoded E2M1 operand (a
BF16 value times an E4M3FN scale needs twelve significant bits). The accepted
shapes are ``sum((a0*b0 + a1*b1) * sa * sb, 1)`` with both operands decoded
E2M1, and the one-scale form ``sum((a0*b0 + a1*b1) * sb, 1)`` whose other
operand is BF16/FP16 or decoded E2M1 without a scale.

The pass accepts a positive-zero FP32 matrix carry and explicit broadcasts,
pair sums and reductions. It preserves FP32 accumulation, with the ordinary
GEMM freedom to reorder its reduction. The positive-zero carry normalizes the
signed zeros that scale distribution can change. E4M3FN has no infinities;
NaNs still propagate. Padding is zeroed *after* scaling and before interleaving
so an inactive K lane cannot introduce a scale NaN into the contraction.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import operator
from typing import TYPE_CHECKING
from typing import cast

import sympy
import torch

from ...language import _tracing_ops
from ...language import creation_ops
from ...language import memory_ops
from ...language.matmul_ops import MATMUL_DIM_BLOCK_IDS_META
from ...language.matmul_ops import MATMUL_FACT_ID_META
from ...language.matmul_ops import dot
from ...language.matmul_ops import enforce_dot_requirements
from ...language.quantized_ops import float4_e2m1fn_x2_to_float32
from ..compile_environment import CompileEnvironment
from ..device_ir import ForLoopGraphInfo
from ..device_ir import control_flow_parent_entries
from .block_scaled_config import extent_hint
from .block_scaled_gated_columns import match_gated_columns
from .block_scaled_mma import batch_offered
from .block_scaled_provenance import BLOCK_SCALED_PROVENANCE
from .block_scaled_provenance import BlockScaledProvenance
from .block_scaled_provenance import capture_block_scaled_provenance
from .block_scaled_provenance import same_packed_operand
from .fold_noop_stores import _is_read_only

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch.fx import Node
    from torch.fx.node import Argument

    from ..device_ir import DeviceIR

_ADD = torch.ops.aten.add.Tensor
_MUL = torch.ops.aten.mul.Tensor
_SUM = torch.ops.aten.sum.dim_IntList
_CONVERT = torch.ops.prims.convert_element_type.default


def _value(node: object, rank: int, dtype: torch.dtype) -> torch.Tensor | None:
    if not isinstance(node, torch.fx.Node):
        return None
    value = node.meta.get("val")
    if (
        not isinstance(value, torch.Tensor)
        or value.ndim != rank
        or value.dtype != dtype
    ):
        return None
    return value


def _same_shape(left: torch.Tensor, right: torch.Tensor) -> bool:
    return tuple(map(sympy.sympify, left.shape)) == tuple(
        map(sympy.sympify, right.shape)
    )


def _binary(node: object, target: object) -> tuple[Node, Node] | None:
    if (
        not isinstance(node, torch.fx.Node)
        or node.op != "call_function"
        or node.target is not target
        or len(node.args) != 2
        or node.kwargs
        or not all(isinstance(arg, torch.fx.Node) for arg in node.args)
    ):
        return None
    return cast("tuple[Node, Node]", node.args)


def _unbroadcast(node: Node, dim: int) -> Node | None:
    if (
        node.target is not torch.ops.aten.unsqueeze.default
        or len(node.args) != 2
        or node.kwargs
        or node.args[1] not in (dim, dim - 3)
        or _value(node, 3, torch.float32) is None
        or _value(node.args[0], 2, torch.float32) is None
    ):
        return None
    return cast("Node", node.args[0])


def _fp4_value(node: Node) -> bool:
    if (
        node.target is not operator.getitem
        or len(node.args) != 2
        or node.kwargs
        or type(node.args[1]) is not int
        or node.args[1] not in (0, 1)
        or _value(node, 2, torch.float32) is None
    ):
        return False
    pair = node.args[0]
    return (
        isinstance(pair, torch.fx.Node)
        and pair.target is float4_e2m1fn_x2_to_float32
        and len(pair.args) == 1
        and not pair.kwargs
        and _value(pair.args[0], 2, torch.float4_e2m1fn_x2) is not None
    )


def _fp8_scale(node: Node) -> bool:
    return (
        node.target is _CONVERT
        and len(node.args) == 2
        and not node.kwargs
        and node.args[1] is torch.float32
        and _value(node.args[0], 2, torch.float8_e4m3fn) is not None
        and _value(node, 2, torch.float32) is not None
    )


@dataclass(frozen=True)
class _ScaledPair:
    """One ``sum((a0*b0 + a1*b1) * scales, 1)`` term of the loop carry.

    ``lhs``/``rhs`` hold the two K-interleaved operand values of a side: the
    decoded E2M1 ``getitem`` nodes of a packed side, or the BF16/FP16 tensors
    whose exact FP32 widening the products multiply (``*_packed`` False).  A
    side without a scale has ``None``; only a packed side may carry one.
    """

    lhs: tuple[Node, Node]
    rhs: tuple[Node, Node]
    lhs_scale: Node | None
    rhs_scale: Node | None
    lhs_packed: bool = True
    rhs_packed: bool = True


@dataclass(frozen=True)
class _Operand:
    node: Node
    packed: bool


def _exact_narrow_source(node: Node) -> Node | None:
    """The BF16/FP16 tensor whose exact FP32 widening ``node`` is."""
    if (
        node.target is not _CONVERT
        or len(node.args) != 2
        or node.kwargs
        or node.args[1] is not torch.float32
        or _value(node, 2, torch.float32) is None
    ):
        return None
    source = node.args[0]
    for dtype in (torch.bfloat16, torch.float16):
        if _value(source, 2, dtype) is not None:
            return cast("Node", source)
    return None


def _operand(node: Node) -> _Operand | None:
    if _fp4_value(node):
        return _Operand(node, True)
    source = _exact_narrow_source(node)
    if source is not None:
        return _Operand(source, False)
    return None


def _product(node: Node) -> tuple[_Operand, _Operand] | None:
    operands = _binary(node, _MUL)
    if operands is None or _value(node, 3, torch.float32) is None:
        return None
    for left, right in (operands, operands[::-1]):
        lhs, rhs = _unbroadcast(left, 2), _unbroadcast(right, 0)
        if lhs is None or rhs is None:
            continue
        first, second = _operand(lhs), _operand(rhs)
        if first is not None and second is not None and (first.packed or second.packed):
            return first, second
    return None


def _scale_side(node: Node) -> tuple[Node, int] | None:
    """An E4M3FN scale broadcast over the output: ``(scale, side)``."""
    for side, dim in ((0, 2), (1, 0)):
        scale = _unbroadcast(node, dim)
        if scale is not None and _fp8_scale(scale):
            return scale, side
    return None


def _scaled_pair(node: Node) -> _ScaledPair | None:
    """Match ``sum((a0*b0 + a1*b1) * sa * sb, dim=1)`` or its one-scale form."""
    if (
        node.target is not _SUM
        or len(node.args) not in (2, 3)
        or node.args[1] not in ([1], [-2], (1,), (-2,))
        or len(node.args) == 3
        and node.args[2] is not False
        or set(node.kwargs) - {"keepdim", "dtype"}
        or node.kwargs.get("keepdim", False) is not False
        or node.kwargs.get("dtype") not in (None, torch.float32)
        or _value(node, 2, torch.float32) is None
    ):
        return None
    # Peel the scale factors (one per side at most) off the pair sum.
    scales: dict[int, Node] = {}
    current = node.args[0]
    while (pairs := _binary(current, _ADD)) is None:
        factors = _binary(current, _MUL)
        if factors is None or _value(current, 3, torch.float32) is None:
            return None
        for inner, factor in (factors, factors[::-1]):
            scale = _scale_side(factor)
            if scale is not None and scale[1] not in scales:
                scales[scale[1]] = scale[0]
                current = inner
                break
        else:
            return None
    first, second = (_product(product) for product in pairs)
    if (
        first is None
        or second is None
        or first[0].packed != second[0].packed
        or first[1].packed != second[1].packed
        or any(not first[side].packed for side in scales)
    ):
        return None
    a_value, b_value = first[0].node.meta["val"], first[1].node.meta["val"]
    output = node.meta["val"]
    sa, sb = scales.get(0), scales.get(1)
    if (
        not all(
            _same_shape(term.meta["val"], a_value)
            for term in (second[0].node, *([sa] if sa is not None else []))
        )
        or not all(
            _same_shape(term.meta["val"], b_value)
            for term in (second[1].node, *([sb] if sb is not None else []))
        )
        or sympy.sympify(a_value.shape[1]) != sympy.sympify(b_value.shape[0])
        or tuple(map(sympy.sympify, output.shape))
        != (sympy.sympify(a_value.shape[0]), sympy.sympify(b_value.shape[1]))
    ):
        return None
    return _ScaledPair(
        (first[0].node, second[0].node),
        (first[1].node, second[1].node),
        sa,
        sb,
        first[0].packed,
        first[1].packed,
    )


def _zero_carry(
    device_ir: DeviceIR, info: ForLoopGraphInfo, node: Node, carry_idx: int = 0
) -> bool:
    parent_entry = control_flow_parent_entries(device_ir.graphs).get(info.graph_id)
    if parent_entry is None:
        return False
    parent, slot = parent_entry
    captures = parent.args[slot]
    if not isinstance(captures, (tuple, list)) or not 0 <= carry_idx < len(captures):
        return False
    seed = captures[carry_idx]
    if (
        not isinstance(seed, torch.fx.Node)
        or seed.target is not creation_ops.full
        or len(seed.args) < 2
        or _value(seed, 2, torch.float32) is None
        or not _same_shape(seed.meta["val"], node.meta["val"])
    ):
        return False
    value = seed.args[1]
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and value == 0
        and math.copysign(1, value) > 0
    )


def _rewrite_loop(device_ir: DeviceIR, info: ForLoopGraphInfo) -> bool:
    env = CompileEnvironment.current()
    if len(info.block_ids) != 1 or not info.node_args:
        return False
    graph = info.graph
    placeholders = list(graph.find_nodes(op="placeholder"))
    outputs = list(graph.find_nodes(op="output"))
    num_carries = len(placeholders)
    if (
        num_carries not in (1, 2)
        or len(info.node_args) != num_carries
        or len(outputs) != 1
    ):
        return False
    output = outputs[0]
    if (
        len(output.args) != 1
        or not isinstance(output.args[0], (list, tuple))
        or len(output.args[0]) != num_carries
    ):
        return False
    k_id = env.canonical_block_id(info.block_ids[0])
    carry_plans: list[tuple[Node, Node, list[_ScaledPair], torch.dtype, set[Node]]] = []
    all_accumulators: set[Node] = set()
    for idx, (carry, result) in enumerate(
        zip(placeholders, output.args[0], strict=True)
    ):
        if (
            not isinstance(result, torch.fx.Node)
            or _value(result, 2, torch.float32) is None
        ):
            return False
        if not _zero_carry(device_ir, info, carry, idx):
            return False
        current = result
        pairs: list[_ScaledPair] = []
        while (args := _binary(current, _ADD)) is not None:
            previous, reduction = args
            if tuple(current.users) != (output,) and len(current.users) != 1:
                return False
            pair = _scaled_pair(reduction)
            if pair is None or tuple(reduction.users) != (current,):
                return False
            pairs.append(pair)
            current = previous
        if not pairs:
            return False
        accumulator = current
        if (
            current.target is _tracing_ops._new_var
            and len(current.args) == 1
            and not current.kwargs
        ):
            current = current.args[0]
        if current is not carry or len(accumulator.users) != 1:
            return False
        if any(
            user is not accumulator and user.target is not torch.ops.aten.sym_size.int
            for user in carry.users
        ):
            return False
        pairs.reverse()
        left_value = pairs[0].lhs[0].meta["val"]
        right_value = pairs[0].rhs[0].meta["val"]
        k_expr = sympy.sympify(left_value.shape[1])
        if (
            k_expr != env.block_sizes[k_id].var
            or k_expr in map(sympy.sympify, result.meta["val"].shape)
            or any(
                not _same_shape(pair.lhs[0].meta["val"], left_value)
                or not _same_shape(pair.rhs[0].meta["val"], right_value)
                or pair.lhs_packed != pairs[0].lhs_packed
                or pair.rhs_packed != pairs[0].rhs_packed
                for pair in pairs[1:]
            )
        ):
            return False
        # Every operand of the contraction shares one narrow dtype: that of the
        # BF16/FP16 side when there is one (both sides narrow must agree), BF16
        # otherwise.  Decoded E2M1 times E4M3FN fits FP16 as it fits BF16 (six
        # significant bits, magnitude within 2**-10 .. 2688).
        narrow_dtypes = {
            value.dtype
            for value, packed in (
                (left_value, pairs[0].lhs_packed),
                (right_value, pairs[0].rhs_packed),
            )
            if not packed
        }
        if len(narrow_dtypes) > 1:
            return False
        narrow = narrow_dtypes.pop() if narrow_dtypes else torch.bfloat16
        old_deps: set[Node] = set()
        pending = [result]
        while pending:
            node = pending.pop()
            if node not in old_deps:
                old_deps.add(node)
                pending.extend(node.all_input_nodes)
        all_accumulators.add(accumulator)
        carry_plans.append((result, accumulator, pairs, narrow, old_deps))

    if any(
        node.op != "output"
        and node not in all_accumulators
        and node.target is not float4_e2m1fn_x2_to_float32
        and not _is_read_only(node)
        for node in graph.nodes
    ):
        return False
    if num_carries == 2:
        # Only rewrite 2-carry K loops that are dual-B block-scaled contractions
        # sharing one packed (A, scale_a) operand; leave unrelated multi-carry
        # loops on their original elementwise lowering.
        pairs0, pairs1 = carry_plans[0][2], carry_plans[1][2]
        # 8 packed bytes = one 16-element NVFP4 scale group (hl.static_range(8)).
        if (
            len(pairs0) != 8
            or len(pairs1) != 8
            or any(
                not (
                    pair.lhs_packed
                    and pair.rhs_packed
                    and pair.lhs_scale is not None
                    and pair.rhs_scale is not None
                )
                for pair in (*pairs0, *pairs1)
            )
            or tuple((p.lhs, p.lhs_scale) for p in pairs0)
            != tuple((p.lhs, p.lhs_scale) for p in pairs1)
        ):
            return False

    all_old_dependencies: set[Node] = set()
    replacements: list[tuple[Node, Node]] = []
    for result, accumulator, pairs, narrow, old_deps in carry_plans:
        all_old_dependencies.update(old_deps)

        def call(
            target: Callable[..., object],
            args: tuple[Argument, ...],
            value: object,
            _result: Node = result,
        ) -> Node:
            new = graph.call_function(target, args)
            new.meta = {**_result.meta, "val": value}
            for key in (
                "lowering",
                "masked_value",
                MATMUL_FACT_ID_META,
                MATMUL_DIM_BLOCK_IDS_META,
            ):
                new.meta.pop(key, None)
            return new

        with graph.inserting_before(result):
            lhs_terms, rhs_terms = [], []
            for pair in pairs:
                for terms, source, scale, packed in (
                    (lhs_terms, pair.lhs, pair.lhs_scale, pair.lhs_packed),
                    (rhs_terms, pair.rhs, pair.rhs_scale, pair.rhs_packed),
                ):
                    for term in source:
                        value = term.meta["val"]
                        if not packed:
                            # Already the narrow dtype; the mask keeps a padded K
                            # lane from meeting the other side's padding.
                            terms.append(call(_tracing_ops._mask_to, (term, 0), value))
                            continue
                        product = term
                        if scale is not None:
                            product = call(
                                _MUL, (term, scale), value.new_empty(value.shape)
                            )
                            # The byte load's zero fill does not prove a zero
                            # product: an independently indexed scale can contain
                            # a padding NaN.  The scalar masked-value lattice
                            # otherwise folds 0*x to 0, discarding the mask needed
                            # before K is interleaved.
                            product.meta["masked_value"] = None
                        narrowed_value = value.new_empty(value.shape, dtype=narrow)
                        narrowed = call(_CONVERT, (product, narrow), narrowed_value)
                        terms.append(
                            call(_tracing_ops._mask_to, (narrowed, 0), narrowed_value)
                        )

            factor = len(lhs_terms)

            def interleave(
                terms: list[Node],
                dim: int,
                _factor: int = factor,
                _call: Callable[..., Node] = call,
            ) -> Node:
                value = terms[0].meta["val"]
                shape = list(value.shape)
                shape.insert(dim, _factor)
                stack = _call(
                    torch.ops.aten.stack.default, (terms, dim), value.new_empty(shape)
                )
                logical_shape = list(value.shape)
                logical_shape[dim - 1] *= _factor
                sizes = [
                    _call(torch.ops.aten.sym_size.int, (terms[0], axis), size)
                    for axis, size in enumerate(value.shape)
                ]
                sizes[dim - 1] = _call(
                    operator.mul, (sizes[dim - 1], _factor), logical_shape[dim - 1]
                )
                return _call(
                    torch.ops.aten.reshape.default,
                    (stack, sizes),
                    value.new_empty(logical_shape),
                )

            lhs, rhs = interleave(lhs_terms, 2), interleave(rhs_terms, 1)
            contraction = call(
                dot, (lhs, rhs, accumulator, torch.float32), result.meta["val"]
            )
            fact_id = enforce_dot_requirements(lhs.meta["val"], rhs.meta["val"])
            fact = env.config_spec.matmul_facts[fact_id]
            # A loop bound that is a device value leaves its block without a size.
            k_block = env.block_sizes[k_id]
            problem_k = (
                k_block.numel if isinstance(k_block.size, (int, torch.SymInt)) else None
            )
            env.config_spec.matmul_facts[fact_id] = fact._replace(
                static_k=(
                    int(problem_k) * factor
                    if problem_k is not None and problem_k.is_Integer
                    else None
                ),
            )
            contraction.meta[MATMUL_FACT_ID_META] = fact_id
            contraction.meta[MATMUL_DIM_BLOCK_IDS_META] = (
                fact.m_block_id,
                fact.n_block_id,
            )
            if (
                fact.m_block_id is not None
                and fact.n_block_id is not None
                and all(
                    pair.lhs_packed
                    and pair.rhs_packed
                    and pair.lhs_scale is not None
                    and pair.rhs_scale is not None
                    for pair in pairs
                )
            ):
                provenance = capture_block_scaled_provenance(
                    pairs,
                    lowered_operands=(lhs, rhs),
                    group_axis=k_id,
                    row_axes=(fact.m_block_id, fact.n_block_id),
                    loop_graph_id=info.graph_id,
                    fact_id=fact_id,
                )
                if provenance is not None:
                    contraction.meta[BLOCK_SCALED_PROVENANCE] = provenance
                    env.config_spec.cute_scaled_mma_available = True
        replacements.append((result, contraction))

    for result, contraction in replacements:
        result.replace_all_uses_with(contraction)
    for node in reversed(list(graph.nodes)):
        if (
            node in all_old_dependencies
            and not node.users
            and node.op == "call_function"
            and (_is_read_only(node) or node.target is float4_e2m1fn_x2_to_float32)
        ):
            graph.erase_node(node)
    graph.lint()
    return True


def expose_scaled_contractions(device_ir: DeviceIR) -> int:
    """Rewrite proved loop carries before ordinary lowering preparation."""
    if CompileEnvironment.current().backend_name != "cute":
        return 0
    count = sum(
        _rewrite_loop(device_ir, info)
        for info in device_ir.graphs
        if isinstance(info, ForLoopGraphInfo)
    )
    env = CompileEnvironment.current()
    if count and env.config_spec.cute_scaled_mma_available:
        offered = batch_offered(device_ir, env)
        env.config_spec.tcgen05.batched_scaled_offered = offered
        if (
            offered
            and len(device_ir.root_ids) == 1
            and len(device_ir.grid_block_ids) == 1
            and len(device_ir.grid_block_ids[0]) == 2
        ):
            provs = [
                prov
                for info in device_ir.graphs
                for node in info.graph.nodes
                if isinstance(
                    prov := node.meta.get(BLOCK_SCALED_PROVENANCE),
                    BlockScaledProvenance,
                )
            ]
            axes = tuple(
                env.canonical_block_id(axis) for axis in device_ir.grid_block_ids[0]
            )
            m_ext = extent_hint(env, env.block_sizes[axes[0]].numel, exact=False)
            n_ext = extent_hint(env, env.block_sizes[axes[1]].numel, exact=False)
            if (
                len(provs) == 2
                and provs[0].loop_graph_id == provs[1].loop_graph_id
                and provs[0].group_axis == provs[1].group_axis
                and same_packed_operand(provs[0].lhs, provs[1].lhs)
                and provs[0].rhs.row_axis == provs[1].rhs.row_axis
            ):
                env.config_spec.tcgen05.direct_2d_scaled_offered = True
                env.config_spec.tcgen05.direct_2d_dual_b = True
            elif (
                len(provs) == 1
                and m_ext is not None
                and n_ext is not None
                and m_ext >= 256
                and n_ext >= 128
            ):
                env.config_spec.tcgen05.direct_2d_scaled_offered = True
    if (
        count
        and env.config_spec.cute_scaled_mma_available
        and len(device_ir.root_ids) == 1
        and not env.settings.fast_math
    ):
        stores = [
            node
            for node in device_ir.graphs[device_ir.root_ids[0]].graph.nodes
            if node.target is memory_ops.store
        ]
        # Enable a search axis on the actual rounded paired-column store, for
        # every group the matcher proves: a lane's registers hold whole pairs
        # of a row whatever the group. The final MMA matcher must still prove
        # the column indices, scales, layout and bounds. A gate stored as its
        # FP32 product has no BF16 pairs to pack.
        if (
            len(stores) == 1
            and (gated := match_gated_columns(stores[0], env)) is not None
        ):
            env.config_spec.tcgen05.gated_lane_pairs_available = (
                gated.dtype == torch.bfloat16
                and (gated.table is not None or env.settings.cute_exact_division)
            )
    return count
