"""CTA-local SIMT lowering for multidimensional static fragments.

The scalar lowering gives each block ID one coordinate. Static dimensions,
including repeated dimensions of a matrix, need independent coordinates. This
path owns a complete root: its pure expressions retain logical index maps and
its loads, contractions, and loop carries are materialized in shared memory.
"""

from __future__ import annotations

import ast
from dataclasses import replace
import itertools
import math
import operator
from typing import TYPE_CHECKING
from typing import cast

import sympy
import torch
from torch._inductor.ir import Reduction
from torch._inductor.virtualized import V
from torch.fx import Node
from torch.utils import _pytree as pytree

from ... import exc
from ...language import _tracing_ops
from ...language import atomic_ops
from ...language import creation_ops
from ...language import inline_asm_ops
from ...language import matmul_ops
from ...language import memory_ops
from ...language import scan_ops
from ...language import tile_ops
from ...language import view_ops
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..device_ir import ForLoopGraphInfo
from ..device_ir import HelperFunctionGraphInfo
from ..device_ir import RootGraphInfo
from ..device_ir import codegen_node_order
from ..device_ir import control_flow_calls
from ..device_ir import control_flow_parent_entries
from ..host_function import HostFunction
from ..inductor_lowering import GenerateASTFromInductor
from ..inductor_lowering import PointwiseLowering
from ..inductor_lowering import ReductionLowering
from ..inductor_lowering import SympyExprLowering
from ..inductor_lowering import emit_scale_check
from ..inductor_lowering import install_inductor_kernel_handlers
from ..inductor_lowering import opmath_scalar_dtype
from ..inductor_lowering import scale_operand
from . import target_facts
from .analysis.gathered_bf16_mma import gathered_phase_region
from .atomic_consumer_fusion import AtomicConsumerRegion
from .atomic_consumer_fusion import atomic_consumer_regions
from .direct_affine_plan import DIRECT_AFFINE_ORDINARY_SCHEDULE
from .dtypes import masked_select_dtype
from .fragment_atomics import FragmentAtomicEmitter
from .fragment_context import Fragment
from .fragment_context import _fragment_logical_shape
from .fragment_context import _loop_carry_slots
from .fragment_context import _resolve
from .fragment_context import _static_selection_extent
from .fragment_context import broadcast_reads
from .fragment_context import subscript_reads
from .fragment_control_flow import FragmentControlFlow
from .fragment_domain import coordinate_names
from .fragment_domain import rectangular_shape
from .fragment_domain import reduction_output_domain
from .fragment_domain import selected_ownership
from .fragment_dot import FragmentDotEmitter
from .fragment_dot import WholeTileProductsTooLarge
from .fragment_expression import FragmentExpression
from .fragment_launch import fragment_option_fits_shared_block
from .fragment_launch import uses_shared_barrier
from .fragment_reshape import LAYOUTS
from .fragment_reshape import RESHAPES
from .fragment_reshape import PhysicalViewRequired
from .fragment_reshape import ReshapeArguments
from .fragment_reshape import crossing_shapes
from .fragment_reshape import element_count
from .fragment_reshape import evaluated
from .fragment_reshape import physical_view_users
from .fragment_reshape import value_inputs
from .fragment_scan import FragmentScanEmitter
from .fragment_selection import FragmentSelectionEmitter
from .fragment_shared_arena import SharedArenaRequest
from .fragment_shared_arena import plan_shared_arena
from .full_reduction_owner import fragment_store_destinations
from .full_reduction_owner import requires_full_reduction_owner
from .gather_domains import loop_domain_facts
from .gathered_bf16_dot import gathered_bf16_dot
from .gathered_launch import GATHERED_SEED_THREADS
from .gathered_launch import gathered_launch_compatible
from .gathered_page_finalization import emit_direct_gathered_page
from .gathered_softmax import emit_gathered_softmax_preamble
from .gathered_softmax import gathered_softmax_page
from .handler_ops import conversion_by_source_expr
from .handler_ops import converted_scalar
from .handler_ops import scalar_read_dtype
from .handler_ops import scalar_value_dtype
from .launch_shape import LINEAR_THREAD
from .local_atomic import local_atomic_allocations
from .local_atomic import prove_local_atomics
from .matmul_utils import SHAPE_QUERY_TARGETS
from .matmul_utils import cute_static_k_invariant_extent
from .native_s2f6_contract import native_s2f6_asm_matches
from .producer_cache import producer_cache_candidates
from .producer_cache import shares_row_values
from .pure_producer_regions import pure_producer_plan
from .reduction_coordinates import captured_reduction_coordinates
from .reduction_coordinates import free_iota_reductions
from .reduction_coordinates import independent_reduction_coordinates
from .reduction_coordinates import owned_iota_reduction_axes
from .reduction_coordinates import physical_capture_axes
from .reduction_coordinates import reduction_coordinate_proof
from .register_layout import RegisterLayoutRefused
from .register_loads import host_load_is_readonly
from .repeated_block_ids import matmul_sum_collapse_nodes
from .repeated_block_ids import scalar_repeated_block_id
from .row_reduction_carry import folded_results
from .row_reduction_carry import phase_region
from .row_reduction_carry import row_phase_supported
from .scalar_fragment_assertion import check_grid_count
from .scalar_fragment_assertion import checked_range_domain
from .scalar_fragment_assertion import requires_assertion_owner
from .scalar_lowering import scalar_lowering_context
from .scan_analysis import additive_scan_helper
from .scan_analysis import completed_scan_plans
from .selection.ordered_selection import is_ordered_selection
from .selection.ordered_selection import ordered_selection_args
from .selection.ordered_selection import topk_outputs_keep_sort_lanes
from .split_weighted_merge import emit_split_weighted_merge
from .state import cute_env_state
from .static_indexing import shape_only_indices
from .static_indexing import static_tensor_index

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable

    from ..autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo
    from ..generate_ast import GenerateAST
    from ..source_location import SourceLocation
    from .fragment_domain import OwnershipMask
    from .fragment_reshape import Length
    from .scalar_fragment_assertion import ScalarFragmentAssertionLowering


class FragmentOps(GenerateASTFromInductor):
    """Use Inductor's index expressions instead of dropping them as SIMT does."""

    def __init__(
        self,
        compiler: FragmentCompiler,
        inputs: dict[str, tuple[Node, Fragment]],
        input_layouts: dict[str, tuple[list[sympy.Expr], list[sympy.Expr]]],
    ) -> None:
        super().__init__(compiler.cg, {})
        self.compiler = compiler
        self.inputs = inputs
        self.input_layouts = input_layouts

    def load(self, name: str, index: sympy.Expr) -> str:
        node, value = self.inputs[name]
        fake = node.meta["val"]
        if not isinstance(fake, torch.Tensor):
            operand = expr_from_string(value.read(()))
            if (
                isinstance(fake, (torch.SymInt, int))
                and not isinstance(fake, bool)
                and opmath_scalar_dtype(V.current_node) is not None
            ):
                # An integer would take the 16-bit operand's type: the cast
                # of the pointwise lowering's operands (``input_asts``).
                backend = CompileEnvironment.current().backend
                operand = backend.scalar_integer_operand_ast(operand)
            return self._lift(operand)
        assert isinstance(fake, torch.Tensor)
        # The inner function indexes the layout saved when it was lowered.
        # A later _mask_to can replace that input with a contiguous fake value;
        # its logical coordinates remain the same, but its strides do not.
        # A buffer that a multi-buffer lowering made for itself has its own
        # layout, which follows the strides of what it is computed from:
        # the squared deviations of a transposed value are transposed too.
        # Its fake value is contiguous.
        layout = self.input_layouts.get(name)
        if layout is None:
            while node.target is _tracing_ops._mask_to:
                node = cast("Node", node.args[0])
            lowering = cast("PointwiseLowering", node.meta["lowering"])
            strides = self.compiler.shape(lowering.buffer.get_stride())
        else:
            strides = self.compiler.shape(layout[1])
        indices = self.direct_coordinates(index, strides, value.shape)
        if indices is None:
            indices = ["0"] * len(value.shape)
            remaining = self.compiler.sym(index)
            for dim in sorted(
                range(len(strides)), key=lambda dim: strides[dim], reverse=True
            ):
                if value.shape[dim] == 1 or strides[dim] == 0:
                    continue
                indices[dim] = f"(({remaining}) // {strides[dim]})"
                remaining = f"(({remaining}) % {strides[dim]})"
        coordinates = self.compiler.coordinate_locals(tuple(indices))
        return self._lift(expr_from_string(value.read(coordinates)))

    def direct_coordinates(
        self, index: sympy.Expr, strides: tuple[int, ...], shape: tuple[int, ...]
    ) -> list[str] | None:
        """The input coordinates when *index* is exactly the layout's affine
        form ``sum(stride[d] * i_d)`` over the current coordinate symbols:
        each symbol names one dimension's coordinate outright, so no
        ``// stride`` / ``% stride`` round trip (which the compiler cannot
        fold without the symbols' ranges) is emitted.  None when a term is
        not a plain coordinate symbol, a constant offset remains, or two
        live dimensions share a stride."""
        symbols = self.compiler.sym_indices
        if not symbols:
            return None
        indices = ["0"] * len(shape)
        used: set[int] = set()
        # A singleton dimension's coordinate is the literal zero: its stride
        # term (which Inductor keeps when the stride is not zero) vanishes.
        index = index.xreplace(
            {
                symbol: sympy.Integer(0)
                for symbol, coord in symbols.items()
                if coord == "0"
            }
        )
        # Stride factors may still be size symbols (``Max(1, u2)``): resolve
        # them the way the staged shape resolved the strides themselves.
        resolved: dict[sympy.Basic, sympy.Integer] = {}
        for symbol in index.free_symbols:
            if symbol in symbols:
                continue
            extent = self.compiler.static_extent(symbol)
            if extent is None:
                return None
            resolved[symbol] = sympy.Integer(extent)
        index = sympy.expand(index.xreplace(resolved))
        for term, coefficient in index.as_coefficients_dict().items():
            if term == 1:
                if coefficient != 0:
                    return None
                continue
            if not isinstance(term, sympy.Symbol) or term not in symbols:
                return None
            if not coefficient.is_Integer:
                return None
            candidates = [
                dim
                for dim in range(len(shape))
                if dim not in used
                and shape[dim] != 1
                and strides[dim] != 0
                and strides[dim] == int(coefficient)
            ]
            if len(candidates) != 1:
                return None
            indices[candidates[0]] = symbols[term]
            used.add(candidates[0])
        return indices

    def to_dtype(
        self,
        x: object,
        dtype: torch.dtype,
        src_dtype: torch.dtype | None = None,
        use_compute_types: bool = True,
    ) -> str:
        # Fragment loads and shared buffers contain logical typed scalars:
        # no value here is the raw byte of a global load, so the conversion
        # by source is asked without ``byte`` and writes the DSL's own
        # conversion of a typed Float8 value, not the byte's decode.
        # An integer or a bool still becomes a float as in the pointwise
        # lowering, where MLIR could fold an 8-bit float conversion into it,
        # and a constant of the config a 16-bit float as a tensor holds it
        # (the divisor of a truncating quotient its fp32 number).
        x_ast = self._to_ast(x)
        converted = converted_scalar(
            x_ast, scalar_read_dtype(dtype), src_dtype, self.cg.device_function
        )
        if converted is not None:
            return self._lift(converted)
        by_source = conversion_by_source_expr(x_ast, dtype, src_dtype)
        if by_source is not None:
            return self._lift(by_source)
        return self._lift(self._create_cast_expr(x_ast, dtype))

    def index_expr(self, expr: sympy.Expr, dtype: torch.dtype) -> str:
        # Inductor emits a floating IndexingConstant for the divisor of a
        # mean, and for both divisors of a two-pass variance. The input's
        # fake size counts padding. Only substitute a proved live length.
        node = V.current_node
        if node is not None and dtype.is_floating_point:
            original = node.meta.get("orig_node", node)
            statistic = self.compiler.statistic_sizes.get(original)
            if statistic is not None:
                count, unproved = statistic
                # The mean used by variance is in an extra pointwise
                # buffer. Only the final variance divides by N - correction:
                # the call itself, or the first result of ``torch.var_mean``.
                correction = 0
                if node.target is torch.ops.aten.var.correction or (
                    original.target is torch.ops.aten.var_mean.correction
                    and node.meta.get("output_index") == 0
                ):
                    correction = original.kwargs.get("correction", 1)
                    if correction is None:
                        correction = 1
                if isinstance(correction, (int, float)):
                    if isinstance(count, str):
                        number = f"({count}) - {correction}"
                        if correction > 1:
                            number = f"max(0, {number})"
                        return self._lift(
                            self._cast_scalar_ast(expr_from_string(number), dtype)
                        )
                    divisor = sympy.sympify(max(0, count - correction))
                    if unproved is None:
                        expr = divisor
                    elif self.compiler.static_extent(expr) != divisor:
                        raise PhysicalViewRequired(unproved)
        return self._lift(
            self._cast_scalar_ast(expr_from_string(self.compiler.sym(expr)), dtype)
        )


def _bounded_by(
    lengths: tuple[int | str, ...], shape: tuple[int, ...]
) -> Callable[[tuple[str, ...]], tuple[str, ...]]:
    """The predicates of a value of ``shape`` whose first ``lengths`` lanes in each dim are
    live."""

    def bounds(coords: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(
            f"({coord}) < ({size})"
            for coord, size, physical in zip(coords, lengths, shape, strict=True)
            if size != physical
        )

    return bounds


class FragmentCompiler(
    FragmentDotEmitter,
    FragmentAtomicEmitter,
    FragmentSelectionEmitter,
    FragmentScanEmitter,
    FragmentControlFlow,
):
    """The computed-fragment root owner: the graph walk and node dispatch over
    the general-purpose fragment emitters, plus the inductor-backed pointwise
    lowering of a fragment node."""

    def __init__(self, cg: GenerateAST, graphs: list[GraphInfo] | None = None) -> None:
        super().__init__(cg, graphs)
        # The elements that a mean or variance divides by. Where only the predicates
        # tell and not the operations below, the reshape among these whose old length
        # the trace may still have.
        self.statistic_sizes: dict[Node, tuple[Length, SourceLocation | None]] = {}
        self.view_shapes: dict[Node, tuple[sympy.Expr, ...]] = {}
        # The repeats that moved the live elements by their predicates.
        self.compact_repeats: set[Node] = set()
        # The symbols in these shapes for the lengths that depend on the tile.
        self.tile_lengths: dict[str, sympy.Dummy] = {}
        self._crossing: (
            tuple[tuple[int | str, ...], dict[Node, tuple[sympy.Expr, ...]]] | None
        ) = None
        views = [n for g in self.graphs for n in g.graph.nodes if n.target in LAYOUTS]
        if views:
            # Helpers can hide the call entirely. Decide these before
            # emission and reserve regeneration for late layout proofs.
            self._reshape_arguments = ReshapeArguments(
                HostFunction.current().body, self._tile_values
            )
            sites = cute_env_state(self.env).physical_view_sites
            pending = [
                n
                for n in views
                if n.meta["location"] in sites
                or (n.target in RESHAPES and self._reshape_arguments.call(n) is None)
            ]
            if pending:
                self.physical_views = physical_view_users(self.graphs, views, pending)

    def pointwise_read(
        self,
        producer: object,
        coordinates: tuple[str, ...],
        evaluate: Callable[[], str],
    ) -> str:
        previous = self.expression
        if previous is None or previous.body is not self.cg.statements_stack[-1]:
            self.expression = FragmentExpression(self.cg)
        try:
            assert self.expression is not None
            return self.expression.read(producer, coordinates, evaluate)
        finally:
            self.expression = previous

    def owned_reduction(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        reduction_shape: tuple[int, ...],
        compute_dtype: torch.dtype,
        kind: str,
        element: Callable[[tuple[str, ...], tuple[str, ...]], str],
        combine: Callable[[str, str], str],
    ) -> Fragment | None:
        """The result of a reduction whose storage a subclass owns."""
        return None

    def pointwise(self, node: Node, values: dict[Node, object]) -> Fragment:
        emit_scale_check(self.cg, node)
        lowering = cast("PointwiseLowering | ReductionLowering", node.meta["lowering"])
        inputs = lowering.input_nodes(node)
        lookup: dict[str, tuple[Node, Fragment]] = {}
        for name, source in zip(lowering.input_names, inputs, strict=True):
            value = values[source]
            if not isinstance(value, Fragment):
                tensor_dtypes = (
                    tuple(
                        operand.dtype
                        for other in inputs
                        if isinstance(operand := values[other], Fragment)
                    )
                    if self.checked_root
                    else ()
                )
                scale = scale_operand(self.cg, node, source, self.sym)
                scalar = (
                    ast.unparse(scale)
                    if scale is not None
                    else self.value_scalar(value, tensor_dtypes)
                )
                value = Fragment((), torch.float32, lambda _, scalar=scalar: scalar)
            lookup[name] = (source, value)
        fake = node.meta["val"]
        if isinstance(fake, tuple):
            fake = fake[node.meta["output_index"]]
        assert isinstance(fake, torch.Tensor)
        ranges = self.shape(lowering.buffer.data.ranges)
        # Use the lowering's own coordinates for its intermediate buffers,
        # as create_extra_node does for their fake values.
        helper = node.target is _tracing_ops._inductor_lowering_extra
        result_shape = self.shape(lowering.buffer.get_size() if helper else fake.shape)

        def element(
            coords: tuple[str, ...], reduction_coords: tuple[str, ...] = ()
        ) -> str:
            if ranges != result_shape:
                # Inductor's ranges usually differ from the fake shape by dims of
                # one alone.
                mapped = self.source_coordinates(coords, result_shape, ranges)
                if any(index not in ("0", *coords) for index in mapped):
                    mapped = self.coordinate_locals(mapped)
                coords = mapped
            prior = self.sym_indices
            self.sym_indices = {
                sympy.Symbol(f"i{i}"): coord
                for i, coord in enumerate((*coords, *reduction_coords))
            }
            try:
                with (
                    node.meta["location"],
                    V.set_current_node(node),
                    install_inductor_kernel_handlers(self.cg, {}),
                    V.set_ops_handler(
                        FragmentOps(self, lookup, lowering.input_layouts)
                    ),
                ):
                    indices = [
                        sympy.Symbol(f"i{i}")
                        for i in range(len(lowering.buffer.data.ranges))
                    ]
                    if isinstance(lowering, ReductionLowering):
                        reduction_indices = [
                            sympy.Symbol(f"i{i + len(indices)}")
                            for i in range(len(reduction_coords))
                        ]
                        return str(
                            lowering.buffer.data.inner_fn(indices, reduction_indices)
                        )
                    return str(lowering.buffer.data.inner_fn(indices))
            finally:
                self.sym_indices = prior

        dependencies = tuple(value for _, value in lookup.values())
        if isinstance(lowering, ReductionLowering):
            from .autotune.heuristics.cute_fragment_reduction import (
                fragment_warp_reduction_supported,
            )

            assert isinstance(lowering.buffer.data, Reduction)
            reduction_shape = self.shape(lowering.buffer.data.reduction_ranges)
            indexed = lowering.reduction_type in ("argmin", "argmax")
            value_dtype = lowering.buffer.data.src_dtype if indexed else fake.dtype
            compute_dtype = (
                torch.float32
                if value_dtype in (torch.float16, torch.bfloat16)
                else value_dtype
            )
            warp = self.df.config.get(
                "cute_fragment_reduction", "serial"
            ) == "warp" and fragment_warp_reduction_supported(node)

            def combine(left: str, right: str) -> str:
                expression = self.env.backend.reduction_combine_expr(
                    lowering.reduction_type, left, right, compute_dtype
                )
                if (
                    lowering.reduction_type in ("min", "max")
                    and compute_dtype.is_floating_point
                ):
                    # A parallel fold must preserve NaNs from either operand,
                    # including a NaN encountered in a preceding local tile.
                    expression = f"{left} if {left} != {left} else ({expression})"
                return expression

            owned = self.owned_reduction(
                result_shape,
                fake.dtype,
                reduction_shape,
                compute_dtype,
                lowering.reduction_type,
                element,
                combine,
            )
            if owned is not None:
                return owned

            if node in self.scan_reductions:
                plan = self.scan_reductions[node]
                result = self.allocate(
                    Fragment(result_shape, fake.dtype, lambda _: "0")
                )
                if not self.scan_pending:
                    self.held.append([])
                cast("list[object]", self.held[-1]).extend([result, *dependencies])
                self.scan_pending.append(
                    (result, element, compute_dtype, lowering.reduction_type)
                )
                if node is plan.reductions[-1]:
                    self.completed_scan_reductions(reduction_shape)
                    self.scan_pending.clear()
                    self.held.pop()
                return result

            if node in self.snapshot_reductions:
                if (
                    result_shape != ()
                    or len(reduction_shape) != 1
                    or reduction_shape not in self.snapshot_shapes
                    or compute_dtype not in (torch.int32, torch.int64)
                    or lowering.reduction_type not in ("sum", "min", "max")
                ):
                    raise exc.InvalidConfig(
                        "register snapshot requires an exact scalar integer reduction"
                    )
                total = self.df.new_var("fragment_snapshot_reduce")
                identity = self.cast(
                    self.scalar(
                        Reduction.default_accumulator(
                            lowering.reduction_type, compute_dtype
                        )
                    ),
                    compute_dtype,
                )
                self.emit(f"{total} = {identity}")

                def partial(coords: tuple[str, ...]) -> None:
                    value = element((), coords)
                    self.emit(
                        f"{total} = {self.cast(combine(total, value), compute_dtype)}"
                    )

                self.elements(reduction_shape, partial, synchronize=False)
                peer = self.df.new_var("fragment_snapshot_peer")
                for distance in (16, 8, 4, 2, 1):
                    self.emit(
                        f"{peer} = cute.arch.shuffle_sync_bfly({total}, offset={distance}, mask=0xffffffff, mask_and_clamp=31)"
                    )
                    self.emit(
                        f"{total} = {self.cast(combine(total, peer), compute_dtype)}"
                    )
                scratch = self.allocate(
                    Fragment((self.threads // 32,), compute_dtype, lambda _: "0")
                )
                self.held.append(scratch)
                self.emit(
                    f"if {self.thread} % 32 == 0:\n    {scratch.read((f'{self.thread} // 32',))} = {total}"
                )
                self.synchronize()
                result = self.allocate(Fragment((), fake.dtype, lambda _: "0"))
                branch = cast(
                    "ast.If", statement_from_string(f"if {self.thread} < 32:\n    pass")
                )
                branch.body.clear()
                with self.cg.set_statements(cast("list[ast.AST]", branch.body)):
                    self.emit(f"{total} = {identity}")
                    self.emit(
                        f"if {self.thread} < {self.threads // 32}:\n    {total} = {scratch.read((self.thread,))}"
                    )
                    for distance in (16, 8, 4, 2, 1):
                        self.emit(
                            f"{peer} = cute.arch.shuffle_sync_bfly({total}, offset={distance}, mask=0xffffffff, mask_and_clamp=31)"
                        )
                        self.emit(
                            f"{total} = {self.cast(combine(total, peer), compute_dtype)}"
                        )
                    self.emit(
                        f"if {self.thread} == 0:\n    {result.read(())} = {self.cast(total, fake.dtype)}"
                    )
                self.cg.add_statement(branch)
                self.synchronize()
                self.held.pop()
                return result

            if self.df.config.get("cute_fragment_reduction", "serial") in (
                "cta",
                "cta_unroll",
            ) and fragment_warp_reduction_supported(node):
                return self.cta_reduction(
                    result_shape,
                    fake.dtype,
                    reduction_shape,
                    compute_dtype,
                    lowering.reduction_type,
                    element,
                    combine,
                    dependencies,
                )

            def reduce(coords: tuple[str, ...]) -> str:
                reduction_type = lowering.reduction_type
                total = self.df.new_var(f"fragment_{reduction_type}")
                index = self.df.new_var("fragment_reduce_index")
                identity = (
                    0
                    if indexed
                    else Reduction.default_accumulator(reduction_type, compute_dtype)
                )
                self.emit(
                    f"{total} = {self.cast(self.scalar(identity), compute_dtype)}"
                )
                selected = self.df.new_var("fragment_selected_index") if indexed else ""
                if indexed:
                    self.emit(f"{selected} = {self.cast('0', fake.dtype)}")
                reduction_range = str(math.prod(reduction_shape))
                if warp:
                    reduction_range = f"{self.thread} % 32, {reduction_range}, 32"
                loop = statement_from_string(
                    f"for {index} in range({reduction_range}):\n    pass"
                )
                # The fragment owner retains full producer coordinates and
                # carries this accumulator across configured reduction tiles.
                # Generic graph rolling would instead capture a full fragment
                # inside a tile-local graph, losing both its coordinate window
                # and its implicit reduction carry.
                tile = self.df.config.reduction_loops
                block = lowering.block_index
                tile = self.env.config_spec.reduction_loops.config_get(
                    tile, block, None
                )
                tiled_loop: ast.For | None = None
                if tile is not None:
                    tile = self.extent(tile)
                    tile_begin = self.df.new_var("fragment_reduce_tile")
                    tiled_loop = cast(
                        "ast.For",
                        statement_from_string(
                            f"for {tile_begin} in range(0, {math.prod(reduction_shape)}, {tile}):\n    pass"
                        ),
                    )
                    assert isinstance(tiled_loop, ast.For)
                    start = (
                        f"{tile_begin} + ({self.thread} % 32)" if warp else tile_begin
                    )
                    stop = f"min({tile_begin} + {tile}, {math.prod(reduction_shape)})"
                    reduction_range = f"{start}, {stop}" + (", 32" if warp else "")
                    loop = statement_from_string(
                        f"for {index} in range({reduction_range}):\n    pass"
                    )
                assert isinstance(loop, ast.For)
                loop.body.clear()
                with self.cg.set_statements(cast("list[ast.AST]", loop.body)):
                    value = element(coords, self.coordinates(index, reduction_shape))
                    if indexed:
                        value = self.cast(value, compute_dtype)
                        compare = ">" if reduction_type == "argmax" else "<"
                        better = f"({value}) {compare} {total}"
                        if compute_dtype.is_floating_point:
                            better = f"({better}) or (({value}) != ({value}) and {total} == {total})"
                        # The increasing local reduction coordinate and strict
                        # comparison preserve the first tie, including NaNs.
                        self.emit(
                            f"if {index} == 0 or ({better}):\n"
                            f"    {total} = {value}\n"
                            f"    {selected} = {self.cast(index, fake.dtype)}"
                        )
                    else:
                        self.emit(f"{total} = {combine(total, value)}")
                if tiled_loop is not None:
                    tiled_loop.body = [loop]
                    self.cg.add_statement(tiled_loop)
                else:
                    self.cg.add_statement(loop)
                if warp:
                    # Output coordinates are warp-uniform, including a short
                    # final output tile. Lanes with no input use the identity;
                    # the complete warp reconverges before each shuffle.
                    peer = self.df.new_var("fragment_reduce_peer")
                    for distance in (16, 8, 4, 2, 1):
                        self.emit(
                            f"{peer} = cute.arch.shuffle_sync_bfly({total}, offset={distance}, mask=0xffffffff, mask_and_clamp=31)"
                        )
                        self.emit(f"{total} = {combine(total, peer)}")
                return selected if indexed else self.cast(total, fake.dtype)

            if node in self.warp_result_nodes:
                groups = self.warp_result_nodes[node]
                name = self.df.new_var("fragment_warp_reduction")
                self.emit(f"{name} = {self.cast('0', fake.dtype)}")
                branch = cast(
                    "ast.If",
                    statement_from_string(
                        f"if {self.thread} // 32 < {groups}:\n    pass"
                    ),
                )
                branch.body.clear()
                with self.cg.set_statements(cast("list[ast.AST]", branch.body)):
                    coords = self.coordinates(f"{self.thread} // 32", result_shape)
                    if warp:
                        self.emit(f"{name} = {reduce(coords)}")
                    else:
                        leader = cast(
                            "ast.If",
                            statement_from_string(
                                f"if {self.thread} % 32 == 0:\n    pass"
                            ),
                        )
                        leader.body.clear()
                        with self.cg.set_statements(cast("list[ast.AST]", leader.body)):
                            self.emit(f"{name} = {reduce(coords)}")
                        self.cg.add_statement(leader)
                        self.emit(
                            f"{name} = cute.arch.shuffle_sync({name}, 0, mask=0xffffffff, mask_and_clamp=31)"
                        )
                self.cg.add_statement(branch)
                # Keep the existing lifetime/mutation ordering boundary.
                self.synchronize()
                return Fragment(result_shape, fake.dtype, lambda _coords: name, True)
            return self.materialize(
                Fragment(
                    result_shape,
                    fake.dtype,
                    reduce,
                    dependencies=dependencies,
                ),
                threads_per_element=32 if warp else 1,
            )
        producer = object()
        logical_dependencies = tuple(
            value for value in dependencies if value.logical_domain is not None
        )
        # These elementwise operations preserve broadcast coordinates. Other
        # lowerings (for example gather) define a different output domain.
        pointwise_domain = isinstance(node.target, torch._ops.OpOverload) and (
            torch.Tag.pointwise in node.target.tags
            or node.target is torch.ops.aten._to_copy.default
        )
        # Inductor splits statistics into several buffers. The division
        # after a sum and the squared deviations before a variance sum are
        # pointwise, but their FX targets are the reduction or an extra node.
        original = node.meta.get("orig_node", node)
        statistic = (
            isinstance(original.target, torch._ops.OpOverload)
            and torch.Tag.reduction in original.target.tags
            and node not in self.physical_views
        )
        # A bare dtype cast of one staged tile (or of a cheap view of one)
        # reads exactly that tile: the mma lanes may read it in place.
        cheap = (
            node.target
            in (
                torch.ops.aten._to_copy.default,
                torch.ops.prims.convert_element_type.default,
            )
            and len(dependencies) == 1
            and ranges == result_shape
            and (dependencies[0].cheap or dependencies[0].physical_row is not None)
            and dependencies[0].shape == result_shape
        )
        result = Fragment(
            result_shape,
            fake.dtype,
            lambda coords: self.pointwise_read(
                producer, coords, lambda: self.cast(element(coords), fake.dtype)
            ),
            dependencies=dependencies,
            logical_domain=(
                lambda coords: tuple(
                    mask
                    for value in logical_dependencies
                    for mask in value.broadcast_domain(coords)
                )
            )
            if logical_dependencies
            and (pointwise_domain or (statistic and result_shape))
            else None,
            cheap=cheap,
            physical_row=dependencies[0].physical_row if cheap else None,
            tile_reads=broadcast_reads(dependencies, len(result_shape))
            if pointwise_domain and ranges == result_shape
            else None,
        )
        if (
            statistic
            and len(dependencies) == 1
            and len(dependencies[0].shape) > len(result_shape)
        ):
            # A reduction of a singleton can lower entirely pointwise. Its
            # input coordinates do not right-align with the kept axes.
            return self.reduced_fragment(result, node, values)
        if statistic and not pointwise_domain:
            return self._guard_reduction_domain(result)
        return result

    def several_results(self, node: Node, values: dict[Node, object]) -> list[object]:
        """The variance and the mean of ``torch.var_mean``. Its lowering makes a node for
        each step, and the last one is the call itself."""
        named = {source.name: value for source, value in values.items()}
        named[node.name] = self.pointwise(node, values)
        nodes = cast("dict[int, str]", node.meta["output_nodes"])
        return [named[name] for _index, name in sorted(nodes.items())]

    def _guard_reduction_domain(self, value: Fragment) -> Fragment:
        """Expose new predicates only to readers using logical coordinates.

        A carry retains its initializer's domain and a lazy _mask_to can
        serve both a dot and a reduction. The node emitting the read selects
        the predicates, even when the producer was lowered outside the view.
        """
        domain = value.logical_domain
        if not self.physical_views or domain is None:
            return value

        def read(coords: tuple[str, ...]) -> tuple[OwnershipMask, ...]:
            # A lazy domain read must run with its consumer as V.current_node.
            return () if V.current_node in self.physical_views else domain(coords)

        return replace(value, logical_domain=read)

    def reduced_fragment(
        self, result: Fragment, node: Node, values: dict[Node, object]
    ) -> Fragment:
        """A reduction keeps the ownership predicates of its free axes."""
        lowering = cast("PointwiseLowering | ReductionLowering", node.meta["lowering"])
        (source,) = lowering.input_nodes(node)
        value = values[source]
        if (
            not isinstance(value, Fragment)
            or value.logical_domain is None
            or not value.shape
            or node in self.physical_views
        ):
            return result
        original = node.meta.get("orig_node", node)
        statistic = original.target in (
            torch.ops.aten.mean.dim,
            torch.ops.aten.mean.default,
            torch.ops.aten.var.correction,
            torch.ops.aten.var_mean.correction,
        )
        if not result.shape and not statistic:
            return result
        # The sum inside a mean has no dimension arguments of its own.
        dims = ReductionLowering._get_reduction_dims(original, source.meta["val"])
        axes = tuple(self.df.new_var("fragment_reduction_axis") for _ in value.shape)
        if statistic:
            logical = self._live_lengths(value)
            lengths = [logical[dim] for dim in dims] if logical is not None else []
            count = element_count(lengths)
            # No predicate at all may only mean that none is known, as for the
            # lanes of a range itself, whose length the divisor has already.
            if logical is not None and self._full_axes_proved(
                source, value, logical, dims
            ):
                self.statistic_sizes[original] = count, None
            elif (view := self._compact_view_below(source)) is not None:
                site = view.meta["location"]
                if logical is None or isinstance(count, str):
                    raise PhysicalViewRequired(site)
                self.statistic_sizes[original] = count, site
        if not result.shape:
            return result
        domain = reduction_output_domain(
            value.domain,
            value.shape,
            dims,
            axes=axes,
            keepdim=len(result.shape) == len(value.shape),
        )
        return self._guard_reduction_domain(replace(result, logical_domain=domain))

    def _compact_view_below(self, node: Node) -> Node | None:
        """A reshape or a repeat that moved the live elements of what ``node`` is
        computed from."""
        views = self.view_shapes.keys() | self.compact_repeats
        if not views:
            return None
        inputs = value_inputs(self.graphs)
        pending, seen = [node], {node}
        while pending:
            below = pending.pop()
            if below in views:
                return below
            new = {*inputs.get(below, ())} - seen
            seen |= new
            pending.extend(new)
        return None

    def _full_axes_proved(
        self,
        node: Node,
        value: Fragment,
        dense: tuple[int | str, ...] | None,
        axes: Iterable[int],
    ) -> bool:
        """Whether those of ``axes`` that no predicate bounds have a live element in
        every lane, by the operations that produce the value."""
        full = [i for i in axes if dense is not None and dense[i] == value.shape[i]]
        if not full:
            return True

        def proved_by(shapes: dict[Node, tuple[sympy.Expr, ...]]) -> bool:
            logical = self._logical_shape(node, shapes)
            # A broadcast can restore one bound lost in a conditional while
            # another axis remains unknown. Check every full axis.
            return (
                logical is not None
                and len(logical) == len(value.shape)
                and all(self.static_extent(logical[i]) == value.shape[i] for i in full)
            )

        return proved_by(self.view_shapes) or proved_by(self._proved_shapes)

    def with_common_lengths(
        self,
        call: Node,
        merged: list[Fragment],
        arms: list[list[Fragment]],
    ) -> list[Fragment]:
        merged = [*merged]
        for index, results in enumerate(zip(*arms, strict=True)):
            items = [
                item
                for item in call.users
                if item.target is operator.getitem
                and cast("int", item.args[1]) % len(merged) == index
            ]
            shape = merged[index].shape
            axes = tuple(self.df.new_var("fragment_arm_axis") for _ in shape)
            sizes = dict(zip(axes, shape, strict=True))
            lengths, other = (
                rectangular_shape(value.domain(axes), sizes) for value in results
            )
            if lengths is None or lengths != other or self.physical_views & {*items}:
                continue
            merged[index] = self._guard_reduction_domain(
                replace(merged[index], logical_domain=_bounded_by(lengths, shape))
            )
        return merged

    def _logical_shape(
        self, node: Node, proved: dict[Node, tuple[sympy.Expr, ...]]
    ) -> tuple[sympy.Expr, ...] | None:
        value = node.meta.get("val")
        if not isinstance(value, torch.Tensor):
            return None
        if node.target is _tracing_ops._host_tensor:
            return tuple(
                self.env.specialize_expr(
                    cast("sympy.Expr", size._sympy_())
                    if isinstance(size, torch.SymInt)
                    else sympy.Integer(size)
                )
                for size in value.shape
            )
        return _fragment_logical_shape(
            self.env,
            node,
            scalar_indexed_loads=True,
            tensor_indexed_loads=True,
            padded_reshape=True,
            proven_domains=proved,
        )

    def _lengths_at(
        self, location: SourceLocation, proved: dict[Node, tuple[sympy.Expr, ...]]
    ) -> tuple[Length | None, ...] | None:
        """The live lengths of the tensor that the expression at ``location`` makes."""
        nodes = (n for g in self.graphs for n in g.graph.nodes)
        made = [n for n in nodes if n.meta.get("location") == location]
        logical = self._logical_shape(made[-1], proved) if made else None
        return None if logical is None else self._lengths(logical)

    def _active_tiles(self) -> dict[str, sympy.Expr]:
        """The lengths of the tiles whose loops are open, with their symbols."""
        tiles: dict[str, sympy.Expr] = {}
        for bid in self.offsets:
            width = self.df.resolved_block_size(bid)
            if isinstance(width, int) and width > 1:
                live = ast.parse(self.tile_live_extent(bid, width), mode="eval")
                tiles[ast.unparse(live)] = self.env.block_sizes[bid].symbol()
        return tiles

    def _lengths(self, logical: tuple[sympy.Expr, ...]) -> tuple[Length | None, ...]:
        """The lengths of a proved shape: numbers, or expressions in a tile."""
        named = {
            symbol: int(length) if length.isdigit() else length
            for length, symbol in (
                *self.tile_lengths.items(),
                *self._active_tiles().items(),
            )
        }
        return tuple(int(n) if n.is_Integer else named.get(n) for n in logical)

    def _symbols(self, lengths: tuple[Length, ...]) -> tuple[sympy.Expr, ...]:
        """The other way around. A new length equals no other one."""
        tiles = self._active_tiles()

        def symbol(length: Length) -> sympy.Expr:
            if isinstance(length, int):
                return sympy.Integer(length)
            text = ast.unparse(ast.parse(length, mode="eval"))
            return tiles.get(text) or self.tile_lengths.setdefault(text, sympy.Dummy())

        return tuple(map(symbol, lengths))

    def _reshaped(
        self,
        node: Node,
        live: tuple[sympy.Expr, ...],
        proved: dict[Node, tuple[sympy.Expr, ...]],
    ) -> tuple[sympy.Expr, ...] | None:
        """The live lengths that a reshape or a repeat will have."""
        lengths = self._lengths(live)
        if node in self.physical_views or None in lengths:
            return None
        lengths = cast("tuple[Length, ...]", lengths)
        source = self.shape(cast("Node", node.args[0]).meta["val"].shape)
        if node.target not in RESHAPES:
            return self._symbols(self._repeated(node, lengths, source))
        shape = self.shape(node.meta["val"].shape)
        target = self._reshape_arguments.shape(
            node,
            shape,
            lengths,
            source,
            lambda location: self._lengths_at(location, proved),
        )
        # (The physical shape stands for the elements in order, with predicates.)
        if target is None or (target == shape and lengths != source):
            return None
        return self._symbols(target)

    @property
    def _proved_shapes(self) -> dict[Node, tuple[sympy.Expr, ...]]:
        """The reshapes that moved live elements, and what crosses a loop or a branch."""
        if not any(control_flow_calls(info.graph) for info in self.graphs):
            return self.view_shapes
        # A body can capture a reshape that was emitted since the last time, and its
        # tiles have lengths inside their loop only.
        known = len(self.view_shapes), *self.offsets.values()
        if self._crossing is None or self._crossing[0] != known:
            shapes = crossing_shapes(
                self.graphs, self.view_shapes, self._logical_shape, self._reshaped
            )
            self._crossing = known, shapes
        return self._crossing[1]

    def compact_reshape(
        self, node: Node, source: Fragment, shape: tuple[int, ...]
    ) -> Fragment | None:
        """Read an inferred reshape in the source's logical row-major order.

        Flattening a 4 by 6 load at its physical stride of 8 leaves holes in
        K that need not line up with those of the other operand of a dot.
        Keep the allocated shape, but put the padding after the live indices
        of the inferred dimension.
        """
        capacity = math.prod(shape)
        if not shape or not capacity or node in self.physical_views:
            return None
        dense = self._live_lengths(source)
        if not self._full_axes_proved(
            cast("Node", node.args[0]), source, dense, range(len(source.shape))
        ):
            if math.prod(source.shape) == capacity == max(shape) == max(source.shape):
                # A single axis beside dims of one: its elements keep their places,
                # however many of them are padding.
                return None
            raise PhysicalViewRequired(node.meta["location"])
        if dense == source.shape:
            return None
        inferred = self._reshape_arguments.shape(
            node,
            shape,
            dense,
            source.shape,
            lambda location: self._lengths_at(location, self._proved_shapes),
        )
        if inferred is None or capacity != math.prod(source.shape):
            raise PhysicalViewRequired(node.meta["location"])
        if dense is None or inferred == shape:
            return None
        target = inferred
        # A later view can trace a full axis through this view's
        # transpose even though the original FX shape includes padding.
        self.view_shapes[node] = self._symbols(target)
        if target == dense and shape == source.shape:
            return source

        def coordinates(coords: tuple[str, ...]) -> tuple[str, ...]:
            # Padding only at the end leaves the addresses unchanged. Still
            # give the next view the proved row bound, even after a transpose.
            if dense[1:] == source.shape[1:] and target[1:] == shape[1:]:
                return self.coordinates(self.flatten(coords, shape), source.shape)
            flat = coords[0]
            for size, index in zip(target[1:], coords[1:], strict=True):
                flat = f"({flat}) * ({size}) + ({index})"
            indices = []
            for size in reversed(dense):
                indices.append(f"({flat}) % ({size})")
                flat = f"({flat}) // ({size})"
            return tuple(reversed(indices))

        return self._laid_out(source, shape, coordinates, target)

    def _live_lengths(self, value: Fragment) -> tuple[Length, ...] | None:
        """The live lanes of each axis that the predicates of ``value`` tell."""
        axes = tuple(self.df.new_var("fragment_view_axis") for _ in value.shape)
        return rectangular_shape(
            value.domain(axes), dict(zip(axes, value.shape, strict=True))
        )

    def _tile_values(self, length: str) -> set[int] | None:
        """The values of ``length`` in the tiles of the loops around it. The first tile
        of a loop stands for all but the last one."""
        names = coordinate_names(length)
        tiles: list[list[dict[str, int]]] = []
        for bid, offset in self.offsets.items():
            end = self.bounds[bid]
            if not names & {offset, end}:
                continue
            width = self.df.resolved_block_size(bid)
            interval = self.tile_intervals.get(offset)
            if interval is None or not isinstance(width, int):
                return None
            start, stop = interval
            last = start + max(0, stop - start - 1) // width * width
            tiles.append(
                [{offset: at, end: min(at + width, stop)} for at in {start, last}]
            )
        values = {
            evaluated(length, {k: v for tile in each for k, v in tile.items()})
            for each in itertools.product(*tiles)
        }
        return None if None in values else cast("set[int]", values)

    def _laid_out(
        self,
        source: Fragment,
        shape: tuple[int, ...],
        coordinates: Callable[[tuple[str, ...]], tuple[str, ...]],
        live: tuple[Length, ...] | None,
    ) -> Fragment:
        """``source`` read at other ``coordinates``. The first ``live`` lanes of each
        axis hold elements, or else those whose coordinates are live in ``source``."""
        if live is None:
            return self._guard_reduction_domain(
                Fragment(
                    shape,
                    source.dtype,
                    lambda coords: source.read(
                        self.coordinate_locals(coordinates(coords))
                    ),
                    source.resident,
                    (source,),
                    logical_domain=lambda coords: source.domain(coordinates(coords)),
                )
            )
        bounds = _bounded_by(live, shape)

        def read(coords: tuple[str, ...]) -> str:
            value = source.read(self.coordinate_locals(coordinates(coords)))
            # The coordinates wrap after the last element. Preserve a load's
            # zero fill even for consumers whose zero mask was optimized out.
            return f"({value} if {self.predicate(bounds(coords))} else {self.cast('0', source.dtype)})"

        return Fragment(
            shape,
            source.dtype,
            read,
            source.resident,
            (source,),
            logical_domain=bounds,
        )

    def _counted_from_the_end(
        self, node: Node, source: Fragment, slices: list[object]
    ) -> list[object]:
        """The index of a select: a negative one counts from the last element."""
        index = cast("int", node.kwargs.get("index", node.args[-1]))
        dim = next(i for i, item in enumerate(slices) if item != slice(None))
        live = self._live_lengths(source) if index < 0 else None
        if live is None or live[dim] == source.shape[dim]:
            return slices
        slices = [*slices]
        slices[dim] = f"({live[dim]}) - {-index}"
        return slices

    def laid_out_lanes(
        self, node: Node, source: Fragment, shape: tuple[int, ...]
    ) -> Fragment | None:
        """A flip or a repeat of a value with padding.

        It stays behind the live elements of an axis whose length is known. In the
        physical layout the lanes keep their places, and their predicates.
        """
        known = self._live_lengths(source)
        if known == source.shape or 0 in shape:
            return None
        live = None if node in self.physical_views else known
        lanes = [*zip(live or source.shape, source.shape, strict=True)]
        if node.target is torch.ops.prims.rev.default:
            dims = {dim % len(lanes) for dim in cast("list[int]", node.args[1])}

            def flipped(coords: tuple[str, ...]) -> tuple[str, ...]:
                return tuple(
                    f"(({size}) - 1 - ({coord}) + {full}) % {full}"
                    if dim in dims
                    else coord
                    for dim, ((size, full), coord) in enumerate(
                        zip(lanes, coords, strict=True)
                    )
                )

            return self._laid_out(source, shape, flipped, live)
        new = len(shape) - len(lanes)
        if live is not None:
            self.compact_repeats.add(node)
            operand = cast("Node", node.args[0])
            logical = self._logical_shape(operand, self._proved_shapes)
            lengths = None if logical is None else self._lengths(logical)
            if lengths is not None and None not in lengths:
                self.view_shapes[node] = self._symbols(
                    self._repeated(
                        node, cast("tuple[Length, ...]", lengths), source.shape
                    )
                )
                copies = cast("list[int]", node.args[1])[new:]
                if all(
                    a == b or n == 1
                    for a, b, n in zip(lengths, live, copies, strict=True)
                ):
                    self.copies_in_order.add(node)
            live = self._repeated(node, live, source.shape)

        def repeated(coords: tuple[str, ...]) -> tuple[str, ...]:
            return tuple(
                coord if copies == full else f"({coord}) % ({size})"
                for coord, copies, (size, full) in zip(
                    coords[new:], shape[new:], lanes, strict=True
                )
            )

        return self._laid_out(source, shape, repeated, live)

    def _repeated(
        self, node: Node, live: tuple[Length, ...], source: tuple[int, ...]
    ) -> tuple[Length, ...]:
        """The live lengths of a repeat, whose operand has ``source`` lanes."""
        shape = self.shape(node.meta["val"].shape)
        new = len(shape) - len(source)

        def length(size: Length, lanes: int, full: int) -> Length:
            if lanes == full or isinstance(size, int):
                return size if lanes == full else size * (lanes // full)
            return f"min({lanes}, ({size}) * {lanes // full})"

        return (*shape[:new], *map(length, live, shape[new:], source))

    def graph(
        self,
        graph: torch.fx.Graph,
        values: dict[Node, object],
        *,
        output_indices: frozenset[int] | None = None,
        private_loop_outputs: dict[int, tuple[Node, Fragment]] | None = None,
        allow_direct_store: bool = True,
    ) -> object:
        if (
            allow_direct_store
            and output_indices == frozenset()
            and self.df.config.get("cute_gathered_page_direct_store")
            and emit_direct_gathered_page(self, graph, values)
        ):
            return []
        if output_indices is None and self.df.config.get(
            "cute_fragment_half_mma", False
        ):
            fused = gathered_softmax_page(self, graph, values, private_loop_outputs)
            if fused is not None:
                return fused
        if private_loop_outputs is not None:
            # Ordinary graph evaluation does not promise that all readers of
            # an incoming carry finished before a returned fragment aliases it.
            # Keep its established parallel-assignment/synchronization path.
            private_loop_outputs.clear()

        cache_nodes = (
            producer_cache_candidates(
                graph,
                self.shape,
                several=not self.scopes,
                row_values=self.row_values,
            )
            if self.df.config.get("cute_fragment_producer_cache", False)
            else frozenset()
        )
        previous_opaque = self.lazy_opaque_producers
        pure_plan = (
            pure_producer_plan(
                graph,
                self.env,
                cache_nodes=cache_nodes,
                shape=self.shape,
                graphs=self.graphs,
            )
            if self.df.config.get("cute_fragment_pure_producer_regions", False)
            and not self.scopes
            else None
        )
        self.lazy_opaque_producers = pure_plan.lazy if pure_plan else frozenset()
        if pure_plan is not None:
            cache_nodes = (cache_nodes - pure_plan.replicated) | pure_plan.publications
        previous_scans, previous_reductions = self.scan_plans, self.scan_reductions
        plans = (
            completed_scan_plans(graph, self.shape)
            if self.df.config.get("cute_fragment_scan_exports", False)
            and not self.scopes
            else ()
        )
        self.scan_plans = {plan.scan: plan for plan in plans}
        self.scan_reductions = {
            node: plan for plan in plans for node in plan.reductions
        }
        uses = {node: len(node.users) for node in graph.nodes}
        dependencies = {node: node.all_input_nodes for node in graph.nodes}
        for node in graph.nodes:
            if node.target is _tracing_ops._phi:
                # This emitter's loop carries are initialized before the loop,
                # and its two branch extractions already name one joined slot.
                # The phi selects args[1]; args[0] is tracing bookkeeping only.
                selected = node.args[1]
                dependencies[node] = [selected] if isinstance(selected, Node) else []
                for source in node.all_input_nodes:
                    if source not in dependencies[node]:
                        uses[source] -= 1
        if output_indices is not None:
            output = graph.find_nodes(op="output")[0]
            returns = cast("list[Node]", output.args[0])
            retained = {returns[index] for index in output_indices}
            # An FX user is one edge even if a value occurs in several slots.
            # Remove only the unobserved return edge, not any executable use.
            for source in output.all_input_nodes:
                if source not in retained:
                    uses[source] -= 1
        regions = (
            atomic_consumer_regions(self.graphs, self.env)
            if self.df.config.get("cute_fragment_atomic_consumer_fusion", False)
            and not self.scopes
            else {}
        )
        region: AtomicConsumerRegion | None = None
        updates: list[tuple[Callable[[tuple[str, ...]], None], bool]] = []
        held: list[object] = []
        previous_cache_nodes, previous_region = self.cache_nodes, self.active_region
        self.cache_nodes = frozenset(cache_nodes)
        self.active_region = None
        self.scopes.append(values)
        self.scope_uses.append(uses)
        try:
            for node in graph.nodes:
                if self.warp_producer_recorder is not None:
                    self.warp_producer_recorder.enter(node)
                if node.op == "placeholder":
                    continue
                if node.op == "output":
                    assert region is None
                    self.flush_pending_barrier()
                    if output_indices is not None:
                        return [
                            _resolve(source, values)
                            if index in output_indices
                            else None
                            for index, source in enumerate(
                                cast("list[Node]", node.args[0])
                            )
                        ]
                    return _resolve(node.args[0], values)
                if (
                    node in regions
                    and not cache_nodes.intersection(regions[node].nodes)
                    and self.can_fuse_atomics(regions[node], values)
                ):
                    assert region is None
                    region = regions[node]
                    self.active_region = region
                    assert not self.iteration_local_returns
                    self.iteration_local_returns = frozenset(region.local_returns)
                    updates, held = [], []
                    self.held.append(held)
                if region is not None:
                    held.extend(
                        (
                            _resolve(node.args, values),
                            [_resolve(value, values) for value in node.kwargs.values()],
                        )
                    )
                with node.meta["location"], V.set_current_node(node):
                    values[node] = (
                        self.node(node, values, updates)
                        if region is not None
                        and node in (*region.atomics, *region.stores)
                        else self.node(node, values)
                    )
                    if region is not None:
                        held.append(values[node])
                    if node in cache_nodes:
                        value = values[node]
                        assert isinstance(value, Fragment)
                        values[node] = self.materialize(value)
                for source in dependencies[node]:
                    uses[source] -= 1
                    if uses[source] == 0:
                        values.pop(source, None)
                if uses[node] == 0:
                    values.pop(node, None)
                if region is not None and node is region.nodes[-1]:
                    self.fused_atomic_updates(region, updates)
                    self.held.pop()
                    region = None
                    self.active_region = None
                    self.iteration_local_returns = frozenset()
        finally:
            self.iteration_local_returns = frozenset()
            self.lazy_opaque_producers = previous_opaque
            self.scan_plans, self.scan_reductions = previous_scans, previous_reductions
            self.cache_nodes, self.active_region = previous_cache_nodes, previous_region
            self.scopes.pop()
            self.scope_uses.pop()
        raise AssertionError("graph has no output")

    def node(
        self,
        node: Node,
        values: dict[Node, object],
        deferred_updates: list[tuple[Callable[[tuple[str, ...]], None], bool]]
        | None = None,
    ) -> object:
        target = node.target
        # A run of batched host loads ends at the first node that is neither
        # one of them nor a lazy recipe (which emits nothing until consumed).
        if (
            self.pending_barrier
            and not self.batchable_host_load(node, values)
            and not self.transparent_node(node)
        ):
            self.synchronize()
        if target is torch.ops.aten.sum.dim_IntList:
            folded = self.folded_row_sums.pop(node, None)
            if folded is not None:
                return folded
        if target is _tracing_ops._phi:
            return _resolve(node.args[1], values)
        fake = node.meta.get("val")
        if target in (_tracing_ops._get_symnode, torch.ops.aten.sym_size.int):
            # Shape-only graph dependencies are intentionally absent from
            # the evaluated value slice of an independent row carry.
            return fake
        args = cast("tuple[object, ...]", _resolve(node.args, values))
        if target is _tracing_ops._host_tensor:
            return self.host_tensor(node)
        if target is _tracing_ops._new_var:
            return args[0]
        if target is operator.getitem:
            sequence, index = args
            assert isinstance(sequence, (list, tuple)) and isinstance(index, int)
            return sequence[index]
        # CTA-local targets have a proved initialize/update/final-read lifetime.
        # Coalesce only updates to disjoint targets. Repeated updates to one
        # target retain their collective epoch boundary, including floating
        # association across threads. Finish pending writes before a read,
        # storage reuse, or conservative effect boundary.
        # Alias-only nodes above do not access memory. Check physical storage,
        # including lazy dependencies, so consumers cannot hide an alias.
        local_update = (
            target is atomic_ops.atomic_add
            and isinstance(args[0], Fragment)
            and id(args[0]) in self.local_logical_sizes
            and not node.users
        )
        read_args = args[1:] if local_update else args
        if (
            target in (_tracing_ops._if, _tracing_ops._while_loop)
            or _tracing_ops.is_for_loop_target(target)
            or (target is atomic_ops.atomic_add and not local_update)
            or (
                local_update
                and cast("Fragment", args[0]).storage in self.pending_local_atomics
            )
            or self.pending_local_atomics
            & self.referenced_buffers(
                [
                    *read_args,
                    *(_resolve(value, values) for value in node.kwargs.values()),
                ]
            )
        ):
            # A loop can execute zero times. Never let a barrier generated only
            # in its body discharge a write from before that loop.
            self.synchronize_local_atomics()
        if target is _tracing_ops._if:
            return self.conditional(node, values)
        if target is _tracing_ops._while_loop:
            return self.resident_while(node, values)
        if _tracing_ops.is_for_loop_target(target):
            if self.df.config.get("cute_fragment_half_mma", False):
                panel = gathered_bf16_dot(self, node, values)
                if panel is not None:
                    return panel
            if (
                self.df.config.get("cute_fragment_row_carry", False)
                and self.cg.current_root_graph_info is not None
                and self.cg.current_root_graph_info.graph_id
                in self.env.config_spec.cute_fragment_row_carry_root_ids
            ):
                folded = folded_results(self, node, values)
                if folded is not None:
                    return folded
            return self.loop(node, values)
        if target is atomic_ops.atomic_add:
            if deferred_updates is not None:
                return self.atomic_add(node, values, deferred_updates)
            return self.atomic_add(node, values)
        if target in (memory_ops.load, memory_ops.store):
            return self.memory(
                node, values, target is memory_ops.store, deferred_updates
            )
        if is_ordered_selection(node):
            return self.topk(node, values)
        if target is torch.ops.aten.gather.default:
            from .bounded_gather import prove_gather

            if (
                self.df.config.get("cute_fragment_bounded_gather", False) is True
                and prove_gather(self.env, node, graphs=self.graphs) is not None
            ):
                return self.bounded_gather(node, values)
            return self.topk_gather(node, values)
        if target is matmul_ops.dot:
            return self.dot(node, values)
        if target is scan_ops._associative_scan:
            return self.scan(node, values)
        if target is torch.ops.aten._assert_async.msg:
            lowering = cast("ScalarFragmentAssertionLowering", node.meta["lowering"])
            predicate = args[0]
            if not isinstance(predicate, Fragment) or predicate.shape != ():
                raise exc.BackendUnsupported("cute", lowering.requirement)
            lowering.emit(self, predicate)
            return None
        if target is inline_asm_ops.inline_asm_elementwise:
            assert isinstance(fake, torch.Tensor)
            asm, constraints, operands, dtype, _is_pure, _pack = args
            assert isinstance(operands, (tuple, list))
            fragments = tuple(cast("Fragment", operand) for operand in operands)

            def inline_asm(coords: tuple[str, ...]) -> str:
                inputs = ", ".join(
                    self.cast(operand.broadcast(coords), operand.dtype)
                    for operand in fragments
                )
                arguments = f"({inputs},)" if inputs else "()"
                return (
                    f"_cute_inline_asm_elementwise({arguments}, asm={asm!r}, "
                    f"constraints={constraints!r}, dtype={self.dtype(fake.dtype)}, "
                    "is_pure=True)"
                )

            # This exact compiler decoder reads only its two scalar inputs;
            # unlike arbitrary "pure" ASM it cannot observe the executing lane.
            # Keep it pointwise like the integer recipe it replaces, rather
            # than adding a shared-memory publication that may exceed capacity.
            native_decode = native_s2f6_asm_matches(
                asm, constraints, dtype, _is_pure, _pack, len(fragments)
            ) and all(operand.dtype is torch.int32 for operand in fragments)
            if native_decode or node in self.lazy_opaque_producers:
                return Fragment(
                    self.shape(fake.shape),
                    fake.dtype,
                    lambda coords: self.pointwise_read(
                        node, coords, lambda: self.cast(inline_asm(coords), fake.dtype)
                    ),
                    dependencies=fragments,
                )

            # Opaque scalar programs may be expensive and can feed several
            # consumers. Evaluate each logical element once before sharing it.
            return self.materialize(
                Fragment(
                    self.shape(fake.shape),
                    fake.dtype,
                    inline_asm,
                    dependencies=fragments,
                )
            )
        if target in (tile_ops.tile_begin, tile_ops.tile_end, tile_ops.tile_id):
            return fake
        if target is tile_ops.tile_index:
            assert isinstance(fake, torch.Tensor)
            block_id = self.env.resolve_block_id(args[0])
            assert block_id in self.offsets
            offset = self.offsets[block_id]
            lane_mask = self.tile_lane_predicate(block_id)
            return Fragment(
                self.shape(fake.shape),
                fake.dtype,
                lambda coords: self.convert(
                    f"({offset}) + ({coords[0]})", self.env.index_dtype, fake.dtype
                ),
                logical_domain=lambda coords: (lane_mask(coords[0]),),
                pure=True,
            )
        if target in (torch.ops.aten.fmin.default, torch.ops.aten.fmax.default):
            assert isinstance(fake, torch.Tensor)
            inputs = tuple(cast("Fragment", value) for value in args)
            logical_inputs = tuple(value for value in inputs if value.logical_domain)
            lowering = node.meta["lowering"]

            def numeric_extremum(coords: tuple[str, ...]) -> str:
                operands = {
                    cast("Node", source): expr_from_string(value.broadcast(coords))
                    for source, value in zip(node.args, inputs, strict=True)
                }
                context = scalar_lowering_context(self.cg, operands)
                expression = lowering.codegen(context, node)
                assert isinstance(expression, ast.AST)
                return self.cast(ast.unparse(expression), fake.dtype)

            return Fragment(
                self.shape(fake.shape),
                fake.dtype,
                lambda coords: self.pointwise_read(
                    node, coords, lambda: numeric_extremum(coords)
                ),
                dependencies=inputs,
                logical_domain=(
                    lambda coords: tuple(
                        mask
                        for value in logical_inputs
                        for mask in value.broadcast_domain(coords)
                    )
                )
                if logical_inputs
                else None,
            )
        if "output_nodes" in node.meta:
            return self.several_results(node, values)
        if target in (torch.ops.prims.rev.default, torch.ops.aten.repeat.default):
            source = cast("Fragment", values[cast("Node", node.args[0])])
            laid_out = self.laid_out_lanes(
                node, source, self.shape(node.meta["val"].shape)
            )
            if laid_out is not None:
                return laid_out
        if isinstance(node.meta["lowering"], ReductionLowering):
            return self.reduced_fragment(self.pointwise(node, values), node, values)
        if isinstance(node.meta["lowering"], PointwiseLowering):
            return self.pointwise(node, values)
        if not isinstance(fake, torch.Tensor):
            return fake
        shape = self.shape(fake.shape)
        if target in (
            creation_ops.full,
            torch.ops.aten.full.default,
            torch.ops.aten.scalar_tensor.default,
            _tracing_ops._constant_tensor,
        ):
            value = (
                args[1]
                if target in (creation_ops.full, torch.ops.aten.full.default)
                else args[0]
            )
            declared_shape = (
                self.shape(args[0])
                if target in (creation_ops.full, torch.ops.aten.full.default)
                else shape
            )
            result = Fragment(
                shape,
                fake.dtype,
                lambda _: self.convert(
                    self.value_scalar(
                        value,
                        (fake.dtype,),
                        # torch.tensor constructs a tensor from its input;
                        # full and scalar_tensor perform scalar assignment.
                        assignment_dtype=(
                            None
                            if target is _tracing_ops._constant_tensor
                            else fake.dtype
                        ),
                    ),
                    value.dtype
                    if isinstance(value, Fragment)
                    else scalar_value_dtype(value),
                    fake.dtype,
                    fill=True,
                ),
                dependencies=(value,) if isinstance(value, Fragment) else (),
                logical_domain=(
                    lambda coords: tuple(
                        f"({coord}) < ({size})"
                        for coord, size in zip(coords, declared_shape, strict=True)
                    )
                )
                if declared_shape != shape
                else None,
                pure=not isinstance(value, Fragment),
            )
            if node in self.local_allocations:
                result = self.materialize(result)
                assert result.storage is not None
                self.local_storage.append(result)
                self.local_logical_sizes[id(result)] = cast("list[int]", node.args[0])[
                    0
                ]
            return result
        if target is torch.ops.prims.iota.default:
            start = _resolve(node.kwargs.get("start", 0), values)
            step = _resolve(node.kwargs.get("step", 1), values)
            # Widen the coordinate before multiplication if either the product
            # or sum could wrap. Common small iotas keep narrow arithmetic.
            wide = fake.dtype == torch.int64
            if wide and isinstance(start, int) and isinstance(step, int):
                last_delta = max(shape[0] - 1, 0) * step
                wide = not all(
                    -(1 << 31) <= v < (1 << 31)
                    for v in (start, step, last_delta, start + last_delta)
                )

            def iota(coords: tuple[str, ...]) -> str:
                coord = self.cast(coords[0], torch.int64) if wide else coords[0]
                return self.cast(
                    f"({self.scalar(start, wide=wide)}) + ({coord}) * ({self.scalar(step, wide=wide)})",
                    fake.dtype,
                )

            return Fragment(
                shape,
                fake.dtype,
                iota,
                pure=True,
                affine=(start, step)
                if len(shape) == 1
                and isinstance(start, int)
                and isinstance(step, int)
                and not isinstance(start, bool)
                and not isinstance(step, bool)
                else None,
            )
        source = args[0]
        assert isinstance(source, Fragment)
        if target is torch.ops.aten.alias.default:
            return source
        if target is torch.ops.aten.view.dtype:
            # Equal-width reinterpretation retains element ownership. Round
            # any widened arithmetic back to its declared dtype first.
            return Fragment(
                shape,
                fake.dtype,
                lambda coords: (
                    f"{self.cast(source.read(coords), source.dtype)}"
                    f".bitcast({self.dtype(fake.dtype)})"
                ),
                dependencies=(source,),
                logical_domain=source.logical_domain,
                tile_reads=source.tile_reads,
            )
        if target in (_tracing_ops._mask_to, _tracing_ops._mask_select):
            if target is _tracing_ops._mask_to:
                # (The size in the trace can be a padded one, ``pointwise``.)
                shape = source.shape
            source_fake = cast("torch.Tensor", cast("Node", node.args[0]).meta["val"])
            blocks = cast("tuple[int, ...]", args[2]) if len(args) == 3 else None
            other = args[1]
            fallback = other if isinstance(other, Fragment) else None

            def tile_masks(coords: tuple[str, ...]) -> list[OwnershipMask]:
                # _mask_to fills every invalid lane, including a locally
                # padded allocation. _mask_select tests only the named loop
                # tiles: a lane can still hold a valid carry from an earlier
                # iteration when the last iteration does not visit it.
                masks: list[OwnershipMask] = (
                    list(source.domain(coords))
                    if blocks is None and source.logical_domain
                    else []
                )
                for coord, size in zip(coords, source_fake.shape, strict=True):
                    bid = self.env.resolve_block_id(size)
                    if bid is None or (
                        blocks is not None
                        and self.env.canonical_block_id(bid) not in blocks
                    ):
                        continue
                    if bid in self.offsets:
                        masks.append(self.tile_lane_predicate(bid)(coord))
                    elif self.env.block_sizes[bid].reduction:
                        masks.append(
                            f"(({coord}) < ({self.sym(self.env.block_sizes[bid].numel)}))"
                        )
                return masks

            def masked(coords: tuple[str, ...]) -> str:
                alt = (
                    fallback.broadcast(coords)
                    if fallback is not None
                    else self.scalar(other)
                )
                dtype = fake.dtype
                select_dtype = masked_select_dtype(dtype)
                selected = f"({self.cast(source.read(coords), select_dtype)} if {self.predicate(tile_masks(coords))} else {self.cast(alt, select_dtype)})"
                return selected if select_dtype == dtype else self.cast(selected, dtype)

            domain = source.logical_domain
            if fallback is not None and (domain or fallback.logical_domain):

                def selected_domain(
                    coords: tuple[str, ...],
                ) -> tuple[OwnershipMask, ...]:
                    return selected_ownership(
                        tile_masks(coords),
                        source.domain(coords),
                        fallback.broadcast_domain(coords),
                    )

                domain = selected_domain
            return Fragment(
                shape,
                fake.dtype,
                masked,
                dependencies=(source, fallback) if fallback is not None else (source,),
                logical_domain=domain,
                tile_reads=broadcast_reads(
                    (source, fallback) if fallback is not None else (source,),
                    len(shape),
                ),
            )
        tensor_index = static_tensor_index(node)
        if target is view_ops.subscript or tensor_index is not None:
            slices = (
                tensor_index[1]
                if tensor_index is not None
                else cast("list[object]", args[1])
            )
            if target is torch.ops.aten.select.int:
                slices = self._counted_from_the_end(node, source, slices)

            def subscript_coordinates(coords: tuple[str, ...]) -> tuple[str, ...]:
                result: list[str] = []
                dim = 0
                source_dim = 0
                for item in slices:
                    if item is None:
                        dim += 1
                    elif isinstance(item, slice):
                        begin = item.start or 0
                        step = item.step or 1
                        result.append(
                            f"({self.scalar(begin)}) + ({coords[dim]}) * ({self.scalar(step)})"
                        )
                        dim += 1
                        source_dim += 1
                    else:
                        position = self.scalar(item)
                        result.append(f"({position}) % {source.shape[source_dim]}")
                        source_dim += 1
                result.extend(coords[dim:])
                return tuple(result)

            def subscript(coords: tuple[str, ...]) -> str:
                return source.read(
                    self.coordinate_locals(subscript_coordinates(coords))
                )

            # ``x[None, :, :]``: new singleton axes and whole slices only keep
            # the staged tile's row order.
            cheap_view = (
                (source.cheap or source.physical_row is not None)
                and all(item is None or item == slice(None) for item in slices)
                and len(shape) >= 2
                and len(source.shape) >= 2
                and slices[-1] == slice(None)
                and (len(slices) < 2 or slices[-2] == slice(None))
            )
            return Fragment(
                shape,
                fake.dtype,
                subscript,
                source.resident,
                (source,),
                logical_domain=lambda coords: source.domain(
                    subscript_coordinates(coords)
                ),
                cheap=cheap_view,
                physical_row=source.physical_row if cheap_view else None,
                tile_reads=subscript_reads(source, slices),
            )
        if target is torch.ops.aten.permute.default:
            order = cast("list[int]", args[1])
            return Fragment(
                shape,
                fake.dtype,
                lambda coords: source.read(
                    tuple(coords[order.index(i)] for i in range(len(order)))
                ),
                source.resident,
                (source,),
                logical_domain=lambda coords: source.domain(
                    tuple(coords[order.index(i)] for i in range(len(order)))
                ),
                tile_reads=frozenset(
                    read._replace(strides=tuple(read.strides[i] for i in order))
                    for read in source.tile_reads
                )
                if source.tile_reads is not None
                else None,
            )
        if target in (torch.ops.aten.expand.default, torch.ops.aten.clone.default):
            # A broadcast of a staged tile (or of a cheap view of one) keeps
            # the tile's own row order wherever it is not broadcast.
            cheap_view = (
                (source.cheap or source.physical_row is not None)
                and len(shape) >= 2
                and source.shape[-2:] == shape[-2:]
            )
            return Fragment(
                shape,
                fake.dtype,
                source.broadcast,
                source.resident,
                (source,),
                logical_domain=source.broadcast_domain,
                cheap=cheap_view,
                physical_row=source.physical_row if cheap_view else None,
                tile_reads=broadcast_reads((source,), len(shape)),
            )
        if target in (
            *RESHAPES,
            torch.ops.aten.unsqueeze.default,
            torch.ops.aten.squeeze.default,
            torch.ops.aten.squeeze.dim,
            torch.ops.aten.squeeze.dims,
        ):
            if target in RESHAPES:
                compact = self.compact_reshape(node, source, shape)
                if compact is not None:
                    return compact
            # Singleton views preserve logical element order. Read through the
            # source recipe so permuted layouts and resident aliases retain
            # their own physical addressing and shared-buffer lifetimes.
            source_live = [i for i, size in enumerate(source.shape) if size != 1]
            target_live = [i for i, size in enumerate(shape) if size != 1]
            structural = [source.shape[i] for i in source_live] == [
                shape[i] for i in target_live
            ]

            def view_domain(coords: tuple[str, ...]) -> tuple[OwnershipMask, ...]:
                domain = source.domain(
                    self.source_coordinates(coords, shape, source.shape)
                )
                if math.prod(shape) == math.prod(source.shape):
                    return domain
                # Indexing may pad a singleton view without preserving numel.
                # Bound the flat coordinate before unflattening can wrap it.
                return (
                    f"({self.flatten(coords, shape)}) < ({math.prod(source.shape)})",
                    *domain,
                )

            # A singleton-only view of a staged tile (or of a cheap view of
            # one) whose last two live dimensions are the tile's keeps the
            # tile's row order.
            cheap_view = (
                structural
                and (source.cheap or source.physical_row is not None)
                and len(target_live) >= 2
                and len(source_live) >= 2
                and target_live[-1] == len(shape) - 1
                and source_live[-1] == len(source.shape) - 1
            )
            return Fragment(
                shape,
                fake.dtype,
                lambda coords: source.read(
                    self.coordinate_locals(
                        self.source_coordinates(coords, shape, source.shape)
                    )
                ),
                source.resident,
                (source,),
                logical_domain=view_domain,
                cheap=cheap_view,
                physical_row=source.physical_row if cheap_view else None,
                tile_reads=frozenset(
                    read._replace(
                        strides=tuple(
                            read.strides[source_live[target_live.index(i)]]
                            if i in target_live
                            else 0
                            for i in range(len(shape))
                        )
                    )
                    for read in source.tile_reads
                )
                if structural and source.tile_reads is not None
                else None,
            )
        if target is torch.ops.aten.where.self:
            condition, lhs, rhs = cast("tuple[Fragment, Fragment, Fragment]", args)
            logical_dependencies = tuple(
                value
                for value in (condition, lhs, rhs)
                if value.logical_domain is not None
            )
            return Fragment(
                shape,
                fake.dtype,
                lambda coords: (
                    f"({self.cast(lhs.broadcast(coords), fake.dtype)} if {condition.broadcast(coords)} else {self.cast(rhs.broadcast(coords), fake.dtype)})"
                ),
                dependencies=(condition, lhs, rhs),
                # All operands share the broadcast output domain, regardless of
                # which value the predicate selects. Preserve logical tails for
                # the reduction's neutral mask; load/value masks are separate.
                logical_domain=(
                    lambda coords: tuple(
                        mask
                        for value in logical_dependencies
                        for mask in value.broadcast_domain(coords)
                    )
                )
                if logical_dependencies
                else None,
                tile_reads=broadcast_reads((condition, lhs, rhs), len(shape)),
            )
        raise exc.BackendUnsupported("cute", f"computed fragment operation {target}")


def computed_fragment_supported(
    env: CompileEnvironment,
    graphs: list[GraphInfo],
    *,
    physical_axes: frozenset[int] = frozenset(),
    owned_iota_axes: frozenset[int] = frozenset(),
    selection_owned: bool = False,
    row_carry_owned: bool = False,
    snapshot_owned: bool = False,
    bounded_gather_owned: bool = False,
    gathered_fold_owned: bool = False,
    allow_unbound: bool = False,
) -> bool:
    """Structural root ownership shared by search discovery and code generation.

    Exact local sizes, strides, scalar predicates and shared capacity remain
    configuration-dependent checks in the emitter.
    """
    # Jagged loops carry per-parent bounds in their first captured tensor.
    # This owner currently tracks only scalar loop ends; preserve the ordinary
    # jagged lowering instead of treating the maximum end as every row's end.
    if any(
        isinstance(info, ForLoopGraphInfo)
        and any(env.is_jagged_tile(bid) for bid in info.block_ids)
        for info in graphs
    ):
        return False
    while_calls = {
        node
        for info in graphs
        for node in info.graph.nodes
        if node.target is _tracing_ops._while_loop
    }
    if while_calls:
        from .resident_while import resident_while_plan

        try:
            plans = [resident_while_plan(call, graphs) for call in while_calls]
            mutable_while = any(plan.local_allocations for plan in plans)
            needs_bounded_gather = any(
                not plan.local_allocations and not plan.readonly_control
                for plan in plans
            )
            for plan in plans:
                if plan.readonly_control:
                    from .uniform_region_tree import uniform_output_stores_are_writeonly
                    from .uniform_region_tree import uniform_readonly_regions

                    if not uniform_output_stores_are_writeonly(
                        env,
                        graphs,
                        uniform_readonly_regions(graphs),
                        allow_unbound=allow_unbound,
                    ):
                        return False
            if mutable_while:
                prove_local_atomics(graphs)
        except exc.InvalidConfig:
            return False

        if (
            (not bounded_gather_owned and needs_bounded_gather)
            or loop_domain_facts(
                env, graphs, allow_unbound=allow_unbound
            ).resident_whiles
            != while_calls
            or (
                not mutable_while
                and any(
                    node.target in atomic_ops.ATOMIC_OPS
                    for info in graphs
                    for node in info.graph.nodes
                )
            )
        ):
            return False
    # If-only frames also require the complete bound output proof: they need
    # not have a host load or a while-domain check to trigger readonly validation.
    if any(
        node.target is memory_ops.store
        for info in graphs
        if not isinstance(info, RootGraphInfo)
        for node in info.graph.nodes
    ):
        from .uniform_region_tree import uniform_local_regions
        from .uniform_region_tree import uniform_output_stores_are_writeonly

        if any(
            len(node.args) != 4 or node.kwargs
            for info in graphs
            for node in info.graph.nodes
            if node.target is memory_ops.store
        ):
            return False
        try:
            tree = uniform_local_regions(graphs)
        except exc.InvalidConfig:
            pass  # Preserve the independently proved legacy terminal path.
        else:
            if not uniform_output_stores_are_writeonly(
                env, graphs, tree, allow_unbound=allow_unbound
            ):
                return False
    graph_by_id = {info.graph_id: info for info in graphs}
    coordinates = reduction_coordinate_proof(
        env, graphs, physical_axes=physical_axes, owned_iota_axes=owned_iota_axes
    )
    local_allocations = local_atomic_allocations(graphs)
    if not local_allocations and any(
        node.target is atomic_ops.atomic_add
        for info in graphs
        for node in info.graph.nodes
    ):
        return False

    def configured_axis(size: int | torch.SymInt) -> bool:
        if isinstance(size, int):
            return size > 0
        expr = env.specialize_expr(cast("sympy.Expr", size._sympy_()))
        if expr.is_number:
            return int(expr) > 0
        return all(env.get_block_id(symbol) is not None for symbol in expr.free_symbols)

    grid_block_ids = {*env.config_spec.grid_block_ids}

    def resident_state(value: object) -> bool:
        # Per-row state such as an online-softmax max over ``hl.tile([B, L])``
        # has one element per grid coordinate, like a 1-D carry: the ordinary
        # lowering already owns each element. Only carries with a non-grid axis
        # are resident matrices that need independent coordinates.
        return (
            isinstance(value, torch.Tensor)
            and value.ndim > 1
            and not all(
                env.resolve_block_id(size) in grid_block_ids for size in value.shape
            )
        )

    carried: set[Node] = set()
    captures: dict[Node, Node] = {}
    parents = control_flow_parent_entries(graphs)
    for info in graphs:
        if info.graph_id not in parents:
            continue
        node, argument_slot = parents[info.graph_id]
        placeholders = list(info.graph.find_nodes(op="placeholder"))
        captures.update(
            zip(
                placeholders,
                cast("list[Node]", node.args[argument_slot]),
                strict=True,
            )
        )
        if _tracing_ops.is_for_loop_target(node.target):
            for slot in _loop_carry_slots(node).values():
                if resident_state(placeholders[slot].meta.get("val")):
                    carried.add(placeholders[slot])

    contractions = {
        node
        for info in graphs
        for node in info.graph.nodes
        if node.target is matmul_ops.dot
    }

    def reads_any(node: Node, sources: set[Node]) -> bool:
        pending = [node]
        seen: set[Node] = set()
        while pending:
            source = pending.pop()
            if source in seen:
                continue
            seen.add(source)
            if source in sources:
                return True
            if (
                source.target in (memory_ops.load, _tracing_ops._host_tensor)
                or source.target in SHAPE_QUERY_TARGETS
            ):
                continue
            if source in captures:
                pending.append(captures[source])
            else:
                pending.extend(source.all_input_nodes)
        return False

    # Only roots needing independent static coordinates or resident computed
    # contractions/scans use this fallback. Tiled contractions also need it
    # when a value repeats scalar coordinates; the ordinary matmul/stack/view
    # exemptions and native collective configuration checks still apply.
    def computed(node: Node) -> bool:
        if node.target in (
            torch.ops.aten.permute.default,
            torch.ops.aten.expand.default,
            torch.ops.aten.clone.default,
            torch.ops.aten.view.default,
            torch.ops.aten.reshape.default,
            torch.ops.aten._unsafe_view.default,
            torch.ops.aten.unsqueeze.default,
            torch.ops.aten.squeeze.default,
            torch.ops.aten.squeeze.dim,
            torch.ops.aten.squeeze.dims,
            torch.ops.prims.convert_element_type.default,
            torch.ops.aten.slice.Tensor,
            torch.ops.aten.select.int,
            view_ops.subscript,
        ):
            return isinstance(node.args[0], Node) and computed(node.args[0])
        return node.target not in (memory_ops.load, _tracing_ops._host_tensor)

    def repeated_axes(value: torch.Tensor) -> bool:
        sizes = [
            size._sympy_() if isinstance(size, torch.SymInt) else size
            for size in value.shape
        ]
        sizes = [size for size in sizes if size != 1]
        return len(sizes) != len(set(sizes))

    selections = [
        node
        for info in graphs
        for node in info.graph.nodes
        if is_ordered_selection(node)
    ]

    collapsed_nodes: set[Node] | None = None

    def needs_coordinates(node: Node) -> bool:
        nonlocal collapsed_nodes
        if node.target is torch.ops.aten._assert_async.msg:
            return True
        index = static_tensor_index(node)
        if index is not None and not shape_only_indices(*index):
            return True
        if is_ordered_selection(node):
            source_node = cast("Node", node.args[0])
            source = source_node.meta.get("val")
            if len(selections) > 1 or (
                isinstance(source, torch.Tensor) and source.ndim > 2
            ):
                return True
            if (
                not isinstance(source, torch.Tensor)
                or source.ndim != 2
                or not computed(source_node)
            ):
                return False
            from .selection.topk import register_topk_owns_root

            # A computed row may lack the scalar sortable-load recipe while
            # still having complete static coordinates. Preserve the existing
            # optimized owner's structural match, including its later alias
            # and layout checks; an unmatched root needs this fallback, and so does
            # a computed ranking or a gather without the storage proof.
            return not register_topk_owns_root(
                env,
                graphs,
                noncanonical_block_ids=HostFunction.current().device_ir.noncanonical_task_origin_block_ids,
            )
        if node in local_allocations or node in coordinates:
            return True
        if node.target is _tracing_ops._host_tensor:
            return False
        if (
            node.op == "call_function"
            and scalar_repeated_block_id(env, node) is not None
        ):
            if collapsed_nodes is None:
                collapsed_nodes = matmul_sum_collapse_nodes(env, graphs)
            if node not in collapsed_nodes:
                return True
        if node.target in (
            torch.ops.aten.view.default,
            torch.ops.aten.reshape.default,
            torch.ops.aten._unsafe_view.default,
        ):
            source = node.args[0]
            assert isinstance(source, Node)
            before = cast("torch.Tensor", source.meta["val"])
            after = cast("torch.Tensor", node.meta["val"])
            # Factoring a full static axis requires independent coordinates for
            # every factor. A scalar recipe for its producer cannot represent
            # both the original flat consumer and the factored consumer.
            static_before = [
                size for size in before.shape if isinstance(size, int) and size != 1
            ]
            static_after = [
                size for size in after.shape if isinstance(size, int) and size != 1
            ]
            symbolic_before = [
                size._sympy_()
                for size in before.shape
                if isinstance(size, torch.SymInt)
            ]
            symbolic_after = [
                size._sympy_() for size in after.shape if isinstance(size, torch.SymInt)
            ]
            if (
                static_before != static_after
                and math.prod(static_before) == math.prod(static_after)
                and symbolic_before == symbolic_after
            ):
                return True
        if node.target is scan_ops._associative_scan:
            source = node.args[1]
            return isinstance(source, Node) and computed(source)
        if isinstance(node.meta.get("lowering"), ReductionLowering):
            if any(reads_any(source, carried) for source in node.all_input_nodes):
                return True
        value = node.meta.get("val")
        if isinstance(value, torch.Tensor) and node.target in (
            torch.ops.aten.gt.Tensor,
            torch.ops.aten.ge.Tensor,
            torch.ops.aten.lt.Tensor,
            torch.ops.aten.le.Tensor,
            torch.ops.aten.eq.Tensor,
            torch.ops.aten.ne.Tensor,
        ):
            if repeated_axes(value):
                return True
        if node.target is not matmul_ops.dot:
            return False
        lhs, rhs = node.args[:2]
        assert isinstance(lhs, Node) and isinstance(rhs, Node)
        left, right = lhs.meta["val"], rhs.meta["val"]
        bid = env.resolve_block_id(left.shape[-1])
        static_k = isinstance(left.shape[-1], int) and left.shape[-1] > 1
        if bid is not None:
            static_k = env.block_sizes[bid].reduction
        # No tile or full slice walks K: a plain static extent, or the kept
        # extent of a range subscript that no full slice joined.
        free_k = bid is None or (
            bid in env.subscript_extent_block_ids
            and bid not in env.subscript_extents_joined_by_slice
        )
        return (
            left.dtype == right.dtype
            and left.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and static_k
            and (
                # A single scalar block coordinate cannot represent two axes
                # within the same operand. This also applies to captured full
                # matrix loads, not just matrices created by comparisons.
                repeated_axes(left)
                or repeated_axes(right)
                # Resident state cannot be reconstructed from global loads for
                # each contraction coordinate, including after a dtype cast.
                or reads_any(lhs, carried)
                or reads_any(rhs, carried)
                # A computed contraction operand needs the completed earlier
                # dot at every K coordinate, including through half casts.
                # Scalar load recipes cannot reconstruct that producer DAG.
                or reads_any(lhs, contractions)
                or reads_any(rhs, contractions)
                # Existing scalar/native half-precision recipes retain their
                # paths when their operands have independent coordinates.
                or (
                    left.dtype == torch.float32
                    and (
                        computed(lhs)
                        or computed(rhs)
                        or left.ndim > 2
                        or right.ndim > 2
                    )
                )
                # A computed operand along such a K has no scalar recipe
                # unless the pair is K-invariant: the fallback needs an
                # active K tile or plain load views.  The extent a range
                # subscript padded to could repeat another axis here, which
                # gave the dot this owner only at such sizes.
                or (
                    free_k
                    and (computed(lhs) or computed(rhs))
                    and cute_static_k_invariant_extent(lhs, rhs) is None
                )
            )
        )

    if not (
        selection_owned
        or gathered_fold_owned
        or row_carry_owned
        or snapshot_owned
        or bounded_gather_owned
        or requires_full_reduction_owner(graphs)
    ) and not any(
        needs_coordinates(node) for info in graphs for node in info.graph.nodes
    ):
        return False
    supported = {
        _tracing_ops._if,
        _tracing_ops._while_loop,
        _tracing_ops._host_tensor,
        _tracing_ops._get_symnode,
        _tracing_ops._new_var,
        _tracing_ops._phi,
        _tracing_ops._constant_tensor,
        _tracing_ops._mask_to,
        _tracing_ops._mask_select,
        _tracing_ops._for_loop,
        _tracing_ops._for_loop_step,
        memory_ops.load,
        memory_ops.store,
        atomic_ops.atomic_add,
        matmul_ops.dot,
        scan_ops._associative_scan,
        torch.ops.aten._assert_async.msg,
        inline_asm_ops.inline_asm_elementwise,
        creation_ops.full,
        torch.ops.aten.full.default,
        view_ops.subscript,
        tile_ops.tile_begin,
        tile_ops.tile_end,
        tile_ops.tile_id,
        tile_ops.tile_index,
        operator.getitem,
        torch.ops.aten.sym_size.int,
        torch.ops.prims.iota.default,
        torch.ops.aten.scalar_tensor.default,
        torch.ops.aten.permute.default,
        torch.ops.aten.expand.default,
        torch.ops.aten.clone.default,
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten._unsafe_view.default,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.squeeze.default,
        torch.ops.aten.squeeze.dim,
        torch.ops.aten.squeeze.dims,
        torch.ops.aten.where.self,
        torch.ops.aten.view.dtype,
        torch.ops.aten.alias.default,
        torch.ops.aten.topk.default,
        torch.ops.aten.sort.default,
        torch.ops.aten.sort.stable,
        torch.ops.aten.gather.default,
        torch.ops.aten.fmin.default,
        torch.ops.aten.fmax.default,
    }
    if any(
        node.op == "call_function"
        and node.target not in supported
        and static_tensor_index(node) is None
        and not isinstance(
            node.meta.get("lowering"),
            (PointwiseLowering, SympyExprLowering, ReductionLowering),
        )
        for info in graphs
        for node in info.graph.nodes
    ):
        return False
    for info in graphs:
        for node in info.graph.nodes:
            # StackTensor lowers its base as (example tensor, pointer table).
            # The fragment address recipe expects a single FX tensor value.
            if node.target in (memory_ops.load, memory_ops.store) and isinstance(
                node.args[0], tuple
            ):
                if requires_assertion_owner(env.config_spec):
                    raise exc.BackendUnsupported(
                        "cute", "StackTensor memory in a computed fragment root"
                    )
                return False
            if is_ordered_selection(node):
                arguments = ordered_selection_args(node)
                if arguments is None:
                    return False
                source_node, k, dim, *_ = arguments
                source = source_node.meta.get("val")
                width = _static_selection_extent(env, source_node)
                if k is None:
                    k = width
                if (
                    not isinstance(source, torch.Tensor)
                    or source.ndim < 1
                    or source.dtype
                    not in (
                        torch.float16,
                        torch.bfloat16,
                        torch.float32,
                        torch.int32,
                        torch.int64,
                    )
                    or dim not in (-1, source.ndim - 1)
                    or width is None
                    or not isinstance(k, int)
                    or not 0 < k <= width
                    or not all(configured_axis(size) for size in source.shape)
                ):
                    return False
            if node.target is torch.ops.aten.gather.default:
                from .bounded_gather import prove_gather

                if (
                    bounded_gather_owned
                    and prove_gather(
                        env, node, graphs=graphs, allow_unbound=allow_unbound
                    )
                    is not None
                ):
                    continue
                source, dim, index = node.args[:3]
                if not isinstance(source, Node) or not isinstance(index, Node):
                    return False
                sf, ix = source.meta.get("val"), index.meta.get("val")
                if (
                    not isinstance(sf, torch.Tensor)
                    or not isinstance(ix, torch.Tensor)
                    or sf.ndim != ix.ndim
                    or dim not in (-1, sf.ndim - 1)
                    or index.target is not operator.getitem
                    or index.args[1] != 1
                    or not isinstance(index.args[0], Node)
                    or not is_ordered_selection(index.args[0])
                ):
                    return False
                original_node = cast("Node", index.args[0].args[0])
                original = original_node.meta["val"]
                original_shape = _fragment_logical_shape(
                    env,
                    original_node,
                    scalar_indexed_loads=True,
                    tensor_indexed_loads=True,
                )
                gathered_shape = _fragment_logical_shape(
                    env, source, scalar_indexed_loads=True, tensor_indexed_loads=True
                )
                if (
                    original_shape is None
                    or gathered_shape is None
                    or tuple(map(sympy.expand, original_shape))
                    != tuple(map(sympy.expand, gathered_shape))
                ):
                    return False
                if (
                    original.ndim != sf.ndim
                    or any(
                        not env.known_equal(a, b)
                        for a, b in zip(original.shape, sf.shape, strict=True)
                    )
                    or any(
                        not env.known_equal(a, b)
                        for a, b in zip(ix.shape[:-1], sf.shape[:-1], strict=True)
                    )
                ):
                    return False
            if node.target is torch.ops.aten.view.dtype:
                source = cast("Node", node.args[0]).meta["val"]
                target = node.meta["val"]
                if (
                    not isinstance(source, torch.Tensor)
                    or not isinstance(target, torch.Tensor)
                    or source.dtype == torch.bool
                    or target.dtype == torch.bool
                    or source.dtype.itemsize != target.dtype.itemsize
                ):
                    return False
            if node.target is inline_asm_ops.inline_asm_elementwise:
                if (
                    node.args[4] is not True
                    or node.args[5] != 1
                    or not isinstance(node.args[3], torch.dtype)
                    or not isinstance(node.meta.get("val"), torch.Tensor)
                ):
                    return False
            if node.target is scan_ops._associative_scan:
                if node.args[4]:
                    return False
                value = node.meta["val"]
                if (
                    not isinstance(value, torch.Tensor)
                    or value.dtype
                    not in (
                        torch.int8,
                        torch.uint8,
                        torch.int16,
                        torch.int32,
                        torch.int64,
                        torch.float16,
                        torch.bfloat16,
                        torch.float32,
                        torch.float64,
                    )
                    or value.ndim == 0
                ):
                    return False
                if not -value.ndim <= cast("int", node.args[2]) < value.ndim:
                    return False
                # Every local axis must be constant or have a configured block
                # owner. Config-dependent values and shared capacity are checked
                # again by the emitter, never replaced by a shape-specific mode.
                if not all(configured_axis(size) for size in value.shape):
                    return False
                helper = graph_by_id[cast("int", node.args[0])]
                assert isinstance(helper, HelperFunctionGraphInfo)
                if not additive_scan_helper(helper):
                    return False
            lowering = node.meta.get("lowering")
            if isinstance(
                lowering, ReductionLowering
            ) and lowering.reduction_type not in (
                "sum",
                "max",
                "min",
                "prod",
                "any",
                "argmin",
                "argmax",
            ):
                return False
            if _tracing_ops.is_for_loop_target(node.target) and any(
                not isinstance(value, torch.Tensor) for value in node.meta["val"]
            ):
                return False
    return True


def computed_fragment_specialization_facts(
    env: CompileEnvironment, ir: DeviceIR
) -> frozenset[CompilerHeuristicSpecializationFact]:
    """Guard shape hints used as capacities before bound-cache publication."""
    if env.settings.static_shapes or ir.host_function is None:
        return frozenset()
    if cute_env_state(env).owner_replaces_fragments:
        # A proved BF16-KV attention replaces its whole root (``plan_bf16_kv_attention``); its
        # runtime-length launch reads the query length at run time and no fragment capacity is generated.  The
        # plan's own layout facts are the source's specializations.  So does the owner of an MMA dataflow
        # program over a runtime extent.
        return frozenset()
    with ir.host_function:
        if computed_fragment_supported(
            env, ir.graphs
        ) or independent_reduction_coordinates(
            env, ir.graphs, include_rolled_outputs=True
        ):
            return frozenset({"input_tensor_metadata"})
    return frozenset()


def prefer_computed_fragment_root(cg: GenerateAST, root_graph_id: int) -> bool:
    """Try fragment ownership before other schedules when this root needs it
    (consulted by the CuTe root-emitter registry only)."""
    env = CompileEnvironment.current()
    if cg.device_function.cute_state.root_plans.register_subblocks_plan is not None:
        # The register sub-block family replaces the root.
        return False
    if cg.device_function.cute_state.root_plans.mma_dag_plan is not None:
        # The warp-MMA recurrence owner replaces the root (its captured
        # reductions are the dot's K extent).
        return False
    graphs = cg.host_function.device_ir.source_graphs
    captured = captured_reduction_coordinates(env, graphs, root_graph_id=root_graph_id)
    owned_iota_axes = owned_iota_reduction_axes(cg)
    free = any(
        node.graph is graphs[root_graph_id].graph
        and node.meta["lowering"].block_index not in owned_iota_axes
        for node in free_iota_reductions(env, graphs)
    )
    config = cg.device_function.config
    spec = env.config_spec
    return (
        bool(captured)
        or free
        or any(
            enabled and root_graph_id in roots
            for enabled, roots in (
                (
                    config.get("cute_fragment_row_carry", False),
                    spec.cute_fragment_row_carry_root_ids,
                ),
                (
                    config.get("cute_fragment_producer_cache", False),
                    spec.cute_fragment_producer_cache_root_ids,
                ),
                (
                    config.get("cute_fragment_warp_scan", False),
                    spec.cute_fragment_warp_scan_root_ids,
                ),
                (
                    config.get("cute_fragment_register_loads", False),
                    spec.cute_fragment_register_load_root_ids,
                ),
                (
                    config.get("cute_fragment_warp_results", False),
                    spec.cute_fragment_warp_result_root_ids,
                ),
                (
                    config.get("cute_fragment_register_lanes", 0) != 0,
                    spec.cute_fragment_register_lanes_root_ids,
                ),
                (
                    config.get("cute_fragment_threads", 128) != 128,
                    spec.cute_fragment_thread_root_ids,
                ),
                (
                    config.get("cute_fragment_scan", "serial") == "cooperative",
                    spec.cute_fragment_scan_root_ids,
                ),
                (
                    config.get("cute_fragment_reduction", "serial") == "warp",
                    spec.cute_fragment_reduction_root_ids,
                ),
            )
        )
    )


def shared_fragment_graphs(graphs: list[GraphInfo], root_id: int) -> list[GraphInfo]:
    """Graphs executed by this persistent-program branch, excluding sibling roots."""
    reachable = {
        gid
        for gid, _ in codegen_node_order(
            graphs, [root_id], repeat_conditions=False, unreached=False
        )
    }
    return [info for info in graphs if info.graph_id in reachable]


def ordinary_shared_fragment(graphs: list[GraphInfo]) -> bool:
    # The other schedules have their own static whole-block layouts.
    return not any(
        n.target
        in (
            _tracing_ops._while_loop,
            scan_ops._associative_scan,
            matmul_ops.dot,
            *atomic_ops.ATOMIC_OPS,
        )
        for info in graphs
        for n in info.graph.nodes
    )


def selection_needs_shared_coordinates(region: list[GraphInfo]) -> bool:
    """A rank-one top-k consumed on coordinates other than the sorted input lanes."""
    return any(
        node.target is torch.ops.aten.topk.default
        and isinstance(source := node.args[0], Node)
        and isinstance(value := source.meta.get("val"), torch.Tensor)
        and value.ndim == 1
        and not topk_outputs_keep_sort_lanes(node)
        for info in region
        for node in info.graph.nodes
    )


def fragment_destinations_are_disjoint(
    env: CompileEnvironment, region: list[GraphInfo], *, allow_unbound: bool = False
) -> bool:
    from ..runtime_tensor_guards import tensor_pairs_with_proven_disjoint_storage

    destinations = tuple(fragment_store_destinations(region))
    proven = tensor_pairs_with_proven_disjoint_storage(
        env, dict(enumerate(destinations)), allow_unbound=allow_unbound
    )
    return len(proven) == len(destinations) * (len(destinations) - 1) // 2


def selection_storage_is_disjoint(
    env: CompileEnvironment, region: list[GraphInfo], *, allow_unbound: bool = False
) -> bool:

    return all(
        host_load_is_readonly(node, env, region, allow_unbound=allow_unbound)
        for info in region
        for node in info.graph.nodes
        if node.target is memory_ops.load
    ) and fragment_destinations_are_disjoint(env, region, allow_unbound=allow_unbound)


def fragment_layouts_supported(
    compiler: FragmentCompiler, graphs: list[GraphInfo]
) -> bool:
    """Whether the inner functions' saved index layouts fit the current shapes."""
    for info in graphs:
        for node in info.graph.nodes:
            lowering = node.meta.get("lowering")
            if not isinstance(lowering, (PointwiseLowering, ReductionLowering)):
                continue
            ranges = lowering.buffer.data.ranges
            if isinstance(lowering, ReductionLowering):
                assert isinstance(lowering.buffer.data, Reduction)
                ranges = [*ranges, *lowering.buffer.data.reduction_ranges]
            if any(compiler.static_extent(dim) is None for dim in ranges):
                return False
            # Captured placeholders do not invoke their producer's inner function.
            if node.op != "call_function":
                continue
            inputs = lowering.input_nodes(node)
            input_layouts = {
                source: lowering.input_layouts[name]
                for name, source in zip(lowering.input_names, inputs, strict=True)
                if name in lowering.input_layouts
            }
            for source in node.all_input_nodes:
                value = source.meta.get("val")
                if not isinstance(value, torch.Tensor):
                    if isinstance(
                        value,
                        (torch.SymInt, torch.SymFloat, torch.SymBool, int, float, bool),
                    ):
                        continue
                    return False
                shape = tuple(compiler.static_extent(dim) for dim in value.shape)
                layout = input_layouts.get(source)
                index_strides = layout[1] if layout is not None else value.stride()
                strides = tuple(compiler.static_extent(dim) for dim in index_strides)
                if len(shape) != len(strides) or any(
                    dim is None for dim in (*shape, *strides)
                ):
                    # Saved strides decode the inner function's index, but loads
                    # address the current fragment shape. Their ranks must agree.
                    # This owner also requires static capacities and strides.
                    return False
                span = 1
                for stride, size in sorted(
                    zip(
                        cast("tuple[int, ...]", strides),
                        cast("tuple[int, ...]", shape),
                        strict=True,
                    )
                ):
                    if size <= 1 or stride == 0:
                        continue
                    if stride < span:
                        return False
                    span += (size - 1) * stride
    return True


def codegen_computed_fragment_root(cg: GenerateAST) -> bool:
    """Own static axes and complete contractions that scalar indexing cannot express."""
    from .autotune.heuristics.cute_fragment_reduction import (
        fragment_warp_reduction_supported,
    )
    from .autotune.heuristics.cute_fragment_register_lanes import AUTO
    from .autotune.heuristics.cute_fragment_topk_network import active_network_roots
    from .autotune.heuristics.cute_fragment_warp_scan import active_warp_scan_roots

    env = CompileEnvironment.current()
    if env.backend_name != "cute":
        return False
    root = cg.current_root_graph_info
    assert root is not None
    sources = cg.host_function.device_ir.source_graphs
    state = cg.device_function.cute_state
    planned = any(
        plan is not None
        for plan in (
            state.root_plans.block_scaled_plan,
            state.root_plans.topk_plan,
            state.root_plans.radix_selection_plan,
            state.root_plans.chunk_prepare_plan,
            state.root_plans.chunk_recurrence_plan,
            state.root_plans.single_token_rank1_plan,
            state.root_plans.split_single_token_rank1_plan,
            state.root_plans.fixed_token_rank1_plan,
            state.root_plans.mma_dag_plan,
            state.flash.block_ids,
            state.flash.bwd_block_ids,
        )
    )
    lanes = cg.device_function.config.get("cute_fragment_register_lanes", 0)
    register_layout_required = (
        lanes != 0
        and root.graph_id in env.config_spec.cute_fragment_register_lanes_root_ids
    )
    if register_layout_required and lanes == AUTO and planned:
        # A layout that is left to the compiler leaves a root to the plan that has it.
        raise RegisterLayoutRefused
    threads_required = (
        cg.device_function.config.get("cute_fragment_threads", 128) != 128
        and root.graph_id in env.config_spec.cute_fragment_thread_root_ids
    )
    published_scalars_required = (
        cg.device_function.config.get("cute_fragment_published_scalars", False)
        and root.graph_id in env.config_spec.cute_fragment_published_scalar_root_ids
    )
    pure_regions_required = (
        cg.device_function.config.get("cute_fragment_pure_producer_regions", False)
        and root.graph_id
        in env.config_spec.cute_fragment_pure_producer_regions_root_ids
    )
    producer_cache_required = (
        cg.device_function.config.get("cute_fragment_producer_cache", False)
        and root.graph_id in env.config_spec.cute_fragment_producer_cache_root_ids
    )
    warp_scan_required = cg.device_function.config.get(
        "cute_fragment_warp_scan", False
    ) and root.graph_id in active_warp_scan_roots(env, cg.device_function.config)
    snapshots_required = (
        cg.device_function.config.get("cute_fragment_register_snapshots", False) is True
        and root.graph_id in env.config_spec.cute_fragment_register_snapshots_root_ids
    )
    topk_network_required = cg.device_function.config.get(
        "cute_fragment_topk_network", False
    ) and root.graph_id in active_network_roots(
        env.config_spec, cg.device_function.config
    )
    bounded_gather_required = (
        cg.device_function.config.get("cute_fragment_bounded_gather", False) is True
        and root.graph_id in env.config_spec.cute_fragment_bounded_gather_root_ids
    )
    register_loads_required = (
        cg.device_function.config.get("cute_fragment_register_loads", False)
        and root.graph_id in env.config_spec.cute_fragment_register_load_root_ids
    )
    warp_results_required = (
        cg.device_function.config.get("cute_fragment_warp_results", False)
        and root.graph_id in env.config_spec.cute_fragment_warp_result_root_ids
    )
    # These options require the fragment owner's coordinate layout instead of
    # borrowing the ordinary scalar/iota layout. Warp-result publication also
    # owns captured reductions, but does not change free-iota ownership.
    coordinate_schedule_required = (
        register_layout_required
        or threads_required
        or register_loads_required
        or producer_cache_required
        or pure_regions_required
        or published_scalars_required
        or topk_network_required
        or bounded_gather_required
        or snapshots_required
        or warp_scan_required
    )
    capture_schedule_required = coordinate_schedule_required or warp_results_required
    local_required = bool(local_atomic_allocations(sources))
    owned_iota_axes = (
        frozenset()
        if coordinate_schedule_required
        or cg.device_function.config.get("cute_fragment_reduction", "serial")
        != "serial"
        else owned_iota_reduction_axes(cg)
    )
    free_required = any(
        node.graph is sources[root.graph_id].graph
        and node.meta["lowering"].block_index not in owned_iota_axes
        for node in free_iota_reductions(env, sources)
    )
    physical_axes = (
        frozenset()
        if capture_schedule_required
        or cg.device_function.config.get("cute_fragment_scan", "serial") != "serial"
        or cg.device_function.config.get("cute_fragment_reduction", "serial")
        != "serial"
        else physical_capture_axes(cg)
    )
    captured_required = bool(
        captured_reduction_coordinates(
            env,
            sources,
            root_graph_id=root.graph_id,
            physical_axes=physical_axes,
        )
    )
    ir = cg.host_function.device_ir
    parallel_merge_required = (
        cg.device_function.config.get("cute_parallel_split_merge")
        and root.graph_id == ir.root_ids[-1]
    )
    fragment_schedule_required = (
        (
            cg.device_function.config.get("cute_fragment_private_scalar_loops", False)
            and root.graph_id
            in env.config_spec.cute_fragment_private_scalar_loop_root_ids
        )
        or parallel_merge_required
        or capture_schedule_required
        or (
            cg.device_function.config.get("cute_fragment_scan", "serial")
            == "cooperative"
            and root.graph_id in env.config_spec.cute_fragment_scan_root_ids
        )
        or (
            cg.device_function.config.get("cute_fragment_reduction", "serial")
            in ("warp", "cta", "cta_unroll")
            and root.graph_id in env.config_spec.cute_fragment_reduction_root_ids
        )
    )
    full_reduction_required = requires_full_reduction_owner(sources)
    if planned:
        # Pre-codegen selected a complete root owner. It must execute its
        # late layout/alias checks; an implicit coordinate requirement must
        # not bypass those checks by replacing its producer with fragments.
        if local_required or fragment_schedule_required:
            raise exc.InvalidConfig(
                "a planned root cannot share a computed fragment schedule"
            )
        return False
    if state.lanes.gathered_phase_threads == GATHERED_SEED_THREADS:
        if emit_split_weighted_merge(cg):
            return True
    if parallel_merge_required:
        raise exc.InvalidConfig("did not emit the configured parallel split merge")
    multiple_roots = len(ir.root_ids) != 1
    row_carry_required = (
        cg.device_function.config.get("cute_fragment_row_carry", False) is True
        and root.graph_id in env.config_spec.cute_fragment_row_carry_root_ids
    )
    if row_carry_required:
        if (
            multiple_roots
            and cg.device_function.config.get("cross_loop_pipeline") != "barrier"
        ):
            raise exc.InvalidConfig("shared row carry needs local phase barriers")
        row_region = phase_region(sources, root.graph_id)
        if not row_phase_supported(env, row_region):
            raise exc.InvalidConfig("a row carry requires phase-local read-only inputs")
        if not fragment_destinations_are_disjoint(env, row_region):
            raise exc.InvalidConfig("a row carry requires disjoint output storage")
    selection_required = False

    def supports_coordinates(
        region: list[GraphInfo],
        *,
        selection_owned: bool,
        gathered_fold_owned: bool = False,
    ) -> bool:
        # An untiled iota may already have a native reduction owner. Compare
        # the intrinsic and selection-owned cases with the exact same facts.
        return computed_fragment_supported(
            env,
            region,
            physical_axes=physical_axes,
            owned_iota_axes=owned_iota_axes,
            selection_owned=selection_owned,
            gathered_fold_owned=gathered_fold_owned,
            row_carry_owned=row_carry_required,
            snapshot_owned=snapshots_required,
            bounded_gather_owned=bounded_gather_required,
        )

    # A local explicit barrier and an inferred barrier pipeline share the
    # same persistent phase loop. In either case retain the per-root alias,
    # ordinary-fragment and lane-geometry checks below.
    cfg = cg.device_function.config
    shared_barrier = uses_shared_barrier(env.config_spec, cfg)
    if (multiple_roots and shared_barrier) or cg.host_function.partial_program:
        region = (
            sources
            if cg.host_function.partial_program
            else shared_fragment_graphs(sources, root.graph_id)
        )
        needs_selection = selection_needs_shared_coordinates(region)
        # Ordered flat lowering projects each root into a single-stage host.
        # Give the serial and warp implementations the same coordinates, but
        # leave independently owned fragments' existing in-place semantics
        # alone: their original load/selection walk already materializes it.
        if (
            needs_selection
            and cg.host_function.partial_program
            and supports_coordinates(region, selection_owned=False)
        ):
            needs_selection = False
        # A projected stage owns the complete launch, including helper
        # graphs for its own tiled reduction. The persistent shared case
        # still requires one ordinary root on the common CTA.
        selection_required = needs_selection and (
            cg.host_function.partial_program or len(region) == 1
        )
        if needs_selection and not selection_storage_is_disjoint(env, region):
            raise exc.BackendUnsupported(
                "cute",
                "torch.topk output requires disjoint input and output storage in a shared phase",
            )
    if free_required or full_reduction_required:
        # A new complete owner changes the placement of global stores relative
        # to vector reductions. Separate destinations need a disjointness
        # proof; declining into the unowned scalar iota path would lose the
        # complete reduction. Repeated stores through one tensor retain their
        # existing ordered semantics.
        if not fragment_destinations_are_disjoint(env, sources):
            if local_required or fragment_schedule_required or full_reduction_required:
                raise exc.InvalidConfig(
                    "fragment store destinations require disjoint storage"
                )
            raise exc.BackendUnsupported(
                "cute", "fragment store destinations require disjoint storage"
            )
    if (
        cg.device_function.config.get(
            "cute_affine_scan_schedule", DIRECT_AFFINE_ORDINARY_SCHEDULE
        )
        != DIRECT_AFFINE_ORDINARY_SCHEDULE
    ):
        # The direct affine schedule must first emit its ordinary producer,
        # then prove and replace that entire region. Implicit free-iota and
        # capture ownership must not erase the producer before that proof.
        if (
            local_required
            or fragment_schedule_required
            or full_reduction_required
            or cg.device_function.config.get("cute_reduction_schedule", "scalar")
            != "scalar"
        ):
            raise exc.InvalidConfig(
                "direct affine schedules cannot share a computed fragment root"
            )
        return False
    if state.lanes.packet_scan_rows and not fragment_schedule_required:
        # The threads hold the scanned row in packets: its lanes compute what they scan.
        return False
    if cg.device_function.config.get("cute_reduction_schedule", "scalar") != "scalar":
        # An explicit resident schedule owns its rectangular carries and
        # performs its own complete proof during materialization. Replacing
        # its scalar producer here erases the structure that proof consumes.
        if (
            local_required
            or free_required
            or fragment_schedule_required
            or full_reduction_required
        ):
            raise exc.InvalidConfig(
                "resident reduction schedules cannot share a computed fragment root"
            )
        return False
    if register_layout_required:
        # Another owner of this root has raised above.
        from .fragment_registers import codegen_register_fragment_root

        return codegen_register_fragment_root(cg)
    # A required ordinary fragment can share the launch with distinct root
    # schedules. Its element walk consumes the physical CTA's dimensions;
    # it cannot choose a block shape on behalf of its siblings.
    shared_launch = (
        multiple_roots
        and (free_required or selection_required or row_carry_required)
        and not full_reduction_required
        and not local_required
        and shared_barrier
        and all(
            fragment_option_fits_shared_block(
                key, value, spec=env.config_spec, config=cg.device_function.config
            )
            for key, value in cg.device_function.config.items()
        )
    )
    original_ir = cg.host_function.device_ir
    wants_gathered_region = (
        len(original_ir.root_ids) == 2
        and root.graph_id == original_ir.root_ids[0]
        and cg.device_function.config.get("cute_fragment_half_mma", False)
        and gathered_launch_compatible(cg.device_function.config.config)
    )
    if (
        (multiple_roots and not shared_launch and not wants_gathered_region)
        or cg.device_function.config.get("cute_collective_mma", False)
        or cg.device_function.config.get("cute_register_chain", False)
    ):
        if full_reduction_required:
            raise exc.InvalidConfig(
                "unmerged full reductions require an unconflicted complete fragment root"
            )
        if local_required:
            raise exc.InvalidConfig(
                "CTA-local atomics require a complete fragment root"
            )
        if free_required:
            raise exc.InvalidConfig(
                "free iota reductions require a complete fragment root"
            )
        if captured_required or capture_schedule_required:
            raise exc.InvalidConfig(
                "captured full reductions require a computed fragment root"
                if captured_required
                else "CTA threads/register loads require a computed fragment root"
            )
        return False
    graphs = (
        cg.host_function.device_ir.build_codegen_graphs(
            cg.device_function.config, roll_reductions=False
        )
        if captured_required
        or local_required
        or selection_required
        or row_carry_required
        or free_required
        or snapshots_required
        or bounded_gather_required
        else cg.codegen_graphs
    )

    scan_required = warp_scan_required or (
        cg.device_function.config.get("cute_fragment_scan", "serial") == "cooperative"
        and root.graph_id
        in CompileEnvironment.current().config_spec.cute_fragment_scan_root_ids
    )
    reduction_required = (
        cg.device_function.config.get("cute_fragment_reduction", "serial")
        in ("warp", "cta", "cta_unroll")
        and root.graph_id
        in CompileEnvironment.current().config_spec.cute_fragment_reduction_root_ids
    )

    def decline() -> bool:
        if row_carry_required:
            raise exc.InvalidConfig("unsupported row carry phase")
        if full_reduction_required:
            raise exc.InvalidConfig(
                "unmerged full reductions require a supported complete fragment root"
            )
        if free_required:
            raise exc.InvalidConfig(
                "free iota reductions require a supported complete fragment root"
            )
        if local_required:
            raise exc.InvalidConfig(
                "CTA-local atomics require a supported complete fragment root"
            )
        if (
            captured_required
            or scan_required
            or reduction_required
            or capture_schedule_required
        ):
            raise exc.InvalidConfig(
                "captured full reductions require a computed fragment root"
                if captured_required
                else "cooperative scan requires a computed fragment root"
                if scan_required
                else "warp reduction requires a computed fragment root"
                if reduction_required
                else "CTA threads/register loads require a computed fragment root"
            )
        return False

    if scan_required and not any(
        node.target is scan_ops._associative_scan
        for info in graphs
        for node in info.graph.nodes
    ):
        return decline()
    if reduction_required and not any(
        fragment_warp_reduction_supported(node)
        for info in graphs
        for node in info.graph.nodes
    ):
        return decline()

    root_id = root.graph_id

    def active_graphs(graphs: list[GraphInfo]) -> list[GraphInfo]:
        if not shared_launch:
            return graphs
        return shared_fragment_graphs(graphs, root_id)

    region = active_graphs(graphs)
    if shared_launch and not ordinary_shared_fragment(region):
        return decline()
    if not wants_gathered_region and not supports_coordinates(
        region, selection_owned=selection_required
    ):
        return decline()
    # This owner implements configured reduction tiling directly. Keep the
    # logical producer graph, including every other codegen transformation,
    # rather than applying scalar graph rolling before fragment ownership.
    if (
        not captured_required
        and not local_required
        and not free_required
        and not selection_required
        and not row_carry_required
        and not snapshots_required
        and not bounded_gather_required
    ):
        graphs = cg.host_function.device_ir.build_codegen_graphs(
            cg.device_function.config, roll_reductions=False
        )
        region = active_graphs(graphs)
    # Projection can rebuild graphs without rolling reductions. Prove and
    # lower the same graph objects and preserve the original ownership facts.
    gathered_region = (
        gathered_phase_region(original_ir, env, graphs)
        if wants_gathered_region
        else None
    )
    if wants_gathered_region and gathered_region is None:
        return decline()
    region_graphs = gathered_region if gathered_region is not None else region
    if not supports_coordinates(
        region_graphs,
        selection_owned=selection_required,
        gathered_fold_owned=gathered_region is not None,
    ):
        return decline()
    root = graphs[root.graph_id]
    from .conditional_attention_codegen import conditional_attention_compiler

    compiler = (
        conditional_attention_compiler(cg, graphs)
        if not fragment_schedule_required
        and not shared_launch
        and not requires_assertion_owner()
        else None
    ) or FragmentCompiler(cg, graphs)
    compiler.row_values = shares_row_values(region_graphs)
    compiler.whole_tile_products = (
        root.graph_id not in cute_env_state(env).scalar_whole_tile_roots
    )
    if shared_launch:
        # Shared launches can packetize the proved row-carry registers, not
        # the serial shared staging walks of arbitrary sibling phases.
        compiler.vector_io = False
        compiler.unrolled_loops = False
        compiler.block_volume = compiler.df.new_var("fragment_block_volume")
    if compiler.df.config.get("cute_fragment_warp_producer_regions", False):
        from .warp_producer_regions import WarpProducerRecorder
        from .warp_producer_regions import producer_prefix

        plan = producer_prefix(root.graph, env, graphs, compiler.shape)
        if plan is not None:
            compiler.warp_producer_recorder = WarpProducerRecorder(compiler, plan)
    if (
        pure_regions_required
        and not pure_producer_plan(root.graph, env, shape=compiler.shape).lazy
    ):
        raise exc.InvalidConfig(
            "pure producer regions require a current same-owner publication"
        )
    compiler.local_allocations = prove_local_atomics(graphs)
    for info in region_graphs:
        for node in info.graph.nodes:
            # A fragment is computed in one loop for all elements of the tile.  In
            # ``if ids[c]:`` and ``for _ in hl.grid(ids[c]):`` each goes its own way.
            deciding: object = ()
            if node.target is _tracing_ops._if:
                deciding = node.args[0]
            elif _tracing_ops.is_for_loop_target(node.target):
                deciding = node.args[1:3]
            for one in pytree.tree_leaves(deciding):
                value = one.meta.get("val") if isinstance(one, Node) else one
                # (The width of ``hl.tile(n, block_size=size)`` is known at the launch.)
                if isinstance(value, torch.Tensor) and any(
                    compiler.static_extent(size) != 1 for size in value.shape
                ):
                    return decline()
    if not fragment_layouts_supported(compiler, region_graphs):
        return decline()
    required_owner = (
        compiler.checked_root
        or local_required
        or free_required
        or fragment_schedule_required
        or full_reduction_required
        or any(
            node.target is _tracing_ops._while_loop
            for info in graphs
            for node in info.graph.nodes
        )
    )
    if cg.device_function.config.get("cute_tiles_per_block", 1) != 1:
        # Packed grid ownership maps thread.y to a separate logical root tile;
        # a fragment root uses the whole CTA for a single logical program.
        if (
            required_owner
            or captured_required
            or (
                compiler.df.config.get("cute_fragment_half_mma", False)
                and root.graph_id in env.config_spec.cute_fragment_half_mma_root_ids
            )
        ):
            raise exc.InvalidConfig(
                "packed grid tiles cannot share a complete fragment CTA"
            )
        # Some optional graphs still require whole-CTA fragments in practice.
        # Let scalar lowering try first; if it refuses, report the config that
        # made the actual owner incompatible instead of warning about the DSL.
        if len(cg.host_function.device_ir.root_ids) == 1:
            compiler.df.cute_state.root_plans.fragment_packed_decline = True
        return False
    grid = cg.current_grid_state
    assert grid is not None
    if local_required:
        if any(
            cg.device_function.resolved_block_size(bid) != 1
            for bid in grid.block_id_to_info
        ):
            raise exc.InvalidConfig("CTA-local atomics require scalar grid owners")
    compiler.begin()
    count = 1
    for bid, info in grid.block_id_to_info.items():
        compiler.offsets[bid] = grid.strategy.grid_origin_var(bid)
        if compiler.checked_root:
            # A scalar root has width one even when its coordinate advances
            # by a larger stride. A contiguous tiled root advances by its width.
            width = compiler.df.resolved_block_size(bid)
            domain = checked_range_domain(
                compiler,
                info.begin_expr,
                info.grid_end_expr,
                info.grid_step_expr if isinstance(width, int) and width == 1 else width,
                root=True,
            )
            count *= max(1, len(domain))
            compiler.checked_domains[compiler.offsets[bid]] = domain
        compiler.bounds[bid] = cast("str", info.end_var_name)
        compiler.record_tile_interval(bid, info.begin_expr, info.end_expr)
    if compiler.checked_root:
        check_grid_count(compiler, count)
    body: list[ast.AST] = []
    with cg.set_statements(body):
        if compiler.block_volume is not None:
            compiler.emit(
                f"{compiler.block_volume} = cute.arch.block_dim()[0] * cute.arch.block_dim()[1] * cute.arch.block_dim()[2]"
            )
            compiler.emit(
                f"{compiler.thread} = cute.arch.thread_idx()[0] + cute.arch.block_dim()[0] * (cute.arch.thread_idx()[1] + cute.arch.block_dim()[1] * cute.arch.thread_idx()[2])"
            )
        elif gathered_region is not None:
            compiler.emit(f"{compiler.thread} = {LINEAR_THREAD}")
        else:
            compiler.emit(
                f"{compiler.thread} = cutlass.Int32(cute.arch.thread_idx()[0])"
            )
        compiler.stage_slabs()
        compiler.graph(root.graph, {})
        compiler.flush_pending_barrier()
        # Root lifetime can be nested in an outer generated grid loop.
        compiler.synchronize_local_atomics()
        if shared_launch and not (
            body
            and isinstance(body[-1], ast.Expr)
            and isinstance(body[-1].value, ast.Call)
            and ast.unparse(body[-1].value.func) == "cute.arch.sync_threads"
        ):
            # The same CTA may immediately reuse the staging buffers for a
            # different logical tile. All consumers must finish the old tile.
            compiler.emit("cute.arch.sync_threads()")
        if compiler.used_gathered_bf16_fold and str(
            compiler.df.config.pid_type
        ).startswith("persistent"):
            # A warp can revisit the shared allocator for the next virtual PID
            # before its peers have read this one's branch condition or state.
            compiler.synchronize()
    if compiler.warp_producer_recorder is not None:
        compiler.warp_producer_recorder.lower(body)
    if (
        gathered_region is not None
        and compiler.df.config.get("cute_gathered_page_pipeline")
        and not compiler.used_async_gathered_page
    ):
        # A different gathered-dot fold is not evidence that the configured
        # complete page pipeline ran. Do not time scalar or direct folds
        # under an explicit async configuration.
        raise exc.InvalidConfig(
            "the certified producer did not emit the configured asynchronous gathered page"
        )
    if (
        gathered_region is not None
        and compiler.df.config.get("cute_gathered_page_direct_store")
        and not compiler.used_gathered_direct_store
    ):
        raise exc.InvalidConfig(
            "the gathered producer did not finalize its certified single-page partial"
        )
    capacity = target_facts.per_cta_smem_capacity_bytes(compiler.env.device)
    if (
        capacity
        and compiler.smem_bytes > capacity
        and compiler.used_whole_tile_products
    ):
        # The tensor cores read padded copies of operands that the scalar loop reads
        # in place. A root that these copies push past the capacity keeps that loop.
        raise WholeTileProductsTooLarge(root.graph_id)
    if (
        required_owner
        and cg.statements_stack[-1] is compiler.df.body
        and not str(compiler.df.config.get("pid_type", "flat")).startswith("persistent")
        and not compiler.df.config.get("cute_pdl", False)
        and not compiler.env.config_spec.has_explicit_pdl
        and capacity
        and compiler.smem_bytes > capacity
        and not compiler.local_allocations
        and compiler.warp_producer_recorder is None
        and not compiler.wants_mma_preamble
        and not published_scalars_required
        and not compiler.df.config.get("cute_fragment_register_producers", False)
    ):
        # Only a required owner may replace an over-capacity layout with an
        # arena. Optional owners keep their ordinary scalar fallback. Planning
        # covers this top-level root only: nested/persistent dispatch and PDL
        # are excluded before committing storage, not by late validation.
        arena = plan_shared_arena(
            compiler.buffers, compiler.buffer_interference, cast("list[ast.stmt]", body)
        )
        if arena is not None and arena.byte_size <= capacity:
            compiler.shared_arena_plan = arena
            compiler.shared_arena_name = compiler.df.new_var("fragment_arena")
            compiler.smem_bytes = arena.byte_size
    if not capacity and full_reduction_required:
        raise exc.InvalidConfig(
            "unmerged full reductions require a known shared memory capacity"
        )
    if not capacity and any(
        node.target is _tracing_ops._while_loop
        for info in graphs
        for node in info.graph.nodes
    ):
        raise exc.InvalidConfig(
            "resident while requires a known shared memory capacity"
        )
    if local_required and not capacity:
        raise exc.InvalidConfig(
            "CTA-local atomics require a known shared memory capacity"
        )
    if producer_cache_required and not capacity:
        raise exc.InvalidConfig(
            "shared producer caches require a known shared memory capacity"
        )
    if capacity and compiler.smem_bytes > capacity:
        if required_owner or compiler.used_async_gathered_page:
            # A required owner has no fallback; an explicitly selected async
            # program must also fit its actual allocation rather than silently
            # timing a scalar fallback under the pipeline's config.
            raise exc.InvalidConfig(
                f"computed fragments need {compiler.smem_bytes} shared bytes, exceeding {capacity}"
            )
        # The fragment program materializes every row of this root in shared
        # memory, so a wide static axis can exceed the CTA capacity for every
        # tile size (layer_norm backward at N=8192 needs 245 KB with one row).
        # The implicit preference for this owner (captured reductions) is a
        # performance choice; the ordinary scalar lowering owns such roots
        # with lane/thread accumulation, so decline instead of failing the
        # default and every other scalar-schedule config.  Nothing emitted
        # above escaped the scratch ``body``: the compiler only allocated
        # variable names and kernel tensor arguments.  A root only this owner
        # can lower (repeated block ids, static matrices) makes the generic
        # lowering refuse; GenerateAST reports that as this config failure.
        cg.device_function.cute_state.root_plans.fragment_capacity_decline = (
            compiler.smem_bytes,
            capacity,
        )
        return False
    if published_scalars_required:
        from .published_scalars import PublishedScalarRequest

        compiler.df.cute_state.published_scalar_requests.append(
            PublishedScalarRequest(
                frozenset(name for name, _, _ in compiler.buffers),
                compiler.thread,
                compiler.threads,
            )
        )
    if compiler.df.config.get("cute_fragment_register_producers", False):
        from .register_producers import RegisterProducerRequest

        compiler.df.cute_state.register_producer_requests.append(
            RegisterProducerRequest(
                frozenset(name for name, _, _ in compiler.buffers),
                tuple(compiler.register_snapshot_buffers.items()),
                compiler.thread,
                compiler.threads,
            )
        )
    # A declined owner must not add unused step arguments or reject their
    # values in the ordinary kernel's host wrapper.
    cg.host_statements.extend(compiler.host_step_statements)
    compiler.df.arguments.extend(compiler.host_step_arguments)
    if not shared_launch and gathered_region is None:
        cg.device_function.cute_state.lanes.owned_root_block_dims = (
            compiler.threads,
            1,
            1,
        )
    elif gathered_region is not None:
        cg.device_function.cute_state.lanes.gathered_phase_threads = compiler.threads
        cg.device_function.cute_state.lanes.gathered_phase_smem_bytes = (
            compiler.smem_bytes
        )
    if compiler.needs_gathered_softmax_runtime:
        emit_gathered_softmax_preamble(cg)
    compiler.emit_mma_preamble()
    allocations = compiler.allocations()
    if compiler.shared_arena_plan is not None:
        compiler.df.cute_state.shared_arena_requests.append(
            SharedArenaRequest(
                compiler.shared_arena_plan,
                compiler.shared_arena_name,
                ast.unparse(
                    ast.Module(
                        body=cast("list[ast.stmt]", allocations), type_ignores=[]
                    )
                ),
            )
        )
    if shared_launch:
        cg.device_function.preamble.extend(allocations)
        allocations = []
    for statement in (*allocations, *body):
        cg.add_statement(statement)
    return True
