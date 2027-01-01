from __future__ import annotations

import ast
import collections
import contextlib
import contextvars
import dataclasses
import logging
import re
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

import sympy
import torch
from torch.utils._device import _device_constructors
from torch.utils._ordered_set import OrderedSet

from .. import exc
from ..language._decorators import is_api_func
from . import host_tensor_placeholders
from .ast_extension import ExtendedAST
from .ast_extension import LoopType
from .ast_extension import NodeVisitor
from .ast_extension import clone_ast
from .ast_extension import create
from .ast_extension import expr_from_string
from .ast_extension import statement_from_string
from .ast_read_writes import ReadWrites
from .ast_read_writes import ast_rename
from .ast_read_writes import dead_assignment_elimination
from .ast_read_writes import dead_expression_elimination
from .ast_read_writes import definitely_does_not_have_side_effects
from .compile_environment import CompileEnvironment
from .cross_loop_report import log_once
from .device_function import DeviceFunction
from .emitter_protocols import KernelTransforms
from .helper_function import CodegenInterface
from .inductor_lowering import CodegenState
from .inductor_lowering import codegen_call_with_graph
from .loop_dependency_checker import mark_intra_loop_raw_barriers
from .output_header import HOST_SOURCE_CALL_ATTR
from .output_header import get_needed_import_lines
from .output_header import protect_kernel_names
from .program_id import ForEachProgramID
from .scratch_tensors import drop_unused_scratch_arguments
from .scratch_tensors import is_allocation_call
from .tile_strategy import DeviceGridState
from .tile_strategy import DeviceLoopState
from .tile_strategy import EmitPipelineLoopState
from .tile_strategy import ForiLoopState
from .variable_origin import ArgumentOrigin
from .variable_origin import TensorSizeOrigin

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping

    from torch.fx.node import Node

    from ..runtime.config import Config
    from .cute.bounded_cache_codegen import BoundedCacheRequest
    from .device_ir import GraphInfo
    from .host_function import HostFunction
    from .pallas.compact_worklist import ResidentPrepHoist
    from .pallas.dma import DmaResources
    from .tile_strategy import DeviceLoopOrGridState
    from .type_info import TensorType

log = logging.getLogger(__name__)


def _flatten_starred_args(args: list[ast.expr]) -> list[ast.expr]:
    """Expand ``f(*xs)`` into per-element nodes (``xs[0]``, ``xs[1]``, ...).

    Type propagation flattens starred args the same way (see
    `TypePropagation.visit_Call`), so host codegen must match it to keep the ast
    args aligned with the proxy args of an API function.
    """
    from .type_info import SequenceType

    if not any(isinstance(arg, ast.Starred) for arg in args):
        return args
    result: list[ast.expr] = []
    for arg in args:
        if not isinstance(arg, ast.Starred):
            result.append(arg)
            continue
        value = arg.value
        assert isinstance(value, ExtendedAST)
        seq_type = value._type_info
        assert isinstance(seq_type, SequenceType)
        for i, element_type in enumerate(seq_type.unpack()):
            result.append(
                create(
                    ast.Subscript,
                    value=value,
                    slice=create(ast.Constant, value=i, kind=None),
                    ctx=ast.Load(),
                    _type_info=element_type,
                )
            )
    return result


_PURE_SCALAR_CALL_MODULES = frozenset({"cutlass", "operator"})


def _is_pure_scalar_expr(expr: ast.expr) -> bool:
    """Whether ``expr`` only combines names and constants: arithmetic,
    comparisons, ``operator`` calls, ``cutlass`` scalar casts and the
    backend's side-effect-free helpers (``Backend.pure_scalar_helpers``)."""
    pure_helpers = CompileEnvironment.current().backend.pure_scalar_helpers
    for node in ast.walk(expr):
        if isinstance(node, ast.Call):
            func = node.func
            if node.keywords or not (
                (
                    isinstance(func, ast.Attribute)
                    and isinstance(func.value, ast.Name)
                    and func.value.id in _PURE_SCALAR_CALL_MODULES
                )
                or (isinstance(func, ast.Name) and func.id in pure_helpers)
            ):
                return False
        elif not isinstance(
            node,
            (
                ast.Name,
                ast.Constant,
                ast.Attribute,
                ast.BinOp,
                ast.UnaryOp,
                ast.BoolOp,
                ast.Compare,
                ast.IfExp,
                ast.Tuple,
                ast.expr_context,
                ast.operator,
                ast.unaryop,
                ast.boolop,
                ast.cmpop,
            ),
        ):
            return False
    return True


def _drop_dead_lane_derived_assignments(
    body: list[ast.AST],
    preamble: list[ast.AST],
    lane_names: set[str],
    rename_groups: Mapping[str, str],
) -> None:
    """Delete the dead assignments computed from lane-loop definitions.

    Once a collective matmul has suppressed the root lane loops, the generic
    lowering of what it took over (the masks of its operand loads and of the
    store its epilogue performs, the K loop's copies of them) still reads the
    per-element coordinates, which nothing defines any more: executed, those
    statements fail at launch.  Only pure scalar assignments whose value
    reaches no other statement are deleted (each becomes ``pass``).

    Names are not yet variables here.  ``rename_groups`` maps each name that
    the final rename merges with others to its group's name
    (``DeviceFunction.variable_renames``): a loop or branch that carries a
    value binds it under one name and reads it under another.  So what is
    read is asked of variables: an assignment is dead when its variable
    reaches no statement other than pure scalar assignments that are dead
    themselves (a carried value's snapshots).
    """

    def variable(name: str) -> str:
        return rename_groups.get(name, name)

    module = ast.Module(body=cast("list[ast.stmt]", body), type_ignores=[])
    # The pure scalar assignments: the name each binds and the names it reads.
    pure: list[tuple[ast.Assign, str, dict[str, int]]] = []
    for node in ast.walk(module):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(target := node.targets[0], ast.Name)
            and _is_pure_scalar_expr(node.value)
        ):
            pure.append((node, target.id, ReadWrites.from_ast(node.value).reads))
    # Derived: computed from a lane-loop definition, through any number of
    # pure scalar assignments.
    readers: dict[str, list[str]] = collections.defaultdict(list)
    for _node, name, reads in pure:
        for read in reads:
            readers[read].append(name)
    derived = set(lane_names)
    todo = list(lane_names)
    while todo:
        for name in readers.get(todo.pop(), ()):
            if name not in derived:
                derived.add(name)
                todo.append(name)
    # Live: the variables that the other statements read, then those that a
    # pure scalar assignment of a live variable reads, and so on.
    counts = collections.Counter(ReadWrites.from_list([*preamble, *body]).reads)
    read_by: dict[str, list[str]] = collections.defaultdict(list)
    for _node, name, reads in pure:
        counts.subtract(reads)
        read_by[variable(name)].extend(reads)
    live: set[str] = set()
    todo = [name for name, count in counts.items() if count > 0]
    while todo:
        if (found := variable(todo.pop())) not in live:
            live.add(found)
            todo.extend(read_by.get(found, ()))
    dead = {
        id(node)
        for node, name, _reads in pure
        if name in derived and name not in lane_names and variable(name) not in live
    }

    class DropDead(ast.NodeTransformer):
        def visit_Assign(self, node: ast.Assign) -> ast.AST:
            if id(node) in dead:
                return ast.copy_location(ast.Pass(), node)
            return node

    DropDead().visit(module)


@dataclasses.dataclass(frozen=True)
class ResidentPrepLowering:
    hoist: ResidentPrepHoist
    resident_window_name: str
    cache_name: str
    # Fill written to the padded tail and used to identify redundant masks.
    tail_fill_value: float


class GenerateAST(NodeVisitor, CodegenInterface):
    def __init__(
        self,
        func: HostFunction,
        config: Config,
        *,
        store_transform: Callable[..., ast.AST] | None = None,
        load_transform: Callable[..., ast.AST] | None = None,
        extra_params: list[str] | None = None,
        codegen_graphs: list[GraphInfo] | None = None,
    ) -> None:
        # Initialize NodeVisitor first
        NodeVisitor.__init__(self)

        # Must be set before DeviceFunction is created so device_function.codegen._extra_params is available immediately.
        self._extra_params: list[str] = extra_params or []

        assert not (
            collisions := {a.arg for a in func.args.args} & set(self._extra_params)
        ), f"extra_params names collide with existing function args: {collisions}"

        # Initialize our attributes
        self.host_function = func
        self._factory_call: str | None = None
        self._factory_device_source: str | None = None
        self._host_locals = func.definition.function_locals.get(
            (func.name, func.location.lineno or 0), frozenset()
        )
        backend = CompileEnvironment.current().backend
        self.backend = backend
        # The backend's per-pass state (``Backend.new_codegen_state``); the
        # CuTe backend reads it through ``cute.state.cute_codegen_state``.
        self.backend_state: object | None = backend.new_codegen_state()
        # A lowering may retain a prior expression to validate the type of
        # a raw selection. Named device-register copies keep that witness.
        self._type_witnesses: dict[str | ast.AST, ast.AST] = {}
        config = backend.codegen_config(config)
        self.codegen_graphs = (
            func.device_ir.build_codegen_graphs(config)
            if codegen_graphs is None
            else codegen_graphs
        )
        self.host_statements: list[ast.AST] = []
        self.module_statements: list[ast.stmt] = []
        self._ensured_module_sources: set[str] = set()
        # The placeholders of host tensors that device code does not load
        # (``host_tensor_placeholders``), one per host expression and
        # operation, allocated in the device function's namespace; and the
        # record's entry of each: placeholder -> (host expression, operation).
        self._host_tensor_placeholders: dict[tuple[str, str | None], str] = {}
        self.unloaded_host_tensors: dict[str, tuple[str, str]] = {}
        self.statements_stack: list[list[ast.AST]] = [self.host_statements]
        self.on_device = False
        self.active_device_loops: dict[int, list[DeviceLoopOrGridState]] = (
            collections.defaultdict(list)
        )
        self.current_grid_state: DeviceGridState | None = None
        # The names only the lane loops of roots emitted without them define
        # (a collective matmul suppressed them): dead reads are dropped
        # (``_drop_dead_lane_derived_assignments``) and live ones refused once
        # codegen is done (``Backend.after_device_codegen``).
        self.suppressed_lane_names: set[str] = set()
        self.divergent_control_flow_depth = 0
        # For each loop around the statements being generated, innermost last:
        # the names that the values it carries have ahead of it (``carrying``).
        self.carried_initials: list[frozenset[str]] = []
        # The variables that the loops being generated carry, with their FX
        # values (``carried_values``).
        self._carried: list[tuple[str, object]] = []
        self.current_root_graph_info: GraphInfo | None = None
        self.max_thread_block_dims = [1, 1, 1]
        self.root_thread_block_dims = [1, 1, 1]
        self.referenced_thread_block_dims = [1, 1, 1]
        self.store_transform = store_transform
        self.load_transform = load_transform
        # Per-pass state of ``load_transform``: the fused inputs whose prologue
        # placeholder this pass has emitted, mapped to their first dim-index
        # expressions (``HelionTemplateBuffer._codegen_prologue_fusion``).  It
        # lives on the pass rather than on the transform so the register-tile
        # retry in ``generate_ast`` emits every placeholder again.
        self.prologue_first_indexing: dict[str, str] = {}
        # The statement blocks each fused input's placeholder was emitted in.
        self.prologue_blocks: dict[str, list[list[ast.AST]]] = {}
        self._statement_owner_fx_node: Node | None = None
        self._codegen_results_by_owner_node_id: dict[int, object] = {}
        self.resident_prep_lowering_stack: list[
            dict[tuple[int, str], ResidentPrepLowering]
        ] = []
        # Grouping-2 worklists codegen the compact body twice, once per static
        # compact block size. Shape-independent ordered-loop resources are shared
        # across those mutually exclusive bodies.
        self.grouped_compact_common_statements: list[ast.AST] | None = None
        self.grouped_resident_prep_lowering_cache: dict[
            tuple[object, ...], list[ResidentPrepLowering]
        ] = {}
        self.grouped_resident_prep_refill_cache: dict[tuple[object, ...], str] = {}
        self.grouped_fori_dma_resource_cache: dict[
            tuple[object, ...], DmaResources
        ] = {}
        self._statements_by_owner_node_id: dict[
            int, list[tuple[list[ast.AST], ast.AST]]
        ] = {}
        self._track_statement_owners = backend.tracks_statement_owners()

        # Now create device function and initialize CodegenInterface
        self.device_function = DeviceFunction(
            f"_helion_{func.name}",
            config,
            self,
        )
        CodegenInterface.__init__(self, self.device_function)

        # Decide once which sibling for-loops and which accesses within one
        # loop body need a CTA barrier before them.
        mark_intra_loop_raw_barriers(
            self.codegen_graphs,
            self.host_function.device_ir.root_ids,
            CompileEnvironment.current().backend,
            divergent_loops=backend.divergent_loops(self),
        )

    def allow_dead_assignments_owned_by_nodes(self, nodes: tuple[Node, ...]) -> None:
        """Allow liveness-based DCE for assignments from proven pure FX nodes.

        Unlike removing their statements, this preserves any CSE temporary
        still read by another node or by a replacement collective lowering.
        The caller must prove that the supplied nodes have no side effects.
        """
        for node in nodes:
            for _body, statement in self._statements_by_owner_node_id.get(id(node), ()):
                for assignment in ast.walk(statement):
                    if (
                        isinstance(assignment, ast.Assign)
                        and len(assignment.targets) == 1
                        and isinstance(target := assignment.targets[0], ast.Name)
                    ):
                        self.device_function.dce_vars.append(target.id)

    def get_graph(self, graph_id: int) -> GraphInfo:
        return self.codegen_graphs[graph_id]

    @contextlib.contextmanager
    def resident_prep_lowering_scope(
        self, lowerings: list[ResidentPrepLowering]
    ) -> Iterator[None]:
        by_node = {
            (lowering.hoist.graph_id, lowering.hoist.prep_node_name): lowering
            for lowering in lowerings
        }
        self.resident_prep_lowering_stack.append(by_node)
        try:
            yield
        finally:
            self.resident_prep_lowering_stack.pop()

    def resident_prep_lowering_for_node(
        self, node: Node
    ) -> ResidentPrepLowering | None:
        for scope in reversed(self.resident_prep_lowering_stack):
            for (graph_id, prep_node_name), lowering in scope.items():
                if prep_node_name != node.name:
                    continue
                if self.get_graph(graph_id).graph is not node.graph:
                    continue
                return lowering
        return None

    def offset_var(self, block_idx: int) -> str:
        return self.active_device_loops[block_idx][-1].strategy.offset_var(block_idx)

    def tile_begin_var(self, block_idx: int) -> str:
        """Uniform first index of the current tile along ``block_idx``.

        ``tile.begin`` / ``tile.end`` / ``tile.id`` and their symbols render
        through this; the CuTe backend derives it from the owning strategy's
        thread / lane partition (``Backend.tile_begin_expr``).
        """
        expr = self.backend.tile_begin_expr(self, block_idx)
        if expr is not None:
            return expr
        return self.active_device_loops[block_idx][-1].strategy.tile_begin_var(
            block_idx
        )

    def unsigned_tile_edge(self, block_idx: int, *, extent: bool) -> str | None:
        """Unsigned endpoint, or its signed block-bounded distance from the origin."""
        loops = self.active_device_loops.get(block_idx)
        owner = loops[-1] if loops else self.current_grid_state
        if owner is None or block_idx not in owner.block_id_to_info:
            return None
        info = owner.block_id_to_info[block_idx]
        end = info.end_var_name
        literal = (
            int(info.grid_end_expr)
            if isinstance(info.grid_end_expr, sympy.Integer)
            else int(end)
            if end is not None and end.isdecimal()
            else None
        )
        if not info.unsigned_grid_end and (literal is None or literal < 2**63):
            return None
        if literal is not None and literal >= 2**64:
            raise exc.InvalidConfig("exclusive tile.end exceeds UInt64")
        assert end is not None
        u64 = self.backend.uint64_expr
        first = u64(self.tile_begin_var(block_idx))
        stop = u64(str(literal) if literal is not None else end)
        span = u64(self.device_function.block_size_var(block_idx) or "1")
        remaining = f"(({stop}) - ({first}))"
        fits = f"(({first}) <= ({stop})) & (({remaining}) >= ({span}))"
        if extent:
            # This quantity is at most the block width even when the exclusive
            # edge itself needs UInt64. Do not expose its subtraction to users.
            tail = self.backend.where_expr(f"({first}) < ({stop})", remaining, u64("0"))
            count = self.backend.where_expr(fits, span, tail)
            return self.backend.cast_expr(count, self.backend.dtype_str(torch.int64))
        edge = self.backend.where_expr(fits, f"({first}) + ({span})", stop)
        name = self.tmpvar(dce=True, prefix="wide_tile_end")
        self.add_statement(
            f"{name} = {self.backend.unbounded_uint64_grid_expr(name, edge)}"
        )
        return name

    def tile_end_expr(self, block_idx: int) -> str:
        """The exclusive tile edge, clipped without overflowing the index type."""
        df = self.device_function
        begin = self.tile_begin_var(block_idx)
        block = df.block_size_var(block_idx) or "1"
        width = df.resolved_block_size(block_idx)
        loops = self.active_device_loops.get(block_idx)
        owner = loops[-1] if loops else self.current_grid_state
        if owner is None or block_idx not in owner.block_id_to_info:
            return f"{begin} + {block}"
        info = owner.block_id_to_info[block_idx]
        masked = owner.strategy.mask_var(block_idx) is not None
        if self.backend.native_nested_tile_bounds and isinstance(
            owner, DeviceLoopState
        ):
            # A nested loop uses its native counter and clips its final tile to
            # its own stop. Root grids may need the wider physical edges below.
            edge = f"{begin} + {block}"
            if masked:
                assert info.end_var_name is not None
                return self.backend.minimum_expr(edge, info.end_var_name)
            return edge
        end = info.end_var_name
        # A device loop's end_expr may be its length, not the absolute end
        # used in code (e.g. tile(4, 64) has length 60). Prove widths from
        # the emitted bound or the explicitly absolute root-grid end.

        def literal(text: str | None, expr: sympy.Expr | None) -> int | None:
            if text is not None and text.removeprefix("-").isdecimal():
                return int(text)
            return int(expr) if isinstance(expr, sympy.Integer) else None

        lo = literal(info.begin_var_name, info.begin_expr)
        hi = literal(end, info.grid_end_expr)
        if unsigned := self.unsigned_tile_edge(block_idx, extent=False):
            return unsigned
        narrow = torch.iinfo(torch.int32)
        if (
            lo is not None
            and hi is not None
            and narrow.min <= lo <= hi <= narrow.max
            and (not masked or (type(width) is int and hi + width - 1 <= narrow.max))
        ):
            naive = f"{begin} + {block}"
            if not masked:
                return naive
            assert end is not None
            return self.backend.minimum_expr(naive, end)

        minimum = self.backend.tile_edge_minimum

        if masked and lo == 0 and info.grid_end_expr is not None:
            origin = self.host_function.expr_to_origin.get(info.grid_end_expr)
            if origin is not None and isinstance(origin.origin, TensorSizeOrigin):
                # A root input size and its zero-origin offset are nonnegative.
                # Cap the width and then the offset, so both the subtraction and
                # the final sum fit the size's native type, even on a surplus PID.
                assert end is not None
                span = minimum(end, block)
                last = f"({end} - {span})"
                return f"({minimum(begin, last)} + {span})"

        dtype = self.backend.dtype_str(torch.int64)
        begin = self.backend.cast_expr(begin, dtype)
        if not masked:
            return f"{begin} + {block}"
        assert end is not None
        # Both operands must remain signed Int64: a backend's index minimum
        # can otherwise narrow them back to the ordinary coordinate width.

        if hi is not None and type(width) is int:
            # Constant-fold the same width-independent clamp used below. A
            # signed-64 cast may execute at 32 bits on some backends.
            ceiling = self.backend.cast_expr(str(max(hi, 0) - width), dtype)
            padded = f"({minimum(begin, ceiling)} + {block})"
            return (
                padded
                if hi >= 0
                else minimum(padded, self.backend.cast_expr(end, dtype))
            )

        # Clamp against max(end, 0) - block before adding. The subtraction
        # fits at any signed width and the padded sum cannot exceed max(end, 0).
        # For a negative end, the final minimum restores the actual endpoint.
        stop = self.backend.cast_expr(end, dtype)
        zero = self.backend.cast_expr("0", dtype)
        nonnegative = self.backend.where_expr(f"{stop} < {zero}", zero, stop)
        ceiling = f"(({nonnegative}) - {block})"
        padded = f"({minimum(begin, ceiling)} + {block})"
        return minimum(padded, stop)

    def index_var(self, block_idx: int) -> str:
        return self.active_device_loops[block_idx][-1].strategy.index_var(block_idx)

    def rolled_reduction_index_var(self, size: object) -> str | None:
        """Index of the rolled reduction loop over the dim of extent ``size``.

        A value over a reduction dim holds every position of the dim.  Where
        the roller moved it into the reduction loop, an iteration holds one
        chunk of them, at the loop's index (``roffset + local``): neither the
        full-extent range nor the chunk-local coordinate.  ``None`` unless
        ``size`` is a reduction dim whose rolled loop is active.
        """
        env = CompileEnvironment.current()
        block_id = env.resolve_block_id(size)
        if (
            block_id is None
            or not env.block_sizes[block_id].reduction
            or env.canonical_block_id(block_id) != block_id
        ):
            return None
        loops = self.active_device_loops.get(block_id)
        if not loops or not isinstance(loops[-1], DeviceLoopState):
            # A persistent reduction covers the whole dim at once.
            return None
        return loops[-1].strategy.index_var(block_id)

    def range_reduction_block(self, length: object) -> int | None:
        """The reduction dim whose positions a range of ``length`` elements holds
        (``hl.arange(x[:, t].size(0))``), if its loop is active, rolled or not.  The
        range is that loop's index then, and starts at its offset."""
        env = CompileEnvironment.current()
        if not isinstance(length, torch.SymInt):
            return None
        block_id = env.resolve_block_id(length)
        if (
            block_id is None
            or not env.block_sizes[block_id].reduction
            or not self.active_device_loops.get(block_id)
        ):
            return None
        return block_id

    def mask_var(self, block_idx: int) -> str | None:
        if loops := self.active_device_loops[block_idx]:
            return loops[-1].strategy.mask_var(block_idx)
        return None

    def unloaded_host_tensor_placeholder(
        self, host_name: str, operation: str | None
    ) -> str:
        """The name printed for the host tensor whose host expression is
        ``host_name``: nothing defines it, so the backend's compiler fails
        where it compiles a use of it. ``operation`` is a use of the tensor
        (``unloaded_host_tensor_operation``): its first use that takes its
        value, or, where only addressing prints it, its first use; None only
        for a node without uses, which dead-code elimination removes. Each
        operation has a name of its own, so where the sides of an ``if`` use
        the tensor in different operations, the compiler's failure names the
        side that it compiles (a side that it does not compile names
        nothing)."""
        name = self._host_tensor_placeholders.get((host_name, operation))
        if name is None:
            name = self.device_function.new_var(
                host_tensor_placeholders.PREFIX + host_name
            )
            self._host_tensor_placeholders[host_name, operation] = name
            if operation is not None:
                self.unloaded_host_tensors[name] = (host_name, operation)
        return name

    def is_host_tensor_placeholder(self, name: str) -> bool:
        return name in self._host_tensor_placeholders.values()

    def ensure_module_statements(
        self, source: str, *, generated_helpers: bool = False
    ) -> None:
        """Append the module-level statements of ``source`` (an import or a
        helper a lowering needs once per generated module) the first time
        they are requested; later requests of the same text are no-ops."""
        if source in self._ensured_module_sources:
            return
        self._ensured_module_sources.add(source)
        for statement in ast.parse(source).body:
            if generated_helpers:
                self.device_function.mark_generated_module_statement(statement)
            self.module_statements.append(statement)

    def type_witness(self, value: ast.AST) -> ast.AST:
        key = value.id if isinstance(value, ast.Name) else value
        return self._type_witnesses.get(key, value)

    def record_type_witness(self, value: str | ast.AST, original: ast.AST) -> None:
        key = value.id if isinstance(value, ast.Name) else value
        self._type_witnesses[key] = original

    def append_statement(
        self,
        body: list[ast.AST],
        stmt: ast.AST | str | None,
        axis_sizes: dict[int, int] | None = None,
    ) -> None:
        """Append a statement while preserving its exact FX owner; its thread
        indices count toward the launch on ``axis_sizes``, by default the
        thread axes active where it is emitted."""

        if stmt is None:
            return
        if isinstance(stmt, str):
            stmt = statement_from_string(stmt)
        body.append(stmt)
        if self._type_witnesses and isinstance(stmt, ast.Assign):
            original = self.type_witness(stmt.value)
            if original is not stmt.value:
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        self.record_type_witness(target, original)
        owner_node = self._statement_owner_fx_node
        if owner_node is not None and self._track_statement_owners:
            self._statements_by_owner_node_id.setdefault(id(owner_node), []).append(
                (body, stmt)
            )
        self._record_statement_thread_references([stmt], axis_sizes)

    def add_statement(self, stmt: ast.AST | str | None) -> None:
        self.append_statement(self.statements_stack[-1], stmt)

    def remove_statements_owned_by_nodes(self, nodes: tuple[Node, ...]) -> None:
        """Remove statements emitted earlier for exactly these FX nodes."""
        for node in nodes:
            entries = self._statements_by_owner_node_id.pop(id(node), ())
            for body, stmt in entries:
                with contextlib.suppress(ValueError):
                    body.remove(stmt)

    def statements_owned_by_node(
        self, node: Node
    ) -> tuple[tuple[list[ast.AST], ast.AST], ...]:
        """Return exact statement/container pairs recorded for one FX node."""

        return tuple(self._statements_by_owner_node_id.get(id(node), ()))

    def replace_owned_statement_span(
        self,
        body: list[ast.AST],
        nodes: tuple[Node, ...],
        replacement: tuple[ast.AST, ...],
    ) -> bool:
        """Atomically replace one contiguous, exactly-owned statement span.

        The method performs every ownership and contiguity check before
        changing ``body`` or the owner index.  This gives late CuTe rewrites a
        fail-closed commit point after constructing and validating detached
        replacement AST.
        """

        if not nodes or len(set(nodes)) != len(nodes):
            return False
        if any(not isinstance(statement, ast.stmt) for statement in replacement):
            return False
        source_ast_ids = {
            id(child)
            for statement in body
            for child in ast.walk(statement)
            if isinstance(child, (ast.stmt, ast.expr))
        }
        replacement_ast_ids = {
            id(child)
            for statement in replacement
            for child in ast.walk(statement)
            if isinstance(child, (ast.stmt, ast.expr))
        }
        if source_ast_ids & replacement_ast_ids:
            return False
        positions = {id(statement): index for index, statement in enumerate(body)}
        if len(positions) != len(body):
            return False
        claimed: list[ast.AST] = []
        for node in nodes:
            entries = self.statements_owned_by_node(node)
            if not entries or any(owner_body is not body for owner_body, _ in entries):
                return False
            claimed.extend(statement for _, statement in entries)
        claimed_ids = [id(statement) for statement in claimed]
        if len(claimed_ids) != len(set(claimed_ids)) or any(
            statement_id not in positions for statement_id in claimed_ids
        ):
            return False
        first = min(positions[statement_id] for statement_id in claimed_ids)
        last = max(positions[statement_id] for statement_id in claimed_ids)
        if {id(statement) for statement in body[first : last + 1]} != set(claimed_ids):
            return False

        referenced_dims = getattr(self, "referenced_thread_block_dims", None)
        previous_referenced_dims = (
            list(referenced_dims) if isinstance(referenced_dims, list) else None
        )
        try:
            self._record_statement_thread_references(list(replacement))
        except Exception:
            if previous_referenced_dims is not None and isinstance(
                referenced_dims, list
            ):
                referenced_dims[:] = previous_referenced_dims
            raise
        body[first : last + 1] = replacement
        for node in nodes:
            self._statements_by_owner_node_id.pop(id(node), None)
        return True

    def record_codegen_result(self, node: Node, result: object) -> None:
        """Record the final result returned for an FX node without mutating metadata."""

        self._codegen_results_by_owner_node_id[id(node)] = result

    def codegen_result_for_node(self, node: Node) -> tuple[bool, object]:
        """Return the final generated result for ``node``, if it was lowered."""

        key = id(node)
        if key not in self._codegen_results_by_owner_node_id:
            return False, None
        return True, self._codegen_results_by_owner_node_id[key]

    def get_rng_seed_buffer_statements(self) -> list[ast.AST]:
        from .compile_environment import CompileEnvironment

        env = CompileEnvironment.current()

        import_stmt = statement_from_string(
            "from torch._inductor import inductor_prims"
        )

        seed_buffer_stmt = statement_from_string(
            f"_rng_seed_buffer = {env.backend.rng_seed_buffer_expr(self.device_function.rng_seed_count)}"
        )

        return [import_stmt, seed_buffer_stmt]

    def lift_pointwise(self, expr: ast.AST) -> ast.Name:
        result = self.lift(expr)
        if not self._type_witnesses or isinstance(expr, ast.Name):
            return result
        # Only pure scalar operations come through this method. Rebuild
        # them with their previous carriers for a later raw selection;
        # address calculations, loads, stores and side effects stay on
        # their normal emission paths. Named intermediate expressions
        # keep the witness linear for a repeatedly used pointwise value.
        renames: dict[str, str] = {}
        for name in ReadWrites.from_ast(expr).reads:
            source = self._type_witnesses.get(name)
            if source is not None:
                renames[name] = self.lift(source, dce=True, prefix="type_source").id
        if renames:
            raw_expr = ast_rename(cast("ast.AST", clone_ast(expr)), renames)
            raw = self.lift(raw_expr, dce=True, prefix="type_source")
            self.record_type_witness(result, raw)
        return result

    def lift(self, expr: ast.AST, *, dce: bool = False, prefix: str = "v") -> ast.Name:
        if isinstance(expr, ast.Name):
            return expr
        assert isinstance(expr, ExtendedAST), expr
        with expr:
            varname = self.tmpvar(dce=dce, prefix=prefix)
            self.add_statement(
                statement_from_string(f"{varname} = {{expr}}", expr=expr)
            )
            return create(ast.Name, id=varname, ctx=ast.Load())

    def lift_symnode(
        self,
        expr: ast.AST,
        sym_expr: sympy.Expr,
        *,
        dce: bool = False,
        prefix: str = "symnode",
    ) -> ast.Name:
        if isinstance(expr, ast.Name):
            return expr
        assert isinstance(expr, ExtendedAST), expr

        target_statements = self.statements_stack[-1]
        env = CompileEnvironment.current()
        from .host_function import HostFunction
        from .variable_origin import BlockSizeOrigin
        from .variable_origin import GridOrigin

        # Identify every block dimension the symbolic value depends on so we know
        # which loop nests the expression depends on.
        dep_block_ids: set[int] = set()
        active_loop_stack = self._active_loop_stack()
        for symbol in sym_expr.free_symbols:
            if not isinstance(symbol, sympy.Symbol):
                continue
            origin_info = HostFunction.current().expr_to_origin.get(symbol)
            if origin_info is None or not isinstance(
                origin_info.origin, GridOrigin | BlockSizeOrigin
            ):
                continue
            canonical_block_id = env.canonical_block_id(origin_info.origin.block_id)
            matching_loop_ids = {
                block_id
                for loop_state in active_loop_stack
                for block_id in loop_state.block_ids
                if env.canonical_block_id(block_id) == canonical_block_id
            }
            if matching_loop_ids:
                dep_block_ids.update(matching_loop_ids)
            else:
                dep_block_ids.add(origin_info.origin.block_id)

        # Walk outward through the active device loops: as soon as we see a loop
        # whose block id appears in the dependency set we must stop, otherwise we
        # can safely hoist into that loop's outer prefix (which executes before the
        # loop body).
        for loop_state in reversed(active_loop_stack):
            if dep_block_ids.intersection(loop_state.block_ids):
                break
            target_statements = loop_state.outer_prefix

        with expr:
            varname = self.tmpvar(dce=dce, prefix=prefix)
            # Emit the temporary into the chosen statement list so the symbolic
            # expression is computed exactly once at the appropriate scope.
            target_statements.append(
                statement_from_string(f"{varname} = {{expr}}", expr=expr)
            )
            # Reuse the temporary everywhere else in the kernel body.
            return create(ast.Name, id=varname, ctx=ast.Load())

    def _active_loop_stack(
        self,
    ) -> list[DeviceLoopState | EmitPipelineLoopState | ForiLoopState]:
        seen: set[int] = set()
        stack: list[DeviceLoopState | EmitPipelineLoopState | ForiLoopState] = []
        for loops in self.active_device_loops.values():
            for loop_state in loops:
                if not isinstance(
                    loop_state, (DeviceLoopState, EmitPipelineLoopState, ForiLoopState)
                ):
                    continue
                key = id(loop_state)
                if key not in seen:
                    stack.append(loop_state)
                    seen.add(key)
        return stack

    @contextlib.contextmanager
    def statement_owner_node(self, node: Node) -> Iterator[None]:
        prior = self._statement_owner_fx_node
        self._statement_owner_fx_node = node
        try:
            yield
        finally:
            self._statement_owner_fx_node = prior

    def _record_thread_axis_sizes(self, axis_sizes: dict[int, int]) -> None:
        for axis, size in axis_sizes.items():
            if 0 <= axis < 3:
                self.max_thread_block_dims[axis] = max(
                    self.max_thread_block_dims[axis], size
                )

    def _record_active_thread_axis_sizes(self) -> None:
        self._record_thread_axis_sizes(self._current_active_thread_axis_sizes())

    @contextlib.contextmanager
    def carrying(self, initials: Iterable[str]) -> Iterator[None]:
        """Generate the body of a loop that carries the values with the names ``initials`` ahead of it (``carried_initials``)."""
        self.carried_initials.append(frozenset(initials))
        try:
            yield
        finally:
            self.carried_initials.pop()

    @contextlib.contextmanager
    def divergent_control_flow(self) -> Iterator[None]:
        """Generate statements of a branch or loop whose condition or length a
        CuTe SIMT thread may evaluate differently from its neighbours; a
        block-wide barrier must not be placed inside
        (``divergent_control_flow_depth``)."""
        self.divergent_control_flow_depth += 1
        try:
            yield
        finally:
            self.divergent_control_flow_depth -= 1

    @contextlib.contextmanager
    def carried_values(self, values: Mapping[str, object]) -> Iterator[None]:
        """Generate the body of a loop that updates the variables ``values``,
        given with their FX values (``open_loop_names``)."""
        depth = len(self._carried)
        self._carried.extend(values.items())
        try:
            yield
        finally:
            del self._carried[depth:]

    def open_loop_names(self) -> dict[str, object]:
        """The names that a loop updates whose body is being generated, with the
        FX value that says their shape and dtype: some of their assignments may
        still be to come.  Such a variable gets a name per assignment, merged once
        the loop is complete (``DeviceFunction.merged_values``)::

            v_1 = 8
            for tile_offset_1 in range(0, 16):
                load = x[v_1 + r]  # 8, 11, 14, ...
                v_8 = v_1 + 3  # one variable with v_1 after the loop
        """
        return {
            alias: value
            for name, value in self._carried
            for alias in self.device_function.variable_aliases(name)
        }

    def active_thread_axis_sizes(self) -> dict[int, int]:
        """The thread count along each launch axis the body being generated may
        address: the active loops' and the free ``hl.arange`` dims'."""
        return self._current_active_thread_axis_sizes()

    def launch_thread_axis_sizes(self) -> dict[int, int]:
        """The thread count along each launch axis, as far as the kernel has claimed it.

        The maximum over the loops emitted so far (``max_thread_block_dims``,
        the launch's block), the active loops and the free ``hl.arange`` dims,
        and every strategy's reserved axes, entered or not.  A block-wide
        barrier concerns every thread of the launch: the threads a loop
        nested in a body addresses run the rest of the body too.
        """
        sizes = self._strategy_thread_axis_sizes()
        for axis, size in self._current_active_thread_axis_sizes().items():
            sizes[axis] = max(sizes.get(axis, 1), size)
        for axis, size in enumerate(self.max_thread_block_dims):
            sizes[axis] = max(sizes.get(axis, 1), size)
        return sizes

    def _current_active_thread_axis_sizes(self) -> dict[int, int]:
        seen: set[int] = set()
        axis_sizes: dict[int, int] = {}
        for loops in self.active_device_loops.values():
            for loop_state in loops:
                key = id(loop_state)
                if key in seen:
                    continue
                seen.add(key)
                for axis, size in loop_state.thread_axis_sizes.items():
                    axis_sizes[axis] = max(axis_sizes.get(axis, 1), size)
        # The thread axes the backend claims outside the strategy loop states
        # (CuTe: the free ``hl.arange`` dims' synthetic axes) fold in here too,
        # so ``_record_statement_thread_references`` grows the launch block to
        # cover the lanes they address.
        for axis, size in self.backend.synthetic_thread_axis_sizes(self).items():
            axis_sizes[axis] = max(axis_sizes.get(axis, 1), size)
        return axis_sizes

    def _strategy_thread_axis_sizes(self) -> dict[int, int]:
        sizes: dict[int, int] = {}
        for loops in self.active_device_loops.values():
            for loop_state in loops:
                for axis, size in loop_state.thread_axis_sizes.items():
                    sizes[axis] = max(sizes.get(axis, 1), size)
        if self.current_grid_state is not None:
            for axis, size in self.current_grid_state.thread_axis_sizes.items():
                sizes[axis] = max(sizes.get(axis, 1), size)
        # Fold in axes reserved by strategies that have not been entered yet
        # (e.g. a matmul K-reduction on axis 0) so synthetic ``hl.arange`` dims
        # both avoid those axes and count them toward the thread budget.
        for axis, size in self._all_strategy_reserved_axes().items():
            sizes[axis] = max(sizes.get(axis, 1), size)
        return sizes

    def _all_strategy_reserved_axes(self) -> dict[int, int]:
        """Thread axes reserved by every dispatcher strategy and their extent.

        Unlike ``_strategy_thread_axis_sizes`` (which only sees *active* loop
        states), this includes strategies that have not begun codegen yet — e.g.
        a matmul's K-reduction strategy that always claims thread axis 0. A free
        ``hl.arange`` allocated before that reduction's loop is entered must still
        avoid its axis, otherwise the arange's row/col lanes collide with the
        reduction's warp lanes and silently corrupt the result.
        """
        sizes: dict[int, int] = {}
        tile_strategy = getattr(self.device_function, "tile_strategy", None)
        if tile_strategy is None:
            return sizes
        # Loops over one registered block size run on one strategy, listed for each.
        for strategy in dict.fromkeys(getattr(tile_strategy, "strategies", [])):
            if strategy.thread_axes_used() <= 0:
                continue
            base_axis = tile_strategy.thread_axis_for_strategy(strategy)
            if base_axis is None:
                continue
            for block_id in strategy.block_ids:
                axis = tile_strategy.thread_axis_for_block_id(block_id)
                extent = tile_strategy.thread_extent_for_block_id(block_id)
                if axis is None or not isinstance(extent, int) or extent <= 1:
                    continue
                sizes[axis] = max(sizes.get(axis, 1), extent)
        return sizes

    def _record_statement_thread_references(
        self,
        statements: list[ast.AST],
        axis_sizes: dict[int, int] | None = None,
    ) -> None:
        if axis_sizes is None:
            axis_sizes = self._current_active_thread_axis_sizes()
        for axis in self.backend.referenced_thread_axes(statements):
            self.referenced_thread_block_dims[axis] = max(
                self.referenced_thread_block_dims[axis],
                axis_sizes.get(axis, 1),
            )

    @contextlib.contextmanager
    def set_statements(self, new_statements: list[ast.AST] | None) -> Iterator[None]:
        if new_statements is None:
            yield
        else:
            expr_to_var_info = self.device_function.expr_to_var_info
            # We don't want to reuse vars assigned in a nested scope, so copy it
            self.device_function.expr_to_var_info = expr_to_var_info.copy()
            self.statements_stack.append(new_statements)
            try:
                yield
            finally:
                self.statements_stack.pop()
                self.device_function.expr_to_var_info = expr_to_var_info

    @contextlib.contextmanager
    def set_on_device(self) -> Iterator[None]:
        assert self.on_device is False
        self.on_device = True
        prior = self.host_statements
        self.host_statements = self.statements_stack[-1]
        try:
            yield
        finally:
            self.on_device = False
            self.host_statements = prior

    @contextlib.contextmanager
    def add_device_loop(
        self,
        device_loop: DeviceLoopState,
        *,
        needs_barrier_before: bool = False,
    ) -> Iterator[None]:
        with self.set_statements(device_loop.inner_statements):
            for idx in device_loop.block_ids:
                active_loops = self.active_device_loops[idx]
                active_loops.append(device_loop)
                if len(active_loops) > 1:
                    raise exc.NestedDeviceLoopsConflict
            self._record_active_thread_axis_sizes()
            self._record_statement_thread_references(device_loop.inner_statements)
            try:
                yield
                # Finalizers first: a collected tile-vector store that a later
                # statement of the body observes returns to its scalar form
                # here, so the nest check and the barrier pass below judge the
                # body as it is emitted.
                for finalize in device_loop.body_finalizers:
                    finalize()
            finally:
                # The loop's nest (its header, the lane loops around the body
                # and their setup) is emitted below, once the loop is closed,
                # but its thread indices run on the loop's own axes too.
                nest_axis_sizes = self._current_active_thread_axis_sizes()
                for idx in device_loop.block_ids:
                    self.active_device_loops[idx].pop()
        # The body is complete: the CuTe per-thread lane loops nested around
        # it must be the tile program (or pin their uniform atomics).
        device_loop.check_lane_loop_nest()
        if needs_barrier_before:
            for statement in self.device_function.cta_barrier():
                self.add_statement(statement)
        self.statements_stack[-1].extend(device_loop.outer_prefix)
        self.append_statement(
            self.statements_stack[-1], device_loop.for_node, nest_axis_sizes
        )
        self.statements_stack[-1].extend(device_loop.outer_suffix)

    @contextlib.contextmanager
    def add_emit_pipeline_loop(
        self, pipeline_state: EmitPipelineLoopState
    ) -> Iterator[None]:
        """Context manager for emit_pipeline-based loops on Pallas/TPU.

        Redirects body codegen into ``pipeline_state.inner_statements``
        and registers block_ids in ``active_device_loops``.  The caller
        is responsible for emitting the function def and pipeline call
        after the context exits.
        """
        with self.set_statements(pipeline_state.inner_statements):
            for idx in pipeline_state.block_ids:
                active_loops = self.active_device_loops[idx]
                active_loops.append(pipeline_state)
                if len(active_loops) > 1:
                    raise exc.NestedDeviceLoopsConflict
            try:
                yield
            finally:
                for idx in pipeline_state.block_ids:
                    self.active_device_loops[idx].pop()
        # Flush any symnode bindings hoisted into the loop's outer_prefix
        # (via lift_symnode) into the parent scope, so they precede the
        # function def + pipeline call the caller is about to add.
        self.statements_stack[-1].extend(pipeline_state.outer_prefix)

    @contextlib.contextmanager
    def add_fori_loop(self, fori_state: ForiLoopState) -> Iterator[None]:
        """Context manager for fori_loop-based loops on Pallas/TPU.

        Redirects body codegen into ``fori_state.inner_statements``
        and registers block_ids in ``active_device_loops``.  The caller
        is responsible for emitting the function def and fori_loop call
        after the context exits.
        """
        with self.set_statements(fori_state.inner_statements):
            for idx in fori_state.block_ids:
                active_loops = self.active_device_loops[idx]
                active_loops.append(fori_state)
                if len(active_loops) > 1:
                    raise exc.NestedDeviceLoopsConflict
            try:
                yield
            finally:
                for idx in fori_state.block_ids:
                    self.active_device_loops[idx].pop()
        self.statements_stack[-1].extend(fori_state.outer_prefix)

    def set_active_loops(self, device_grid: DeviceLoopOrGridState) -> None:
        if isinstance(device_grid, DeviceGridState):
            # The root's own axes: reductions lowered in the body add theirs
            # to ``thread_axis_sizes`` later, and a reduction axis may launch
            # fewer threads than it records (MMA fallbacks, collectives).
            device_grid.root_axis_sizes = {
                axis: size
                for axis, size in device_grid.thread_axis_sizes.items()
                if 0 <= axis < 3
            }
            for axis, size in device_grid.root_axis_sizes.items():
                self.root_thread_block_dims[axis] = max(
                    self.root_thread_block_dims[axis], size
                )
        self.current_grid_state = (
            device_grid if isinstance(device_grid, DeviceGridState) else None
        )
        for idx in device_grid.block_ids:
            self.active_device_loops[idx] = [device_grid]
        self._record_active_thread_axis_sizes()
        if isinstance(device_grid, DeviceGridState):
            self._record_statement_thread_references(device_grid.lane_setup_statements)

    def push_active_loops(self, device_loop: DeviceLoopOrGridState) -> None:
        for idx in device_loop.block_ids:
            self.active_device_loops[idx].append(device_loop)
        self._record_active_thread_axis_sizes()

    def generic_visit(self, node: ast.AST) -> ast.AST:
        assert isinstance(node, ExtendedAST)
        fields = {}
        for field, old_value in ast.iter_fields(node):
            if isinstance(old_value, list):
                fields[field] = new_list = []
                with self.set_statements(
                    new_list
                    if old_value and isinstance(old_value[0], ast.stmt)
                    else None
                ):
                    for item in old_value:
                        # Not every item is a node: the key of a dict's
                        # ``**`` entry is None.
                        new_list.append(  # mutation in visit
                            self.visit(item) if isinstance(item, ast.AST) else item
                        )
            elif isinstance(old_value, ast.AST):
                fields[field] = self.visit(  # pyrefly: ignore[unsupported-operation]
                    old_value
                )
            else:
                fields[field] = old_value
        # pyrefly: ignore[bad-return, bad-argument-type]
        return node.new(fields)

    def visit_Global(self, node: ast.Global) -> ast.AST:
        # The wrapper is another module than the kernel's.  It reads that
        # module's globals through it, and a name it binds is its own, so
        # the statement cannot mean here what it means in the kernel.
        raise exc.StatementNotSupported(type(node).__name__)

    @staticmethod
    def _wrap_root_body(
        grid_state: DeviceGridState, body: list[ast.AST]
    ) -> list[ast.AST]:
        """``body`` wrapped in the grid's lane loops, then given to the grid's
        body finalizers."""
        wrapped = grid_state.wrap_body(body)
        for finalize in grid_state.body_finalizers:
            finalize(wrapped)
        return wrapped

    def visit_For(self, node: ast.For) -> ast.AST | None:
        from .type_info import SequenceType

        assert isinstance(node, ExtendedAST)
        if (
            node._loop_type == LoopType.DEVICE
            and isinstance(node.iter, ExtendedAST)
            and isinstance(node.iter._type_info, SequenceType)
            and not node._host_iteration
        ):
            # A device helper can be defined beside the host loops.
            # Its static steps have already been emitted by the device
            # walk. There is no host implementation of hl.static_range.
            return node
        if node._loop_type == LoopType.GRID:
            assert not node.orelse

            assert node._root_id is not None
            if node._root_id == 0:
                # The checks of host scalars that nodes of the device loops
                # ask for (``HostScalarCheck``), before the launch: those of
                # the operations that the launch is known to reach
                # (``settle_host_scalar_checks``), in the order the program
                # reaches them.  No host statement stands between two device
                # loops, so every such scalar has its value here.
                for check in self.host_function.device_ir.host_scalar_checks():
                    self.device_function.host_scalar_check(
                        check.scalar, check.failure, check.message, check.reached
                    )
            if len(self.host_function.device_ir.root_ids) == 1:
                body = self.device_function.body
            else:
                assert len(self.host_function.device_ir.root_ids) > 1
                # Multiple top level for loops

                if node._root_id == 0:
                    self.device_function.set_pid(
                        ForEachProgramID(
                            self.device_function.new_var("pid_shared", dce=False),
                            pre_wait=CompileEnvironment.current().pdl_pre_wait_roots,
                        )
                    )
                    self.device_function.body.extend(
                        # pyrefly: ignore [missing-attribute]
                        self.device_function.pid.codegen_pid_init()
                    )
                body = []
            with (
                self.set_on_device(),
                self.set_statements(body),
            ):
                assert node._root_id is not None
                root_graph_info = self.get_graph(
                    self.host_function.device_ir.root_ids[node._root_id],
                )
                previous_root_graph_info = self.current_root_graph_info
                self.current_root_graph_info = root_graph_info
                try:
                    iter_node = node.iter
                    assert isinstance(iter_node, ExtendedAST)
                    # The loop's call stays the node being processed while
                    # its setup is generated: a number of the call that code
                    # generation finds no name for is refused by its argument
                    # (``HostFunction.refuse_unnamed_root_loop_number``).
                    with iter_node:
                        assert isinstance(iter_node, ast.Call)
                        args = []
                        kwargs = {}
                        for arg_node in _flatten_starred_args(iter_node.args):
                            assert isinstance(arg_node, ExtendedAST)
                            assert arg_node._type_info is not None
                            args.append(arg_node._type_info.proxy())
                        for kwarg_node in iter_node.keywords:
                            assert kwarg_node.arg is not None
                            assert isinstance(kwarg_node.value, ExtendedAST)
                            assert kwarg_node.value._type_info is not None
                            kwargs[kwarg_node.arg] = kwarg_node.value._type_info.proxy()
                        fn_node = iter_node.func
                        assert isinstance(fn_node, ExtendedAST)
                        assert fn_node._type_info is not None
                        fn = fn_node._type_info.proxy()
                        assert is_api_func(fn)
                        env = CompileEnvironment.current()
                        codegen_fn = fn._codegen.lookup(
                            env.codegen_name,
                            backend_name=env.backend_name,
                            what=f"codegen for API function {fn.__qualname__}",
                        )
                        bound = fn._signature.bind(*args, **kwargs)
                        bound.apply_defaults()
                        from .inductor_lowering import CodegenState

                        state = CodegenState(
                            self,
                            fx_node=None,
                            proxy_args=[*bound.arguments.values()],
                            # pyrefly: ignore [bad-argument-type]
                            ast_args=None,
                        )

                        codegen_fn(state)
                    if isinstance(self.current_grid_state, DeviceGridState):
                        self.current_grid_state.hoist_parent_statements = (
                            self.statements_stack[-1]
                        )
                    root = root_graph_info.graph
                    # The backend's special-purpose root emitters, in priority
                    # order; none owning the root leaves it to the ordinary
                    # lowering below.
                    root_emitters = CompileEnvironment.current().backend.root_emitters()
                    owner = next((e for e in root_emitters if e.try_emit(self)), None)
                    if owner is None:
                        grid_state = self.current_grid_state
                        if isinstance(grid_state, DeviceGridState):
                            # Codegen the body first so synthetic free-``hl.arange``
                            # lane loops registered *during* body lowering (CuTe
                            # over-budget chunking) are visible to the wrap below.
                            wrapped_body: list[ast.AST] = []
                            with self.set_statements(wrapped_body):
                                codegen_call_with_graph(self, root, [])
                            if self.backend.rewrite_lowered_root(
                                self, grid_state, wrapped_body
                            ):
                                self.statements_stack[-1].extend(
                                    grid_state.outer_prefix
                                )
                                self.statements_stack[-1].extend(wrapped_body)
                                self.statements_stack[-1].extend(
                                    grid_state.outer_suffix
                                )
                            elif grid_state.has_lane_loops():
                                self.statements_stack[-1].extend(
                                    grid_state.outer_prefix
                                )
                                if self.backend.consume_root_lane_loop_suppression(
                                    self.device_function
                                ):
                                    self.suppressed_lane_names |= (
                                        grid_state.lane_defined_names()
                                    )
                                    self.statements_stack[-1].extend(wrapped_body)
                                else:
                                    self.statements_stack[-1].extend(
                                        self._wrap_root_body(grid_state, wrapped_body)
                                    )
                                self.statements_stack[-1].extend(
                                    grid_state.outer_suffix
                                )
                            else:
                                # A shared launch can require coordinate and
                                # surplus-mask setup even with no lane loops.
                                self.statements_stack[-1].extend(
                                    grid_state.outer_prefix
                                )
                                self.statements_stack[-1].extend(
                                    self._wrap_root_body(grid_state, wrapped_body)
                                )
                                self.statements_stack[-1].extend(
                                    grid_state.outer_suffix
                                )
                        else:
                            codegen_call_with_graph(self, root, [])
                    self.backend.end_root_loop(self, root_graph_info, owner)
                finally:
                    self.current_root_graph_info = previous_root_graph_info

                # Reduction preambles can register extents that depend on a later
                # root's block size. Its cached name exists before its host
                # assignment, so wait until every root has emitted its definitions.
                if node._root_id == len(self.host_function.device_ir.root_ids) - 1:
                    self.device_function.flush_deferred_rdim_defs(self)

                pid = self.device_function.pid
                if isinstance(pid, ForEachProgramID):
                    pid.case_bodies.append(body)
                    pid.case_phases.append(
                        self.host_function.device_ir.phase_for_root(node._root_id)
                    )
                    if node._root_id < len(self.host_function.device_ir.root_ids) - 1:
                        pid.case_branches.append(
                            create(
                                ast.If,
                                test=pid.codegen_test(state),
                                body=body,
                                orelse=[],
                            )
                        )
            if node._root_id == len(self.host_function.device_ir.root_ids) - 1:
                if isinstance(self.device_function.pid, ForEachProgramID):
                    pid = self.device_function.pid
                    self.device_function.body.extend(pid.codegen_dispatch(pid.pre_wait))
                    self.device_function.set_pre_wait(pid.codegen_pre_wait())
                if self.suppressed_lane_names:
                    _drop_dead_lane_derived_assignments(
                        self.device_function.body,
                        self.device_function.preamble,
                        self.suppressed_lane_names,
                        self.device_function.variable_renames(),
                    )
                if self.device_function.pid is not None:
                    persistent_body = self.device_function.pid.setup_persistent_kernel(
                        self.device_function
                    )
                    if persistent_body is not None:
                        # pyrefly: ignore [bad-assignment]
                        self.device_function.body = persistent_body
                # Mark extra params as placeholder args — they appear only in
                # placeholder strings, not in the AST body, so DCE would
                # otherwise remove them.
                for param in self._extra_params:
                    self.device_function.placeholder_args.add(param)
                CompileEnvironment.current().backend.lower_owned_lane_loop(self)
                self.device_function.dead_code_elimination()
                if not self.device_function.preamble and not self.device_function.body:
                    raise exc.EmptyDeviceLoopAfterDCE
                return self.device_function.codegen_function_call()
            return None
        return self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        # A nested function sees both its own locals and captured names.
        assert isinstance(node, ExtendedAST)
        previous = self._host_locals
        self._host_locals = (
            previous
            | self.host_function.definition.function_locals.get(
                (node.name, node._location.lineno or 0), frozenset()
            )
        )
        try:
            return self.generic_visit(node)
        finally:
            self._host_locals = previous

    def visit_Name(self, node: ast.Name) -> ast.AST:
        from .type_info import ConfigFragmentType

        assert isinstance(node, ExtendedAST)
        if isinstance(node.ctx, ast.Load) and node._type_info is not None:
            origin = node._type_info.origin
            if (
                isinstance(origin, ArgumentOrigin)
                and origin.name in self.host_function.constexpr_args
            ):
                if not self.on_device and node._type_info.contains_type(
                    ConfigFragmentType
                ):
                    # Fragments, including container leaves, are not Python
                    # literals. Preserve the actual argument and custom equality.
                    name = origin.name
                    return expr_from_string(
                        f"{name}.value if isinstance({name}, hl.constexpr) else {name}"
                    )
                value = self.host_function.constexpr_args[origin.name]
                if not self.on_device:
                    return expr_from_string(
                        self.host_function.constexpr_literal_expr(value)
                    )
                return expr_from_string(
                    self.host_function.literal_expr(value)
                    if type(value) in (torch.dtype, torch.device)
                    else repr(value)
                )
            # A local can inherit the origin of the global selected during
            # tracing. Its assignment makes that selection again at launch.
            if origin.needs_rename() and (
                self.on_device or node.id not in self._host_locals
            ):
                # `x` => `_source_module.x`
                return expr_from_string(origin.host_str())
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        from .type_info import CallableType
        from .type_info import SequenceType
        from .type_info import TileIndexType

        func_node = node.func
        assert isinstance(func_node, ExtendedAST)

        assert isinstance(node, ExtendedAST)
        env = CompileEnvironment.current()
        if self.on_device:
            pass
        elif isinstance(type_info := node._type_info, TileIndexType):
            return expr_from_string(
                self.host_function.literal_expr(
                    self.device_function.resolved_block_size(type_info.block_id),
                    self.device_function.config,
                )
            )
        elif (
            isinstance(type_info, SequenceType)
            and not type_info.record_choices
            and type_info.element_types
            and all(isinstance(x, TileIndexType) for x in type_info.unpack())
        ):
            values = [
                value
                for value in type_info.unpack()
                if isinstance(value, TileIndexType)
            ]
            return expr_from_string(
                self.host_function.literal_expr(
                    [
                        self.device_function.resolved_block_size(x.block_id)
                        for x in values
                    ],
                    self.device_function.config,
                )
            )
        elif isinstance(fn_type_info := func_node._type_info, CallableType) and (
            is_api_func(api := fn_type_info.value)
        ):
            codegen_fn = api._codegen.lookup(
                env.codegen_name,
                backend_name=env.backend_name,
                what=f"codegen for API function {api.__qualname__}",
            )
            ast_args = []
            ast_kwargs = {}
            proxy_args = []
            proxy_kwargs = {}
            for arg in _flatten_starred_args(node.args):
                assert isinstance(arg, ExtendedAST)
                assert arg._type_info is not None
                ast_args.append(arg)
                proxy_args.append(arg._type_info.proxy())
            for kwarg in node.keywords:
                assert kwarg.arg is not None
                assert isinstance(kwarg.value, ExtendedAST)
                assert kwarg.value._type_info is not None
                ast_kwargs[kwarg.arg] = kwarg.value
                proxy_kwargs[kwarg.arg] = kwarg.value._type_info.proxy()
            ast_params = api._signature.bind(*ast_args, **ast_kwargs)
            proxy_params = api._signature.bind(*proxy_args, **proxy_kwargs)
            ast_params.apply_defaults()
            proxy_params.apply_defaults()
            # pyrefly: ignore [bad-return]
            return codegen_fn(
                CodegenState(
                    self,
                    None,
                    proxy_args=[*proxy_params.arguments.values()],
                    ast_args=[*ast_params.arguments.values()],
                )
            )
        call = self.generic_visit(node)
        if not self.on_device and isinstance(func_node, ast.Name):
            # Keep a user's call distinct from a generated builtin call even
            # in a branch type propagation skipped.
            setattr(call, HOST_SOURCE_CALL_ATTR, True)
        if not self.on_device and not any(kw.arg == "device" for kw in node.keywords):
            assert isinstance(call, ast.Call)
            self._supply_factory_device(func_node, call)
        return call

    def _factory_var(self, prefix: str) -> str:
        # These names are read in nested Python scopes as well as the wrapper.
        scopes = self.host_function.definition.function_locals.values()
        name = self.device_function.new_var(prefix)
        while any(name in scope for scope in scopes):
            name = self.device_function.new_var(prefix)
        return name

    def _supply_factory_device(self, original: ast.expr, call: ast.Call) -> None:
        """Default to the first tensor's device only for actual factories."""
        from .type_info import CallableType
        from .type_info import NestedFunctionType
        from .type_info import TensorType

        assert isinstance(original, ExtendedAST)
        info = original._type_info
        if info is None:
            return
        if (
            isinstance(info, NestedFunctionType)
            and isinstance(original, ast.Name)
            and info.func_node.name == original.id
        ):
            return
        factory = isinstance(info, CallableType) and any(
            info.value is constructor for constructor in _device_constructors()
        )
        # A local or a computed callee can select a different callable on
        # reuse, including a non-factory or a tensor method in either arm.
        receiver = original
        while isinstance(receiver, ast.Attribute):
            if isinstance(receiver.value, ExtendedAST) and isinstance(
                receiver.value._type_info, TensorType
            ):
                # A tensor method already has its receiver's device.
                break
            receiver = receiver.value
        dynamic = (
            isinstance(receiver, ast.Name)
            and receiver.id in self._host_locals
            or isinstance(receiver, (ast.IfExp, ast.Subscript, ast.Call))
        )
        if not (dynamic or factory):
            return
        name = self.host_function.first_tensor_param()
        if name is None:
            return
        wrapped = dynamic or any(kw.arg is None for kw in call.keywords)
        # Nested scopes can shadow even the first tensor parameter. Capture
        # it once at wrapper entry, shared by direct and indirect factories.
        if wrapped or any(
            isinstance(
                scope, (ast.FunctionDef, ast.ListComp, ast.DictComp, ast.GeneratorExp)
            )
            for scope in ExtendedAST.current()
        ):
            if self._factory_device_source is None:
                self._factory_device_source = self._factory_var("_helion_device_source")
                self.statements_stack[0].insert(
                    0, statement_from_string(f"{self._factory_device_source} = {name}")
                )
            name = self._factory_device_source
        if not wrapped:
            call.keywords.append(
                create(
                    ast.keyword, arg="device", value=expr_from_string(f"{name}.device")
                )
            )
            return

        # Evaluate each expression once. Expanded keyword arguments may
        # already supply a device. Positional-only parameters leave all
        # user keyword names available to the original callable.
        if self._factory_call is None:
            self._factory_call = self._factory_var("_helion_factory_call")
            self.ensure_module_statements("import torch.utils._device")
            self.statements_stack[0].insert(
                0,
                statement_from_string(
                    f"""def {self._factory_call}(fn, /, *args, **kwargs):
    if "device" not in kwargs:
        for op in torch.utils._device._device_constructors():
            if fn is op:
                kwargs["device"] = {name}.device
                break
    return fn(*args, **kwargs)
"""
                ),
            )
        call.args = [call.func, *call.args]
        call.func = ast.Name(id=self._factory_call, ctx=ast.Load())
        setattr(call, HOST_SOURCE_CALL_ATTR, True)

    def host_dead_code_elimination(
        self, dead_allocations: Collection[str] = ()
    ) -> None:
        """``dead_allocations``: host names of scratch tensors whose kernel
        parameter went (``drop_unused_scratch_arguments``); their unread
        ``torch.empty``-family allocations go too."""
        dce_vars: OrderedSet[str] = OrderedSet(dead_allocations)
        allow_compiler_shape_helpers = (
            self.device_function.config.cross_loop_pipeline != "barrier"
        )

        def pure(stmt: ast.Assign) -> bool:
            return definitely_does_not_have_side_effects(
                stmt.value, allow_compiler_shape_helpers=allow_compiler_shape_helpers
            )

        for stmt in self.host_statements:
            if (
                isinstance(stmt, ast.Assign)
                and pure(stmt)
                and all(isinstance(name, ast.Name) for name in stmt.targets)
            ):
                for name in stmt.targets:
                    assert isinstance(name, ast.Name)
                    dce_vars.add(name.id)

        def removable(stmt: ast.Assign) -> bool:
            # A host variable is a user's: beside its pure assignment it may
            # have others with effects (``flag = 0`` and ``flag = x.add_(1)``,
            # flag never read), which must run.  A dead scratch tensor's
            # allocation goes too: its one binding (``kernel_local_scratch``),
            # a factory call that runs no user code.
            (target,) = stmt.targets
            assert isinstance(target, ast.Name)
            return pure(stmt) or (
                target.id in dead_allocations and is_allocation_call(stmt.value)
            )

        dead_assignment_elimination(
            self.host_statements, list(dce_vars), removable=removable
        )
        dead_expression_elimination(self.host_statements)


class TensorReference(NamedTuple):
    node: ast.AST
    name: str
    type_info: TensorType

    @property
    def is_host(self) -> bool:
        return self.type_info.origin.is_host()


def emit_main_def() -> ast.stmt:
    return statement_from_string("""
if __name__ == "__main__":
    call()
    """)


def _maybe_emit_compact_worklist_builder(codegen: GenerateAST) -> None:
    """Emit the module-level worklist builder for a compact-worklist kernel.

    The jnp ``_build_worklist`` runs as XLA ops before the launch; a plan with
    static inner loops instead gets ``_fill_worklist``, which the launcher runs
    inside the kernel on SMEM refs.
    """
    env = CompileEnvironment.current()
    plan = env.compact_worklist_plan
    if plan is None:
        return
    from .pallas.compact_worklist import render_build_worklist
    from .pallas.compact_worklist import render_fill_worklist

    if plan.static_inner_loops:
        source, offset_params = render_fill_worklist(
            plan,
            block=env.compact_worklist_block,
            sublane=env.compact_worklist_sublane,
        )
    else:
        source, offset_params = render_build_worklist(
            plan,
            block_expr=str(env.compact_worklist_block),
            upper_expr=str(env.compact_worklist_upper),
        )
    env.compact_worklist_offset_params = offset_params
    codegen.module_statements.append(statement_from_string(source))


# Cleared while one export's source is generated: a module that whoever
# loads it calls, with inputs of any dtype.  Whole-kernel generators that
# call ``generate_ast`` again run inside the same scope.  (A binding that an
# AOT cache holds to its export says so for good:
# ``CompileEnvironment.input_dtypes_enforced``.)
_HOST_NAMES_BOUND_DTYPES: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_HOST_NAMES_BOUND_DTYPES", default=True
)


@contextlib.contextmanager
def host_expressions_as_written() -> Iterator[None]:
    """Generate host code that computes what a binding fixes instead of
    naming it (``_name_promoted_dtypes``).

    For source that leaves the binding: a dependency-free export
    (``OutputCodeOptions(allow_helion_deps=False)``) or a ``jax_fn`` module
    is called by whoever loads it.  A binding's own module, and the source
    ``to_code`` returns for it, are reached through its dispatch, which
    checks the dtype of every tensor argument; the callable
    ``compile_config`` returns is for the binding's input types only
    (docs/deployment_autotuning.md).
    """
    token = _HOST_NAMES_BOUND_DTYPES.set(False)
    try:
        yield
    finally:
        _HOST_NAMES_BOUND_DTYPES.reset(token)


def _reads_no_call(node: ast.expr) -> bool:
    """Whether ``node`` is a name or a chain of attributes of one
    (``x.dtype``, ``torch.promote_types``): an expression that runs
    nothing."""
    while isinstance(node, ast.Attribute):
        node = node.value
    return isinstance(node, ast.Name)


def _bound_dtype(node: ast.expr) -> torch.dtype | None:
    """The dtype ``node`` reads where it reads one that the binding fixes,
    and runs nothing: the ``.dtype`` of a tensor the kernel was called with
    (an argument, or a tensor in an argument's field), which every
    specialization key holds and the prepared guard checks.  None for
    anything else: a local name or a global need not hold a value that the
    binding keys."""
    from .type_info import TensorType

    if (
        isinstance(node, ast.Attribute)
        and node.attr == "dtype"
        and _reads_no_call(node)
        and isinstance(value := node.value, ExtendedAST)
        and isinstance(value_type := value._type_info, TensorType)
        and value_type.origin.is_argument()
    ):
        return value_type.fake_value.dtype
    return None


def _name_promoted_dtypes(node: ast.AST, host: HostFunction) -> ast.AST:
    """``node`` with every host call of ``torch.promote_types`` on the
    binding's dtypes replaced by the dtype it returns for them, behind a
    check that no torch function mode is active:
    ``torch.float32 if not torch._C._is_torch_function_mode_enabled() else
    torch.promote_types(x.dtype, y.dtype)``.

    A binding's dtypes are fixed (every specialization key holds them), and
    host code runs before every launch: the call costs about 0.3 us alone
    and several times that between the other statements of a launch.  Only
    a call that is spelled without a call (``torch.promote_types``, not
    ``pick()(...)``) on dtypes the binding fixes is replaced
    (``_bound_dtype``: ``x.dtype`` of an argument tensor): any
    other call stays, with whatever its callee and operands do and
    whatever they read at the time of the call.

    A torch function mode sees the call and may answer it (PyTorch hands
    ``torch.promote_types`` to the active modes), and no key of the binding
    holds the modes of a call.  So the call stays for a launch under one
    (the check is the one PyTorch itself makes before it asks the modes),
    and the dtype that is named is the function's own answer for the bound
    dtypes, taken here with the modes off: where the trace ran under a mode
    that answered otherwise (or answered for a pair that the function
    refuses), the two differ and the statement stays as written.

    Nodes without such a call are returned as they are; the others are
    rebuilt, so a node the generated code shares with the kernel's source is
    not changed.
    """
    from .type_info import CallableType
    from .type_info import LiteralType

    if (
        isinstance(node, ast.Call)
        and isinstance(node, ExtendedAST)
        and isinstance(type_info := node._type_info, LiteralType)
        and type(type_info.value) is torch.dtype
        and isinstance(func := node.func, ExtendedAST)
        and isinstance(func._type_info, CallableType)
        and func._type_info.value is torch.promote_types
        and _reads_no_call(node.func)
        and not node.keywords
        and len(node.args) == 2
        and (lhs := _bound_dtype(node.args[0])) is not None
        and (rhs := _bound_dtype(node.args[1])) is not None
    ):
        try:
            with torch._C.DisableTorchFunction():
                promoted: torch.dtype | None = torch.promote_types(lhs, rhs)
        except RuntimeError:
            # A pair the function itself refuses (FP8 beside another type):
            # only a mode can have answered the trace.
            promoted = None
        if promoted is type_info.value:
            return expr_from_string(
                f"({host.literal_expr(promoted)} "
                "if not torch._C._is_torch_function_mode_enabled() else {call})",
                call=node,
            )
    changed = False
    fields: dict[str, object] = {}
    for field, old in ast.iter_fields(node):
        new: object = old
        if isinstance(old, list):
            new = [
                _name_promoted_dtypes(item, host) if isinstance(item, ast.AST) else item
                for item in old
            ]
            changed |= any(a is not b for a, b in zip(new, old, strict=True))
        elif isinstance(old, ast.AST):
            new = _name_promoted_dtypes(old, host)
            changed |= new is not old
        fields[field] = new
    if not changed:
        return node
    rebuilt = (
        cast("ast.AST", node.new(fields))
        if isinstance(node, ExtendedAST)
        else ast.copy_location(type(node)(**fields), node)
    )
    if getattr(node, HOST_SOURCE_CALL_ATTR, False):
        # A call of the program's own keeps its mark, else a name of a
        # builtin that the host function binds would be read as the builtin
        # (``output_header.protect_kernel_names``).
        setattr(rebuilt, HOST_SOURCE_CALL_ATTR, True)
    return rebuilt


def generate_ast(
    func: HostFunction,
    config: Config,
    emit_repro_caller: bool,
    *,
    store_transform: Callable[..., ast.AST] | None = None,
    load_transform: Callable[..., ast.AST] | None = None,
    extra_params: list[str] | None = None,
    _codegen_graphs: list[GraphInfo] | None = None,
    _memory_counters: dict[str, int] | None = None,
    _host_prefix: list[ast.AST] | None = None,
    _bounded_cache_request: BoundedCacheRequest | None = None,
) -> ast.Module:
    """Generate the kernel module for ``config``.

    A backend may ask for the kernel to be generated again after a decision
    made before the tile body existed is revisited once it does: its
    ``retry_policy`` names the regeneration signals and repairs the config for
    the next pass (``CuteRegeneration`` documents the CuTe ones).  An abandoned
    pass leaves nothing behind but its host prefix, which is dropped here;
    per-pass state of the memory transforms lives on the pass's
    ``GenerateAST`` (``prologue_first_indexing``), so a retry starts it afresh.
    The policy may also start all of this over, from the first config
    (``RetryPolicy.run``).
    """
    from .device_ir import refuse_replaced_power_scalars

    prefix_length = len(_host_prefix) if _host_prefix is not None else 0
    backend = CompileEnvironment.current().backend
    policy = backend.retry_policy()

    def generate() -> ast.Module:
        attempt = config
        with policy.scope():
            while True:
                try:
                    module = _generate_ast(
                        func,
                        attempt,
                        emit_repro_caller,
                        store_transform=store_transform,
                        load_transform=load_transform,
                        extra_params=extra_params,
                        _codegen_graphs=_codegen_graphs,
                        _memory_counters=_memory_counters,
                        _host_prefix=_host_prefix,
                        _bounded_cache_request=_bounded_cache_request,
                    )
                    # Every replacement that code generation makes has been
                    # made: a power's scalar that one replaced is judged here.
                    with func:
                        refuse_replaced_power_scalars(func.device_ir)
                    CompileEnvironment.current().report_descriptor_refusals()
                    protect_kernel_names(module, func.name)
                    return module
                except policy.signals as signal:
                    # ``NO_RETRY`` has no signals: ``except ()`` catches nothing
                    # and every error propagates from the single pass above.
                    if _host_prefix is not None:
                        del _host_prefix[prefix_length:]
                    repaired = policy.repair(
                        signal, attempt, caller_graphs=_codegen_graphs is not None
                    )
                    if repaired is None:
                        raise
                    attempt = repaired

    # A stage's graphs, host prefix and memory counters are its caller's, whose own
    # generation the policy starts over.
    return generate() if _codegen_graphs is not None else policy.run(generate, func)


def _unloaded_host_tensor_record(
    codegen: GenerateAST, statements: list[ast.stmt]
) -> list[ast.stmt]:
    """The record of the placeholders of unloaded host tensors that the
    module's device ``statements`` hold (a lowering may have replaced one: a
    rank-0 index entry is loaded), for the launchers' error
    (``host_tensor_placeholders.raise_unloaded_host_tensor``). A placeholder
    stands as a name in Python code, and in the text of device code that a
    backend writes into a string (``Backend.device_code_in_strings``)."""
    in_strings = codegen.backend.device_code_in_strings
    names: set[str] = set()
    texts: list[str] = []
    for statement in statements:
        for node in ast.walk(statement):
            if isinstance(node, ast.Name):
                names.add(node.id)
            elif (
                in_strings
                and isinstance(node, ast.Constant)
                and isinstance(node.value, str)
            ):
                texts.append(node.value)
    record = {
        name: entry
        for name, entry in codegen.unloaded_host_tensors.items()
        if name in names or any(re.search(rf"\b{name}\b", text) for text in texts)
    }
    if not record:
        return []
    return [host_tensor_placeholders.record_statement(record)]


def _generate_ast(
    func: HostFunction,
    config: Config,
    emit_repro_caller: bool,
    *,
    store_transform: Callable[..., ast.AST] | None = None,
    load_transform: Callable[..., ast.AST] | None = None,
    extra_params: list[str] | None = None,
    _codegen_graphs: list[GraphInfo] | None = None,
    _memory_counters: dict[str, int] | None = None,
    _host_prefix: list[ast.AST] | None = None,
    _bounded_cache_request: BoundedCacheRequest | None = None,
) -> ast.Module:
    with func:
        env = CompileEnvironment.current()
        if _codegen_graphs is None:
            env.backend.validate_codegen_config(env, func.device_ir, config)
        # The backend's whole-kernel generators, first match wins; one that
        # applies but cannot honor this call's transforms declines (raising or
        # rewriting ``config``) and the next is tried.
        transforms = KernelTransforms(
            store_transform=store_transform,
            load_transform=load_transform,
            extra_params=extra_params,
            codegen_graphs=_codegen_graphs,
            memory_counters=_memory_counters,
            host_prefix=_host_prefix,
            bounded_cache_request=_bounded_cache_request,
        )
        for generator in env.backend.kernel_generators():
            if not generator.applies(func, config, transforms):
                continue
            if not generator.transform_policy.honors(config, transforms):
                config = generator.transform_policy.decline(config)
                continue
            return generator.generate(func, config, emit_repro_caller, transforms)
        if len(func.device_ir.phases) > 1:
            pid_type = str(config.pid_type)
            # A backend that launches the phases in order itself keeps the pid
            # type it does that under (``Backend.barrier_allows_pid_type``).
            if not pid_type.startswith(
                "persistent"
            ) and not env.backend.barrier_allows_pid_type(pid_type):
                raise exc.BarrierRequiresPersistent(config.pid_type)
        codegen = GenerateAST(
            func,
            config,
            store_transform=store_transform,
            load_transform=load_transform,
            extra_params=extra_params,
            codegen_graphs=_codegen_graphs,
        )
        if _memory_counters is not None:
            for name, value in _memory_counters.items():
                setattr(codegen.device_function, name, value)
        with codegen.device_function:
            CompileEnvironment.current().backend.pre_codegen(
                graphs=codegen.codegen_graphs,
                config=config,
                tile_strategy=codegen.device_function.tile_strategy,
            )

            # Emit the worklist builder + record its offset params BEFORE the host
            # body is visited (the launcher call -- which reads the offset params
            # via build_launcher_args -- is generated during that visit).
            _maybe_emit_compact_worklist_builder(codegen)

            prefix_recorded = False
            for stmt in func.body:
                if (
                    _host_prefix is not None
                    and not prefix_recorded
                    and isinstance(stmt, ExtendedAST)
                    and stmt._loop_type is LoopType.GRID
                ):
                    _host_prefix.extend(codegen.host_statements)
                    prefix_recorded = True
                try:
                    codegen.add_statement(codegen.visit(stmt))
                except exc.BackendUnsupported as error:
                    # A lane-loop pass after the root dispatch can refuse a
                    # root the fragment owner declined for capacity.
                    failure = env.backend.explain_root_failure(codegen, error)
                    if failure is error:
                        # ``raise error from error`` would make the exception
                        # its own cause and recurse while being printed.
                        raise
                    raise failure from error
            env.backend.after_device_codegen(codegen, func, config)
            if (
                env.settings.megakernel_timeline is not None
                and codegen.device_function.timeline is None
                and env.config_spec.offers_megakernel
            ):
                # Kernels no config compiles as a megakernel record nothing.
                pipeline = config.config.get("cross_loop_pipeline", "barrier")
                log_once(
                    f"megakernel_timeline is set, but {func.name} compiles no "
                    f"megakernel with this config (cross_loop_pipeline={pipeline!r}): "
                    "nothing is recorded",
                    logging.getLogger("helion.runtime.timeline"),
                    logging.WARNING,
                )
            try:
                if _bounded_cache_request is None:
                    kernel_def = codegen.device_function.codegen_function_def()
                else:
                    kernel_def = codegen.device_function.codegen_function_def(
                        bounded_cache_request=_bounded_cache_request
                    )
            except exc.BackendUnsupported as error:
                # The backend may know a prior owner declined this root for a
                # config-level reason (``Backend.explain_root_failure``).
                failure = env.backend.explain_root_failure(codegen, error)
                if failure is error:
                    raise
                raise failure from error
            codegen.host_dead_code_elimination(
                drop_unused_scratch_arguments(
                    func, codegen.device_function, kernel_def, codegen.host_statements
                )
            )

            # Retarget output-only tensor allocations to ``device='meta'`` so
            # the factory call produces a zero-storage metadata-only tensor
            # instead of allocating real HBM. The launcher reassigns the
            # variable to the real result tensor.
            output_only_names = CompileEnvironment.current().backend.output_only_names()
            if output_only_names:
                oo_set = set(output_only_names)
                # ``static_shapes=True``: cache the output-only meta placeholder
                # ``torch.empty(..., device='meta')`` on the inner device
                # function when the backend proves its metadata fixed.
                # Dynamic or unproved metadata keeps the per-call allocation.
                cache_static_shapes = (
                    CompileEnvironment.current().settings.static_shapes
                )
                cacheable_names = set(env.backend.cacheable_output_only_names())
                inner_fn_name = codegen.device_function.name
                cached_meta_index = 0
                new_host_statements: list[ast.AST] = []
                for stmt in codegen.host_statements:
                    if not (
                        isinstance(stmt, ast.Assign)
                        and len(stmt.targets) == 1
                        and isinstance(stmt.targets[0], ast.Name)
                        and stmt.targets[0].id in oo_set
                        and not getattr(stmt, "_is_kernel_call", False)
                        and isinstance(stmt.value, ast.Call)
                    ):
                        new_host_statements.append(stmt)
                        continue
                    call = stmt.value
                    call.keywords = [
                        kw for kw in call.keywords if kw.arg != "device"
                    ] + [ast.keyword(arg="device", value=ast.Constant(value="meta"))]
                    if (
                        not cache_static_shapes
                        or stmt.targets[0].id not in cacheable_names
                    ):
                        new_host_statements.append(stmt)
                        continue
                    # Read the cache slot (``getattr`` -> ``None`` on the first
                    # call) and populate it inline on the miss.  Kept inline (no
                    # helper/lambda) so the warm path stays a plain attr read.
                    varname = stmt.targets[0].id
                    cache_attr = f"_helion_output_meta_cache_{cached_meta_index}"
                    cached_meta_index += 1
                    get_stmt = statement_from_string(
                        f"{varname} = getattr({inner_fn_name}, '{cache_attr}', None)"
                    )
                    if_stmt = statement_from_string(
                        f"if {varname} is None:\n"
                        f"    {varname} = {inner_fn_name}.{cache_attr} = "
                        f"{{__orig_call__}}\n",
                        __orig_call__=call,
                    )
                    new_host_statements.extend([get_stmt, if_stmt])
                if cache_static_shapes:
                    codegen.host_statements = new_host_statements

            # Inject RNG seed buffer creation if needed
            rng_statements = (
                codegen.get_rng_seed_buffer_statements()
                if codegen.device_function.has_rng_ops()
                else []
            )
            final_host_statements: list[ast.AST] = [
                *rng_statements,
                *codegen.host_statements,
            ]
            post_kernel_metadata_statements: list[ast.AST] = []
            # Assert sourceless prologue params were actually removed by DCE
            if codegen.device_function.sourceless_prologue_params:
                remaining = codegen.device_function.sourceless_prologue_params & {
                    arg.name for arg in codegen.device_function.arguments
                }
                assert not remaining, (
                    f"sourceless prologue params not removed by DCE: {remaining}"
                )

            final_host_statements, fill_kernels = env.backend.finalize_host_statements(
                codegen, func, final_host_statements
            )
            post_kernel_metadata_statements.extend(fill_kernels)
            if env.input_dtypes_enforced and _HOST_NAMES_BOUND_DTYPES.get():
                # Last: the backend's host passes find a statement by its
                # source.
                final_host_statements = [
                    _name_promoted_dtypes(statement, func)
                    for statement in final_host_statements
                ]

            host_def = func.codegen_function_def(
                final_host_statements,
                extra_params=codegen._extra_params,
                removed_args=codegen.device_function.sourceless_prologue_params,
            )

            call_def = []
            main_def = []
            if emit_repro_caller:
                call_def = [func.codegen_call_function()]
                main_def = [emit_main_def()]

            # Lowering a helper can request module-level code of its own.
            helper_functions = codegen.device_function.codegen_helper_functions()
            module_body: list[ast.stmt] = []
            for stmt in (
                *func.codegen_imports(),
                *codegen.module_statements,
                *helper_functions,
                *kernel_def,
                *post_kernel_metadata_statements,
            ):
                assert isinstance(stmt, ast.stmt)
                module_body.append(stmt)
            if codegen.unloaded_host_tensors:
                # Ahead of the host function, which a repro caller calls; the
                # host function itself holds the tensors.
                module_body.extend(_unloaded_host_tensor_record(codegen, module_body))
            host_attributes = env.backend.host_attribute_statements(func, host_def)
            for stmt in (host_def, *host_attributes, *call_def, *main_def):
                assert isinstance(stmt, ast.stmt)
                module_body.append(stmt)
            result = ast.Module(module_body, [])
            codegen.device_function.finish_module_helper_names(result)
            existing_imports = {
                ast.unparse(stmt)
                for stmt in result.body
                if isinstance(stmt, (ast.Import, ast.ImportFrom))
            }
            missing_imports = [
                line
                for line in get_needed_import_lines(result)
                if line not in existing_imports
            ]
            insert_at = 0
            while insert_at < len(result.body):
                stmt = result.body[insert_at]
                if not isinstance(stmt, ast.ImportFrom) or stmt.module != "__future__":
                    break
                insert_at += 1
            result.body[insert_at:insert_at] = [
                statement_from_string(line) for line in missing_imports
            ]
            if _memory_counters is not None:
                for name in _memory_counters:
                    _memory_counters[name] = getattr(codegen.device_function, name)
            # break circular reference for better GC
            del codegen.device_function.codegen
            return result
