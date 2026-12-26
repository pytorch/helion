"""Resident feature carries for rectangular serial-loop reductions.

A kernel that reduces its rows over their features and accumulates partials of
each feature over the rows (the backward of LayerNorm or RMSNorm) comes as a
lane loop over a thread's features around the serial loop over the rows, each
row's sums as lane reductions::

    for lane in range(16):
        column = ...
        carry = 0
        for row in range(rows):
            g, xh = grad[row, column], x_hat[row, column]
            carry = carry + g * xh
            dot = _helion_lane_reduce(g * xh, "sum", ...)
            out[row, column] = g - xh * dot
        partial[column] = carry

This pass puts the row loop outside.  Register fragments hold the carries and
what the sweeps of a row over its features hand on to each other, and each
sum separates two sweeps (``_Sweep``)::

    for row_group in range(0, rows, 1):
        for lane in range(16):
            g, xh = grad[row, column], x_hat[row, column]
            state[lane] = state[lane] + g * xh
            value[lane], value_1[lane] = g, xh
            partial_sum = partial_sum + g * xh
        sums = _cute_resident_sums(partial_sum, threads)
        for lane in range(16):
            out[row, column] = value[lane] - value_1[lane] * sums[0]

Sixteen-byte packets carry a thread's loads and stores (``_feature_loop``).
The pipelined schedule copies the features of the row groups ahead into shared
memory while a group runs (``_stage_group``), and loads the rows' own values
ahead into registers (``_RowValues``).  ``_plan`` proves the rewrite, whose
conditions each name what would be wrong without them.
"""

from __future__ import annotations

import ast
import dataclasses
import itertools
import math
import operator
from typing import TYPE_CHECKING
from typing import cast

import sympy
import torch

from ... import exc
from ..ast_extension import statement_from_string
from ..ast_read_writes import ReadWrites
from ..ast_read_writes import ast_rename
from ..compile_environment import CompileEnvironment
from ..device_function import TensorArg
from ..device_function import TensorSizeArg
from ._ast_pass_utils import assigned_name
from ._ast_pass_utils import call_path_str
from .affine_vector_io import _PYTHON_MOD
from .affine_vector_io import _i32_offset
from .interchanged_store_dce import _known_statements
from .interchanged_store_dce import _known_subscript
from .interchanged_store_dce import _live_in
from .interchanged_store_dce import _single_store
from .lane_loops.markers import HELION_FINALIZED
from .lane_loops.markers import _ascending_lane_loop_form
from .lane_loops.markers import _is_lane_reduce_marker_assign
from .lane_loops.markers import _LaneReduceMarker
from .persistent_branch_vec import _binding_write_roots
from .persistent_branch_vec import _freeze_definition
from .persistent_branch_vec import _memory_load_calls
from .persistent_branch_vec import _plain_scalar_load_pointer
from .persistent_branch_vec import _plain_scalar_store_pointer
from .persistent_branch_vec import _pointer_integer_affine_form
from .persistent_branch_vec import _scalar_pointer_calls_are_known
from .resident_windows import FeatureWindow
from .resident_windows import feature_window
from .scalar_integer import _integer_expression
from .scalar_integer import integer_address_parameter_kinds
from .scalar_recipe import build_recipe
from .tile_bounds import clipped_tile_width
from .tile_bounds import minimum_terms
from .unpadded_rows import resident_row_layout

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Mapping

    from ...runtime.config import Config
    from ..device_function import DeviceFunction


@dataclasses.dataclass(frozen=True)
class ResidentReductionLayout:
    block_id: int
    feature_extent: int
    threads: int
    lane_extent: int
    vector_width: int
    index_name: str


def supports_resident_threads(fn: DeviceFunction, block_id: int) -> bool:
    """Admit whole-CTA sums only for an unbranched serial row-loop tree."""
    from ..device_ir import ForLoopGraphInfo
    from ..device_ir import RootGraphInfo
    from ..reduction_strategy import ReductionStrategy

    env = CompileEnvironment.current()
    if (
        fn.config.config.get("cute_reduction_schedule", "scalar") == "scalar"
        or block_id not in env.config_spec.cute_resident_reduction_blocks
        or fn.config.config.get("cute_cluster_n", 1) != 1
    ):
        return False
    if any(
        not isinstance(info, (RootGraphInfo, ForLoopGraphInfo))
        for info in fn.codegen.codegen_graphs
    ):
        return False
    for strategy in fn.tile_strategy.strategies:
        if isinstance(strategy, ReductionStrategy):
            if strategy._reduction_thread_count() > 1:
                return False
        elif any(size > 1 for size in strategy.thread_block_sizes()):
            return False
    return True


def proven_resident_tensor_strides(fn: DeviceFunction) -> dict[tuple[str, int], int]:
    """Combine guarded input strides with static fresh-allocation strides."""
    env = CompileEnvironment.current()
    result = fn.proven_tensor_stride_values()
    constants = _guarded_metadata_constants(fn)
    input_storages = {id(tensor.untyped_storage()) for tensor in env.input_sources}
    for argument in fn.arguments:
        if not isinstance(argument, TensorArg):
            continue
        tensor = argument.fake_value
        if id(tensor.untyped_storage()) in input_storages:
            continue
        for dimension, stride in enumerate(tensor.stride()):
            value = _resolved_integer(stride, constants)
            if value is not None:
                result[argument.name, dimension] = value
    return result


def proven_resident_tensor_extents(fn: DeviceFunction) -> dict[str, int]:
    """The elements from a tensor's first to its last, where its sizes and
    strides are known: an offset below them is in bounds.  An empty tensor has
    none, whatever its strides say: ``(2, 0, 16)`` has ``(16, 16, 1)``."""
    constants = _guarded_metadata_constants(fn)
    result = {}
    for argument in fn.arguments:
        if not isinstance(argument, TensorArg):
            continue
        tensor = argument.fake_value
        dims = [
            (_resolved_integer(size, constants), _resolved_integer(stride, constants))
            for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
        ]
        if any(size == 0 for size, _stride in dims):
            result[argument.name] = 0
        elif all(size is not None and stride is not None for size, stride in dims):
            result[argument.name] = 1 + sum(
                (cast("int", size) - 1) * cast("int", stride) for size, stride in dims
            )
    return result


def _guarded_metadata_constants(fn: DeviceFunction) -> dict[sympy.Expr, sympy.Integer]:
    """The value of each symbolic input size and stride.

    The ``input_tensor_metadata`` fact keys the bound kernel on exact input
    sizes and strides, so the traced hint is the value every call it serves
    has (``CompileEnvironment.keyed_hint``).
    """
    env = CompileEnvironment.current()
    if not env.exact_input_metadata_holds():
        return {}
    values: dict[sympy.Expr, sympy.Integer] = {}
    for argument in fn.arguments:
        if not isinstance(argument, TensorArg):
            continue
        fake = argument.fake_value
        if env.tensor_input_source(fake) is None:
            continue
        for symbolic in (*fake.shape, *fake.stride()):
            if not isinstance(symbolic, torch.SymInt):
                continue
            value = env.keyed_hint(symbolic)
            if value is not None:
                expression = env.shape_env.replace(symbolic._sympy_())
                values[expression] = sympy.Integer(value)
    return values


def _resolved_integer(
    value: int | torch.SymInt, constants: Mapping[sympy.Expr, sympy.Integer]
) -> int | None:
    if isinstance(value, int):
        return value
    env = CompileEnvironment.current()
    expression = env.specialize_expr(
        env.shape_env.replace(value._sympy_()).xreplace(constants)
    )
    return int(expression) if isinstance(expression, sympy.Integer) else None


def proven_resident_tensor_alignments(fn: DeviceFunction) -> dict[str, int]:
    from .memory_ops import tensor_has_specialized_base_alignment

    env = CompileEnvironment.current()
    constants = _guarded_metadata_constants(fn)
    input_storages = {id(tensor.untyped_storage()) for tensor in env.input_sources}
    result = {}
    for argument in fn.arguments:
        if not isinstance(argument, TensorArg):
            continue
        tensor = argument.fake_value
        if id(tensor.untyped_storage()) not in input_storages:
            offset = _resolved_integer(tensor.storage_offset(), constants)
            if offset is not None:
                result[argument.name] = math.gcd(16, offset * tensor.element_size())
            continue
        for alignment in (16, 8, 4, 2):
            if tensor_has_specialized_base_alignment(env, tensor, alignment):
                result[argument.name] = alignment
                break
    return result


@dataclasses.dataclass(frozen=True)
class ResidentPassContext:
    """Facts about one device function that both resident passes read.

    Built once per device function by ``for_device_function`` (including the
    constexpr block sizes); the reduction pass adds the stride / alignment
    proofs through ``with_reduction_facts`` so the sequence-only path never
    computes them.
    """

    tensor_dtypes: Mapping[str, str]
    rename_groups: dict[str, str]
    disjoint_pairs: set[frozenset[str]]
    uniform_names: set[str]
    new_var: Callable[[str], str]
    tensor_strides: Mapping[tuple[str, int], int] = dataclasses.field(
        default_factory=dict
    )
    tensor_alignments: Mapping[str, int] = dataclasses.field(default_factory=dict)
    tensor_extents: Mapping[str, int] = dataclasses.field(default_factory=dict)
    constexpr_values: Mapping[str, int] = dataclasses.field(default_factory=dict)
    tensor_size_names: frozenset[str] = frozenset()
    integer_parameters: frozenset[str] = frozenset()

    @classmethod
    def for_device_function(
        cls,
        fn: DeviceFunction,
        *,
        extra_params: Iterable[str],
        disjoint_pairs: set[frozenset[str]],
    ) -> ResidentPassContext:
        """The kernel arguments and ``extra_params`` are uniform across the CTA;
        ``disjoint_pairs`` is ``fn.proven_disjoint_tensor_pairs()``, computed
        once by the caller and shared with the lane passes."""
        env = CompileEnvironment.current()
        return cls(
            tensor_dtypes={
                argument.name: env.backend.dtype_str(argument.fake_value.dtype)
                for argument in fn.arguments
                if isinstance(argument, TensorArg)
            },
            rename_groups={
                name: aliases[0] for name, aliases in fn._variable_renames.items()
            },
            disjoint_pairs=disjoint_pairs,
            uniform_names={argument.name for argument in fn.arguments}
            | set(extra_params),
            new_var=fn.new_var,
            constexpr_values={
                name: size
                for block_ids, name in fn.block_size_var_cache.items()
                if len(block_ids) == 1
                and isinstance(size := fn.resolved_block_size(block_ids[0]), int)
            },
            tensor_size_names=frozenset(
                arg.name for arg in fn.arguments if isinstance(arg, TensorSizeArg)
            ),
        )

    def with_reduction_facts(self, fn: DeviceFunction) -> ResidentPassContext:
        _, integers = integer_address_parameter_kinds(
            fn, fn.arguments, self.constexpr_values
        )
        return dataclasses.replace(
            self,
            integer_parameters=integers,
            tensor_strides=proven_resident_tensor_strides(fn),
            tensor_alignments=proven_resident_tensor_alignments(fn),
            tensor_extents=proven_resident_tensor_extents(fn),
        )


@dataclasses.dataclass(frozen=True)
class ResidentReductionOptions:
    """The ``cute_reduction_*`` knobs of one config, read once.

    ``shared_memory_budget`` is supplied by the caller (only a pipelined
    schedule prices shared memory, and the budget is a patched test seam), and
    so is ``reload_blocks``: the reduction blocks whose
    ``cute_reduction_reloads`` entry is ``"gmem"``, a per-block knob that the
    config spec resolves. ``stage_once_blocks`` are those whose entry is
    ``"gmem"`` or ``"auto"``: a pipelined schedule keeps the features that
    every row reads (LayerNorm's weight) in its stage, not in registers.
    """

    group_rows: int = 1
    pipelined: bool = False
    pipeline_depth: int = 2
    row_values: str = "stage"
    repeated_loads: str = "row"
    row_schedule: str = "batched"
    pack_output: bool = False
    local_tree: bool = False
    shared_memory_budget: int = 0
    reload_blocks: frozenset[int] = frozenset()
    stage_once_blocks: frozenset[int] = frozenset()

    @classmethod
    def from_config(cls, config: Config) -> ResidentReductionOptions:
        knobs = config.config
        return cls(
            group_rows=cast("int", knobs.get("cute_reduction_group_rows", 1)),
            pipelined=knobs.get("cute_reduction_schedule") == "pipelined",
            pipeline_depth=config.cute_reduction_pipeline_depth,
            row_values=cast("str", knobs.get("cute_reduction_row_values", "stage")),
            repeated_loads=cast(
                "str", knobs.get("cute_reduction_repeated_loads", "row")
            ),
            row_schedule=cast(
                "str", knobs.get("cute_reduction_row_schedule", "batched")
            ),
            pack_output=cast("bool", knobs.get("cute_reduction_pack_output", False)),
            local_tree=cast("bool", knobs.get("cute_reduction_local_tree", False)),
        )


def feature_index_expression(layout: ResidentReductionLayout, lane: str) -> str:
    """Give each thread V contiguous features in each T*V-wide chunk."""
    tid = "cutlass.Int32(cute.arch.thread_idx()[0])"
    if layout.vector_width == 1:
        return f"{tid} + cutlass.Int32({lane}) * {layout.threads}"
    width = layout.vector_width
    return (
        f"({tid} + cutlass.Int32({lane} // {width}) * {layout.threads})"
        f" * {width} + cutlass.Int32({lane} % {width})"
    )


def _clone(statement: ast.AST) -> ast.stmt:
    return statement_from_string(ast.unparse(statement))


def _reads(node: ast.AST) -> set[str]:
    return set(ReadWrites.from_ast(node).reads)


def _assignment(statement: ast.AST) -> str | None:
    return assigned_name(statement)


_INTEGER_OPERATORS: dict[type[ast.operator | ast.unaryop], Callable[..., int]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Invert: operator.invert,
}


def _python_int(expression: ast.expr) -> int | None:
    """The value of arithmetic on integer literals, which Python computes."""

    def operation(op: ast.AST) -> Callable[..., int] | None:
        # (by class: the nodes of a device function can be of their own types)
        return next(
            (run for kind, run in _INTEGER_OPERATORS.items() if isinstance(op, kind)),
            None,
        )

    match expression:
        case ast.Constant(value=value) if type(value) is int:
            return value
        case ast.UnaryOp(op=op, operand=operand):
            value, run = _python_int(operand), operation(op)
            return None if value is None or run is None else run(value)
        case ast.Call(func=ast.Name(id="abs"), args=[operand], keywords=[]):
            value = _python_int(operand)
            return None if value is None else abs(value)
        case ast.BinOp(left=left, op=op, right=right):
            one, other, run = _python_int(left), _python_int(right), operation(op)
            if one is None or other is None or run is None:
                return None
            if isinstance(op, (ast.FloorDiv, ast.Mod)) and other == 0:
                return None
            if isinstance(op, (ast.Pow, ast.LShift, ast.RShift)) and other < 0:
                return None
            # (not numbers too long to write)
            bits = one.bit_length()
            if isinstance(op, ast.Pow) and bits * other > 4096:
                return None
            if isinstance(op, ast.LShift) and bits + other > 4096:
                return None
            return run(one, other)
    return None


# The types (_dtype()) of index setup, which a sweep can compute again.
_SETUP_TYPES = {
    "int",
    "long",
    "bool",
    "cutlass.Int32",
    "cutlass.Int64",
    "cutlass.Boolean",
}


def _dtype(
    expression: ast.expr,
    names: Mapping[str, str],
    tensor_dtypes: Mapping[str, str],
) -> str | None:
    """The type of a value: a cutlass type, or for what Python computes "int",
    "float", "bool", or "long", an integer that the DSL holds in an Int64."""
    if (value := _python_int(expression)) is not None:
        return "int" if -(2**31) <= value < 2**31 else "long"
    if isinstance(expression, ast.Constant):
        if type(expression.value) is bool:
            return "bool"
        if type(expression.value) is float:
            return "float"
        return None
    if isinstance(expression, ast.Name):
        return names.get(expression.id)
    if isinstance(expression, (ast.Compare, ast.BoolOp)):
        return "cutlass.Boolean"
    if isinstance(expression, ast.UnaryOp):
        if isinstance(expression.op, ast.Not):
            return "cutlass.Boolean"
        operand = _dtype(expression.operand, names, tensor_dtypes)
        # (a number that _python_int() does not know can be -(-(2**31)))
        negates = isinstance(expression.op, ast.USub)
        return None if negates and operand in {"int", "long"} else operand
    if isinstance(expression, ast.IfExp):
        left = _dtype(expression.body, names, tensor_dtypes)
        right = _dtype(expression.orelse, names, tensor_dtypes)
        return left if left is not None and left == right else None
    if isinstance(expression, ast.BinOp):
        left = _dtype(expression.left, names, tensor_dtypes)
        right = _dtype(expression.right, names, tensor_dtypes)
        if left is None or right is None:
            return None
        divides = isinstance(expression.op, ast.Div)
        if {left, right} <= {"int", "long", "float"}:
            # Python's own arithmetic, for two integers all that _python_int()
            # did not compute.
            inverts = isinstance(expression.op, ast.Pow) and (
                (_python_int(expression.right) or 0) < 0
            )
            return "float" if divides or inverts or "float" in (left, right) else None
        left, right = (
            "cutlass.Int64" if kind == "long" else kind for kind in (left, right)
        )
        if divides and {left, right} <= {
            "int",
            "cutlass.Boolean",
            "cutlass.Int32",
            "cutlass.Int64",
        }:
            return "cutlass.Float32"
        if left == right:
            return left
        if left in {"int", "float"}:
            left, right = right, left
        if right not in {"int", "float"} or not left.startswith("cutlass."):
            return None
        # The DSL makes a Python number an Int32 or a Float32 and takes the
        # wider type: ``cutlass.Float16(x) + 1.0`` is a Float32, which a
        # Float16 fragment does not hold ("Type mismatch, store ...").
        if left in {"cutlass.Float32", "cutlass.Float64"}:
            return left
        if left in {"cutlass.Float16", "cutlass.BFloat16"}:
            return "cutlass.Float32"
        if right == "float":
            return "cutlass.Float64" if left == "cutlass.Int64" else "cutlass.Float32"
        return "cutlass.Int32" if left == "cutlass.Boolean" else left
    if isinstance(expression, ast.Call):
        name = call_path_str(expression.func)
        if name in {
            f"operator.{test}" for test in ("lt", "le", "gt", "ge", "eq", "ne")
        }:
            return "cutlass.Boolean"
        if (
            name
            in {
                "cutlass.Boolean",
                "cutlass.Int32",
                "cutlass.Int64",
                "cutlass.Float16",
                "cutlass.BFloat16",
                "cutlass.Float32",
                "cutlass.Float64",
            }
            and len(expression.args) == 1
        ):
            return name
        if name in ("abs", "_cute_gelu_erf_exact_f32x2") and len(expression.args) == 1:
            operand = _dtype(expression.args[0], names, tensor_dtypes)
            return None if operand in {"int", "long"} else operand
        if (
            name
            in (
                "_cute_python_mod",
                "_cute_copysign",
                "_cute_hypot",
                "_cute_numeric_extremum",
            )
            and len(expression.args) == 2
        ):
            left, right = (
                _dtype(argument, names, tensor_dtypes) for argument in expression.args
            )
            return left if left == right else None
        pointer = _plain_scalar_load_pointer(expression)
        if pointer is not None:
            parts = _pointer_parts(pointer)
            return tensor_dtypes.get(parts[0]) if parts is not None else None
        if name is not None and name.startswith("cute.math."):
            dtypes = {
                _dtype(argument, names, tensor_dtypes) for argument in expression.args
            }
            return (
                "cutlass.Float32"
                if "cutlass.Float32" in dtypes
                and dtypes <= {"cutlass.Float32", "int", "float"}
                else None
            )
    return None


def _pointer_parts(pointer: ast.expr) -> tuple[str, ast.expr] | None:
    if (
        isinstance(pointer, ast.Attribute)
        and pointer.attr == "iterator"
        and isinstance(pointer.value, ast.Name)
    ):
        return pointer.value.id, ast.Constant(value=0)
    if isinstance(pointer, ast.BinOp) and isinstance(pointer.op, (ast.Add, ast.Sub)):
        left = _pointer_parts(pointer.left)
        if left is not None and not any(
            isinstance(node, ast.Attribute) and node.attr == "iterator"
            for node in ast.walk(pointer.right)
        ):
            return left[0], ast.BinOp(left=left[1], op=pointer.op, right=pointer.right)
    return None


def _definitions(
    statements: list[ast.stmt],
    boundaries: set[str],
    initial: Mapping[str, ast.expr] | None = None,
) -> dict[str, ast.expr] | None:
    definitions = dict(initial or {})
    for statement in statements:
        name = _assignment(statement)
        if name is None or name in boundaries:
            continue
        assert isinstance(statement, ast.Assign)
        value = _freeze_definition(statement.value, definitions)
        if value is None:
            return None
        definitions[name] = value
    return definitions


def _slice(statements: list[ast.stmt], needed: set[str]) -> list[ast.stmt]:
    result: list[ast.stmt] = []
    needed = set(needed)
    for statement in reversed(statements):
        name = _assignment(statement)
        if name is not None and name in needed:
            result.append(statement)
            needed.remove(name)
            needed.update(_reads(statement))
    return list(reversed(result))


def _address_names(statement: ast.stmt) -> set[str]:
    """The names that the addresses of a statement's loads and stores read."""
    store = _single_store(statement)
    calls = [*_memory_load_calls(statement), *([] if store is None else [store])]
    return {name for call in calls for name in _reads(call.func)}


def _floating_literal(expression: ast.expr) -> bool:
    if isinstance(expression, ast.UnaryOp) and isinstance(
        expression.op, (ast.UAdd, ast.USub)
    ):
        expression = expression.operand
    return isinstance(expression, ast.Constant) and type(expression.value) is float


def _tainted(statements: list[ast.stmt], initial: set[str]) -> set[str]:
    result = set(initial)
    for statement in statements:
        name = _assignment(statement)
        if name is not None:
            if _is_lane_reduce_marker_assign(statement) is not None:
                continue
            if _reads(statement) & result:
                result.add(name)
            else:
                result.discard(name)
    return result


# Calls that only compute on the registers they are given, as ``cute.math.exp``
# does, but that the proofs the backend's passes share do not list
# (``scalar_recipe.PURE_HELPERS``).  Without them a row of gelu values has no
# staged schedule, and where a column sum reads a row's sum no other loop order is
# right: no config compiles.  They stay out of the shared list, which decides the
# code of other kernels.
_PURE_CALLS = frozenset(
    {
        "_cute_gelu_erf_exact_f32x2",
        # (torch.fmax and torch.fmin)
        "_cute_numeric_extremum",
    }
)


class _ListedCalls(ast.NodeTransformer):
    """Each call of ``_PURE_CALLS`` as a listed one of the same operands."""

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if call_path_str(node.func) not in _PURE_CALLS or any(
            not isinstance(keyword.value, ast.Constant) for keyword in node.keywords
        ):
            return node
        name = "cute.math.exp" if len(node.args) == 1 else "cute.math.max"
        return ast.Call(ast.parse(name, mode="eval").body, node.args, [])


def _listed(statements: list[ast.stmt]) -> list[ast.stmt]:
    """A copy of ``statements`` for the shared proofs to read, not to emit.

    Only the values of assignments: a store of such a call
    (``.store(_cute_numeric_extremum(a, b))``) is none that ``_single_store``
    finds in the statement itself, so the rewrite would leave it out."""
    return [
        _ListedCalls().visit(_clone(statement))
        if isinstance(statement, ast.Assign)
        else statement
        for statement in statements
    ]


def _known_region(statements: list[ast.stmt]) -> bool:
    statements = _listed(statements)
    if not _known_statements(statements):
        return False
    for statement in statements:
        for node in ast.walk(statement):
            if isinstance(node, ast.Subscript) and not (
                isinstance(node.slice, ast.Constant)
                and type(node.slice.value) is int
                and node.slice.value >= 0
            ):
                return False
        if _is_lane_reduce_marker_assign(statement) is not None:
            continue
        store = _single_store(statement)
        values: list[ast.expr] = []
        if isinstance(statement, ast.Assign):
            values.append(statement.value)
        elif store is not None:
            pointer = _plain_scalar_store_pointer(store)
            assert pointer is not None
            values.extend([pointer, *store.args])
            values.extend(
                node.test for node in ast.walk(statement) if isinstance(node, ast.If)
            )
        if any(build_recipe(value, [], _reads(value)) is None for value in values):
            return False
    return True


# A CTA's place in the launch grid, as ``_pointer_integer_affine_form`` names it.
_BLOCK_INDICES = tuple(
    ast.dump(ast.parse(f"cute.arch.block_idx()[{axis}]", mode="eval").body)
    for axis in range(3)
)


def _row_count_bound(
    iterator: ast.expr,
    definitions: dict[str, ast.expr],
    mutable_names: set[str],
    context: ResidentPassContext,
) -> tuple[int, bool, bool] | None:
    """The most rows that a loop over ``iterator`` runs, whether it runs that
    many or none, and whether it surely runs a row.

    ``range(Int32(start), Int32(Int32(start) + Int32(4)))`` runs four rows, or
    none if a bound wraps.  Constants within Int32 do not, nor do the rows of a
    CTA's tile (``block_idx()[0] * 4`` and the three behind it): the launch
    grid covers an Int32 extent.  Integers only: the cast of a float cuts its
    fraction off, and ``Int32(half + 2) - Int32(half)`` is 1 for -0.5, as a
    bound or as the step."""
    uniform_names = context.uniform_names | set(context.tensor_dtypes)
    integers = (
        context.integer_parameters
        | context.tensor_size_names
        | set(context.constexpr_values)
    )
    if not (
        isinstance(iterator, ast.Call)
        and call_path_str(iterator.func) == "range"
        and not iterator.keywords
        and 1 <= len(iterator.args) <= 3
    ):
        return None
    arguments = [_freeze_definition(arg, definitions) for arg in iterator.args]
    if any(arg is None for arg in arguments):
        return None
    args = cast("list[ast.expr]", arguments)
    if len(args) == 3:
        step = _pointer_integer_affine_form(args[2], "", {}, set(), "")
        # (the DSL counts in the widest type of the three)
        if (
            step != (0, {}, 1)
            or _dtype(args[2], {}, {}) not in {"int", "cutlass.Int32"}
            or not _is_integer(args[2], integers, {}, through_casts=True)
        ):
            return None
    start, end = (ast.Constant(value=0), args[0]) if len(args) == 1 else args[:2]
    if any(
        not (
            isinstance(value, ast.Call)
            and call_path_str(value.func) == "cutlass.Int32"
            and len(value.args) == 1
            and not value.keywords
            or isinstance(value, ast.Constant)
            and type(value.value) is int
            and -(2**31) <= value.value < 2**31
        )
        for value in (start, end)
    ):
        return None
    if (_reads(start) | _reads(end)) & mutable_names:
        return None
    for value in (start, end):
        if (
            not _scalar_pointer_calls_are_known(value)
            or _reads(value) - (uniform_names | {"cutlass", "cute"})
            or any(
                isinstance(node, ast.Call)
                and call_path_str(node.func)
                in {"cute.arch.thread_idx", "cute.arch.warp_idx"}
                or isinstance(node, ast.Subscript)
                and not _known_subscript(node)
                for node in ast.walk(value)
            )
        ):
            return None
    width = clipped_tile_width(start, end, context.tensor_size_names)
    if width is not None:
        return width, False, False
    first = _pointer_integer_affine_form(start, "", {}, set(), "")
    candidates = [(end, True)]
    unwrapped = end
    while (
        isinstance(unwrapped, ast.Call)
        and call_path_str(unwrapped.func) == "cutlass.Int32"
        and len(unwrapped.args) == 1
        and (
            _i32_offset(unwrapped.args[0])
            or isinstance(unwrapped.args[0], ast.IfExp)
            and _i32_offset(unwrapped.args[0].body)
            and _i32_offset(unwrapped.args[0].orelse)
        )
    ):
        unwrapped = unwrapped.args[0]
    upper = minimum_terms(unwrapped)
    if upper is not None and all(_i32_offset(term) for term in upper):
        # min(start + coarse_extent, runtime_end) has a bounded trip count,
        # but its last group may be partial. Do not narrow Int64 operands.
        candidates.extend((term, False) for term in upper)
    for candidate, exact in candidates:
        difference = _pointer_integer_affine_form(
            ast.BinOp(left=candidate, op=ast.Sub(), right=start), "", {}, set(), ""
        )
        # Equal symbolic bases and a nonnegative constant difference bound
        # the trip count even when final Int32 bounds wrap to an empty range.
        if (
            difference is not None
            and difference[:2] == (0, {})
            and 0 <= difference[2] < 2**31
            and all(
                _is_integer(bound, integers, context.tensor_dtypes, through_casts=True)
                for bound in (start, candidate)
            )
        ):
            count = difference[2]
            runs_a_row = (
                exact
                and count > 0
                and first is not None
                and (
                    -(2**31) <= first[2] < 2**31 - count
                    if not first[1]
                    else first[2] == 0
                    and first[1] in [{block: count} for block in _BLOCK_INDICES]
                )
            )
            return count, exact, runs_a_row
    return None


@dataclasses.dataclass
class _VectorAccess:
    tensor: str
    offset: ast.expr
    dtype: str
    write: bool
    feature_stride: int
    # A staged load of the same features for every row: the stage holds one
    # copy, which no row's replaces.
    once: bool = False
    # A staged load at another function of the feature than itself: the
    # window of the tensor that the stage holds, and the tensor's elements.
    window: FeatureWindow | None = None
    extent: int = 0

    def staged_elements(self, features: int) -> int:
        """The elements the stage holds of a row: one of a value of its own,
        which no feature indexes."""
        if self.window is not None:
            return self.window.count
        return features if self.feature_stride else 1


def _is_integer(
    expression: ast.expr,
    integers: Collection[str],
    tensor_dtypes: Mapping[str, str],
    *,
    through_casts: bool = False,
) -> bool:
    """Whether the device computes the expression in integers alone, given the
    names that hold one: not where a floating-point literal, a true division or
    a name of another type (a scalar argument of the kernel) is a part of it.
    A window can keep an integer cast intact in its base. The alignment
    proof opens the casts (``through_casts``), so their operands too must
    be integer expressions, including the block coordinates they wrap."""

    def integer(node: ast.expr) -> bool:
        match node:
            case ast.Constant(value=value):
                return type(value) is int
            case ast.Name(id=name):
                return name in integers
            case ast.UnaryOp(op=ast.USub() | ast.UAdd(), operand=operand):
                return integer(operand)
            case ast.BinOp(op=ast.Add() | ast.Sub() | ast.Mult() | ast.FloorDiv()):
                return integer(node.left) and integer(node.right)
            case ast.BinOp(op=ast.Mod()):
                return integer(node.left) and integer(node.right)
            case ast.Subscript(value=ast.Attribute(attr="stride" | "shape") as sizes):
                return isinstance(sizes.value, ast.Attribute) and (
                    sizes.value.attr == "layout"
                )
            # Opening Int32(cute.arch.block_idx()[0]) in a packed base
            # still leaves an integer coordinate.
            case ast.Subscript(value=ast.Call(func=function)) if through_casts:
                return call_path_str(function) == "cute.arch.block_idx"
            case ast.Call(func=function, args=arguments, keywords=[]):
                name = call_path_str(function)
                if name == _PYTHON_MOD or (
                    through_casts and name in ("cutlass.Int32", "cutlass.Int64")
                ):
                    return all(map(integer, arguments))
                return _dtype(node, {}, tensor_dtypes) in (
                    "cutlass.Int32",
                    "cutlass.Int64",
                )
        return False

    return integer(expression)


def _window_access(
    load: ast.Call,
    definitions: dict[str, ast.expr],
    layout: ResidentReductionLayout,
    row_name: str,
    context: ResidentPassContext,
) -> _VectorAccess | None:
    """Stage a load that ``_vector_accesses`` does not take, as a dense span or in
    whole packets."""
    pointer = _plain_scalar_load_pointer(load)
    expanded = _freeze_definition(pointer, definitions) if pointer is not None else None
    parts = _pointer_parts(expanded) if expanded is not None else None
    if parts is None:
        return None
    tensor, offset = parts
    dtype = context.tensor_dtypes.get(tensor)
    called = {
        node.func.id
        for node in ast.walk(offset)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    if (
        dtype not in ("cutlass.Float32", "cutlass.Float16", "cutlass.BFloat16")
        or not 0 < context.tensor_extents.get(tensor, 0) < 1 << 31
        # The copies' offsets are Int32, as the load's is.
        or not _i32_offset(offset, frozenset({layout.index_name, row_name}))
        or context.tensor_alignments.get(tensor, 1) < 16
        or not _scalar_pointer_calls_are_known(offset)
        or _reads(offset)
        - (
            context.uniform_names
            | set(context.tensor_dtypes)
            | called
            | {"cutlass", "cute", layout.index_name, row_name}
        )
        or any(
            isinstance(node, ast.Call)
            and call_path_str(node.func)
            in {"cute.arch.thread_idx", "cute.arch.lane_idx", "cute.arch.warp_idx"}
            for node in ast.walk(offset)
        )
    ):
        return None
    integers = {
        layout.index_name,
        row_name,
        *context.constexpr_values,
        *context.tensor_size_names,
    }
    packet = _packet_width(dtype)
    window = feature_window(
        offset,
        layout.index_name,
        layout.feature_extent,
        context.tensor_strides,
        lambda term: _is_integer(term, integers, context.tensor_dtypes),
        packet=packet,
    )
    if window is None:
        return None
    base = ast.parse(window.base, mode="eval").body
    if window.packed:
        # With flat[plane * (r // 8) + row * 9 + r % 8], seven bf16
        # rows in eight take the scalar fallback of the async copy. Leave
        # the loads in the sweep rather than stage those elements too.
        # The affine proof opens casts: Int32(4 * shift) is not a
        # multiple of four for a floating shift (0.3 gives 1).
        if not _is_integer(base, integers, context.tensor_dtypes, through_casts=True):
            return None
        form = _pointer_integer_affine_form(
            base, row_name, context.tensor_strides, set(), ""
        )
        if form is None or any(
            term % packet for term in (form[0], *form[1].values(), form[2])
        ):
            return None
    return _VectorAccess(
        tensor,
        offset,
        dtype,
        False,
        1,
        once=row_name not in _reads(base),
        window=window,
        extent=context.tensor_extents[tensor],
    )


def _feature_form(
    offset: ast.expr,
    layout: ResidentReductionLayout,
    context: ResidentPassContext,
    row_name: str = "",
) -> tuple[int, dict[str, int], int] | None:
    # The affine form opens casts. Int32(r + shift) with shift = -0.5
    # reads x[0], x[0], x[1], ... rather than a vector starting at x[0].
    # And Int32(4 * shift) - 4 * Int32(shift) can move two stores closer
    # together than the form says. Uniform need not mean integer.
    if not _integer_expression(
        offset, layout.index_name, context.integer_parameters | {row_name}
    ):
        return None
    return _pointer_integer_affine_form(
        offset, layout.index_name, context.tensor_strides, set(), ""
    )


def _vector_accesses(
    statements: list[ast.stmt],
    definitions: dict[str, ast.expr],
    layout: ResidentReductionLayout,
    row_name: str,
    context: ResidentPassContext,
    *,
    include_broadcast: bool = False,
) -> dict[str, _VectorAccess]:
    result = {}
    element_bytes = {"cutlass.Float32": 4, "cutlass.Float16": 2, "cutlass.BFloat16": 2}
    for statement in statements:
        write = False
        if isinstance(statement, ast.Assign) and isinstance(statement.value, ast.Call):
            call = statement.value
            pointer = _plain_scalar_load_pointer(call)
        elif isinstance(statement, ast.Expr):
            call = _single_store(statement)
            pointer = _plain_scalar_store_pointer(call) if call is not None else None
            write = True
        else:
            continue
        if pointer is None or call is None:
            continue
        expanded = _freeze_definition(pointer, definitions)
        parts = _pointer_parts(expanded) if expanded is not None else None
        if parts is None:
            continue
        tensor, offset = parts
        dtype = context.tensor_dtypes.get(tensor)
        if dtype not in element_bytes:
            continue
        assert dtype is not None
        if not _i32_offset(
            offset, frozenset({layout.index_name, row_name})
        ) or not _scalar_pointer_calls_are_known(offset):
            continue
        if _reads(offset) - (
            context.uniform_names
            | set(context.tensor_dtypes)
            | {"cutlass", "cute", layout.index_name, row_name}
        ):
            continue
        if any(
            isinstance(node, ast.Call)
            and call_path_str(node.func)
            in {"cute.arch.thread_idx", "cute.arch.lane_idx", "cute.arch.warp_idx"}
            for node in ast.walk(offset)
        ):
            continue
        form = _feature_form(offset, layout, context, row_name)
        if form is None or form[0] not in ((0, 1) if include_broadcast else (1,)):
            continue
        if form[0] == 0 and layout.index_name in _reads(offset):
            continue
        width = layout.vector_width if form[0] else 1
        if context.tensor_alignments.get(tensor, 1) >= min(
            16, width * element_bytes[dtype]
        ):
            result[ast.dump(call)] = _VectorAccess(
                tensor, offset, dtype, write, form[0]
            )
    return result


@dataclasses.dataclass
class _Sweep:
    """One pass over a row's features: what runs between two of its sums.

    A sum along the row is complete once every feature has contributed, so a
    statement that reads it runs in a later pass over the features than the
    one that adds its terms (``_row_sweeps``).  LayerNorm's backward reads
    its first sum in the terms of its second one, which its store reads:
    three sweeps."""

    # The statements of a feature, and those of the row, which run once
    # before the features. A row's own store (a row's sum) is one thread's.
    features: list[ast.stmt]
    row: list[ast.stmt]
    row_stores: list[ast.stmt]
    # The sums whose terms the sweep adds, complete after it.
    markers: list[_LaneReduceMarker]
    # Statements of the row in earlier sweeps, which this one runs again: a
    # row group runs a sweep for all of its rows before the next sweep.
    replay_row: list[ast.stmt]
    # The values that a later sweep reads, of a feature and of the row, which
    # registers hold until then.
    stash: list[str]
    row_stash: list[str]


@dataclasses.dataclass
class _Plan:
    layout: ResidentReductionLayout
    lane_name: str
    row_loop: ast.For
    # The block's own loads, which every row reads.
    uniform: list[ast.stmt]
    prefix: list[ast.stmt]
    suffix: list[ast.stmt]
    row_setup: list[ast.stmt]
    sweeps: list[_Sweep]
    state_names: list[str]
    carry_names: list[str]
    dtypes: Mapping[str, str]
    replay_prefix: list[ast.stmt]
    vector_accesses: dict[str, _VectorAccess]
    group_rows: int
    # What a pipelined schedule loads ahead of its row: features into shared
    # memory, and the row's own values into registers (``_RowValues``).
    staged_loads: dict[str, _VectorAccess]
    row_loads: dict[str, _VectorAccess]
    partial_rows: bool
    pipeline_depth: int
    terminal_product: str | None

    def stashed(self, attribute: str) -> list[str]:
        """The names of every sweep's ``stash`` or ``row_stash``, sorted."""
        return sorted(
            {name for sweep in self.sweeps for name in getattr(sweep, attribute)}
        )


# The registers of an SM's file and the most one thread addresses, and those
# left for the rest of a resident row (indices, pointers, the row's scalars).
# Measured on RMSNorm's backward and on one of LayerNorm with two outputs, B200:
# a thread that holds up to 216 values uses no local memory, one of 240 or more
# mostly does, and from 320 on it is slower than loading them for each row.  In
# between it can still be faster, which this limit gives away.
_REGISTER_FILE = 65536
_THREAD_REGISTERS = 255
_THREAD_REGISTER_OVERHEAD = 20


def fits_thread_registers(values: int, threads: int) -> bool:
    """Whether one of ``threads`` threads has the registers to hold ``values``
    values of its features: its share of the SM's register file, at most the
    255 a thread addresses.  The rest goes to the thread's local memory, and
    the row's sweeps run several times slower (rms_norm_bwd, 32768 fp32
    features over 256 threads in coarse tiles of 32 rows: 2267 us against 365
    us reloading them)."""
    return values + _THREAD_REGISTER_OVERHEAD <= min(
        _THREAD_REGISTERS, _REGISTER_FILE // threads
    )


# The dtypes a register fragment holds a feature's value in.
_FRAGMENT_DTYPES = frozenset({"cutlass.Float32", "cutlass.Float16", "cutlass.BFloat16"})


def _row_sweeps(
    row_body: list[ast.stmt], carries: set[str]
) -> list[list[ast.stmt]] | None:
    """The row's statements by the sweep over its features that runs them, in
    their order: a statement runs in the first sweep in which every value it
    reads is known, one after the terms of the last sum among them.

    A copy (``old = carry``) runs in the sweep that first reads it: earlier
    it would hold a register of each feature until then.  ``None`` when a
    sweep other than the one that updates a carry reads it: a row group runs
    a sweep for all of its rows before the next one, so another sweep would
    read the carry of another row.
    """
    known: dict[str, int] = {}
    levels: list[int] = []
    for statement in row_body:
        marker = _is_lane_reduce_marker_assign(statement)
        reads = {marker.input_name} if marker is not None else _reads(statement)
        level = max((known.get(name, 0) for name in reads), default=0)
        levels.append(level)
        if marker is not None:
            known[marker.result_var] = level + 1
        elif (name := _assignment(statement)) is not None:
            known[name] = level

    def readers(name: str, first: int) -> list[int]:
        return [
            levels[index]
            for index, statement in enumerate(row_body[first:], first)
            if name
            in (
                {marker.input_name}
                if (marker := _is_lane_reduce_marker_assign(statement)) is not None
                else _reads(statement)
            )
        ]

    updates = {
        name: level
        for level, statement in zip(levels, row_body, strict=True)
        if (name := _assignment(statement)) in carries
    }
    for index in reversed(range(len(row_body))):
        statement = row_body[index]
        name = _assignment(statement)
        if (
            isinstance(statement, ast.Assign)
            and isinstance(statement.value, ast.Name)
            and name is not None
            and name not in carries
            and (used := readers(name, index + 1))
        ):
            # (a copy of a carry reads it in the sweep that updates it)
            first = min(*used, updates.get(statement.value.id, max(used)))
            levels[index] = max(levels[index], first)
    for index, statement in enumerate(row_body):
        name = _assignment(statement)
        if (
            name is not None
            and name in carries
            and set(readers(name, 0)) - {levels[index]}
        ):
            return None
    sweeps: list[list[ast.stmt]] = [[] for _ in range(max(levels, default=0) + 1)]
    for level, statement in zip(levels, row_body, strict=True):
        sweeps[level].append(statement)
    return sweeps


class _FoldMask(ast.NodeTransformer):
    """The statements where the names of a mask are true."""

    def __init__(self, names: set[str]) -> None:
        self.names = names

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if node.id in self.names and isinstance(node.ctx, ast.Load):
            return ast.Constant(value=True)
        return node

    @staticmethod
    def _literal(node: ast.expr) -> bool | None:
        value = node.value if isinstance(node, ast.Constant) else None
        return value if isinstance(value, bool) else None

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.expr:
        self.generic_visit(node)
        absorbing = isinstance(node.op, ast.Or)
        values = [value for value in node.values if self._literal(value) is None]
        if any(self._literal(value) is absorbing for value in node.values):
            return ast.Constant(value=absorbing)
        if not values:
            return ast.Constant(value=not absorbing)
        node.values = values
        return node if len(values) > 1 else values[0]

    def visit_IfExp(self, node: ast.IfExp) -> ast.expr:
        self.generic_visit(node)
        test = self._literal(node.test)
        return node if test is None else node.body if test else node.orelse

    def visit_If(self, node: ast.If) -> ast.stmt | list[ast.stmt]:
        self.generic_visit(node)
        test = self._literal(node.test)
        return node if test is None else node.body if test else node.orelse


def _assigned(statements: list[ast.stmt]) -> set[str]:
    return {name for stmt in statements if (name := _assignment(stmt)) is not None}


def _lane_parts(
    loop: ast.For,
) -> tuple[list[ast.stmt], ast.For, list[ast.stmt]] | None:
    """What a lane does ahead of its rows, the loop over them, and what it does
    behind it.

    The schedule runs each of the three for all lanes before the next one, and
    it moves statements between them.  So they have to be straight-line code
    that assigns a name once, and no lane may read what the one before it left:
        carry = cutlass.Float32(last)    # of the previous lane
        for row in ...: ...
        last = carry"""
    serial = [part for part in loop.body if isinstance(part, ast.For)]
    lane = loop.target
    if loop.orelse or not isinstance(lane, ast.Name) or len(serial) != 1:
        return None
    (rows,) = serial
    if (
        rows.orelse
        or not isinstance(rows.target, ast.Name)
        or any(
            isinstance(node, (ast.For, ast.While))
            for stmt in rows.body
            for node in ast.walk(stmt)
        )
    ):
        return None
    position = loop.body.index(rows)
    prefix, suffix = loop.body[:position], loop.body[position + 1 :]
    parts = (prefix, rows.body, suffix)
    if not all(map(_known_region, parts)):
        return None
    ahead, inside, behind = map(_assigned, parts)
    once = all(
        len(names) == sum(_assignment(stmt) is not None for stmt in part)
        for names, part in zip((ahead, inside, behind), parts, strict=True)
    )
    counters = {lane.id, rows.target.id}
    changed = ahead | inside | behind
    if not once or behind & (ahead | inside) or counters & changed:
        return None
    passed = (
        _live_in(prefix)
        | (_reads(rows.iter) | _live_in(rows.body) - {rows.target.id}) - ahead
        | _live_in(suffix) - ahead - inside
    )
    if passed & (changed | {rows.target.id}):
        return None
    return prefix, rows, suffix


def _whole_vector_lanes(
    loop: ast.For, layout: ResidentReductionLayout
) -> tuple[ast.For, ResidentReductionLayout] | None:
    """The lane loop with the lanes that hold the row in whole vectors, and
    none past it.

    The vectors of all threads cover the row in steps of ``threads * width``
    features, the last step in part when they do not divide it: 3072 features
    over 256 threads of 8 are one step and the first 128 threads of a second
    one.  The schedule guards that step (``_feature_chunks``).

    A row that no whole lanes of the threads cover comes with masked lanes up
    to a power of two: 10000 features over 256 threads in 64 lanes under
    ``mask = column < 10000``.  Helion masks what each lane adds to a sum and
    what it stores (``node_masking``), so a lane past the row adds zero and
    stores nothing: the schedule runs none, and the mask holds for the others.

    ``None`` for a loop that has other parts (``_lane_parts``) or does not
    count the layout's lanes up: the schedule re-emits them ascending, inside
    the row loop, where a reverse scan's descending loop would lose its order."""
    parts = _lane_parts(loop)
    form = _ascending_lane_loop_form(loop)
    if parts is None or form is None or form[1] != layout.lane_extent:
        return None
    lanes = (
        -(-layout.feature_extent // (layout.threads * layout.vector_width))
        * layout.vector_width
    )
    masks = {
        name
        for statement in loop.body
        if isinstance(statement, ast.Assign)
        and (name := _assignment(statement)) is not None
        and ast.unparse(statement.value)
        == f"{layout.index_name} < {layout.feature_extent}"
        # (a row may give the name another value)
        and name not in _assigned(parts[1].body)
    }
    if not masks and lanes == layout.lane_extent:
        return loop, layout
    inside = _clone(loop)
    assert isinstance(inside, ast.For)
    _FoldMask(masks).visit(inside)
    inside.body = [
        statement for statement in inside.body if _assignment(statement) not in masks
    ]
    inside.iter = ast.parse(f"range({lanes})", mode="eval").body
    return inside, dataclasses.replace(layout, lane_extent=lanes)


def _row_invariant_loads(
    prefix: list[ast.stmt],
    row_body: list[ast.stmt],
    row_name: str,
    feature_names: set[str],
) -> tuple[list[ast.stmt], list[ast.stmt], list[ast.stmt]]:
    """The loads of the row loop whose address does not depend on the row,
    with what only they feed: those of the block (a scalar), those of a
    feature (``weight[:]``), and the rest of the row's statements.

    The rows of a block read the same elements, and the loop stores to no
    tensor that it loads, so one load serves them all.  Not always the faster
    choice (``cute_reduction_repeated_loads``).

    A name that the prefix assigns too stays in the row:
        prior = cutlass.Float32(0)
        for row in ...:
            increment = gradient * normalized + prior
            prior = (mean.iterator + cutlass.Int32(0)).load()
    Loaded once ahead of the lanes, ``prior`` would be 0 for every row."""
    varying = _tainted(prefix, set(feature_names)) | feature_names
    prefix_names = _assigned(prefix)
    row_names = {row_name} | _assigned(row_body)
    uniform: list[ast.stmt] = []
    features: list[ast.stmt] = []
    rest: list[ast.stmt] = []
    hoisted: set[str] = set()
    for statement in row_body:
        name = _assignment(statement)
        reads = _reads(statement)
        if (
            name is None
            or name in prefix_names
            or _is_lane_reduce_marker_assign(statement) is not None
            or not (_memory_load_calls(statement) or reads & hoisted)
            or reads & (row_names - hoisted)
            # The block's loads run ahead of the lane loop, which assigns these.
            or not reads & varying
            and reads & prefix_names
        ):
            rest.append(statement)
            continue
        hoisted.add(name)
        if reads & varying:
            varying.add(name)
            features.append(statement)
        else:
            uniform.append(statement)
    return uniform, features, rest


def _rows_apart(
    offset: ast.expr,
    feature_form: tuple[int, dict[str, int], int] | None,
    row_name: str,
    row_count: int,
    layout: ResidentReductionLayout,
    context: ResidentPassContext,
) -> bool:
    """Whether the rows of a store share no element: a span of features, or
    one element, at a stride of whole spans."""
    row_form = _pointer_integer_affine_form(
        offset, row_name, context.tensor_strides, set(), ""
    )
    if feature_form is None or feature_form[0] not in (0, 1) or row_form is None:
        return False
    span = layout.feature_extent if feature_form[0] else 1
    if row_form[0] < span or row_form[0] % span:
        return False
    # Offsets are Int32. Distinct rows remain distinct modulo 2**32
    # only up to the exact period of the row stride.
    if row_count > (1 << 32) // math.gcd(row_form[0], 1 << 32):
        return False
    # Their feature spans stay apart as well when the span divides
    # 2**32: the wrapped difference of two rows is then a multiple
    # of it.  A span that is no power of two has no such multiples
    # (96 features at a stride of 2**32 + 32: rows 0 and 1 share 64
    # elements), so no difference of two rows may come within a span
    # of 2**32.
    return not span & (span - 1) or (row_count - 1) * row_form[0] + span <= 1 << 32


def _stores_apart(
    left: tuple[str, ast.expr | None],
    right: tuple[str, ast.expr | None],
    layout: ResidentReductionLayout,
    context: ResidentPassContext,
) -> bool:
    """Whether two stores write no element in common: to tensors proven
    apart, or, after the row loop, the features a constant apart in one tensor
    (``partials[0, tile, :]`` and ``partials[1, tile, :]``), the second store's
    first element behind the last one of the first store."""
    if left[0] != right[0]:
        return frozenset((left[0], right[0])) in context.disjoint_pairs
    if left[1] is None or right[1] is None:
        return False
    forms = [_feature_form(offset, layout, context) for offset in (left[1], right[1])]
    if forms[0] is None or forms[1] is None or forms[0][:2] != forms[1][:2]:
        return False
    # (128 features at ``p[2 * r]`` and ``p[2 * r + 128]`` share elements from 128 on)
    span = abs(forms[0][0]) * (layout.feature_extent - 1) + 1
    distance = (forms[0][2] - forms[1][2]) % (1 << 32)
    return span <= distance <= (1 << 32) - span


def _plan(
    loop: ast.For,
    layout: ResidentReductionLayout,
    context: ResidentPassContext,
    enclosing_definitions: Mapping[str, ast.expr],
    options: ResidentReductionOptions,
    *,
    hoist: bool,
) -> _Plan | None:
    if (
        not isinstance(loop.target, ast.Name)
        or layout.lane_extent < 2
        or not (
            0
            <= layout.threads * layout.lane_extent - layout.feature_extent
            < layout.threads * layout.vector_width
        )
        or layout.feature_extent <= 0
        # The row's sum over the CTA combines whole warps, or one
        # power-of-two subgroup of a warp (``_cute_resident_sums``).
        or not resident_row_layout(layout.threads, layout.threads * layout.lane_extent)
        # The local tree pairs complete subtrees of each thread's lanes.
        or (
            options.local_tree
            and (
                layout.lane_extent & (layout.lane_extent - 1)
                or layout.feature_extent != layout.threads * layout.lane_extent
            )
        )
        or layout.vector_width not in (1, 2, 4, 8)
        or layout.lane_extent % layout.vector_width
        or options.group_rows not in (1, 2, 3, 4)
        or type(options.pipeline_depth) is not int
        or options.pipeline_depth not in (2, 4)
        or (options.pipeline_depth != 2 and not options.pipelined)
        or options.row_schedule not in ("batched", "serial", "serial_deferred")
        or (
            options.row_schedule == "serial_deferred"
            and (
                not options.pipelined
                or options.pipeline_depth != 2
                or layout.threads <= 32
            )
        )
    ):
        return None
    parts = _lane_parts(loop)
    if parts is None:
        return None
    prefix, row_loop, suffix = parts
    row_body = row_loop.body
    assert isinstance(row_loop.target, ast.Name)
    lane_name, row_name = loop.target.id, row_loop.target.id
    uniform: list[ast.stmt] = []
    stage_once = (
        hoist and options.pipelined and layout.block_id in options.stage_once_blocks
    )
    held: list[ast.stmt] = []
    if hoist:
        uniform, features, row_body = _row_invariant_loads(
            prefix, row_body, row_name, {lane_name, layout.index_name}
        )
        if stage_once or layout.block_id in options.reload_blocks:
            # The stage holds them (``_VectorAccess.once``), or each row
            # reads them again rather than hold them in registers.
            row_body = [
                statement for statement in row_loop.body if statement not in uniform
            ]
        else:
            prefix, held = [*prefix, *features], features
    if any(_single_store(statement) is not None for statement in prefix):
        return None
    prefix_names, row_names = _assigned(prefix), _assigned(row_body)
    mutable_names = _binding_write_roots(loop)
    if mutable_names & set(context.tensor_dtypes):
        return None
    if layout.index_name in row_names:
        return None
    carries = prefix_names & row_names
    if not carries:
        return None
    if _live_in(row_body) & (row_names - carries):
        return None
    if _live_in(suffix) & ((row_names - carries) | {row_name}):
        return None
    index_definition = next(
        (stmt for stmt in prefix if _assignment(stmt) == layout.index_name), None
    )
    expected_index = ast.parse(
        feature_index_expression(layout, lane_name), mode="eval"
    ).body
    if not isinstance(index_definition, ast.Assign) or ast.dump(
        index_definition.value
    ) != ast.dump(expected_index):
        return None
    markers = [
        marker
        for statement in row_body
        if (marker := _is_lane_reduce_marker_assign(statement)) is not None
    ]
    if not markers or any(
        marker.reduction_type != "sum"
        or marker.identity_expr != "cutlass.Float32(0)"
        or marker.wrap_template != f"cutlass.Float32({HELION_FINALIZED})"
        or marker.threads_in_group != layout.threads
        or marker.group_pre != 1
        or marker.group_span not in (0, layout.threads)
        or marker.group_count != 1
        or marker.group_cluster_n != 1
        for marker in markers
    ):
        return None
    marker_names = {marker.result_var for marker in markers}
    # The rewrite sums a marker's input when the row's other statements have
    # run for the feature, so the name has to hold then what the marker read.
    # A row assigns a name once, and only a carry is read ahead of its
    # assignment: a marker above ``carry = old_carry + increment`` sums the
    # carry the row started with, where the rewrite would sum the updated one.
    for position, statement in enumerate(row_body):
        marker = _is_lane_reduce_marker_assign(statement)
        if marker is not None and any(
            _assignment(later) == marker.input_name
            for later in row_body[position + 1 :]
        ):
            return None
    if any(
        _is_lane_reduce_marker_assign(statement) is not None
        for statement in [*prefix, *suffix]
    ):
        return None
    # The row-range proof below requires final Int32 bounds. Its induction
    # variable therefore remains Int32 when rematerializing row coordinates.
    types: dict[str, str] = {
        # Integer names defined before the lane loop, the enclosing tiles'
        # indices among them (``indices_0 + rows * row``).
        name: dtype
        for name, value in enclosing_definitions.items()
        if (dtype := _dtype(value, {}, context.tensor_dtypes))
        in ("cutlass.Int32", "cutlass.Int64")
    } | {row_name: "cutlass.Int32"}
    prefix_types: dict[str, str] = {}
    # The names of Python integers, by their values: whether ``step * 4`` is an
    # Int32 depends on them.
    numbers: dict[str, ast.expr] = {
        name: ast.Constant(value=number)
        for name, value in enclosing_definitions.items()
        if (number := _python_int(value)) is not None
    }
    for statement in [*uniform, *prefix, *row_body]:
        name = _assignment(statement)
        if name is None:
            continue
        assert isinstance(statement, ast.Assign)
        value = statement.value
        if _reads(value) & numbers.keys():
            value = _freeze_definition(value, numbers)
            if value is None:
                return None
        if (number := _python_int(value)) is not None:
            numbers[name] = ast.Constant(value=number)
        else:
            numbers.pop(name, None)
        dtype = _dtype(value, types, context.tensor_dtypes)
        if dtype is not None:
            types[name] = dtype
        else:
            types.pop(name, None)
        if statement in prefix and dtype is not None:
            prefix_types[name] = dtype
    live_prefix = prefix_names & (_live_in(row_body) | _live_in(suffix))
    state = {
        name for name in live_prefix if prefix_types.get(name) == "cutlass.Float32"
    }
    if not carries <= state or any(
        types.get(name) != "cutlass.Float32" for name in carries
    ):
        return None
    if any(types.get(marker.input_name) != "cutlass.Float32" for marker in markers):
        return None
    # Integer index setup is rematerialized. Other persistent values need an
    # explicit supported fragment dtype rather than an implicit narrowing.
    if any(prefix_types.get(name) not in _SETUP_TYPES for name in live_prefix - state):
        return None
    replay = _slice(
        [statement for statement in prefix if _assignment(statement) not in state],
        _live_in(row_body) | _live_in(suffix),
    )
    if any(
        _memory_load_calls(statement) or _reads(statement) & state
        for statement in replay
    ):
        return None
    row_setup = _slice(prefix, _reads(row_loop.iter))
    if any(
        _reads(statement) & ({lane_name, layout.index_name} | state)
        or _memory_load_calls(statement)
        for statement in row_setup
    ):
        return None
    all_statements = [*uniform, *prefix, *row_body, *suffix]
    writes = [
        store
        for statement in all_statements
        if (store := _single_store(statement)) is not None
    ]
    row_stores = {
        id(store)
        for statement in row_body
        if (store := _single_store(statement)) is not None
    }
    # What the addresses and the row's bounds are made of.  The row's arithmetic
    # stays out: inlined, a value that is read twice by one that is read twice
    # doubles each time, and a dozen steps (softplus of a maximum) exceed what a
    # proof expands.
    definitions = _definitions(
        _slice(
            all_statements,
            _reads(row_loop.iter).union(*map(_address_names, all_statements)),
        ),
        {layout.index_name, row_name, *state, *marker_names},
        enclosing_definitions,
    )
    if definitions is None:
        return None
    row_domain = _row_count_bound(row_loop.iter, definitions, mutable_names, context)
    if row_domain is None:
        return None
    row_count, exact_row_count, runs_a_row = row_domain
    if (uniform or held) and not runs_a_row:
        # A loop without a row loads nothing.
        return None
    read_roots: set[str] = set()
    # Each store's tensor, and its offset where no other store of the tensor
    # may share an element with it (``_stores_apart``).
    write_roots: list[tuple[str, ast.expr | None]] = []
    owned_stores: set[int] = set()
    for statement in all_statements:
        for load in _memory_load_calls(statement):
            pointer = _plain_scalar_load_pointer(load)
            if pointer is None:
                return None
            # The offset may hold a loaded index (``table[ids[row], :]``).
            parts = _pointer_parts(pointer)
            if parts is None:
                expanded = _freeze_definition(pointer, definitions)
                parts = _pointer_parts(expanded) if expanded is not None else None
            if parts is None or parts[0] not in context.tensor_dtypes:
                return None
            read_roots.add(parts[0])
    for store in writes:
        pointer = _plain_scalar_store_pointer(store)
        assert pointer is not None
        expanded = _freeze_definition(pointer, definitions)
        parts = _pointer_parts(expanded) if expanded is not None else None
        if parts is None or not _i32_offset(
            parts[1], frozenset({layout.index_name, row_name})
        ):
            return None
        if _reads(parts[1]) & (state | marker_names | {lane_name}):
            return None
        called = {
            node.func.id
            for node in ast.walk(parts[1])
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        if not _scalar_pointer_calls_are_known(parts[1]) or _reads(parts[1]) - (
            context.uniform_names
            | set(context.tensor_dtypes)
            | called
            | {"cutlass", "cute", layout.index_name, row_name}
        ):
            return None
        if any(
            isinstance(node, ast.Call)
            and call_path_str(node.func)
            in {"cute.arch.thread_idx", "cute.arch.lane_idx", "cute.arch.warp_idx"}
            for node in ast.walk(parts[1])
        ):
            return None
        feature_form = _feature_form(parts[1], layout, context, row_name)
        if id(store) in row_stores:
            # A store of the row itself (``total[row] = row_sum``) writes one
            # element, which one thread stores.
            if layout.index_name not in _reads(parts[1]):
                owned_stores.add(id(store))
            # A later row's store of an element that an earlier row stored
            # stays where every thread passes a barrier between the two: that
            # of the sums, which one warp combines without, or the stage's.
            # A group stores its rows without one.  Those have to be apart.
            ordered = options.group_rows == 1 and (
                layout.threads == 1 or layout.threads > 32 or options.pipelined
            )
            if not ordered and not _rows_apart(
                parts[1], feature_form, row_name, row_count, layout, context
            ):
                return None
            write_roots.append((parts[0], None))
        elif row_name in _reads(parts[1]) or layout.index_name not in _reads(parts[1]):
            return None
        else:
            write_roots.append((parts[0], parts[1]))
    if any(
        left == right or frozenset((left, right)) not in context.disjoint_pairs
        for left, _offset in write_roots
        for right in read_roots
    ) or not all(
        _stores_apart(left, right, layout, context)
        for left, right in itertools.combinations(write_roots, 2)
    ):
        return None
    statements = _row_sweeps(row_body, carries)
    if statements is None:
        return None
    varying = _tainted([*replay, *row_body], {lane_name, layout.index_name, *state})
    # Each feature keeps its own carry, which the feature loop loads and
    # stores around the row's statements.  An update that reads nothing of
    # its feature (``carry = cutlass.Float32(row)``) would run once for the
    # row, ahead of that loop, which then stores the carry's old value back.
    if not carries <= varying:
        return None
    for statement in row_body:
        store = _single_store(statement)
        # The one thread that stores a row's own element has to have its
        # value: a value of the thread's features is not the other threads'.
        if (
            store is not None
            and id(store) in owned_stores
            and _reads(statement) & varying
        ):
            return None

    def is_feature(statement: ast.stmt) -> bool:
        store = _single_store(statement)
        if store is not None:
            return id(store) not in owned_stores
        return _assignment(statement) in varying

    def sweeps(reload: bool) -> list[_Sweep] | None:
        """The row's sweeps, a value that a later one reads held in registers
        or, with ``reload``, computed again by each sweep that reads it.
        ``None`` when a proof of the values they read fails."""
        bodies: list[list[ast.stmt]] = []
        for index, own in enumerate(statements):
            earlier = [
                statement
                for part in statements[:index]
                for statement in part
                if _assignment(statement) in varying
            ]
            reused = _live_in(own) & {_assignment(statement) for statement in earlier}
            if not reload:
                # No register fragment holds a value of another dtype (a
                # mask, an index): its sweep computes it again from the
                # values that one does.
                earlier = [
                    statement
                    for statement in earlier
                    if types.get(_assignment(statement) or "") not in _FRAGMENT_DTYPES
                ]
                reused &= {_assignment(statement) for statement in earlier}
            again = _slice(earlier, cast("set[str]", reused))
            # A carry holds the next row's value by then, and a load of the
            # row runs again only where the config asks for it.
            if _live_in(again) & carries or (
                not reload and any(_memory_load_calls(statement) for statement in again)
            ):
                return None
            bodies.append([*again, *own])
        result: list[_Sweep] = []
        for index, body in enumerate(bodies):
            features = [
                statement
                for statement in body
                if _is_lane_reduce_marker_assign(statement) is None
                and is_feature(statement)
            ]
            own_row = [
                statement
                for statement in body
                if _assignment(statement) is not None
                and _assignment(statement) not in varying
                and _is_lane_reduce_marker_assign(statement) is None
            ]
            defined = {_assignment(statement) for statement in statements[index]}
            live = {
                name
                for later in bodies[index + 1 :]
                for name in _live_in(later) & defined - marker_names
            }
            stash = live & varying - carries
            if any(types.get(name) not in _FRAGMENT_DTYPES for name in stash):
                return None
            result.append(
                _Sweep(
                    features=features,
                    row=own_row,
                    row_stores=[
                        statement
                        for statement in body
                        if _single_store(statement) is not None
                        and not is_feature(statement)
                    ],
                    markers=[
                        marker
                        for statement in body
                        if (marker := _is_lane_reduce_marker_assign(statement))
                        is not None
                    ],
                    replay_row=[],
                    stash=sorted(stash),
                    row_stash=sorted(
                        name
                        for name in live - varying
                        if types.get(name) == "cutlass.Float32"
                    ),
                )
            )
        for index, sweep in enumerate(result):
            live = _live_in([*sweep.row, *sweep.features, *sweep.row_stores])
            while True:
                before = [
                    (statement, earlier_sweep)
                    for earlier_sweep in result[:index]
                    for statement in earlier_sweep.row
                    if _assignment(statement) not in earlier_sweep.row_stash
                ]
                sweep.replay_row = _slice([statement for statement, _ in before], live)
                # A group holds a value that a replayed condition or index
                # reads (``dot > 0``) rather than compute it again.
                operands = [
                    (name, producer)
                    for statement, producer in before
                    if statement in sweep.replay_row
                    and isinstance(statement, ast.Assign)
                    and (name := _assignment(statement)) is not None
                    and types.get(name) == "cutlass.Float32"
                    and not _floating_literal(statement.value)
                ]
                if options.group_rows == 1 or not operands:
                    break
                name, producer = operands[-1]
                producer.row_stash = sorted({*producer.row_stash, name})
            if options.group_rows > 1 and any(
                _memory_load_calls(statement)
                or (
                    types.get(_assignment(statement) or "") not in _SETUP_TYPES
                    # CUDA decomposition can replace division by a constant with a
                    # reciprocal literal. Re-emitting that same literal is exact and
                    # preserves the original consumer arithmetic, including its type.
                    and not (
                        isinstance(statement, ast.Assign)
                        and _floating_literal(statement.value)
                    )
                )
                for statement in sweep.replay_row
            ):
                return None
        return result

    # The later sweeps as the loop has them: they hold the values they read
    # of the earlier ones in registers.
    row_sweeps = sweeps(False)
    # ``cute_reduction_reloads`` "gmem": a later sweep holds none of the
    # earlier ones' values in registers.  It runs the statements that computed
    # them again, on the row's loads: from the stage under a pipelined
    # schedule, from global memory (the row is still in L2) otherwise.  Three
    # rows keep their registers.  Deferred retirement leaves out the barrier
    # after the last sweep, which a sweep that reads the stage again would
    # bring back.  A value computed from a carry cannot be computed again,
    # because the carry holds the next row's value by then.  And the
    # statements that run again bring what they read into the later sweep:
    # where that fails a proof the holding sweeps pass (a row group replays
    # a value of the row that is no integer), the holding sweeps stay, so
    # every config that compiled before compiles now.
    if (
        layout.block_id in options.reload_blocks
        and options.row_schedule != "serial_deferred"
    ):
        row_sweeps = sweeps(True) or row_sweeps
    if row_sweeps is None:
        return None
    if held and not fits_thread_registers(
        layout.lane_extent
        * (
            len(state)
            + (options.group_rows if options.row_schedule == "batched" else 1)
            * len({name for sweep in row_sweeps for name in sweep.stash})
        ),
        layout.threads,
    ):
        # Registers hold no row's feature loads beside the rest: each row
        # loads them again.
        return None
    terminal_product = (
        _terminal_output_product(
            row_sweeps[-1].features, carries, types, context.tensor_dtypes
        )
        if options.pack_output
        else None
    )
    if options.pack_output and (
        layout.vector_width not in (2, 4, 8) or terminal_product is None
    ):
        return None
    staged_loads = {}
    row_loads = {}
    if options.pipelined:
        candidates = _vector_accesses(
            row_body,
            definitions,
            layout,
            row_name,
            context,
            include_broadcast=True,
        )
        for key, access in candidates.items():
            row_form = _pointer_integer_affine_form(
                access.offset, row_name, context.tensor_strides, set(), ""
            )
            if (
                not access.write
                and row_form is not None
                and (row_form[0] != 0 or (stage_once and access.feature_stride))
                and (
                    not access.feature_stride
                    or context.tensor_alignments.get(access.tensor, 1) >= 16
                )
            ):
                access.once = row_form[0] == 0
                # A row's own value: in the stage where it can be copied there
                # (``cute_reduction_row_values``), as the row's features are.
                staged = access.feature_stride or (
                    options.row_values == "stage"
                    and context.tensor_alignments.get(access.tensor, 1) >= 4
                )
                (staged_loads if staged else row_loads)[key] = access
        for statement in row_body:
            for load in _memory_load_calls(statement):
                key = ast.dump(load)
                if key in candidates:
                    # A contiguous row at a row like row * row gets no window: the
                    # sweep loads it as it would without a stage.
                    continue
                access = _window_access(load, definitions, layout, row_name, context)
                if access is not None and (stage_once or not access.once):
                    staged_loads[key] = access

        def stage_bytes() -> int:
            shared_bytes = sum(
                (1 if access.once else options.pipeline_depth * options.group_rows)
                * _stage_pitch(access, layout)
                * (4 if access.dtype == "cutlass.Float32" else 2)
                for access in staged_loads.values()
            )
            # Each allocation is aligned to 16 bytes; fused reduction scratch
            # needs one FP32 scalar per participating warp and per row/sum.
            return (
                shared_bytes
                + 16 * len(staged_loads)
                + options.group_rows * len(markers) * max(1, layout.threads // 32) * 4
            )

        # Keep the old set of copies when the extra packets do not fit:
        # first leave the sparse input in global memory, then the dense
        # windows too if only the contiguous rows fit.
        for packed in (True, False):
            if stage_bytes() <= options.shared_memory_budget:
                break
            staged_loads = {
                key: access
                for key, access in staged_loads.items()
                if access.window is None or access.window.packed != packed
            }
        if (
            not any(
                access.feature_stride and not access.once
                for access in staged_loads.values()
            )
            or stage_bytes() > options.shared_memory_budget
        ):
            return None
    return _Plan(
        layout,
        lane_name,
        row_loop,
        uniform,
        prefix,
        suffix,
        row_setup,
        row_sweeps,
        sorted(state),
        sorted(carries),
        types,
        replay,
        _vector_accesses(
            all_statements,
            definitions,
            layout,
            row_name,
            context,
        ),
        options.group_rows,
        staged_loads,
        row_loads,
        not exact_row_count or row_count % options.group_rows != 0,
        options.pipeline_depth,
        terminal_product,
    )


def _loop(lane: str, extent: int, body: list[ast.stmt], *, first: int = 0) -> ast.For:
    bounds = f"{first}, {first + extent}" if first else f"{extent}"
    statement = statement_from_string(
        f"for {lane} in cutlass.range_constexpr({bounds}):\n    pass"
    )
    assert isinstance(statement, ast.For)
    statement.body = body
    return statement


def _terminal_output_product(
    consumer: list[ast.stmt],
    carries: set[str],
    types: Mapping[str, str],
    tensor_dtypes: Mapping[str, str],
) -> str | None:
    """Prove a terminal FP32 product whose only remaining users are casts/store.

    Packing must not reassociate an earlier multiply/add, reduce across lanes,
    or change a carried value. The resident proof already establishes disjoint
    output ownership; here the straight-line suffix has no other effects.
    """
    if not consumer or not isinstance(consumer[-1], ast.Expr):
        return None
    store = _single_store(consumer[-1])
    if store is None or len(store.args) != 1:
        return None
    value = store.args[0]
    allowed_casts = {"cutlass.Float16", "cutlass.BFloat16", "cutlass.Float32"}

    def strip_casts(node: ast.expr) -> ast.expr:
        while (
            isinstance(node, ast.Call)
            and call_path_str(node.func) in allowed_casts
            and len(node.args) == 1
            and not node.keywords
        ):
            node = node.args[0]
        return node

    value = strip_casts(value)
    for statement in reversed(consumer[:-1]):
        name = _assignment(statement)
        if (
            name is None
            or name in carries
            or not isinstance(value, ast.Name)
            or value.id != name
        ):
            return None
        assert isinstance(statement, ast.Assign)
        expression = statement.value
        if isinstance(expression, ast.BinOp) and isinstance(expression.op, ast.Mult):
            if types.get(name) != "cutlass.Float32" or any(
                _dtype(operand, types, tensor_dtypes) != "cutlass.Float32"
                for operand in (expression.left, expression.right)
            ):
                return None
            return name
        stripped = strip_casts(expression)
        if stripped is expression:
            return None
        value = stripped
    return None


def _packed_terminal_body(
    body: list[ast.stmt],
    component: str,
    width: int,
    product_name: str | None,
    new_var: Callable[[str], str],
    index_name: str,
) -> list[ast.stmt]:
    """Pair only the proven terminal product; keep each preceding scalar DAG."""
    assert product_name is not None and width in (2, 4, 8)
    # Vector I/O has already replaced feature addresses with the chunk base.
    # Do not keep a renamed, otherwise dead scalar coordinate in each lane.
    if not any(
        index_name in _reads(statement)
        for statement in body
        if _assignment(statement) != index_name
    ):
        body = [statement for statement in body if _assignment(statement) != index_name]
    matches = [
        index
        for index, statement in enumerate(body)
        if _assignment(statement) == product_name
    ]
    assert len(matches) == 1
    split = matches[0]
    product = body[split]
    assert isinstance(product, ast.Assign) and isinstance(product.value, ast.BinOp)
    assert isinstance(product.value.op, ast.Mult)
    names = {name for statement in body if (name := _assignment(statement)) is not None}
    result: list[ast.stmt] = []
    for first in range(0, width, 2):
        mappings = [
            {name: new_var(f"packed_output_{lane}_{name}") for name in sorted(names)}
            for lane in (first, first + 1)
        ]

        def lane_copy(
            statement: ast.AST,
            lane: int,
            first: int = first,
            mappings: list[dict[str, str]] = mappings,
        ) -> ast.stmt:
            copied = _clone(statement)
            ast_rename(copied, mappings[lane])

            class Component(ast.NodeTransformer):
                def visit_Name(self, node: ast.Name) -> ast.expr:
                    return ast.Constant(first + lane) if node.id == component else node

            return cast("ast.stmt", Component().visit(copied))

        for lane in (0, 1):
            result.extend(lane_copy(statement, lane) for statement in body[:split])
        products = [lane_copy(product, lane) for lane in (0, 1)]
        assert all(
            isinstance(statement, ast.Assign) and isinstance(statement.value, ast.BinOp)
            for statement in products
        )
        expressions = [
            cast("ast.BinOp", cast("ast.Assign", statement).value)
            for statement in products
        ]
        result.append(
            statement_from_string(
                f"{mappings[0][product_name]}, {mappings[1][product_name]} = cute.arch.mul_packed_f32x2("
                f"({ast.unparse(expressions[0].left)}, {ast.unparse(expressions[1].left)}), "
                f"({ast.unparse(expressions[0].right)}, {ast.unparse(expressions[1].right)}), rnd='rn', ftz=False)"
            )
        )
        for lane in (0, 1):
            result.extend(lane_copy(statement, lane) for statement in body[split + 1 :])
    return result


def _feature_loop(
    plan: _Plan,
    body: list[ast.stmt],
    new_var: Callable[[str], str],
    *,
    pack_output: bool = False,
) -> list[ast.stmt]:
    """Run ``body`` for the features of a thread, the vectors that every
    thread has, and then the last one, which the first threads have."""
    layout = plan.layout
    chunks = layout.lane_extent // layout.vector_width
    whole = layout.feature_extent // (layout.threads * layout.vector_width)
    return [
        _feature_chunks(
            plan,
            [*map(_clone, body)] if first else body,
            new_var,
            first,
            count,
            pack_output=pack_output,
        )
        for first, count in ((0, whole), (whole, chunks - whole))
        if count
    ]


def _feature_chunks(
    plan: _Plan,
    body: list[ast.stmt],
    new_var: Callable[[str], str],
    first: int,
    count: int,
    *,
    pack_output: bool,
) -> ast.For:
    layout = plan.layout
    width = layout.vector_width
    partial = (first + count) * layout.threads * width > layout.feature_extent

    def guarded(index: str, statements: list[ast.stmt]) -> list[ast.stmt]:
        if not partial:
            return statements
        guard = statement_from_string(
            f"if {index} < {layout.feature_extent}:\n    pass"
        )
        assert isinstance(guard, ast.If)
        guard.body = statements
        return [guard]

    if width == 1:
        return _loop(
            plan.lane_name,
            count,
            guarded(feature_index_expression(layout, plan.lane_name), body),
            first=first,
        )
    chunk, component, base = (
        new_var(name) for name in ("resident_chunk", "resident_lane", "resident_base")
    )
    lane = statement_from_string(f"{plan.lane_name} = {chunk} * {width} + {component}")
    start = statement_from_string(
        f"{base} = {feature_index_expression(layout, f'({chunk} * {width})')}"
    )
    if partial and layout.feature_extent % width:
        # The row ends inside a vector.
        body = guarded(f"{base} + {component}", body)
        return _loop(
            chunk, count, [start, _loop(component, width, [lane, *body])], first=first
        )
    before: list[ast.stmt] = []
    after: list[ast.stmt] = []
    rewritten: list[ast.stmt] = [lane]
    for statement in body:
        call = (
            statement.value
            if isinstance(statement, (ast.Assign, ast.Expr))
            and isinstance(statement.value, ast.Call)
            else None
        )
        access = plan.vector_accesses.get(ast.dump(call)) if call else None
        if access is None:
            rewritten.append(statement)
            continue
        fragment = new_var("resident_copy")
        expression = _freeze_definition(
            access.offset,
            {layout.index_name: ast.Name(id=base, ctx=ast.Load())},
        )
        assert expression is not None
        offset = ast.unparse(expression)
        if access.write:
            assert isinstance(statement, ast.Expr) and isinstance(call, ast.Call)
            before.append(
                statement_from_string(
                    f"{fragment} = cute.make_rmem_tensor({width}, {access.dtype})"
                )
            )
            rewritten.append(
                statement_from_string(
                    f"{fragment}[{component}] = {access.dtype}({ast.unparse(call.args[0])})"
                )
            )
            after.append(
                statement_from_string(
                    f"_cute_resident_store_vector({access.tensor}, {offset}, {fragment}, {width})"
                )
            )
        else:
            assert isinstance(statement, ast.Assign)
            before.append(
                statement_from_string(
                    f"{fragment} = _cute_resident_load_vector({access.tensor}, {offset}, {width})"
                )
            )
            assignment = _clone(statement)
            assert isinstance(assignment, ast.Assign)
            assignment.value = ast.parse(f"{fragment}[{component}]", mode="eval").body
            rewritten.append(assignment)
    vectors = [
        *before,
        *(
            _packed_terminal_body(
                rewritten,
                component,
                width,
                plan.terminal_product,
                new_var,
                layout.index_name,
            )
            if pack_output
            else [_loop(component, width, rewritten)]
        ),
        *after,
    ]
    return _loop(chunk, count, [start, *guarded(base, vectors)], first=first)


def _packet_width(dtype: str) -> int:
    """Elements in one 16-byte copy."""
    return 4 if dtype == "cutlass.Float32" else 8


def _stage_width(span: int, dtype: str) -> int:
    """The elements one staged copy moves: 16 bytes of them, the whole of a
    shorter row, or fewer when no whole number of those fills the row (70
    FP32 features in copies of 8 bytes)."""
    width = min(span, _packet_width(dtype))
    while span % width:
        width //= 2
    return width


def _stage_pitch(access: _VectorAccess, layout: ResidentReductionLayout) -> int:
    """The elements between two rows of the stage: each starts where a copy of
    16 bytes and a vector load can.  With vectors of 4, 380 FP32 features need no
    gap, and 70 are followed by two free elements.  Rows shorter than the wider
    of the two keep their length, and are copied in smaller pieces."""
    span = access.staged_elements(layout.feature_extent)
    width = max(_packet_width(access.dtype), layout.vector_width)
    return -(-span // width) * width if span > width else span


def _stage_group(
    plan: _Plan,
    shared: Mapping[str, str],
    first_row: str,
    slot: str,
    end: str,
    new_var: Callable[[str], str],
    *,
    once: bool = False,
) -> list[ast.stmt]:
    """Copy a row group into its slot; with ``once``, the features that every
    row reads into theirs."""
    tid = "cutlass.Int32(cute.arch.thread_idx()[0])"
    result: list[ast.stmt] = []
    for key, access in plan.staged_loads.items():
        if access.once != once:
            continue
        relative = new_var("resident_stage_row")
        span = access.staged_elements(plan.layout.feature_extent)
        width = _stage_width(span, access.dtype)
        # One thread copies a row's own value, the threads share its features.
        shares = bool(access.feature_stride)
        column = new_var("resident_stage_column") if shares else "0"
        offset = _row_offset(
            plan, access, f"({first_row}) + cutlass.Int64({relative})", column
        )
        # A window's last copy may reach past the last element of the tensor.
        helper, bound = (
            ("_cute_resident_copy_async", "")
            if access.window is None
            else ("_cute_resident_copy_within", f", {access.extent}")
        )
        copy = statement_from_string(
            f"{helper}({access.tensor}, {shared[key]}, "
            f"{offset}, cutlass.Int32((({slot}) * {plan.group_rows} + "
            f"{relative}) * {_stage_pitch(access, plan.layout)}) + {column}, "
            f"{width}{bound})"
        )
        chunk = new_var("resident_stage_chunk") if shares else ""
        conditional = statement_from_string(
            f"if {f'{column} < {span}' if shares else f'{tid} == 0'}:\n    pass"
        )
        assert isinstance(conditional, ast.If)
        conditional.body = [copy]
        row_body: list[ast.stmt] = [
            conditional
            if not shares
            else _loop(
                chunk,
                (span + plan.layout.threads * width - 1)
                // (plan.layout.threads * width),
                [
                    statement_from_string(
                        f"{column} = ({tid} + cutlass.Int32({chunk}) * "
                        f"{plan.layout.threads}) * {width}"
                    ),
                    conditional,
                ],
            )
        ]
        if plan.partial_rows and not once:
            active = statement_from_string(
                f"if ({first_row}) + cutlass.Int64({relative}) < ({end}):\n    pass"
            )
            assert isinstance(active, ast.If)
            active.body = row_body
            row_body = [active]
        result.append(_loop(relative, 1 if once else plan.group_rows, row_body))
    return result


def _row_offset(plan: _Plan, access: _VectorAccess, row: str, column: str) -> str:
    """The offset of ``access`` at an Int64 ``row`` and a feature, or an
    element of its window."""
    assert isinstance(plan.row_loop.target, ast.Name)
    window = access.window
    # For a packed stage the column names the first feature of a packet,
    # not the distance from the window's start in the input. The copy
    # checks the resulting address for bounds and alignment as usual.
    offset = _freeze_definition(
        access.offset
        if window is None or window.packed
        else ast.parse(
            f"cutlass.Int32({window.base}) + {window.first} + {plan.layout.index_name}",
            mode="eval",
        ).body,
        {
            plan.row_loop.target.id: ast.parse(
                f"cutlass.Int32({row})", mode="eval"
            ).body,
            plan.layout.index_name: ast.parse(column, mode="eval").body,
        },
    )
    assert offset is not None
    return ast.unparse(offset)


class _RowValues:
    """The rows' own values of a pipelined schedule (a row's scale) that no
    stage holds, loaded into registers while the rows before theirs run, as
    the stage's copies are: under ``cute_reduction_row_values`` "register",
    and for a value that the stage cannot take.

    The stage waits for a copy by one thread, the registers for a load by
    every thread.  Registers are faster as a rule: LayerNorm's and RMSNorm's
    backward on a B200, 77 seeds of six kernels, each with both: 1.09x by
    geometric mean, 0.86x to 1.27x.  They lose on four seeds, all of 2560
    bf16 features (20.5 us against 17.9 us for four rows at a time over 320
    threads)."""

    def __init__(self, plan: _Plan, new_var: Callable[[str], str]) -> None:
        self.plan = plan
        self.rows = plan.group_rows
        self.ahead = (plan.pipeline_depth - 1) * plan.group_rows
        self.held = {key: new_var("resident_row_ahead") for key in plan.row_loads}
        self.incoming = {key: new_var("resident_row_next") for key in plan.row_loads}
        self.index = new_var("resident_row_slot") if plan.row_loads else ""
        self.row = new_var("resident_row_loaded") if plan.row_loads else ""

    def declarations(self) -> list[ast.stmt]:
        return [
            statement_from_string(
                f"{fragment} = cute.make_rmem_tensor({size}, {self.plan.row_loads[key].dtype})"
            )
            for fragments, size in ((self.held, self.ahead), (self.incoming, self.rows))
            for key, fragment in fragments.items()
        ]

    def load(
        self, fragments: Mapping[str, str], count: int, first_row: str, end: str
    ) -> list[ast.stmt]:
        """Load the values of ``count`` rows from ``first_row``, and the last
        row's again for those that the loop does not have.

        A register that is only loaded where its row exists is undefined on the
        other path, and ptxas then moves it under the load's predicate:
        ``@P0 R2UR UR7, R35`` for ``held[0] = incoming[0]``.  With two groups of
        four rows P0 held the predicate of the next group by then, and the
        second group read the first one's values."""
        if not fragments:
            return []
        row = f"({first_row}) + cutlass.Int64({self.index})"
        return [
            _loop(
                self.index,
                count,
                [
                    statement_from_string(
                        f"{self.row} = {row} if {row} < ({end}) else ({end}) - 1"
                    ),
                    *(
                        statement_from_string(
                            f"{fragment}[{self.index}] = ({access.tensor}.iterator + "
                            f"{_row_offset(self.plan, access, self.row, '0')}).load()"
                        )
                        for key, fragment in fragments.items()
                        for access in [self.plan.row_loads[key]]
                    ),
                ],
            )
        ]

    def load_first(self, begin: str, end: str) -> list[ast.stmt]:
        """The values that the first row group finds, defined for a loop
        without a row as well."""
        loads = self.load(self.held, self.ahead, begin, end)
        if not loads:
            return []
        first = statement_from_string(f"if ({begin}) < ({end}):\n    pass")
        assert isinstance(first, ast.If)
        first.body = loads
        first.orelse = [
            _loop(
                self.index,
                self.ahead,
                [
                    statement_from_string(
                        f"{fragment}[{self.index}] = {self.plan.row_loads[key].dtype}(0)"
                    )
                    for key, fragment in self.held.items()
                ],
            )
        ]
        return [first]

    def advance(self) -> list[ast.stmt]:
        """The next row group's values take the place of this one's."""
        return [
            _loop(self.index, count, body)
            for count, body in (
                (
                    self.ahead - self.rows,
                    [
                        statement_from_string(
                            f"{held}[{self.index}] = {held}[{self.index} + {self.rows}]"
                        )
                        for held in self.held.values()
                    ],
                ),
                (
                    self.rows,
                    [
                        statement_from_string(
                            f"{held}[{self.ahead - self.rows} + {self.index}] = "
                            f"{self.incoming[key]}[{self.index}]"
                        )
                        for key, held in self.held.items()
                    ],
                ),
            )
            if count and body
        ]


def _shared_loads(
    plan: _Plan,
    statements: list[ast.stmt],
    shared: Mapping[str, str],
    held: Mapping[str, str],
    slot: str,
    relative: str,
) -> list[ast.stmt]:
    """``statements`` with the loads that the schedule ran ahead of the row
    read from where it left them (``_stage_group``, ``_RowValues``)."""
    result = []
    for statement in statements:
        statement = _clone(statement)
        for load in _memory_load_calls(statement):
            key = ast.dump(load)
            access = plan.staged_loads.get(key)
            if key in held:
                _replace(statement, load, f"{held[key]}[{relative}]")
            elif access is not None:
                pitch = _stage_pitch(access, plan.layout)
                column = (
                    access.window.position
                    if access.window is not None
                    else plan.layout.index_name
                    if access.feature_stride
                    else "0"
                )
                offset = ast.parse(
                    f"cutlass.Int32({column})"
                    if access.once
                    else f"cutlass.Int32(({slot} * {plan.group_rows} + {relative}) * {pitch})"
                    f" + cutlass.Int32({column})",
                    mode="eval",
                ).body
                staged = _replace(
                    statement,
                    load,
                    f"({shared[key]}.iterator + {ast.unparse(offset)}).load()",
                )
                if access.feature_stride and (
                    access.window is None or access.window.packed
                ):
                    plan.vector_accesses[ast.dump(staged)] = _VectorAccess(
                        shared[key], offset, access.dtype, False, 1
                    )
        result.append(statement)
    return result


def _replace(statement: ast.stmt, call: ast.Call, expression: str) -> ast.expr:
    """Put ``expression`` in the place of ``call`` in ``statement``."""
    value = ast.parse(expression, mode="eval").body

    class Replacement(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.AST:
            return value if node is call else self.generic_visit(node)

    Replacement().visit(statement)
    return value


def _local_tree_update(
    lane: str, extent: int, value: str, fragment: str, result: str
) -> list[ast.stmt]:
    """Combine adjacent complete subtrees using logarithmic temporary storage.

    Every branch is resolved while unrolling the complete feature fragment.
    Slot k retains its left subtree until the corresponding right subtree is
    complete. Only the last feature writes the final sum. This reassociates
    the local FP32 sum; cross-row carries and the CTA reduction are unchanged.
    """
    # Preserve the positive-zero sum identity, including an all-negative-zero
    # fragment and the one-element case. Reassociation alone need not do so.
    body: list[ast.stmt] = [
        statement_from_string(f"{result} = cutlass.Float32(0) + {value}")
    ]
    for level in reversed(range(extent.bit_length() - 1)):
        half = 1 << level
        branch = statement_from_string(
            f"if cutlass.const_expr(({lane} % {2 * half}) < {half}):\n"
            f"    {fragment}[{level}] = {value}\n"
            f"else:\n    pass"
        )
        assert isinstance(branch, ast.If)
        branch.orelse = [
            statement_from_string(f"{value} = {fragment}[{level}] + {value}"),
            *body,
        ]
        body = [branch]
    return body


def _emit(
    plan: _Plan,
    new_var: Callable[[str], str],
    options: ResidentReductionOptions,
) -> list[ast.stmt]:
    lane = plan.lane_name
    extent = plan.layout.lane_extent
    rows = plan.group_rows
    serial = options.row_schedule != "batched"
    deferred = options.row_schedule == "serial_deferred"
    stored_rows = 1 if serial else rows
    depth = plan.pipeline_depth
    group, relative = new_var("resident_row_group"), new_var("resident_row")
    assert isinstance(plan.row_loop.target, ast.Name)
    row_name = plan.row_loop.target.id
    row_index = lane if serial else f"{relative} * {extent} + {lane}"
    row_storage_index = "0" if serial else relative
    shared = {key: new_var("resident_shared") for key in plan.staged_loads}
    slot = new_var("resident_slot")
    state = {name: new_var("resident_state") for name in plan.state_names}
    stash = {name: new_var("resident_value") for name in plan.stashed("stash")}
    row_stash = {
        name: new_var("resident_row_value") for name in plan.stashed("row_stash")
    }
    # The per-thread folds and the CTA's sums of each sweep that adds terms.
    folds = {
        index: (new_var("resident_partials"), new_var("resident_sums"))
        for index, sweep in enumerate(plan.sweeps)
        if sweep.markers
    }
    declarations = [
        statement_from_string(f"{fragment} = cute.make_rmem_tensor({size}, {dtype})")
        for fragment, size, dtype in [
            *((name, extent, "cutlass.Float32") for name in state.values()),
            *(
                (fragment, stored_rows * extent, plan.dtypes[name])
                for name, fragment in stash.items()
            ),
            *((name, stored_rows, "cutlass.Float32") for name in row_stash.values()),
            *(
                (
                    partials,
                    stored_rows * len(plan.sweeps[index].markers),
                    "cutlass.Float32",
                )
                for index, (partials, _sums) in folds.items()
            ),
        ]
    ]
    # Two sums that depend on each other retire each other's scratch: the
    # threads that publish the terms of one have read the other.  A single
    # sum's readers need a barrier of their own before the next group
    # publishes into it (``_cute_resident_sums``).
    chained = not serial and len(folds) > 1
    scratch = (
        {index: new_var("resident_reduce_shared") for index in folds}
        if serial or chained
        else {}
    )
    declarations.extend(
        statement_from_string(
            f"{name} = cutlass.utils.SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_layout({rows * len(plan.sweeps[index].markers) * max(1, plan.layout.threads // 32)}))"
        )
        for index, name in scratch.items()
    )
    for key, access in plan.staged_loads.items():
        size = _stage_pitch(access, plan.layout) * (1 if access.once else depth * rows)
        declarations.append(
            statement_from_string(
                f"{shared[key]} = cute.make_tensor(cute.arch.alloc_smem("
                f"{access.dtype}, {size}, alignment=16), cute.make_layout({size}))"
            )
        )
    row_values = _RowValues(plan, new_var)
    declarations.extend(row_values.declarations())
    init = [*map(_clone, plan.prefix)]
    init.extend(
        statement_from_string(f"{fragment}[{lane}] = {name}")
        for name, fragment in state.items()
    )
    row_assignment = statement_from_string(
        f"{row_name} = cutlass.Int32({group} + cutlass.Int64({relative}))"
    )
    row_sweeps: list[list[ast.stmt]] = []
    for position, sweep in enumerate(plan.sweeps):
        # Between the sweeps of a group, registers hold what the later ones
        # read: the values of a feature, those of the row, and the sums.
        row: list[ast.stmt] = [_clone(row_assignment)]
        # (a sum may add another one, the same for each feature)
        row_live = _live_in(
            [*sweep.replay_row, *sweep.row, *sweep.features, *sweep.row_stores]
        ) | {marker.input_name for marker in sweep.markers}
        row.extend(
            statement_from_string(f"{name} = {fragment}[{row_storage_index}]")
            for name, fragment in row_stash.items()
            if name in row_live
        )
        for index, (_partials, sums) in folds.items():
            if index >= position:
                continue
            markers = plan.sweeps[index].markers
            row.extend(
                statement_from_string(
                    f"{marker.result_var} = cutlass.Float32({sums}[{offset if serial else f'{relative} * {len(markers)} + {offset}'}])"
                )
                for offset, marker in enumerate(markers)
                if marker.result_var in row_live
            )
        # (behind the sums and values of this row, which it may read)
        row.extend(map(_clone, sweep.replay_row))
        row.extend(
            _shared_loads(plan, sweep.row, shared, row_values.held, slot, relative)
        )
        row.extend(
            statement_from_string(f"{row_stash[name]}[{row_storage_index}] = {name}")
            for name in sweep.row_stash
        )
        if sweep.row_stores:
            owner = statement_from_string(
                "if cutlass.Int32(cute.arch.thread_idx()[0]) == 0:\n    pass"
            )
            assert isinstance(owner, ast.If)
            owner.body = [_clone(statement) for statement in sweep.row_stores]
            row.append(owner)
        accumulators = {
            marker.result_var: new_var("resident_sum") for marker in sweep.markers
        }
        tree_fragments = (
            {marker.result_var: new_var("resident_tree") for marker in sweep.markers}
            if options.local_tree and extent > 1
            else {}
        )
        declarations.extend(
            statement_from_string(
                f"{fragment} = cute.make_rmem_tensor({extent.bit_length() - 1}, cutlass.Float32)"
            )
            for fragment in tree_fragments.values()
        )
        row.extend(
            statement_from_string(f"{name} = cutlass.Float32(0)")
            for name in accumulators.values()
        )
        updated = {_assignment(statement) for statement in sweep.features}
        live = _live_in([*plan.replay_prefix, *sweep.features]) | (
            {marker.input_name for marker in sweep.markers} - updated
        )
        features = [
            statement_from_string(f"{name} = {fragment}[{lane}]")
            for name, fragment in state.items()
            if name in live
        ]
        features.extend(map(_clone, plan.replay_prefix))
        features.extend(
            statement_from_string(f"{name} = {fragment}[{row_index}]")
            for name, fragment in stash.items()
            if name in live
        )
        features.extend(
            _shared_loads(plan, sweep.features, shared, row_values.held, slot, relative)
        )
        features.extend(
            statement_from_string(f"{state[name]}[{lane}] = {name}")
            for name in plan.carry_names
            if name in updated
        )
        features.extend(
            statement_from_string(f"{stash[name]}[{row_index}] = {name}")
            for name in sweep.stash
        )
        for marker in sweep.markers:
            accumulator = accumulators[marker.result_var]
            if options.local_tree:
                value = new_var("resident_tree_value")
                features.append(statement_from_string(f"{value} = {marker.input_name}"))
                features.extend(
                    _local_tree_update(
                        lane,
                        extent,
                        value,
                        tree_fragments.get(marker.result_var, ""),
                        accumulator,
                    )
                )
            else:
                features.append(
                    statement_from_string(
                        f"{accumulator} = {accumulator} + {marker.input_name}"
                    )
                )
        if sweep.features or sweep.markers:
            row.extend(
                _feature_loop(
                    plan,
                    features,
                    new_var,
                    pack_output=options.pack_output
                    and position == len(plan.sweeps) - 1,
                )
            )
        if sweep.markers:
            partials = folds[position][0]
            row.extend(
                statement_from_string(
                    f"{partials}[{offset if serial else f'{relative} * {len(sweep.markers)} + {offset}'}] = {accumulators[marker.result_var]}"
                )
                for offset, marker in enumerate(sweep.markers)
            )
        row_sweeps.append(row)
    row_loop = _clone(plan.row_loop)
    assert isinstance(row_loop, ast.For) and isinstance(row_loop.iter, ast.Call)
    row_loop.target = ast.Name(id=group, ctx=ast.Store())
    bounds = row_loop.iter.args[:2]
    if len(bounds) == 1:
        bounds.insert(0, ast.Constant(value=0))
    # Evaluate the original final Int32 bounds before widening the scheduler.
    # A grouped increment or a speculative next-row guard can cross INT32_MAX,
    # even though every original row is representable. Only active rows narrow
    # back to the original type before evaluating their unchanged arithmetic.
    bounds = [
        ast.parse(f"cutlass.Int64({ast.unparse(bound)})", mode="eval").body
        for bound in bounds
    ]
    row_loop.iter.args = [*bounds, ast.Constant(value=rows)]
    begin, end = (ast.unparse(bound) for bound in bounds)

    def active(body: list[ast.stmt]) -> list[ast.stmt]:
        """``body`` for the rows of a group that the loop has."""
        if not plan.partial_rows:
            return body
        guard = statement_from_string(
            f"if {group} + cutlass.Int64({relative}) < ({end}):\n    pass"
        )
        assert isinstance(guard, ast.If)
        guard.body = body
        return [guard]

    row_loop.body = []
    if serial:
        serial_body: list[ast.stmt] = []
        for position, row in enumerate(row_sweeps):
            serial_body.extend(row)
            if position in folds:
                partials, sums = folds[position]
                serial_body.append(
                    statement_from_string(
                        f"{sums} = _cute_resident_sums_disjoint({partials}, {plan.layout.threads}, {scratch[position]}, {relative})"
                    )
                )
                if not deferred:
                    serial_body.append(
                        statement_from_string("cute.arch.sync_threads()")
                    )
        row_loop.body.append(_loop(relative, rows, active(serial_body)))
    else:
        if plan.partial_rows:
            # A row past the end adds nothing to its sums, which the CTA's
            # threads still combine with the other rows'.
            for position, (partials, _sums) in folds.items():
                index = new_var("resident_partial_index")
                row_loop.body.append(
                    _loop(
                        index,
                        rows * len(plan.sweeps[position].markers),
                        [
                            statement_from_string(
                                f"{partials}[{index}] = cutlass.Float32(0)"
                            )
                        ],
                    )
                )
        for position, row in enumerate(row_sweeps):
            row_loop.body.append(_loop(relative, rows, active(row)))
            if position in folds:
                partials, sums = folds[position]
                row_loop.body.append(
                    statement_from_string(
                        f"{sums} = _cute_resident_sums_disjoint({partials}, {plan.layout.threads}, {scratch[position]}, 0)"
                        if chained
                        else f"{sums} = _cute_resident_sums({partials}, {plan.layout.threads})"
                    )
                )
    prologue: list[ast.stmt] = []
    if shared:
        # Keep the depth-two AST and variable allocation order unchanged.
        # Deeper rings prefill D-1 guarded groups; all threads commit a group,
        # including threads with no copy, so each wait has the same age.
        initial_row, initial_slot = begin, "0"
        initial = new_var("resident_prefetch_initial") if depth > 2 else None
        if initial is not None:
            initial_row = new_var("resident_prefetch_row")
            initial_slot = new_var("resident_prefetch_slot")
        initial_stage = statement_from_string(
            f"if ({initial_row}) < ({end}):\n    pass"
        )
        assert isinstance(initial_stage, ast.If)
        initial_stage.body = [
            *_stage_group(plan, shared, initial_row, initial_slot, end, new_var),
            statement_from_string("cute.arch.cp_async_commit_group()"),
        ]
        prologue = [statement_from_string(f"{slot} = cutlass.Int32(0)"), initial_stage]
        if once := _stage_group(plan, shared, "0", "0", end, new_var, once=True):
            # In the first group of copies, which the first row waits for.
            stage_once = statement_from_string(f"if ({begin}) < ({end}):\n    pass")
            assert isinstance(stage_once, ast.If)
            stage_once.body = once
            prologue.insert(1, stage_once)
        prologue[1:1] = row_values.load_first(begin, end)
        if initial is not None:
            prologue[-1] = _loop(
                initial,
                depth - 1,
                [
                    statement_from_string(
                        f"{initial_row} = ({begin}) + cutlass.Int64({initial}) * {rows}"
                    ),
                    statement_from_string(f"{initial_slot} = cutlass.Int32({initial})"),
                    initial_stage,
                ],
            )
        lookahead = (depth - 1) * rows
        next_slot = (
            f"1 - {slot}"
            if depth == 2
            else f"({slot} + cutlass.Int32({depth - 1})) % cutlass.Int32({depth})"
        )
        next_stage = statement_from_string(
            f"if ({group} + {lookahead}) < ({end}):\n    pass\nelse:\n    pass"
        )
        assert isinstance(next_stage, ast.If)
        next_stage.body = [
            *_stage_group(
                plan, shared, f"{group} + {lookahead}", next_slot, end, new_var
            ),
            statement_from_string("cute.arch.cp_async_commit_group()"),
            statement_from_string(f"cute.arch.cp_async_wait_group({depth - 1})"),
        ]
        next_stage.orelse = [statement_from_string("cute.arch.cp_async_wait_group(0)")]
        # The next group's copies may land in a slot once every thread has
        # read it: after the barrier of the last sum when only the sweeps
        # before it read the stage.
        # (one warp combines its sums without a barrier)
        retired = (deferred or (chained and plan.layout.threads > 32)) and not any(
            access is not None and not access.once
            for sweep in plan.sweeps[max(folds) + 1 :]
            for statement in (*sweep.row, *sweep.features)
            for load in _memory_load_calls(statement)
            for access in [plan.staged_loads.get(ast.dump(load))]
        )
        row_loop.body = [
            *row_values.load(row_values.incoming, rows, f"{group} + {lookahead}", end),
            next_stage,
            statement_from_string("cute.arch.sync_threads()"),
            *row_loop.body,
            *([] if retired else [statement_from_string("cute.arch.sync_threads()")]),
            statement_from_string(
                f"{slot} = cutlass.Int32(1) - {slot}"
                if depth == 2
                else f"{slot} = ({slot} + cutlass.Int32(1)) % cutlass.Int32({depth})"
            ),
            *row_values.advance(),
        ]
    live = _live_in([*plan.replay_prefix, *plan.suffix])
    suffix = [
        statement_from_string(f"{name} = {fragment}[{lane}]")
        for name, fragment in state.items()
        if name in live
    ]
    suffix.extend(map(_clone, plan.replay_prefix))
    suffix.extend(map(_clone, plan.suffix))
    return [
        *declarations,
        *map(_clone, plan.uniform),
        *_feature_loop(plan, init, new_var),
        *map(_clone, plan.row_setup),
        *prologue,
        row_loop,
        *_feature_loop(plan, suffix, new_var),
    ]


def materialize_resident_reductions(
    body: list[ast.AST],
    *,
    layouts: Mapping[str, ResidentReductionLayout],
    context: ResidentPassContext,
    options: ResidentReductionOptions,
    require_proof: bool = False,
) -> list[ast.AST]:
    rename_groups = context.rename_groups
    result: list[ast.AST] = []
    materialized: set[str] = set()
    for index, statement in enumerate(body):
        layout = (
            layouts.get(statement.target.id)
            if isinstance(statement, ast.For) and isinstance(statement.target, ast.Name)
            else None
        )
        if layout is None:
            result.append(statement)
            continue
        cloned = _clone(statement)
        ast_rename(cloned, rename_groups)
        assert isinstance(cloned, ast.For)
        prelude = [_clone(node) for node in body[:index]]
        for node in prelude:
            ast_rename(node, rename_groups)
        names = [_assignment(node) for node in prelude if isinstance(node, ast.Assign)]
        if (
            not _known_region(prelude)
            or len(names) != len(set(names))
            or set(names) & set(context.tensor_dtypes)
        ):
            result.append(statement)
            continue
        definitions = _definitions(
            prelude,
            set(),
            {
                name: ast.Constant(value=value)
                for name, value in context.constexpr_values.items()
            },
        )
        if definitions is None:
            result.append(statement)
            continue
        # (of the loop as it stands, with the masks that the trimmed one folds)
        escapes = {
            rename_groups.get(name, name)
            for later in body[index + 1 :]
            for name in _reads(later)
        } & _binding_write_roots(cloned)
        whole = _whole_vector_lanes(cloned, layout)
        if whole is None or escapes:
            result.append(statement)
            continue
        cloned, layout = whole
        plan = None
        # (``cute_reduction_repeated_loads``; a load per row where a thread has
        # no registers for the block's)
        for hoist in (True, False) if options.repeated_loads == "block" else (False,):
            plan = _plan(cloned, layout, context, definitions, options, hoist=hoist)
            if plan is not None:
                break
        if plan is None:
            result.append(statement)
        else:
            result.extend(_emit(plan, context.new_var, options))
            materialized.add(plan.lane_name)
    if require_proof and materialized != layouts.keys():
        raise exc.BackendUnsupported(
            "cute",
            "resident reduction could not prove rectangular independent FP32 carries",
        )
    return result
