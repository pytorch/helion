"""Conservative scalar AST recipes for CuTe collective operand staging.

The caller supplies a dominating statement sequence and the names available at
the replay site, including every coordinate it intends to replace.  This module
does not prove that moving a recipe across a control-flow or alias boundary is
legal; the caller must keep the replay in the same proven memory/control region.
"""

from __future__ import annotations

import ast
import dataclasses
from typing import TYPE_CHECKING
from typing import TypeVar
from typing import cast

from ..ast_extension import ExtendedAST
from ._ast_pass_utils import call_path
from ._ast_pass_utils import cutlass_scalar_type
from ._ast_pass_utils import names_read as _read_names

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Mapping
    from collections.abc import Sequence

_NUMERIC_TYPES = frozenset(
    {
        "Boolean",
        "Int8",
        "Int16",
        "Int32",
        "Int64",
        "Uint8",
        "Uint16",
        "Uint32",
        "Uint64",
        "BFloat16",
        "Float16",
        "Float32",
        "Float64",
        "Float8E4M3FN",
        "Float8E5M2",
        "Float8E8M0FNU",
        "Float4E2M1FN",
    }
)
_MATH_CALLS = frozenset(
    {
        "abs",
        "absf",
        "acos",
        "acosh",
        "asin",
        "asinh",
        "atan",
        "atan2",
        "atanh",
        "ceil",
        "copysign",
        "cos",
        "cosh",
        "div",
        "erf",
        "erfc",
        "exp",
        "exp2",
        "expm1",
        "fabs",
        "floor",
        "fma",
        "fmax",
        "fmin",
        "fmod",
        "isfinite",
        "isinf",
        "isnan",
        "ldexp",
        "log",
        "log1p",
        "log2",
        "log10",
        "max",
        "min",
        "pow",
        "rcp",
        "roundeven",
        "rsqrt",
        "sin",
        "sinh",
        "sqrt",
        "tan",
        "tanh",
        "trunc",
    }
)
_INDEX_CALLS = frozenset(
    {
        "block_idx",
        "thread_idx",
        "lane_idx",
        "warp_idx",
        "block_dim",
        "grid_dim",
        "cluster_idx",
        "cluster_dim",
        "cluster_rank",
    }
)
_OPERATOR_CALLS = frozenset(
    {
        "abs",
        "add",
        "and_",
        "eq",
        "floordiv",
        "ge",
        "gt",
        "invert",
        "le",
        "lshift",
        "lt",
        "mod",
        "mul",
        "ne",
        "neg",
        "not_",
        "or_",
        "pos",
        "pow",
        "rshift",
        "sub",
        "truediv",
        "xor",
    }
)
_BUILTINS = frozenset({"abs", "bool", "float", "int", "max", "min", "round"})
# Quantized decode helpers from ``quantized_helpers.py``: side-effect-free PTX
# ``cvt`` inline asm over a register operand, so a call may be replayed or moved
# across lane-loop scopes.
PURE_DECODE_HELPERS = frozenset(
    {
        "_cute_float4_e2m1fn_x16_dot_float32",
        "_cute_float4_e2m1fn_x2_to_float32",
        "_cute_fp8e4m3fn_to_float32",
        "_cute_fp8e4m3fn_x2_to_float32",
    }
)
# Those whose value has the type that their operands share: torch.fmax and
# torch.fmin (``_cute_numeric_extremum``) among them.
OPERAND_TYPED_HELPERS = frozenset(
    {
        "_cute_copysign",
        "_cute_gelu_erf_exact_f32x2",
        "_cute_hypot",
        "_cute_numeric_extremum",
        "_cute_python_mod",
    }
)
# Every pure helper generated code may call: the decode helpers, Python's
# modulo, the trace-time numeric conversion at a dynamic if-join
# (``join_cast.py``), the bitwise copysign (``copysign.py``) and the value of
# one element of a broadcast tile (``lane_value.py``).  Shared with
# ``tile_strategy``'s relocation proofs.
PURE_HELPERS = (
    PURE_DECODE_HELPERS
    | OPERAND_TYPED_HELPERS
    | {"_cute_join_cast", "_cute_lane_value"}
)
# Those of torch.fmax and torch.fmin of FP32 and of the exact GELU: a generation of a
# kernel can take them for calls of unknown effects (``CuteRegeneration.run``).
DOUBTED_HELPERS = frozenset({"_cute_gelu_erf_exact_f32x2", "_cute_numeric_extremum"})
# Pure functions of FP32 scalars as well: the forms of torch.erf() and others in
# ``epilogue_helpers.py``.
_RECIPE_HELPERS = PURE_HELPERS | {
    "_cute_bf16_roundtrip_f32x2",
    "_cute_erf_exact_f32x2",
    "_cute_exp_exact_f32x2",
    "_cute_gelu_tanh_exact_f32x2",
    "_cute_log1p_exact_f32x2",
    "_cute_sigmoid_approx_ftz_f32",
    "_cute_silu_exact_f32x2",
    "_cute_tanh_exact_f32x2",
}
# ``_cute_inline_asm_elementwise`` enters a recipe only as one of the explicitly
# rounded products ``is_rounded_multiply`` recognizes (``_PureExpression.visit_Call``).
_GLOBALS = (
    _BUILTINS
    | _RECIPE_HELPERS
    | {"cutlass", "cute", "math", "operator", "_cute_inline_asm_elementwise"}
)
_METADATA = frozenset({"iterator", "layout", "shape", "stride", "element_type"})
_AstT = TypeVar("_AstT", bound=ast.AST)


class _NotRecipe(Exception):
    pass


def _clone(node: _AstT) -> _AstT:
    """Copy ordinary and ExtendedAST nodes without invoking pickle/deepcopy."""

    def clone_field(value: object) -> object:
        if isinstance(value, ast.AST):
            return _clone(value)
        if isinstance(value, list):
            return [clone_field(item) for item in value]
        return value

    fields = {name: clone_field(value) for name, value in ast.iter_fields(node)}
    if isinstance(node, ExtendedAST):
        return cast("_AstT", node.new(fields))
    return ast.copy_location(type(node)(**fields), node)


ROUNDED_FP32_MULTIPLY_ASM = "mul.rn.f32 $0, $1, $2;"
ROUNDED_FP32_MULTIPLY_CONSTRAINTS = "=f,f,f"
ROUNDED_HALF_MULTIPLY_CONSTRAINTS = "=h,h,h"
# The explicitly rounded products ``scalar_recipe_rounding`` emits, by the
# ``cutlass`` dtype of the result: ``(asm, constraints)``.  The FP32 form is
# the rounding-preserving product; the 16-bit forms are the exact products
# ``narrow_exact_products`` makes of two upcasts and a cast back.
ROUNDED_MULTIPLY_FORMS: dict[str, tuple[str, str]] = {
    "Float32": (ROUNDED_FP32_MULTIPLY_ASM, ROUNDED_FP32_MULTIPLY_CONSTRAINTS),
    "Float16": ("mul.rn.f16 $0, $1, $2;", ROUNDED_HALF_MULTIPLY_CONSTRAINTS),
    "BFloat16": ("mul.rn.bf16 $0, $1, $2;", ROUNDED_HALF_MULTIPLY_CONSTRAINTS),
}


def rounded_multiply_dtype(value: ast.expr) -> str | None:
    """The ``cutlass`` dtype name of an explicitly rounded product of
    ``scalar_recipe_rounding`` (a key of ``ROUNDED_MULTIPLY_FORMS``), else None."""
    if not (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id == "_cute_inline_asm_elementwise"
        and len(value.args) == 1
        and isinstance(value.args[0], ast.Tuple)
        and len(value.args[0].elts) == 2
        and len(value.keywords) == 4
    ):
        return None
    keywords = {keyword.arg: ast.unparse(keyword.value) for keyword in value.keywords}
    for dtype, (asm, constraints) in ROUNDED_MULTIPLY_FORMS.items():
        if keywords == {
            "asm": repr(asm),
            "constraints": repr(constraints),
            "dtype": f"cutlass.{dtype}",
            "is_pure": "True",
        }:
            return dtype
    return None


def is_rounded_multiply(value: ast.expr) -> bool:
    """Recognize any explicitly rounded product of ``scalar_recipe_rounding``
    (FP32, or the 16-bit forms of ``narrow_exact_products``): two register
    operands, one register result, no memory or other effect."""
    return rounded_multiply_dtype(value) is not None


def is_rounded_fp32_multiply(value: ast.expr) -> bool:
    """Recognize the explicitly rounded FP32 product of ``scalar_recipe_rounding``.

    Only this form has an FP32 result: the packed ``mul_packed_f32x2`` rewrite
    and the typed FP32 proofs of the register chain must not accept the
    16-bit forms.
    """
    return rounded_multiply_dtype(value) == "Float32"


class _PureExpression(ast.NodeVisitor):
    """Validate the small scalar language, tracking ordinary memory reads."""

    def __init__(self) -> None:
        self.reads_memory = False

    def generic_visit(self, node: ast.AST) -> None:
        raise _NotRecipe

    def visit_Name(self, node: ast.Name) -> None:
        if not isinstance(node.ctx, ast.Load):
            raise _NotRecipe

    def visit_Constant(self, node: ast.Constant) -> None:
        pass

    def visit_Tuple(self, node: ast.Tuple) -> None:
        if not isinstance(node.ctx, ast.Load):
            raise _NotRecipe
        for item in node.elts:
            self.visit(item)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if not isinstance(node.ctx, ast.Load):
            raise _NotRecipe
        if node.attr in _METADATA or cutlass_scalar_type(node) in _NUMERIC_TYPES:
            self.visit(node.value)
            return
        path = call_path(node)
        if path in {("math", "inf"), ("math", "nan"), ("math", "pi")}:
            self.visit(node.value)
            return
        if path is not None and path[:3] == ("cute", "math", "RoundingMode"):
            return
        raise _NotRecipe

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if not isinstance(node.ctx, ast.Load):
            raise _NotRecipe
        # A named container may be a tensor, so conservatively classify it as
        # a read. Metadata and architecture index tuples are immutable.
        path = call_path(node.value.func) if isinstance(node.value, ast.Call) else None
        immutable = (
            isinstance(node.value, ast.Tuple)
            or isinstance(node.value, ast.Attribute)
            and node.value.attr in {"shape", "stride"}
            or path is not None
            and path[:2] == ("cute", "arch")
            and path[-1] in _INDEX_CALLS
        )
        self.reads_memory |= not immutable
        self.visit(node.value)
        self.visit(node.slice)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if isinstance(node.op, ast.MatMult):
            raise _NotRecipe
        self.visit(node.left)
        self.visit(node.right)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        self.visit(node.operand)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        for value in node.values:
            self.visit(value)

    def visit_Compare(self, node: ast.Compare) -> None:
        if any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops):
            raise _NotRecipe
        self.visit(node.left)
        for value in node.comparators:
            self.visit(value)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self.visit(node.test)
        self.visit(node.body)
        self.visit(node.orelse)

    def visit_Call(self, node: ast.Call) -> None:
        if is_rounded_multiply(node):
            # ``preserve_fp32_multiply_rounding``'s spelling of an FP32
            # product, already emitted for a product that
            # ``mark_narrowed_fp32_multiplies`` flagged at device-IR time, or
            # the 16-bit product ``narrow_exact_products`` made of one.
            self.visit(node.args[0])
            return
        path = call_path(node.func)
        pure_global = path is not None and (
            len(path) == 1
            and path[0] in _BUILTINS | _RECIPE_HELPERS
            or len(path) == 2
            and path[0] == "cutlass"
            and path[1] in _NUMERIC_TYPES | {"min", "max"}
            or len(path) == 2
            and path[0] == "math"
            and path[1] in _MATH_CALLS
            or len(path) == 2
            and path[0] == "operator"
            and path[1] in _OPERATOR_CALLS
            or len(path) == 3
            and path[:2] == ("cute", "math")
            and path[2] in _MATH_CALLS
            or path == ("cute", "where")
            or path == ("cute", "crd2idx")
            and len(node.args) == 2
            and not node.keywords
        )
        index_call = (
            path is not None
            and len(path) == 3
            and path[:2] == ("cute", "arch")
            and path[2] in _INDEX_CALLS
            and not node.args
            and not node.keywords
        )
        if (
            path == ("cute", "arch", "load")
            and len(node.args) == 2
            and not node.keywords
            and cutlass_scalar_type(node.args[1]) in _NUMERIC_TYPES
        ):
            self.reads_memory = True
        elif pure_global or index_call:
            # The global root's reaching definition is checked separately.
            pass
        elif isinstance(node.func, ast.Attribute):
            if node.func.attr == "load" and not node.args and not node.keywords:
                self.reads_memory = True
                self.visit(node.func.value)
            elif (
                node.func.attr in {"bitcast", "to"}
                and len(node.args) == 1
                and not node.keywords
                and cutlass_scalar_type(node.args[0]) in _NUMERIC_TYPES
            ):
                self.visit(node.func.value)
            else:
                raise _NotRecipe
        else:
            raise _NotRecipe
        for arg in node.args:
            self.visit(arg)
        for keyword in node.keywords:
            if keyword.arg is None:
                raise _NotRecipe
            self.visit(keyword.value)


def _memory_reads(value: ast.expr) -> bool:
    visitor = _PureExpression()
    visitor.visit(value)
    return visitor.reads_memory


@dataclasses.dataclass(frozen=True, eq=False)
class _Definition:
    name: str
    order: int
    statement: ast.Assign | None
    references: Mapping[str, _Definition]
    dependencies: frozenset[str]
    epoch: int
    reads_memory: bool = False


@dataclasses.dataclass(frozen=True)
class _Expression:
    value: ast.expr
    references: Mapping[str, str | _Definition]


@dataclasses.dataclass(frozen=True)
class ScalarRecipe:
    """A proven dependency slice; AST inputs and emitted copies stay independent."""

    boundary_names: frozenset[str]
    _assignments: tuple[tuple[_Definition, _Expression], ...]
    _result: _Expression

    @property
    def source_statement_indices(self) -> tuple[int, ...]:
        """Pure assignments selected from the supplied dominating sequence."""
        return tuple(definition.order for definition, _ in self._assignments)

    def emit(
        self,
        replacements: Mapping[str, ast.expr],
        fresh_name: Callable[[str], str],
    ) -> tuple[list[ast.Assign], ast.expr]:
        """Replay once per definition, substituting boundary coordinates only.

        ``fresh_name(hint)`` must return a name unused by the insertion scope.
        Unused replacement keys are harmless. Replacement trees are copied and
        are not recursively substituted into one another.
        """
        names: dict[_Definition, str] = {}
        occupied = set(self.boundary_names | _GLOBALS)
        for value in replacements.values():
            occupied.update(_read_names(value))
        statements: list[ast.Assign] = []
        for definition, expression in self._assignments:
            name = fresh_name(f"{definition.name}_remat")
            if not name.isidentifier() or name in occupied:
                raise ValueError("fresh_name must return an unused Python identifier")
            occupied.add(name)
            names[definition] = name
            assert definition.statement is not None
            statement = _clone(definition.statement)
            target = statement.targets[0]
            assert isinstance(target, ast.Name)
            target.id = name
            statement.value = _emit_expression(expression, names, replacements)
            statements.append(ast.fix_missing_locations(statement))
        return statements, _emit_expression(self._result, names, replacements)


def _emit_expression(
    expression: _Expression,
    names: Mapping[_Definition, str],
    replacements: Mapping[str, ast.expr],
) -> ast.expr:
    class Rewrite(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.expr:
            reference = expression.references[node.id]
            if isinstance(reference, _Definition):
                replacement: ast.expr = _clone(node)
                assert isinstance(replacement, ast.Name)
                replacement.id = names[reference]
            elif reference in replacements and reference not in _GLOBALS:
                replacement = _clone(replacements[reference])
            else:
                replacement = _clone(node)
            return ast.copy_location(replacement, node)

    result = Rewrite().visit(_clone(expression.value))
    assert isinstance(result, ast.expr)
    return ast.fix_missing_locations(result)


def build_recipe(
    value_expr: ast.expr,
    dominating_statements: Sequence[ast.stmt],
    boundary_names: Collection[str],
    *,
    mutable_names: Collection[str] = (),
) -> ScalarRecipe | None:
    """Capture a scalar value using its precise reaching definitions.

    Names listed in ``boundary_names`` stop expansion at their *current*
    definition. Include kernel arguments, constexprs, tile origins, and names
    whose coordinates will be replaced. Earlier shadowed versions are resolved
    through their original definition, never through the final name binding.

    Only single-name assignments are replayed. Control flow and unknown calls
    cannot supply definitions. Stores, barriers, and other unknown statements
    invalidate preceding memory reads. Explicit ``mutable_names`` and detected
    scalar recurrences are never replayed, even when also listed as boundaries.
    The caller should list accumulators whose updates lie outside this prefix.
    """
    boundaries = frozenset(boundary_names)
    mutable = set(mutable_names)
    environment: dict[str, _Definition] = {}
    epoch = 0

    def lookup(name: str) -> _Definition:
        if name not in environment:
            environment[name] = _Definition(name, -1, None, {}, frozenset(), 0)
        return environment[name]

    globals_at_entry = {name: lookup(name) for name in _GLOBALS}

    def reads_memory_here(value: ast.expr) -> bool:
        result = _memory_reads(value)
        if any(
            lookup(name) is not globals_at_entry[name]
            for name in _read_names(value) & _GLOBALS
        ):
            raise _NotRecipe
        return result

    for order, statement in enumerate(dominating_statements):
        if (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
        ):
            name = statement.targets[0].id
            references = {key: lookup(key) for key in _read_names(statement.value)}
            dependencies = frozenset(references).union(
                *(item.dependencies for item in references.values())
            )
            if name in dependencies:
                mutable.add(name)
            try:
                reads_memory = reads_memory_here(statement.value)
            except _NotRecipe:
                epoch += 1
                environment[name] = _Definition(
                    name, order, None, references, dependencies, epoch
                )
            else:
                environment[name] = _Definition(
                    name,
                    order,
                    _clone(statement),
                    references,
                    dependencies,
                    epoch,
                    reads_memory,
                )
            continue
        if isinstance(statement, ast.Expr):
            try:
                reads_memory_here(statement.value)
            except _NotRecipe:
                pass
            else:
                continue
        # Never flatten a branch/loop into the dominating sequence. Its writes
        # kill reaching definitions even if the statement is otherwise unused.
        epoch += 1
        for node in ast.walk(statement):
            if (
                isinstance(
                    node,
                    (
                        ast.FunctionDef,
                        ast.AsyncFunctionDef,
                        ast.ClassDef,
                        ast.Import,
                        ast.ImportFrom,
                        ast.Global,
                        ast.Nonlocal,
                    ),
                )
                or isinstance(node, ast.Attribute)
                and isinstance(node.ctx, (ast.Store, ast.Del))
            ):
                return None
            if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                mutable.add(node.target.id)
            if isinstance(node, ast.Name) and isinstance(
                node.ctx, (ast.Store, ast.Del)
            ):
                environment[node.id] = _Definition(
                    node.id, order, None, {}, frozenset(), epoch
                )

    assignments: dict[_Definition, _Expression] = {}
    required_boundaries: set[str] = set()

    def resolve(definition: _Definition) -> str | _Definition:
        name = definition.name
        if name in mutable:
            raise _NotRecipe
        if name in globals_at_entry:
            if (
                definition is not globals_at_entry[name]
                or lookup(name) is not definition
            ):
                raise _NotRecipe
            return name
        if name in boundaries and lookup(name) is definition:
            required_boundaries.add(name)
            return name
        if definition.statement is None:
            raise _NotRecipe
        if definition.reads_memory and definition.epoch != epoch:
            raise _NotRecipe
        if definition not in assignments:
            references = {
                key: resolve(value) for key, value in definition.references.items()
            }
            assignments[definition] = _Expression(
                definition.statement.value, references
            )
        return definition

    try:
        reads_memory_here(value_expr)
        references = {name: resolve(lookup(name)) for name in _read_names(value_expr)}
    except _NotRecipe:
        return None
    ordered = tuple(sorted(assignments.items(), key=lambda item: item[0].order))
    return ScalarRecipe(
        frozenset(required_boundaries),
        ordered,
        _Expression(_clone(value_expr), references),
    )
