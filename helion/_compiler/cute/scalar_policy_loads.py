"""Lower hinted scalar loads after all CuTe memory scheduling passes.

``lower_scalar_policy_loads`` turns the hinted ``cute.arch.load(ptr,
cutlass.T, <hint>)`` placeholders of 4- and 8-byte elements into
exact-policy PTX.  ``hint_element_loads`` runs after every other pass, under
the ``cute_scalar_load_hints`` config knob: it gives the element loads that
are still plain the L2 policy their tensor's load slots name, and makes a
hinted element load under a mask one predicated load.  Under
``cute_narrow_load_hints`` it does the same for every policy of a 2-byte
tensor.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections import defaultdict
import functools
import operator
from typing import TYPE_CHECKING
from typing import cast

from ..ast_read_writes import binding_names
from ..ast_read_writes import binding_targets
from ..ast_scoped_rename import enclosing_named_expr_targets
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import dealias_shared_nodes
from ._ast_pass_utils import is_trace_time_test
from .cache_policy_loads import LOAD_POLICY_KEYWORDS
from .cache_policy_loads import CachePolicy
from .dtypes import CUTLASS_DTYPE_NAME
from .dtypes import CUTLASS_INTEGER_TYPE_NAMES
from .reduce_call import integer_bounds
from .scalar_integer import _INTEGER_OPERATORS
from .scalar_integer import _integer_expression

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Mapping

    import torch

_SCALAR_TYPES = frozenset(("Float32", "Float64", "Int32", "Int64", "Uint32", "Uint64"))


def _is_arch_load(node: ast.Call) -> bool:
    return (
        isinstance(node.func, ast.Attribute)
        and node.func.attr == "load"
        and isinstance(node.func.value, ast.Attribute)
        and node.func.value.attr == "arch"
        and isinstance(node.func.value.value, ast.Name)
        and node.func.value.value.id == "cute"
    )


def scalar_load_policy(node: ast.Call) -> str | None:
    """The ``_cute_scalar_policy_load`` policy a hinted scalar
    ``cute.arch.load(ptr, cutlass.<T>, <hint>)`` lowers to, or None when
    ``lower_scalar_policy_loads`` leaves the call as it is."""
    if not _is_arch_load(node) or len(node.args) != 2 or len(node.keywords) != 1:
        return None
    dtype = node.args[1]
    if (
        not isinstance(dtype, ast.Attribute)
        or not isinstance(dtype.value, ast.Name)
        or dtype.value.id != "cutlass"
        or dtype.attr not in _SCALAR_TYPES
    ):
        return None
    cache_policy = CachePolicy.from_load_keywords(node.keywords)
    return cache_policy.scalar_policy if cache_policy is not None else None


def is_extended_scalar_load(node: ast.Call) -> bool:
    """Whether a hinted scalar ``cute.arch.load`` reaches NVVM as an extended
    load: one with cache keywords and a scalar dtype (not a vector type) that
    ``lower_scalar_policy_loads`` does not turn into exact-policy PTX."""
    if not _is_arch_load(node) or not node.keywords:
        return False
    if len(node.args) >= 2 and (
        isinstance(node.args[1], ast.Call)
        and ast.unparse(node.args[1].func) == "ir.VectorType.get"
    ):
        return False
    return scalar_load_policy(node) is None


class _LowerScalarPolicyLoads(ast.NodeTransformer):
    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        policy = scalar_load_policy(node)
        if policy is None:
            return node
        return ast.copy_location(
            ast.Call(
                func=ast.Name(id="_cute_scalar_policy_load", ctx=ast.Load()),
                args=[*node.args, ast.Constant(value=policy)],
                keywords=[],
            ),
            node,
        )


def lower_scalar_policy_loads(body: list[ast.stmt]) -> list[ast.stmt]:
    """Preserve load recognition until the final device emission boundary.

    Mixing scalar NVVM extended loads with ordinary LLVM loads can abort the
    SDK load/store vectorizer. Exact-policy PTX avoids that grouping without
    changing the selected cache hints. Earlier scheduling and alias passes
    must still see their original ``cute.arch.load`` nodes.
    """
    if not any(
        isinstance(node, ast.keyword) and node.arg in LOAD_POLICY_KEYWORDS
        for statement in body
        for node in ast.walk(statement)
    ):
        # Every lowered load carries a policy keyword; without one the
        # transformer would return each statement unchanged.
        return list(body)
    lower = _LowerScalarPolicyLoads()
    return [cast("ast.stmt", lower.visit(statement)) for statement in body]


# -- the element hints of ``cute_scalar_load_hints`` -------------------------

_SCALAR_POLICY_LOAD = "_cute_scalar_policy_load"
_ELEMENT_POLICY_LOAD = "_cute_element_policy_load"
_ELEMENT_POLICY_LOAD_IF = "_cute_element_policy_load_if"
# Calls whose value depends on no memory: the launch coordinates.
_COORDINATE_CALLS = frozenset(
    f"cute.arch.{name}" for name in ("thread_idx", "block_idx", "block_dim", "grid_dim")
)
# The attributes of a tensor whose constant subscripts are launch-invariant
# integers: ``x.layout.stride[0]``, ``x.shape[1]``.
_LAYOUT_ATTRIBUTES = frozenset(("stride", "shape"))
_NUMERIC_TYPES = CUTLASS_INTEGER_TYPE_NAMES | frozenset(CUTLASS_DTYPE_NAME.values())


def _is_zero_of(node: ast.expr, dtype: str) -> bool:
    """Whether ``node`` is ``<dtype>(0)``, the masked-off value of a scalar
    load of that type (``_cute_masked_value_expr``)."""
    return (
        isinstance(node, ast.Call)
        and len(node.args) == 1
        and not node.keywords
        and isinstance(node.args[0], ast.Constant)
        and type(node.args[0].value) is int
        and node.args[0].value == 0
        and ast.unparse(node.func) == dtype
    )


def _is_constant_index(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) is int


def integer_tensor_names(tensors: Mapping[str, torch.dtype]) -> frozenset[str]:
    """Global tensor parameters whose emitted element type is integer."""
    return frozenset(
        name
        for name, dtype in tensors.items()
        if CUTLASS_DTYPE_NAME.get(dtype) in CUTLASS_INTEGER_TYPE_NAMES
    )


def _python_dependencies(expr: ast.expr) -> set[str] | None:
    """Names that must be trace-time values for this pure expression to be one."""
    result: set[str] = set()
    pending = [expr]
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Constant) or is_trace_time_test(node):
            continue
        if isinstance(node, ast.Name):
            result.add(node.id)
        elif isinstance(node, ast.BoolOp):
            pending.extend(node.values)
        elif isinstance(node, ast.Compare):
            pending.extend((node.left, *node.comparators))
        elif isinstance(node, ast.BinOp):
            pending.extend((node.left, node.right))
        elif isinstance(node, ast.UnaryOp):
            pending.append(node.operand)
        elif (
            isinstance(node, ast.Call)
            and call_path_str(node.func)
            in {
                "_cute_python_mod",
                "_cute_join_cast",
                "operator.eq",
                "operator.ne",
                "operator.lt",
                "operator.le",
                "operator.gt",
                "operator.ge",
                "operator.add",
                "operator.sub",
                "operator.mul",
                "operator.mod",
                "operator.floordiv",
                "operator.and_",
                "operator.or_",
                "operator.xor",
                "operator.lshift",
                "operator.rshift",
            }
            and not node.keywords
        ):
            pending.extend(node.args)
        else:
            return None
    return result


def _signed_literal(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return int(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _signed_literal(node.operand)
        if value is not None:
            return -value if isinstance(node.op, ast.USub) else value
    return None


_INTEGER_CALL_OPS: dict[str, type[ast.operator]] = {
    "operator.add": ast.Add,
    "operator.sub": ast.Sub,
    "operator.mul": ast.Mult,
    "operator.floordiv": ast.FloorDiv,
    "operator.mod": ast.Mod,
    "_cute_python_mod": ast.Mod,
    "operator.lshift": ast.LShift,
    "operator.rshift": ast.RShift,
    "operator.and_": ast.BitAnd,
    "operator.or_": ast.BitOr,
    "operator.xor": ast.BitXor,
}
_COMPARISON_CALLS = frozenset(
    {
        "operator.eq",
        "operator.ne",
        "operator.lt",
        "operator.le",
        "operator.gt",
        "operator.ge",
    }
)


def _numeric_comparison_operands(node: ast.expr) -> tuple[ast.expr, ...] | None:
    if isinstance(node, ast.Compare) and all(
        isinstance(op, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE))
        for op in node.ops
    ):
        return (node.left, *node.comparators)
    if (
        isinstance(node, ast.Call)
        and call_path_str(node.func) in _COMPARISON_CALLS
        and len(node.args) == 2
        and not node.keywords
    ):
        return tuple(node.args)
    return None


def _wrapper_domains(
    node: ast.expr, named: Mapping[str, frozenset[tuple[int, int]]] | None
) -> set[tuple[int, int]]:
    result: set[tuple[int, int]] = set()
    for part in ast.walk(node):
        if (
            isinstance(part, ast.Call)
            and (domain := integer_bounds(call_path_str(part.func) or "")) is not None
        ):
            result.add(domain)
        elif isinstance(part, ast.Name) and named is not None:
            result.update(named.get(part.id, ()))
    return result


def _python_integer_bounds(
    node: ast.expr,
    names: Mapping[str, tuple[int, int]],
    wrapped: Mapping[str, frozenset[tuple[int, int]]] | None = None,
    *,
    scalar_layout: Callable[[ast.Subscript], bool] | None = None,
) -> tuple[int, int] | None:
    """Bounds for a numeric value about to be converted by CuTe arithmetic."""
    literal = _signed_literal(node)
    if literal is not None:
        return literal, literal
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr in _LAYOUT_ATTRIBUTES
        and _is_constant_index(node.slice)
        and scalar_layout is not None
        and scalar_layout(node)
    ):
        return (0 if node.value.attr == "shape" else -(2**63)), 2**63 - 1
    if isinstance(node, ast.IfExp):
        left = _python_integer_bounds(
            node.body, names, wrapped, scalar_layout=scalar_layout
        )
        right = _python_integer_bounds(
            node.orelse, names, wrapped, scalar_layout=scalar_layout
        )
        if left is None or right is None:
            return None
        return min(left[0], right[0]), max(left[1], right[1])
    if isinstance(node, ast.Call) and len(node.args) == 2 and not node.keywords:
        operation = _INTEGER_CALL_OPS.get(call_path_str(node.func) or "")
        if operation is not None:
            return _python_integer_bounds(
                ast.BinOp(left=node.args[0], op=operation(), right=node.args[1]),
                names,
                wrapped,
                scalar_layout=scalar_layout,
            )
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        limits = integer_bounds(call_path_str(node.func) or "")
        if limits is None:
            return None
        inner = _python_integer_bounds(
            node.args[0], names, wrapped, scalar_layout=scalar_layout
        )
        if inner is not None:
            if limits[0] <= inner[0] <= inner[1] <= limits[1]:
                return inner
            if inner[0] == inner[1] and -(2**63) <= inner[0] < 2**64:
                value = limits[0] + (inner[0] - limits[0]) % (limits[1] - limits[0] + 1)
                return value, value
        return limits
    if isinstance(node, ast.UnaryOp) and isinstance(
        node.op, (ast.UAdd, ast.USub, ast.Invert)
    ):
        if (
            v := _python_integer_bounds(
                node.operand, names, wrapped, scalar_layout=scalar_layout
            )
        ) is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return v
        lo, hi = (-v[1], -v[0]) if isinstance(node.op, ast.USub) else (~v[1], ~v[0])
        if any(
            not minimum <= lo <= hi <= maximum
            for minimum, maximum in _wrapper_domains(node.operand, wrapped)
        ):
            return None
        return lo, hi
    if not isinstance(node, ast.BinOp):
        return None
    left, right = (
        _python_integer_bounds(expr, names, wrapped, scalar_layout=scalar_layout)
        for expr in (node.left, node.right)
    )
    if left is None or right is None:
        return None
    domains = _wrapper_domains(node, wrapped)
    # Python operands are promoted to the other CuTe operand's integer
    # type before arithmetic. A negative number multiplied by a Uint64
    # can first become UINT64_MAX.
    if any(
        lo < minimum or hi > maximum
        for minimum, maximum in domains
        for lo, hi in (left, right)
    ):
        return None
    if isinstance(node.op, ast.Mod) and right[0] == right[1]:
        if right[0] > 0:
            return 0, right[0] - 1
        if right[0] < 0:
            return right[0] + 1, 0
        return None
    if isinstance(node.op, ast.BitAnd) and (left[0] >= 0 or right[0] >= 0):
        return 0, min(v[1] for v in (left, right) if v[0] >= 0)
    if isinstance(node.op, (ast.BitOr, ast.BitXor)) and left[0] >= 0 and right[0] >= 0:
        return 0, (1 << max(left[1], right[1]).bit_length()) - 1
    operations: dict[type[ast.operator], Callable[[int, int], int]] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.FloorDiv: operator.floordiv,
        ast.LShift: operator.lshift,
        ast.RShift: operator.rshift,
    }
    operation = next(
        (fn for kind, fn in operations.items() if isinstance(node.op, kind)), None
    )
    if operation is None or isinstance(node.op, ast.FloorDiv) and right[0] <= 0:
        return None
    if (
        isinstance(node.op, (ast.LShift, ast.RShift))
        and not 0 <= right[0] <= right[1] <= 64
    ):
        return None
    # Cap work on repeated products of large constants; an unknown bound
    # here only keeps the address inside the conditional.
    if any(abs(n).bit_length() > 65 for n in (*left, *right)):
        return None
    ends = [operation(a, b) for a in left for b in right]
    lo, hi = min(ends), max(ends)
    # The operands are already representable in every possible promoted
    # type. A mathematical result representable by the constructor may
    # wrap to any value in its fixed-width result type (for example an
    # Int32 stride times 2); do not use only the unwrapped interval later.
    if domains and not -(2**63) <= lo <= hi < 2**64:
        return None
    for minimum, maximum in domains:
        if not minimum <= lo <= hi <= maximum:
            lo, hi = min(lo, minimum), max(hi, maximum)
    return lo, hi


class _MaskedAddressFacts:
    """Scalar kinds and Python tests used when exposing a masked pointer."""

    def __init__(
        self,
        body: list[ast.stmt],
        parameter_names: Collection[str],
        *,
        integer_parameters: Collection[str],
        integer_tensors: Collection[str],
        constexpr_names: Collection[str],
        constexpr_values: Mapping[str, object] | None = None,
        runtime_parameters: Collection[str] | None = None,
        numeric_parameters: Collection[str] = (),
        nonboolean_parameters: Collection[str] = (),
        nonboolean_tensors: Collection[str] = (),
        flat_tensors: Collection[str] = (),
        tensor_ranks: Mapping[str, int] | None = None,
        captured_bounds: Mapping[str, tuple[int, int]] | None = None,
        captured_wrappers: Mapping[str, frozenset[tuple[int, int]]] | None = None,
    ) -> None:
        values = constexpr_values or {}
        self.numeric_parameters = (
            set(numeric_parameters)
            | set(integer_parameters)
            | set(nonboolean_parameters)
        )
        self._tensor_parameter_ranks = tensor_ranks or {}
        self.nonboolean_parameters = set(nonboolean_parameters)
        self._nonboolean_tensor_parameters = frozenset(nonboolean_tensors)
        self._flat_tensor_parameters = (
            frozenset(flat_tensors)
            | self._nonboolean_tensor_parameters
            | frozenset(integer_tensors)
            | self._tensor_parameter_ranks.keys()
        )
        self.numeric_parameters.update(
            n for n, v in values.items() if type(v) in (int, float, bool)
        )
        self.nonboolean_parameters.update(
            n for n, v in values.items() if type(v) in (int, float)
        )
        self.captured_bounds = captured_bounds or {}
        self.captured_wrappers = captured_wrappers or {}
        self.body = body
        self.parameters = set(parameter_names)
        self.runtime_parameters = (
            set(runtime_parameters) if runtime_parameters is not None else None
        )
        self.constexpr_values = {n: v for n, v in values.items() if type(v) is int}
        self.integer_parameters = set(integer_parameters) | self.constexpr_values.keys()
        self._integer_tensor_parameters = frozenset(integer_tensors)
        self.constexpr_names = frozenset(constexpr_names) | values.keys()

    @classmethod
    def from_body(
        cls,
        body: list[ast.stmt],
        parameter_names: Collection[str],
        *,
        integer_parameters: Collection[str] = (),
        integer_tensors: Collection[str] = (),
        constexpr_names: Collection[str] = (),
        constexpr_values: Mapping[str, object] | None = None,
        runtime_parameters: Collection[str] | None = None,
        numeric_parameters: Collection[str] = (),
        nonboolean_parameters: Collection[str] = (),
        nonboolean_tensors: Collection[str] = (),
        flat_tensors: Collection[str] = (),
        tensor_ranks: Mapping[str, int] | None = None,
        captured_bounds: Mapping[str, tuple[int, int]] | None = None,
        captured_wrappers: Mapping[str, frozenset[tuple[int, int]]] | None = None,
    ) -> _MaskedAddressFacts:
        """Bind the unwrapped kernel body before a FunctionDef is available."""
        return cls(
            body,
            parameter_names,
            integer_parameters=integer_parameters,
            integer_tensors=integer_tensors,
            constexpr_names=constexpr_names,
            constexpr_values=constexpr_values,
            runtime_parameters=runtime_parameters,
            numeric_parameters=numeric_parameters,
            nonboolean_parameters=nonboolean_parameters,
            nonboolean_tensors=nonboolean_tensors,
            flat_tensors=flat_tensors,
            tensor_ranks=tensor_ranks,
            captured_bounds=captured_bounds,
            captured_wrappers=captured_wrappers,
        )

    @classmethod
    def from_definition(
        cls,
        definition: ast.FunctionDef,
        integer_parameters: Collection[str],
        integer_tensors: Collection[str],
        constexpr_names: Collection[str],
        constexpr_values: Mapping[str, object] | None = None,
        *,
        nonboolean_parameters: Collection[str] = (),
        nonboolean_tensors: Collection[str] = (),
        flat_tensors: Collection[str] = (),
        tensor_ranks: Mapping[str, int] | None = None,
    ) -> _MaskedAddressFacts:
        args = (
            *definition.args.posonlyargs,
            *definition.args.args,
            *definition.args.kwonlyargs,
        )
        declared = {
            arg.arg
            for arg in args
            if arg.annotation is not None
            and call_path_str(arg.annotation) == "cutlass.Constexpr"
        }
        return cls.from_body(
            definition.body,
            {arg.arg for arg in args},
            integer_parameters=integer_parameters,
            integer_tensors=integer_tensors,
            constexpr_names=set(constexpr_names) | declared,
            constexpr_values=constexpr_values,
            numeric_parameters={
                arg.arg
                for arg in args
                if arg.annotation is not None
                and call_path_str(arg.annotation) in _NUMERIC_TYPES
            },
            nonboolean_parameters=set(nonboolean_parameters)
            | {
                arg.arg
                for arg in args
                if arg.annotation is not None
                and call_path_str(arg.annotation)
                in _NUMERIC_TYPES - {"cutlass.Boolean"}
            },
            nonboolean_tensors=nonboolean_tensors,
            flat_tensors=flat_tensors,
            tensor_ranks=tensor_ranks,
        )

    @functools.cached_property
    def scope_nodes(self) -> dict[ast.AST, None]:
        """Names in the kernel's scope; nested binders have their own values."""
        nodes: dict[ast.AST, None] = {}
        pending: list[ast.AST] = list(reversed(self.body))
        while pending:
            node = pending.pop()
            nodes[node] = None
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                # Defaults execute in the enclosing scope even if the nested
                # function is never called.
                pending.append(node.args)
                if not isinstance(node, ast.Lambda):
                    pending.extend(node.decorator_list)
                    if node.returns is not None:
                        pending.append(node.returns)
            elif isinstance(node, ast.ClassDef):
                pending.extend((*node.decorator_list, *node.bases, *node.keywords))
            elif not isinstance(node, _NESTED_SCOPES):
                pending.extend(reversed(list(ast.iter_child_nodes(node))))
        return nodes

    @functools.cached_property
    def _bindings(
        self,
    ) -> tuple[Counter[str], dict[str, ast.expr], Counter[str], set[str]]:
        counts: Counter[str] = Counter()
        assignments: dict[str, ast.expr] = {}
        python_loops: Counter[str] = Counter()
        shadowed: set[str] = set()
        bound_targets: set[ast.Name] = set()
        for node in self.scope_nodes:
            # Count lvalue positions even when generated targets have Load
            # context, or two assignments reuse a Name node.
            for target in binding_targets(node):
                if isinstance(target, ast.Name):
                    bound_targets.add(target)
                    counts[target.id] += 1
            if (
                isinstance(node, ast.Name)
                and node not in bound_targets
                and isinstance(node.ctx, (ast.Store, ast.Del))
            ):
                counts[node.id] += 1
            elif (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                assignments[node.targets[0].id] = node.value
            elif (
                isinstance(node, ast.For)
                and isinstance(node.target, ast.Name)
                and isinstance(node.iter, ast.Call)
                and call_path_str(node.iter.func) == "cutlass.range_constexpr"
            ):
                python_loops[node.target.id] += 1
            elif isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                shadowed.add(node.name)
            elif isinstance(
                node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
            ):
                shadowed.update(enclosing_named_expr_targets(node))
            elif isinstance(node, ast.alias):
                shadowed.add(node.asname or node.name.split(".", 1)[0])
            elif isinstance(node, (ast.Global, ast.Nonlocal)):
                shadowed.update(node.names)
            elif isinstance(node, ast.ExceptHandler) and node.name is not None:
                shadowed.add(node.name)
        # A nested nonlocal write can change an enclosing binding.
        for stmt in self.body:
            for node in ast.walk(stmt):
                if isinstance(node, (ast.Global, ast.Nonlocal)):
                    shadowed.update(node.names)
        return counts, assignments, python_loops, shadowed

    @functools.cached_property
    def integer_tensors(self) -> frozenset[str]:
        counts, _, _, shadowed = self._bindings
        return self._integer_tensor_parameters.difference(counts, shadowed)

    @functools.cached_property
    def nonboolean_tensors(self) -> frozenset[str]:
        counts, _, _, shadowed = self._bindings
        return self._nonboolean_tensor_parameters.difference(counts, shadowed)

    @functools.cached_property
    def flat_tensors(self) -> frozenset[str]:
        counts, _, _, shadowed = self._bindings
        return self._flat_tensor_parameters.difference(counts, shadowed)

    @functools.cached_property
    def tensor_ranks(self) -> dict[str, int]:
        return {
            name: rank
            for name, rank in self._tensor_parameter_ranks.items()
            if name in self.flat_tensors
        }

    def _scalar_subscript(self, node: ast.Subscript) -> bool:
        value = node.value
        if isinstance(value, ast.Attribute) and value.attr in _LAYOUT_ATTRIBUTES:
            root = value.value
            if isinstance(root, ast.Attribute) and root.attr == "layout":
                root = root.value
            # A hierarchical local layout can return a tuple at a single
            # subscript. Launch tensors have one scalar dimension per axis.
            if not isinstance(root, ast.Name) or root.id not in self.flat_tensors:
                return False
            rank = self.tensor_ranks.get(root.id)
            return rank is not None and (
                isinstance(node.slice, ast.Constant)
                and type(node.slice.value) is int
                and -rank <= node.slice.value < rank
            )
        return True

    @functools.cached_property
    def integer_names(self) -> set[str]:
        # The hoisting and packet passes read scalar loads from this module.
        from .hoist_lane_invariant_loads import integral_bound_names

        _, _, _, shadowed = self._bindings
        return integral_bound_names(
            self.body,
            integer_names=self.integer_parameters,
            noninteger_names=(self.parameters - self.integer_parameters) | shadowed,
            integer_tensors=set(self.integer_tensors),
            rename_groups={},
            integer_value=self._integer_value,
            nodes=self.scope_nodes,
        )

    def is_integer(self, name: str) -> bool:
        return name in self.integer_names

    @functools.cached_property
    def _python_names(self) -> set[str]:
        counts, assignments, loops, shadowed = self._bindings
        known = set(self.constexpr_names) - counts.keys() - shadowed
        known.update(
            name
            for name in loops
            if counts[name] == loops[name]
            and name not in self.parameters
            and name not in shadowed
        )
        missing: dict[str, set[str]] = {}
        users: dict[str, list[str]] = defaultdict(list)
        ready: list[str] = []
        for name, expr in assignments.items():
            if counts[name] != 1 or name in self.parameters or name in shadowed:
                continue
            refs = _python_dependencies(expr)
            if refs is None:
                continue
            deps = refs - known
            missing[name] = deps
            for dep in deps:
                users[dep].append(name)
            if not deps:
                ready.append(name)
        while ready:
            name = ready.pop()
            known.add(name)
            for user in users[name]:
                missing[user].remove(name)
                if not missing[user]:
                    ready.append(user)
        return known

    def trace_time(self, node: ast.expr) -> bool:
        """An entirely Python predicate skips the unused branch while tracing."""
        deps = _python_dependencies(node)
        return deps is not None and (not deps or deps <= self._python_names)

    def _number_expr(self, value: ast.expr, known: set[str], nonboolean: bool) -> bool:
        if isinstance(value, ast.Constant):
            return type(value.value) in (
                (int, float) if nonboolean else (int, float, bool)
            )
        if isinstance(value, ast.Name):
            return value.id in known
        operands = _numeric_comparison_operands(value)
        if operands is not None:
            return not nonboolean and all(
                self._number_expr(part, known, False) for part in operands
            )
        if isinstance(value, ast.Compare):
            return not nonboolean and all(
                isinstance(op, (ast.Is, ast.IsNot, ast.In, ast.NotIn))
                for op in value.ops
            )
        if isinstance(value, ast.UnaryOp):
            return (
                not nonboolean
                if isinstance(value.op, ast.Not)
                else self._number_expr(value.operand, known, nonboolean)
            )
        if isinstance(value, ast.IfExp):
            return all(
                self._number_expr(x, known, nonboolean)
                for x in (value.body, value.orelse)
            )
        if isinstance(value, ast.BinOp):
            return isinstance(value.op, _INTEGER_OPERATORS) and all(
                self._number_expr(x, known, nonboolean)
                for x in (value.left, value.right)
            )
        if isinstance(value, ast.Subscript):
            return self._scalar_subscript(value) and _is_plain_address(
                value, known.__contains__, converted=True
            )
        if not isinstance(value, ast.Call):
            return False
        target = call_path_str(value.func)
        allowed = _NUMERIC_TYPES - {"cutlass.Boolean"} if nonboolean else _NUMERIC_TYPES
        if target in allowed:
            return True
        if target in ("cute.arch.lane_idx", "cute.arch.warp_idx"):
            return True
        if isinstance(value.func, ast.Attribute):
            if value.func.attr in ("to", "bitcast") and len(value.args) == 1:
                return call_path_str(value.args[0]) in allowed
            if value.func.attr == "load" and not value.args:
                name = _pointer_tensor(value.func.value)
                return (
                    name in self.nonboolean_tensors
                    if nonboolean
                    else name in self.integer_tensors | self.nonboolean_tensors
                )
        if (
            target in ("cute.arch.load", _SCALAR_POLICY_LOAD, _ELEMENT_POLICY_LOAD)
            and len(value.args) >= 2
        ):
            return call_path_str(value.args[1]) in allowed
        if (
            target in (_ELEMENT_POLICY_LOAD_IF, "_cute_element_fill_load_if")
            and len(value.args) >= 3
        ):
            return call_path_str(value.args[2]) in allowed
        return (
            bool(value.args)
            and (
                target in _INTEGER_CALL_OPS
                or target
                in (
                    "_cute_join_cast",
                    "cute.math.min",
                    "cute.math.max",
                    "make_warp_uniform",
                    "cute.arch.make_warp_uniform",
                )
            )
            and all(self._number_expr(v, known, nonboolean) for v in value.args)
        )

    def _number_names(self, nonboolean: bool) -> set[str]:
        counts, _, _, shadowed = self._bindings
        base = self.nonboolean_parameters if nonboolean else self.numeric_parameters
        bindings: dict[str, list[ast.expr]] = defaultdict(list)
        for node in self.scope_nodes:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(target := node.targets[0], ast.Name)
            ):
                bindings[target.id].append(node.value)
            elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                bindings[node.target.id].append(
                    ast.BinOp(left=node.target, op=node.op, right=node.value)
                )
            elif (
                isinstance(node, ast.For)
                and isinstance(node.target, ast.Name)
                and isinstance(node.iter, ast.Call)
                and call_path_str(node.iter.func)
                in ("range", "cutlass.range", "cutlass.range_constexpr")
            ):
                bindings[node.target.id].append(ast.Constant(value=0))
        candidates = {
            name
            for name, vals in bindings.items()
            if len(vals) == counts[name]
            and name not in shadowed
            and (name not in self.parameters or name in base)
        }
        fixed = set(base) - counts.keys() - shadowed
        while True:
            known = fixed | candidates
            smaller = {
                name
                for name in candidates
                if all(self._number_expr(v, known, nonboolean) for v in bindings[name])
            }
            if smaller == candidates:
                return known
            candidates = smaller

    @functools.cached_property
    def numeric_names(self) -> set[str]:
        return self._number_names(False)

    @functools.cached_property
    def nonboolean_names(self) -> set[str]:
        return self._number_names(True)

    def definitely_nonboolean_numeric(self, value: str | ast.expr) -> bool:
        """All reaching values support ordinary numeric arithmetic, including unary minus."""
        return (
            value in self.nonboolean_names
            if isinstance(value, str)
            else self._number_expr(value, self.nonboolean_names, True)
        )

    def _integer_value(
        self, node: ast.expr, names: set[str], tensors: set[str]
    ) -> bool:
        """Kind of a previously evaluated scalar, including packet unpacking."""
        operands = _numeric_comparison_operands(node)
        if operands is not None:
            return all(
                self._number_expr(value, self.numeric_names, False)
                for value in operands
            )
        if isinstance(node, ast.BinOp):
            return isinstance(node.op, _INTEGER_OPERATORS) and all(
                self._integer_value(arg, names, tensors)
                for arg in (node.left, node.right)
            )
        if isinstance(node, ast.UnaryOp):
            return isinstance(
                node.op, (ast.UAdd, ast.USub, ast.Invert)
            ) and self._integer_value(node.operand, names, tensors)
        if isinstance(node, ast.Subscript):
            return self._scalar_subscript(node) and _is_plain_address(
                node, names.__contains__, converted=True
            )
        if isinstance(node, ast.Call):
            target = call_path_str(node.func)
            if (
                target in ("cute.arch.lane_idx", "cute.arch.warp_idx")
                and not node.args
                and not node.keywords
            ):
                return True
            if (
                target in ("make_warp_uniform", "cute.arch.make_warp_uniform")
                and len(node.args) == 1
                and not node.keywords
            ):
                return self._integer_value(node.args[0], names, tensors)
            if (
                target == "_cute_python_mod"
                and len(node.args) == 2
                and not node.keywords
            ):
                # The helper returns a Python int or a CuTe Integer.
                return True
            if (
                target
                in {
                    "operator.add",
                    "operator.sub",
                    "operator.mul",
                    "operator.floordiv",
                    "operator.mod",
                    "operator.lshift",
                    "operator.rshift",
                    "operator.and_",
                    "operator.or_",
                    "operator.xor",
                }
                and len(node.args) == 2
                and not node.keywords
            ):
                return all(
                    self._integer_value(arg, names, tensors) for arg in node.args
                )

            if (
                target in CUTLASS_INTEGER_TYPE_NAMES
                and len(node.args) == 1
                and not node.keywords
            ):
                return True
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in ("to", "bitcast")
                and isinstance(node.func.value, ast.Call)
                and call_path_str(node.func.value.func) in _NUMERIC_TYPES
                and len(node.args) == 1
                and not node.keywords
                and call_path_str(node.args[0]) in CUTLASS_INTEGER_TYPE_NAMES
            ):
                return True
            if (
                target in ("cute.math.min", "cute.math.max", "_cute_join_cast")
                and len(node.args) == 2
            ):
                return all(
                    self._integer_value(arg, names, tensors) for arg in node.args
                )
            if (
                target in ("cute.arch.load", _SCALAR_POLICY_LOAD, _ELEMENT_POLICY_LOAD)
                and len(node.args) >= 2
            ):
                return call_path_str(node.args[1]) in CUTLASS_INTEGER_TYPE_NAMES
            if (
                target in (_ELEMENT_POLICY_LOAD_IF, "_cute_element_fill_load_if")
                and len(node.args) >= 3
            ):
                return call_path_str(node.args[2]) in CUTLASS_INTEGER_TYPE_NAMES
        if isinstance(node, ast.IfExp):
            return all(
                self._integer_value(part, names, tensors)
                for part in (node.body, node.orelse)
            )
        return _integer_expression(node, "", names, integer_tensors=tensors)

    def _device_value(self, expr: ast.expr, known: set[str]) -> bool:
        if isinstance(expr, ast.Name):
            return expr.id in known
        if isinstance(expr, ast.Attribute) and expr.attr == "iterator":
            return True
        if isinstance(expr, ast.BinOp):
            return self._device_value(expr.left, known) or self._device_value(
                expr.right, known
            )
        if isinstance(expr, ast.UnaryOp):
            return self._device_value(expr.operand, known)
        if isinstance(expr, ast.Compare):
            if any(
                isinstance(op, (ast.Is, ast.IsNot, ast.In, ast.NotIn))
                for op in expr.ops
            ):
                # Identity and membership use Python's truth protocol.
                return False
            values = (expr.left, *expr.comparators)
            return all(
                self._number_expr(v, self.numeric_names, False) for v in values
            ) and any(self._device_value(v, known) for v in values)
        if isinstance(expr, ast.BoolOp):
            return all(self._device_value(v, known) for v in expr.values)
        if isinstance(expr, ast.IfExp):
            # A device predicate forms an SSA result even if its false arm
            # is a Python-backed zero. A Python predicate selects one arm.
            return self._device_value(expr.test, known) or (
                self._device_value(expr.body, known)
                and self._device_value(expr.orelse, known)
            )
        if isinstance(expr, ast.Subscript):
            return self._scalar_subscript(expr) and (
                isinstance(expr.value, ast.Call)
                and call_path_str(expr.value.func) in _COORDINATE_CALLS
                or self._device_value(expr.value, known)
            )
        if isinstance(expr, ast.Call):
            target = call_path_str(expr.func)
            if target in _COMPARISON_CALLS:
                return all(
                    self._number_expr(v, self.numeric_names, False) for v in expr.args
                ) and any(self._device_value(v, known) for v in expr.args)
            if target in _NUMERIC_TYPES:
                return len(expr.args) == 1 and self._device_value(expr.args[0], known)
            if target in ("cute.arch.lane_idx", "cute.arch.warp_idx"):
                return True
            if target in (
                "cute.arch.load",
                _SCALAR_POLICY_LOAD,
                _ELEMENT_POLICY_LOAD,
                _ELEMENT_POLICY_LOAD_IF,
                "_cute_element_fill_load_if",
            ):
                return True
            if isinstance(expr.func, ast.Attribute) and expr.func.attr in (
                "to",
                "bitcast",
                "load",
            ):
                return (
                    _pointer_tensor(expr.func.value) is not None
                    if expr.func.attr == "load"
                    else self._device_value(expr.func.value, known)
                )
            if target == "_cute_join_cast":
                # The second operand chooses the type, not the payload.
                return len(expr.args) == 2 and self._device_value(expr.args[0], known)
            if (
                target
                in (
                    "make_warp_uniform",
                    "cute.arch.make_warp_uniform",
                    "_cute_python_mod",
                    "cute.math.min",
                    "cute.math.max",
                )
                or target in _INTEGER_CALL_OPS
                or target in _COMPARISON_CALLS
            ):
                return any(self._device_value(v, known) for v in expr.args)
        return False

    @functools.cached_property
    def runtime_names(self) -> set[str]:
        """Names known to hold a DSL value. Unknown helper results may be Python."""
        counts, _, _, shadowed = self._bindings
        bindings: dict[str, list[ast.expr]] = defaultdict(list)
        dynamic_loops: Counter[str] = Counter()
        builtin_range = "range" not in (
            self.parameters | counts.keys() | shadowed | self.constexpr_names
        )
        for node in self.scope_nodes:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(target := node.targets[0], ast.Name)
            ):
                bindings[target.id].append(node.value)
            elif (
                isinstance(node, ast.For)
                and isinstance(node.target, ast.Name)
                and isinstance(node.iter, ast.Call)
                and (
                    call_path_str(node.iter.func) == "cutlass.range"
                    or builtin_range
                    and call_path_str(node.iter.func) == "range"
                )
            ):
                dynamic_loops[node.target.id] += 1
        params = (
            self.parameters
            if self.runtime_parameters is None
            else self.runtime_parameters
        )
        base = set(params) - self.constexpr_names - counts.keys() - shadowed

        candidates = {
            n
            for n in counts
            if n not in self.constexpr_names
            and (n not in self.parameters or n in params)
            and n not in shadowed
            and counts[n] == len(bindings[n]) + dynamic_loops[n]
        }
        while True:
            known = base | candidates
            reduced = {
                n
                for n in candidates
                if all(self._device_value(v, known) for v in bindings[n])
            }
            if reduced == candidates:
                return known
            candidates = reduced

    @staticmethod
    def _bound_operands(expr: ast.expr) -> tuple[ast.expr, ...]:
        if isinstance(expr, ast.Call):
            return tuple(expr.args)
        if isinstance(expr, ast.BinOp):
            return expr.left, expr.right
        if isinstance(expr, ast.UnaryOp):
            return (expr.operand,)
        if isinstance(expr, ast.IfExp):
            return expr.body, expr.orelse
        return ()

    @functools.cached_property
    def python_wrappers(self) -> dict[str, frozenset[tuple[int, int]]]:
        """Possible fixed-width wrappers of the Python part of each binding."""
        domains: dict[str, set[tuple[int, int]]] = defaultdict(set)
        for name, inherited in self.captured_wrappers.items():
            domains[name].update(inherited)
        users: dict[str, set[str]] = defaultdict(set)
        for node in self.scope_nodes:
            if (
                not isinstance(node, ast.Assign)
                or len(node.targets) != 1
                or not isinstance(target := node.targets[0], ast.Name)
            ):
                continue
            pending = [node.value]
            while pending:
                expr = pending.pop()
                if isinstance(expr, ast.Name):
                    users[expr.id].add(target.id)
                    continue
                if isinstance(expr, ast.Call):
                    dtype = call_path_str(expr.func)
                    if (
                        isinstance(expr.func, ast.Attribute)
                        and expr.func.attr in ("to", "bitcast")
                        and len(expr.args) == 1
                    ):
                        dtype = call_path_str(expr.args[0])
                    if (domain := integer_bounds(dtype or "")) is not None:
                        domains[target.id].add(domain)
                        continue
                pending.extend(self._bound_operands(expr))
        pending_names = list(domains)
        while pending_names:
            name = pending_names.pop()
            for user in users[name]:
                previous = len(domains[user])
                domains[user].update(domains[name])
                if len(domains[user]) != previous:
                    pending_names.append(user)
        return {name: frozenset(value) for name, value in domains.items()}

    @functools.cached_property
    def python_bounds(self) -> dict[str, tuple[int, int]]:
        counts, _, _, shadowed = self._bindings
        bounds = {
            name: (v, v)
            for name, v in self.constexpr_values.items()
            if name not in counts and name not in shadowed
        }
        bounds.update(
            (name, value)
            for name, value in self.captured_bounds.items()
            if name not in counts and name not in shadowed
        )
        definitions: dict[str, list[ast.expr | ast.For]] = defaultdict(list)
        for node in self.scope_nodes:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(target := node.targets[0], ast.Name)
            ):
                definitions[target.id].append(node.value)
            elif (
                isinstance(node, ast.For)
                and isinstance(node.target, ast.Name)
                and isinstance(node.iter, ast.Call)
                and call_path_str(node.iter.func)
                in {"range", "cutlass.range_constexpr"}
            ):
                definitions[node.target.id].append(node)

        def interval(value: ast.expr | ast.For) -> tuple[int, int] | None:
            if not isinstance(value, ast.For):
                return _python_integer_bounds(
                    value,
                    bounds,
                    self.python_wrappers,
                    scalar_layout=self._scalar_subscript,
                )
            assert isinstance(value.iter, ast.Call)
            parts = [
                _python_integer_bounds(
                    arg,
                    bounds,
                    self.python_wrappers,
                    scalar_layout=self._scalar_subscript,
                )
                for arg in value.iter.args
            ]
            if not 1 <= len(parts) <= 3 or any(v is None for v in parts):
                return None
            limits = [v for v in parts if v is not None]
            start, stop = ((0, 0), limits[0]) if len(limits) == 1 else limits[:2]
            step = limits[2] if len(limits) == 3 else (1, 1)
            if step[0] > 0:
                return start[0], max(start[0], stop[1] - 1)
            if step[1] < 0:
                return min(start[0], stop[0] + 1), start[1]
            return None

        # Publish a bound only after every binding of the name has complete
        # inputs. A dependent loop must never see the first of two bounds.
        missing: dict[str, set[str]] = {}
        users: dict[str, list[str]] = defaultdict(list)
        ready: list[str] = []
        params = (
            self.parameters
            if self.runtime_parameters is None
            else self.runtime_parameters
        )
        runtime_incoming = set(params) - self.constexpr_names
        python_values: dict[str, list[ast.expr | ast.For]] = {}
        for name, values in definitions.items():
            if len(values) != counts[name] or name in shadowed:
                continue
            if (
                name in self.parameters
                and name not in runtime_incoming
                and name not in self.constexpr_values
            ):
                continue
            possible: list[ast.expr | ast.For] = []
            if name in self.constexpr_values:
                possible.append(ast.Constant(value=self.constexpr_values[name]))
            pending = values.copy()
            while pending:
                value = pending.pop()
                if isinstance(value, ast.expr) and self._device_value(
                    value, self.runtime_names
                ):
                    continue
                if isinstance(value, ast.IfExp):
                    # A held value has already selected its arm. Only the
                    # possible Python payloads matter; replay checks the test.
                    pending.extend((value.body, value.orelse))
                else:
                    possible.append(value)
            if not possible:
                continue
            python_values[name] = possible
            deps: set[str] = set()
            for v in possible:
                parts = (
                    v.iter.args
                    if isinstance(v, ast.For) and isinstance(v.iter, ast.Call)
                    else [v]
                )
                for expr in parts:
                    if isinstance(expr, ast.expr):
                        operands = [expr]
                        while operands:
                            operand = operands.pop()
                            if isinstance(operand, ast.Name):
                                deps.add(operand.id)
                            else:
                                operands.extend(self._bound_operands(operand))
            missing[name] = deps - bounds.keys()
            for dep in missing[name]:
                users[dep].append(name)
            if not missing[name]:
                ready.append(name)
        while ready:
            name = ready.pop()
            ranges = [interval(v) for v in python_values[name]]
            if any(v is None for v in ranges):
                continue
            proven = [v for v in ranges if v is not None]
            bounds[name] = min(v[0] for v in proven), max(v[1] for v in proven)
            for user in users[name]:
                missing[user].remove(name)
                if not missing[user]:
                    ready.append(user)
        return bounds

    @functools.cached_property
    def wrapped_integer_bounds(self) -> dict[str, tuple[int, int]]:
        counts, assignments, _, shadowed = self._bindings
        result = {}
        for name, expr in assignments.items():
            if counts[name] != 1 or name in self.parameters or name in shadowed:
                continue
            if (
                isinstance(expr, ast.Subscript)
                and isinstance(expr.value, ast.Attribute)
                and expr.value.attr in _LAYOUT_ATTRIBUTES
                and _is_constant_index(expr.slice)
                and self._scalar_subscript(expr)
            ):
                # A named layout dimension or stride keeps the same integer
                # domain as an inline query even if it is a Python constant.
                result[name] = (
                    0 if expr.value.attr == "shape" else -(2**63),
                    2**63 - 1,
                )
                continue
            if not isinstance(expr, ast.Call):
                continue
            target = call_path_str(expr.func)
            if (
                isinstance(expr.func, ast.Attribute)
                and expr.func.attr in ("to", "bitcast")
                and len(expr.args) == 1
            ):
                target = call_path_str(expr.args[0])
            bounds = integer_bounds(target or "")
            if bounds is not None:
                result[name] = bounds
        return result

    def held_value_fits(self, name: str) -> bool:
        """A device value or a held name whose possible Python payloads fit."""
        if name in self.runtime_names or name in self.wrapped_integer_bounds:
            return True
        bounds = self.python_bounds.get(name)
        return bounds is not None and -(2**63) <= bounds[0] <= bounds[1] < 2**64

    def python_operands_fit(self, expr: ast.expr) -> bool:
        """Whether eager CuTe arithmetic can convert every Python operand.

        A device float stays a device value. A Python float or an unbounded
        integer can fail while tracing, before a device predicate matters.
        Both values of a conditional are possible without its branch proof.
        """
        pending = [expr]
        while pending:
            node = pending.pop()
            if (
                isinstance(node, ast.Call)
                and call_path_str(node.func) == "operator.sub"
                and len(node.args) == 2
                and not node.keywords
            ):
                node = ast.BinOp(left=node.args[0], op=ast.Sub(), right=node.args[1])
            if isinstance(node, ast.IfExp):
                # A bare scalar condition is already evaluated. A conversion
                # or arithmetic in the condition still runs before either arm.
                if not isinstance(node.test, (ast.Name, ast.Constant)):
                    pending.append(node.test)
                pending.extend((node.body, node.orelse))
                continue
            if isinstance(node, ast.Call):
                target = call_path_str(node.func)
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "toint"
                    and not node.args
                    and not node.keywords
                ):
                    # Converting a device pointer to its numeric address does
                    # not read memory. The pointer's numeric operands still
                    # have to fit, including the base of a typed make_ptr.
                    pointer = node.func.value
                    root = pointer
                    while isinstance(root, ast.BinOp) and isinstance(
                        root.op, (ast.Add, ast.Sub)
                    ):
                        off = root.right
                        if not self.integer_result(off):
                            return False
                        if isinstance(root.op, ast.Sub):
                            off = ast.UnaryOp(op=ast.USub(), operand=off)
                        pending.append(off)
                        root = root.left
                    if _pointer_tensor(pointer) is None and not (
                        isinstance(root, ast.Call)
                        and call_path_str(root.func) == "cute.make_ptr"
                    ):
                        return False
                    pending.append(root)
                    continue
                if (
                    target == "cute.make_ptr"
                    and len(node.args) == 3
                    and not node.keywords
                    and call_path_str(node.args[0]) in _NUMERIC_TYPES
                    and call_path_str(node.args[2]) == "cute.AddressSpace.gmem"
                ):
                    pending.append(node.args[1])
                    continue
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "load"
                    and _pointer_tensor(node.func.value) is not None
                    and not node.args
                    and not node.keywords
                ):
                    # The element itself is a device value; the pointer
                    # can still expose an unbounded Python offset.
                    pending.append(node.func.value)
                    continue
                if (
                    target
                    in ("cute.arch.load", _SCALAR_POLICY_LOAD, _ELEMENT_POLICY_LOAD)
                    and len(node.args) >= 2
                ):
                    pending.append(node.args[0])
                    continue
                if (
                    target in (_ELEMENT_POLICY_LOAD_IF, "_cute_element_fill_load_if")
                    and len(node.args) >= 3
                ):
                    pending.extend(node.args[:2])
                    continue
            if (
                isinstance(node, ast.BinOp)
                and isinstance(node.op, ast.Sub)
                and not self._number_expr(node.left, self.numeric_names, False)
            ):
                # Pointer.__sub__ calls __add__(-offset). A named or
                # composed pointer needs the explicit negation's entire
                # kind and Python-range proof as well.
                node = ast.BinOp(
                    left=node.left,
                    op=ast.Add(),
                    right=ast.UnaryOp(op=ast.USub(), operand=node.right),
                )
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
                # CuTe numeric wrappers do not implement Python's __pos__,
                # including when the wrapper still contains a Python integer.
                if (
                    not self.trace_time(node.operand)
                    or _wrapper_domains(node.operand, self.python_wrappers)
                    or _python_integer_bounds(
                        node.operand,
                        self.python_bounds,
                        scalar_layout=self._scalar_subscript,
                    )
                    is None
                ):
                    return False
            if (
                isinstance(node, ast.UnaryOp)
                and isinstance(node.op, ast.Invert)
                and not self._integer_value(
                    node.operand, self.integer_names, set(self.integer_tensors)
                )
            ):
                return False
            if (
                isinstance(node, ast.UnaryOp)
                and isinstance(node.op, ast.USub)
                and not self.trace_time(node.operand)
                and not self.definitely_nonboolean_numeric(node.operand)
            ):
                return False
            if isinstance(node, ast.Name):
                if not self.held_value_fits(node.id):
                    return False
                continue
            if isinstance(
                node, (ast.Constant, ast.UnaryOp, ast.BinOp)
            ) and not self._device_value(node, self.runtime_names):
                available = self.wrapped_integer_bounds | self.python_bounds
                value = _python_integer_bounds(
                    node,
                    available,
                    self.python_wrappers,
                    scalar_layout=self._scalar_subscript,
                )
                if value is None or not -(2**63) <= value[0] <= value[1] < 2**64:
                    return False
            if isinstance(node, ast.Constant):
                continue
            if isinstance(node, ast.BinOp):
                pending.extend((node.left, node.right))
            elif isinstance(node, ast.UnaryOp):
                pending.append(node.operand)
            elif isinstance(node, ast.BoolOp):
                pending.extend(node.values)
            elif isinstance(node, ast.Compare):
                pending.extend((node.left, *node.comparators))
            elif isinstance(node, ast.Call):
                target = call_path_str(node.func)
                if (
                    target in _NUMERIC_TYPES - CUTLASS_INTEGER_TYPE_NAMES
                    and not self._device_value(node, self.runtime_names)
                ):
                    return False
                if (
                    target in ("cute.arch.lane_idx", "cute.arch.warp_idx")
                    and not node.args
                    and not node.keywords
                ):
                    continue
                if (
                    target not in _NUMERIC_TYPES
                    and target
                    not in {
                        "_cute_join_cast",
                        "_cute_python_mod",
                        "make_warp_uniform",
                        "cute.arch.make_warp_uniform",
                        "cute.math.min",
                        "cute.math.max",
                    }
                    and target not in _INTEGER_CALL_OPS
                    and target not in _COMPARISON_CALLS
                ):
                    return False
                if node.keywords:
                    return False
                if (
                    target == "_cute_python_mod"
                    and len(node.args) == 2
                    and not self._device_value(node, self.runtime_names)
                    and _wrapper_domains(node, self.python_wrappers)
                ):
                    # python_mod determines the promoted wrapper using lhs + rhs.
                    summed = ast.BinOp(
                        left=node.args[0], op=ast.Add(), right=node.args[1]
                    )
                    if (
                        _python_integer_bounds(
                            summed,
                            self.wrapped_integer_bounds | self.python_bounds,
                            self.python_wrappers,
                            scalar_layout=self._scalar_subscript,
                        )
                        is None
                    ):
                        return False
                if target in _INTEGER_CALL_OPS and not self._device_value(
                    node, self.runtime_names
                ):
                    value = _python_integer_bounds(
                        node,
                        self.wrapped_integer_bounds | self.python_bounds,
                        self.python_wrappers,
                        scalar_layout=self._scalar_subscript,
                    )
                    if value is None or not -(2**63) <= value[0] <= value[1] < 2**64:
                        return False
                pending.extend(node.args)
            elif isinstance(node, ast.Subscript):
                if not self._scalar_subscript(node) or not _is_plain_address(
                    node, self.is_integer, converted=True
                ):
                    return False
            elif isinstance(node, ast.Attribute):
                if node.attr != "iterator" or not isinstance(node.value, ast.Name):
                    return False
            elif not isinstance(node, ast.Name):
                return False
        return True

    def integer_result(self, value: ast.expr) -> bool:
        return self._integer_value(value, self.integer_names, set(self.integer_tensors))

    def may_expose(self, pointer: ast.expr) -> bool:
        base = pointer
        while isinstance(base, ast.BinOp) and isinstance(base.op, (ast.Add, ast.Sub)):
            if not self.integer_result(base.right):
                return False
            base = base.left
        return _is_plain_address(
            pointer, self.is_integer, integer_value=self.integer_result
        ) and self.python_operands_fit(pointer)


_NESTED_SCOPES = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Lambda,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


def _is_plain_address(
    node: ast.expr,
    integer_names: Callable[[str], bool],
    *,
    converted: bool = False,
    integer_value: Callable[[ast.expr], bool] | None = None,
) -> bool:
    """Whether this pointer expression is defined on lanes its mask excludes.

    A predicated instruction evaluates its address eagerly. Integer casts
    therefore need integer operands, and a quotient needs a nonzero divisor.
    Memory reads, helper calls and conditionals remain under the original mask.
    """
    operands = _numeric_comparison_operands(node)
    if operands is not None:
        # Only a single comparison of plain integer operands can be replayed.
        # A chain short-circuits, and a pair of device floats can require an
        # unsupported promotion. A previously held comparison is already a Boolean.
        if isinstance(node, ast.Compare) and len(node.ops) != 1:
            return False
        return integer_value is not None and all(
            integer_value(value)
            and _is_plain_address(value, integer_names, integer_value=integer_value)
            for value in operands
        )
    if isinstance(node, ast.Name):
        return not converted or integer_names(node.id)
    if isinstance(node, ast.Constant):
        return type(node.value) in (int, bool)
    if isinstance(node, ast.Attribute):
        return not converted and _is_plain_address(
            node.value, integer_names, integer_value=integer_value
        )
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, (ast.FloorDiv, ast.Mod)):
            if (
                not isinstance(node.right, ast.Constant)
                or type(node.right.value) is not int
                or node.right.value <= 0
            ):
                return False
        elif isinstance(node.op, (ast.LShift, ast.RShift)):
            if (
                not isinstance(node.right, ast.Constant)
                or type(node.right.value) is not int
                or node.right.value < 0
            ):
                return False
        elif not isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.BitAnd, ast.BitOr, ast.BitXor)
        ):
            return False
        return all(
            _is_plain_address(
                part, integer_names, converted=converted, integer_value=integer_value
            )
            for part in (node.left, node.right)
        )
    if isinstance(node, ast.UnaryOp):
        return isinstance(
            node.op, (ast.UAdd, ast.USub, ast.Invert)
        ) and _is_plain_address(
            node.operand,
            integer_names,
            converted=converted,
            integer_value=integer_value,
        )
    if isinstance(node, ast.Subscript):
        if not _is_constant_index(node.slice):
            return False
        value = node.value
        if isinstance(value, ast.Call):
            return (
                call_path_str(value.func) in _COORDINATE_CALLS
                and isinstance(node.slice, ast.Constant)
                and type(node.slice.value) is int
                and 0 <= node.slice.value < 3
                and not value.args
                and not value.keywords
            )
        return (
            isinstance(value, ast.Attribute)
            and value.attr in _LAYOUT_ATTRIBUTES
            and _is_plain_address(
                value.value, integer_names, integer_value=integer_value
            )
        )
    if isinstance(node, ast.Call):
        return (
            call_path_str(node.func) in CUTLASS_INTEGER_TYPE_NAMES
            and len(node.args) == 1
            and not node.keywords
            and _is_plain_address(
                node.args[0], integer_names, converted=True, integer_value=integer_value
            )
        )
    return False


def _pointer_tensor(pointer: ast.expr) -> str | None:
    """The tensor whose elements ``pointer`` addresses: ``X.iterator`` plus
    or minus offsets that name no iterator, so the pointer keeps ``X``'s
    element type.  None for any other pointer (a named or selected pointer,
    a cast one)."""
    node = pointer
    while isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        if any(
            isinstance(child, ast.Attribute) and child.attr == "iterator"
            for child in ast.walk(node.right)
        ):
            return None
        node = node.left
    if (
        isinstance(node, ast.Attribute)
        and node.attr == "iterator"
        and isinstance(node.value, ast.Name)
    ):
        return node.value.id
    return None


def _helper_call(name: str, arguments: list[ast.expr], like: ast.AST) -> ast.Call:
    return ast.copy_location(
        ast.Call(func=ast.Name(id=name, ctx=ast.Load()), args=arguments, keywords=[]),
        like,
    )


class _HintElementLoads(ast.NodeTransformer):
    def __init__(
        self,
        hints: Mapping[str, tuple[str, str]],
        predicate_lowered: bool,
        facts: _MaskedAddressFacts,
    ) -> None:
        self.hints = hints
        self.predicate_lowered = predicate_lowered
        self.facts = facts
        # Inside a branch of a conditional expression a hinted load would be
        # inline PTX under a branch: nothing is rewritten there.  The
        # masked-zero form is taken at the top of its expression only.
        self.conditional_depth = 0

    def visit(self, node: ast.AST) -> ast.AST:
        if not isinstance(node, _NESTED_SCOPES):
            return super().visit(node)
        if not any(
            isinstance(part, ast.Call)
            and (
                isinstance(part.func, ast.Attribute)
                and part.func.attr == "load"
                or call_path_str(part.func) == _SCALAR_POLICY_LOAD
            )
            for part in ast.walk(node)
        ):
            return node
        # Keep policies on free tensor references, including closures and
        # comprehensions. Local names cannot inherit their outer kind or hint.
        locals_ = binding_names(node) | {
            part.arg for part in ast.walk(node) if isinstance(part, ast.arg)
        }
        active = {n: v for n, v in self.hints.items() if n not in locals_}
        exprs = [
            part for part in ast.iter_child_nodes(node) if isinstance(part, ast.expr)
        ]
        stmts = [
            part for part in ast.iter_child_nodes(node) if isinstance(part, ast.stmt)
        ]
        parameters = (
            {
                arg.arg
                for arg in (
                    *node.args.posonlyargs,
                    *node.args.args,
                    *node.args.kwonlyargs,
                )
            }
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
            else locals_
        )
        facts = _MaskedAddressFacts.from_body(
            [*stmts, *(ast.Expr(value=e) for e in exprs)],
            parameters,
            integer_parameters=self.facts.integer_names - locals_,
            integer_tensors=self.facts.integer_tensors - locals_,
            constexpr_names=self.facts._python_names - locals_,
            constexpr_values={
                name: lo
                for name, (lo, hi) in self.facts.python_bounds.items()
                if lo == hi and name not in locals_ and name in self.facts._python_names
            },
            runtime_parameters=self.facts.runtime_names - locals_,
            numeric_parameters=self.facts.numeric_names - locals_,
            nonboolean_parameters=self.facts.nonboolean_names - locals_,
            nonboolean_tensors=self.facts.nonboolean_tensors - locals_,
            flat_tensors=self.facts.flat_tensors - locals_,
            tensor_ranks={
                n: r for n, r in self.facts.tensor_ranks.items() if n not in locals_
            },
            captured_bounds={
                name: value
                for name, value in self.facts.python_bounds.items()
                if name not in locals_
            },
            captured_wrappers={
                name: value
                for name, value in self.facts.python_wrappers.items()
                if name not in locals_
            },
        )
        nested = _HintElementLoads(active, self.predicate_lowered, facts)
        nested.conditional_depth = self.conditional_depth
        if isinstance(
            node, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            # The body owns the new bindings; defaults, decorators, and
            # class bases still run under the surrounding environment.
            for field, value in ast.iter_fields(node):
                visitor = nested if field == "body" else self
                if isinstance(value, ast.AST):
                    setattr(node, field, visitor.visit(value))
                elif isinstance(value, list):
                    setattr(
                        node,
                        field,
                        [
                            visitor.visit(item) if isinstance(item, ast.AST) else item
                            for item in value
                        ],
                    )
            return node
        assert isinstance(
            node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
        )
        # Python obtains the first iterable before entering the comprehension.
        for index, generator in enumerate(node.generators):
            generator.iter = cast(
                "ast.expr", (self if index == 0 else nested).visit(generator.iter)
            )
            generator.target = cast("ast.expr", nested.visit(generator.target))
            generator.ifs = [
                cast("ast.expr", nested.visit(test)) for test in generator.ifs
            ]
        if isinstance(node, ast.DictComp):
            node.key = cast("ast.expr", nested.visit(node.key))
            node.value = cast("ast.expr", nested.visit(node.value))
        else:
            node.elt = cast("ast.expr", nested.visit(node.elt))
        return node

    def plain_load(self, node: ast.expr) -> tuple[ast.expr, str, str] | None:
        """``(pointer, dtype, policy)`` of a plain ``(PTR).load()`` of a
        hinted tensor's element."""
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "load"
            and not node.args
            and not node.keywords
        ):
            return None
        pointer = node.func.value
        hint = self.hints.get(_pointer_tensor(pointer) or "")
        return None if hint is None else (pointer, *hint)

    def hinted_load(self, node: ast.expr) -> tuple[ast.expr, str, str] | None:
        """``(pointer, dtype, policy)`` of a lowered hinted scalar load,
        ``_cute_scalar_policy_load(PTR, cutlass.T, 'policy')``."""
        if not (
            self.predicate_lowered
            and isinstance(node, ast.Call)
            and call_path_str(node.func) == _SCALAR_POLICY_LOAD
            and len(node.args) == 3
            and not node.keywords
            and isinstance(node.args[2], ast.Constant)
            and isinstance(node.args[2].value, str)
        ):
            return None
        return node.args[0], ast.unparse(node.args[1]), node.args[2].value

    def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
        # ``load if mask else T(0)``: the masked element load.  The
        # predicated helper loads under the mask in one instruction and
        # yields the same zero where the mask is false.  It evaluates the
        # address for a masked-off element too, so the address must be
        # plain arithmetic; any other load keeps its conditional, and a
        # plain load its plain form.
        load = self.plain_load(node.body) or self.hinted_load(node.body)
        if (
            load is not None
            and not self.conditional_depth
            and _is_zero_of(node.orelse, load[1])
        ):
            pointer, dtype, policy = load
            if self.facts.trace_time(node.test):
                # Preserve both lazy evaluation and the requested cache
                # policy. The Python false branch never builds the pointer.
                node.body = _helper_call(
                    _ELEMENT_POLICY_LOAD,
                    [
                        pointer,
                        ast.parse(dtype, mode="eval").body,
                        ast.Constant(value=policy),
                    ],
                    node.body,
                )
                return node
            if self.facts.may_expose(pointer):
                return _helper_call(
                    _ELEMENT_POLICY_LOAD_IF,
                    [
                        pointer,
                        cast("ast.expr", self.visit(node.test)),
                        ast.parse(dtype, mode="eval").body,
                        ast.Constant(value=policy),
                    ],
                    node,
                )
        node.test = cast("ast.expr", self.visit(node.test))
        self.conditional_depth += 1
        node.body = cast("ast.expr", self.visit(node.body))
        node.orelse = cast("ast.expr", self.visit(node.orelse))
        self.conditional_depth -= 1
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        load = None if self.conditional_depth else self.plain_load(node)
        if load is None:
            return self.generic_visit(node)
        pointer, dtype, policy = load
        return _helper_call(
            _ELEMENT_POLICY_LOAD,
            [pointer, ast.parse(dtype, mode="eval").body, ast.Constant(value=policy)],
            node,
        )


def hint_element_loads(
    definition: ast.FunctionDef,
    hints: Mapping[str, tuple[str, str] | None],
    *,
    predicate_lowered: bool = True,
    integer_parameters: frozenset[str] = frozenset(),
    integer_tensors: frozenset[str] = frozenset(),
    nonboolean_parameters: frozenset[str] = frozenset(),
    nonboolean_tensors: frozenset[str] = frozenset(),
    flat_tensors: frozenset[str] | None = None,
    tensor_ranks: Mapping[str, int] | None = None,
    constexpr_names: frozenset[str] = frozenset(),
    constexpr_values: Mapping[str, int] | None = None,
) -> list[ast.stmt]:
    """The body of the kernel ``definition`` with the element-load forms of
    ``cute_scalar_load_hints`` and ``cute_narrow_load_hints``.

    ``hints`` maps a tensor parameter to the cutlass type of its elements
    and the cache policy its load slots name (``element_load_hint``, recorded
    by the load lowering), or to None where the tensor takes no hint (one of
    its 2-byte loads spells out its own policy).  Every ``(X.iterator + offset).load()`` of such a
    tensor that is still a plain element load takes it:
    ``_cute_element_policy_load(ptr, T, policy)``.  This is the last pass, so
    the loads the vectorizers merged into packets, the loads a register
    serves and the loads other passes rewrote are gone, and no pass saw a
    hinted form it does not read.  A hint changes no value, so which loads
    remain is a matter of speed only.

    A hinted load under a mask, ``load if mask else T(0)`` with a plain
    hinted tensor load or (``predicate_lowered``: the scalar knob, not the
    narrow one alone) a lowered ``_cute_scalar_policy_load`` as its load,
    becomes ``_cute_element_policy_load_if(ptr, mask, T, policy)``:
    one predicated load, where inline PTX inside the conditional compiles to
    a branch around it.  That needs the masked-off value to be ``T(0)`` of
    the load's type and the address to be plain arithmetic
    (``_is_plain_address``), since the predicated form evaluates the address
    where the mask is false too. A trace-time mask keeps the conditional
    and places the hinted load in its true arm. Other conditional loads
    that cannot use the predicated form keep their original lowering.

    A tensor is taken by name: only parameters of ``definition`` that the
    body never rebinds count.
    """
    # A tuple or call may be reused as both a default and a nested body's
    # expression. Each occurrence must receive only its own scope's hint.
    dealias_shared_nodes(definition.body)
    facts = _MaskedAddressFacts.from_definition(
        definition,
        integer_parameters,
        integer_tensors,
        constexpr_names,
        constexpr_values,
        nonboolean_parameters=nonboolean_parameters,
        nonboolean_tensors=nonboolean_tensors,
        flat_tensors=hints.keys() if flat_tensors is None else flat_tensors,
        tensor_ranks=tensor_ranks,
    )
    counts, _, _, shadowed = facts._bindings
    hint = _HintElementLoads(
        {
            name: value
            for name, value in hints.items()
            if value is not None
            and name in facts.parameters
            and name not in counts
            and name not in shadowed
        },
        predicate_lowered,
        facts,
    )
    return [cast("ast.stmt", hint.visit(statement)) for statement in definition.body]
