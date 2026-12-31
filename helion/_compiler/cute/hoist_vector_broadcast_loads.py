"""Hoist straddling broadcast scalar loads out of flattened vector loops.

When a flattened N-D pointwise tile vectorizes along its contiguous flat index
``offsets = base + elem_off`` over a span ``S`` (either a single vector loop
``for vec_lane in cutlass.range_constexpr(V):`` with ``S = V``, or a blocked
outer lane loop ``for lane in cutlass.range_constexpr(L):`` of contiguous
``V``-element packets with ``S = L * V``) and a broadcast tensor is indexed by
a quotient ``offsets // D`` where ``D >= S`` and ``D % V != 0``,
``divide_vector_bases`` leaves ``offsets // D`` inside the vector loop.  Each
element then repeats the integer division and reloads the same broadcast
address from L1::

    for lane in cutlass.range_constexpr(2):
        lane_base = offsets_base + cutlass.Int32(lane) * 8
        for vec_lane in cutlass.range_constexpr(8):
            offsets = lane_base + cutlass.Int32(vec_lane)
            indices_1 = cutlass.Int32(
                cutlass.Uint32(
                    cutlass.Int32(cutlass.Uint32(offsets) // cutlass.Uint32(49))
                )
                % cutlass.Uint32(2048)
            )
            tmp1 = (in1.iterator + cutlass.Int32(indices_1) * ...).load()

Because ``0 <= base <= 2**31 - S`` and ``D >= S``, the contiguous span
``[base, base + S - 1]`` crosses at most one multiple of ``D``: ``offsets // D``
is ``q0 = base // D`` while ``r0 + elem_off < D`` and ``q1 = q0 + 1`` once
``r0 + elem_off >= D`` (where ``r0 = base - q0 * D``).  The whole span crosses
a boundary iff ``r0 >= D - (S - 1)``.  This pass computes ``q0``, ``r0``,
``q1``, the boundary predicate, and each broadcast load's two values once
before the loop (predicating the second load on the boundary crossing and any
upper bound on ``offsets`` so no speculative out-of-bounds read is ever
issued), and selects between them inside the vector loop::

    _straddle_q0 = cutlass.Uint32(offsets_base) // cutlass.Uint32(49)
    _straddle_r0 = cutlass.Int32(
        cutlass.Uint32(offsets_base) - _straddle_q0 * cutlass.Uint32(49)
    )
    _straddle_q1 = _straddle_q0 + cutlass.Uint32(1)
    _straddle_cross = _straddle_r0 >= cutlass.Int32(34)
    _straddle_indices_1_0 = cutlass.Int32(
        cutlass.Uint32(cutlass.Int32(_straddle_q0)) % cutlass.Uint32(2048)
    )
    _straddle_indices_1_1 = cutlass.Int32(
        cutlass.Uint32(cutlass.Int32(_straddle_q1)) % cutlass.Uint32(2048)
    )
    _hoist_tmp1_0 = (in1.iterator + cutlass.Int32(_straddle_indices_1_0) * ...).load()
    _hoist_tmp1_1 = (
        (in1.iterator + cutlass.Int32(_straddle_indices_1_1) * ...).load()
        if _straddle_cross
        else cutlass.Float32(0)
    )
    for lane in cutlass.range_constexpr(2):
        ...
        for vec_lane in cutlass.range_constexpr(8):
            _straddle_use1 = _straddle_r0 >= cutlass.Int32(49 - (lane * 8 + vec_lane))
            tmp1 = _hoist_tmp1_1 if _straddle_use1 else _hoist_tmp1_0

The hoisted loads stay plain ``.load()`` / ``_cute_scalar_policy_load(...)``
expressions so ``predicate_element_loads`` and ``hint_element_loads`` still
apply their configured cache policies.  After hoisting unmasked/always-true
broadcast loads, step 5b also hoists pure, non-trapping scalar broadcast
computation chains (e.g. dtype casts, ``var + eps``, ``cute.math.rsqrt``) whose
loop-defined inputs come exclusively from hoisted values of one base divisor,
and drops hoisted selects whose values are no longer read in the vector loop.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ._ast_pass_utils import _is_proven_relocatable_call
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import deep_clone
from ._ast_pass_utils import exposed_reads
from ._ast_pass_utils import is_constexpr_range
from ._ast_pass_utils import loop_extent
from ._ast_pass_utils import loop_target_names
from ._ast_pass_utils import name_assignment
from ._ast_pass_utils import names_read
from ._ast_pass_utils import names_stored_or_deleted
from ._ast_pass_utils import parse_expr
from ._ast_pass_utils import rename_names
from ._ast_pass_utils import tensor_roots_may_alias
from .address_maps import _LOOP_CALLS
from .dtypes import CUTLASS_DTYPE_NAME
from .fuse_two_pass_loads import _is_store_call
from .hoist_lane_invariant_loads import _address_roots
from .hoist_lane_invariant_loads import _store_root
from .hoist_lane_invariant_reductions import _is_atomic_call
from .hoist_lane_invariant_reductions import _is_private_store_staging_append
from .hoist_lane_invariant_reductions import _rmem_declaration
from .packet_access import call_write_roots
from .scalar_recipe import is_rounded_multiply

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Mapping

    import torch

    from .lane_invariant_division import LaunchExtents

_INT32_MAX = (1 << 31) - 1
_MAX_DIVISOR = 1 << 30
_INT_CAST_CALLS = frozenset(("cutlass.Int32", "cutlass.Uint32", "cutlass.Int64"))
_SCALAR_TYPE_CALLS = frozenset(CUTLASS_DTYPE_NAME.values()) | frozenset(
    ("cutlass.Uint8", "cutlass.Uint16", "cutlass.Uint32", "cutlass.Uint64")
)
_SCALAR_POLICY_LOAD = "_cute_scalar_policy_load"
_POLICY_LOAD_CALLS = frozenset(
    (
        _SCALAR_POLICY_LOAD,
        "_cute_element_policy_load",
        "_cute_element_policy_load_if",
    )
)


_SAFE_HOIST_OPERATOR_CALLS = frozenset(
    (
        "operator.add",
        "operator.sub",
        "operator.mul",
        "operator.neg",
        "operator.pos",
        "operator.lt",
        "operator.le",
        "operator.gt",
        "operator.ge",
        "operator.eq",
        "operator.ne",
        "operator.and_",
        "operator.or_",
        "operator.xor",
    )
)


def _is_safe_hoist_broadcast_expr(expr: ast.expr) -> bool:
    """Whether ``expr`` is a pure, non-trapping scalar expression that may be
    evaluated ahead of a straddling vector loop for both the primary (``_0``)
    and straddling (``_1``, possibly zero-filled when not crossing) sides.

    Rejects all memory accesses, integer division/modulo (which can trap on the
    zero fill of side ``_1``), bit shifts, subscripts, and unproven calls.
    """

    def visit(node: ast.AST) -> bool:
        if isinstance(node, ast.Constant):
            return isinstance(node.value, (int, float, bool))
        if isinstance(node, ast.Name):
            return isinstance(node.ctx, ast.Load)
        if isinstance(node, ast.UnaryOp):
            return isinstance(
                node.op, (ast.UAdd, ast.USub, ast.Invert, ast.Not)
            ) and visit(node.operand)
        if isinstance(node, ast.BinOp):
            return (
                isinstance(
                    node.op,
                    (
                        ast.Add,
                        ast.Sub,
                        ast.Mult,
                        ast.Div,
                        ast.BitAnd,
                        ast.BitOr,
                        ast.BitXor,
                    ),
                )
                and visit(node.left)
                and visit(node.right)
            )
        if isinstance(node, ast.Compare):
            return (
                all(
                    isinstance(
                        op, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)
                    )
                    for op in node.ops
                )
                and visit(node.left)
                and all(visit(c) for c in node.comparators)
            )
        if isinstance(node, ast.BoolOp):
            return isinstance(node.op, (ast.And, ast.Or)) and all(
                visit(v) for v in node.values
            )
        if isinstance(node, ast.IfExp):
            return visit(node.test) and visit(node.body) and visit(node.orelse)
        if isinstance(node, ast.Call):
            if is_rounded_multiply(node):
                operands = node.args[0]
                return isinstance(operands, ast.Tuple) and all(
                    visit(elt) for elt in operands.elts
                )
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "bitcast"
                and len(node.args) == 1
                and not node.keywords
                and call_path_str(node.args[0]) in _SCALAR_TYPE_CALLS
            ):
                return visit(node.func.value)
            if not all(visit(a) for a in node.args) or not all(
                visit(kw.value) for kw in node.keywords
            ):
                return False
            path = call_path_str(node.func)
            if path is None:
                return False
            if path in _SCALAR_TYPE_CALLS:
                return True
            if path.startswith(("cute.math.", "math.")):
                return True
            if path in ("cute.arch.fmax", "cute.arch.fmin"):
                return True
            return path in _SAFE_HOIST_OPERATOR_CALLS
        return False

    return visit(expr)


def _make_use1_select(use1_var: str, v1: str, v0: str) -> ast.IfExp:
    return ast.IfExp(
        test=ast.Name(id=use1_var, ctx=ast.Load()),
        body=ast.Name(id=v1, ctx=ast.Load()),
        orelse=ast.Name(id=v0, ctx=ast.Load()),
    )


@dataclass(frozen=True)
class _HoistExpr:
    """A pure broadcast expression inside the vector loop derived solely from
    hoisted broadcast values of one base divisor."""

    stmt_index: int
    target: str
    rhs: ast.expr
    divisor: int


@dataclass(frozen=True)
class _StraddleDef:
    """A pure expression inside the vector loop that depends on ``offsets``
    only through quotients ``offsets // (m * divisor)``."""

    divisor: int
    expr: ast.expr
    stmt_index: int


@dataclass(frozen=True)
class _HoistLoad:
    """An eligible broadcast scalar load inside the vector loop."""

    stmt_index: int
    target: str
    pointer: ast.expr
    divisor: int
    mask_kind: str  # "none" | "true" | "lt"
    mask_name: str | None
    mask_bound: int | None
    zero_expr: ast.expr
    # When the original load was `_cute_scalar_policy_load(ptr, dtype, policy)`,
    # holds `(dtype_expr, policy_expr)` so the hoisted loads preserve the policy.
    policy_args: tuple[ast.expr, ast.expr] | None = None


def _int_const(node: ast.AST, constexpr_values: Mapping[str, int]) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) is int
    ):
        return -node.operand.value
    if isinstance(node, ast.Name) and node.id in constexpr_values:
        return constexpr_values[node.id]
    if (
        isinstance(node, ast.Call)
        and len(node.args) == 1
        and not node.keywords
        and call_path_str(node.func) in _INT_CAST_CALLS
    ):
        return _int_const(node.args[0], constexpr_values)
    return None


def _is_pure_constant_fill(node: ast.expr) -> bool:
    """Whether ``node`` is a pure scalar constant (or cast of one) safe to
    evaluate speculatively in the hoisted prefix."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, bool)):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_pure_constant_fill(node.operand)
    if (
        isinstance(node, ast.Call)
        and len(node.args) == 1
        and not node.keywords
        and call_path_str(node.func) in _SCALAR_TYPE_CALLS
    ):
        return _is_pure_constant_fill(node.args[0])
    return False


def _strip_int_cast(node: ast.expr) -> ast.expr:
    while (
        isinstance(node, ast.Call)
        and len(node.args) == 1
        and not node.keywords
        and call_path_str(node.func) in _INT_CAST_CALLS
    ):
        node = node.args[0]
    return node


def _is_name_or_cast(node: ast.expr, name: str) -> bool:
    inner = _strip_int_cast(node)
    return isinstance(inner, ast.Name) and inner.id == name


_UNKNOWN_TYPE = "unknown"
_PROVEN_INT_TYPES = frozenset(("cutlass.Int32", "cutlass.Uint32", "cutlass.Int64"))


def _promote_scalar_type(left: str | None, right: str | None) -> str | None:
    """Promote two CuTe integer scalar types (``None`` = Python int literal)."""
    if left == _UNKNOWN_TYPE or right == _UNKNOWN_TYPE:
        return _UNKNOWN_TYPE
    if left is None:
        return right
    if right is None:
        return left
    if left == right:
        return left
    if left in _PROVEN_INT_TYPES and right in _PROVEN_INT_TYPES:
        if "cutlass.Int64" in (left, right):
            return "cutlass.Int64"
    return _UNKNOWN_TYPE


def _python_int_scalar_type(lo: int, hi: int) -> str | None:
    """CuTe DSL scalar type of a Python int in ``[lo, hi]``: ``None`` when
    guaranteed within Int32 (promotes like Int32 via ``Numeric._from_python_value``),
    ``cutlass.Int64`` when strictly outside Int32 and within Int64, else unknown."""
    if -(1 << 31) <= lo <= hi <= _INT32_MAX:
        return None
    if (hi < -(1 << 31) or lo > _INT32_MAX) and -(1 << 63) <= lo <= hi <= (1 << 63) - 1:
        return "cutlass.Int64"
    return _UNKNOWN_TYPE


def _eval_bounds(
    node: ast.expr,
    env: Mapping[str, tuple[int, int, str | None]],
    constexpr_values: Mapping[str, int],
    launch: LaunchExtents | None,
) -> tuple[int, int, str | None] | None:
    """Compute a sound inclusive integer range ``(lo, hi, scalar_type)`` for ``node``.

    ``scalar_type is None`` means a Python ``int`` (arithmetic with another
    Python ``int`` stays a Python ``int``; conversion to ``Int32`` / ``Int64``
    happens only where it meets a CuTe-typed operand in ``BinOp``).
    """
    if isinstance(node, ast.Constant) and type(node.value) is int:
        v = node.value
        return (v, v, None)
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id in constexpr_values:
            v = constexpr_values[node.id]
            return (v, v, None)
        return None
    if isinstance(node, ast.Subscript):
        if (
            launch is not None
            and isinstance(node.value, ast.Call)
            and not node.value.args
            and not node.value.keywords
            and isinstance(node.slice, ast.Constant)
            and type(node.slice.value) is int
        ):
            call = call_path_str(node.value.func)
            if call is not None:
                coord = launch.coordinate(call, node.slice.value)
                if coord is not None:
                    return (coord[0], coord[1], "cutlass.Int32")
        return None
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        path = call_path_str(node.func)
        if path in _INT_CAST_CALLS:
            b = _eval_bounds(node.args[0], env, constexpr_values, launch)
            if b is None:
                return None
            lo, hi, _ = b
            if path == "cutlass.Int32" and not (-(1 << 31) <= lo <= hi <= _INT32_MAX):
                return None
            if path == "cutlass.Uint32" and not (0 <= lo <= hi <= (1 << 32) - 1):
                return None
            if path == "cutlass.Int64" and not (
                -(1 << 63) <= lo <= hi <= (1 << 63) - 1
            ):
                return None
            return (lo, hi, path)
        return None
    if isinstance(node, ast.BinOp):
        left = _eval_bounds(node.left, env, constexpr_values, launch)
        right = _eval_bounds(node.right, env, constexpr_values, launch)
        if left is None or right is None:
            return None
        llo, lhi, lty = left
        rlo, rhi, rty = right
        if isinstance(node.op, ast.Add):
            lo, hi = llo + rlo, lhi + rhi
        elif isinstance(node.op, ast.Sub):
            lo, hi = llo - rhi, lhi - rlo
        elif isinstance(node.op, ast.Mult) and llo >= 0 and rlo >= 0:
            lo, hi = llo * rlo, lhi * rhi
        elif isinstance(node.op, ast.FloorDiv) and llo >= 0 and rlo == rhi and rlo > 0:
            lo, hi = llo // rlo, lhi // rlo
        elif isinstance(node.op, ast.Mod) and llo >= 0 and rlo == rhi and rlo > 0:
            lo, hi = 0, min(lhi, rlo - 1)
        else:
            return None
        # Reject any intermediate result outside signed 32-bit range so no
        # intermediate Int32 arithmetic can wrap before a later // or %.
        if lo < -(1 << 31) or hi > _INT32_MAX:
            return None
        if lty is None and rty is None:
            result_ty: str | None = None
        else:
            eff_lty = _python_int_scalar_type(llo, lhi) if lty is None else lty
            eff_rty = _python_int_scalar_type(rlo, rhi) if rty is None else rty
            result_ty = _promote_scalar_type(eff_lty, eff_rty)
        return (lo, hi, result_ty)
    return None


def _quotient_result_type(
    node: ast.BinOp,
    offsets_type: str | None,
) -> str | None:
    """Result scalar type of ``node`` (a matched ``offsets // D`` binop), or
    ``None`` when not provably one of ``Int32`` / ``Uint32`` / ``Int64``."""

    def operand_type(expr: ast.expr, *, is_offsets: bool) -> str | None:
        if (
            isinstance(expr, ast.Call)
            and len(expr.args) == 1
            and not expr.keywords
            and (path := call_path_str(expr.func)) in _INT_CAST_CALLS
        ):
            return path
        if is_offsets:
            return offsets_type
        if isinstance(expr, ast.Constant) and type(expr.value) is int:
            return None
        if isinstance(expr, ast.Name):
            return None
        return _UNKNOWN_TYPE

    ty = _promote_scalar_type(
        operand_type(node.left, is_offsets=True),
        operand_type(node.right, is_offsets=False),
    )
    return ty if ty in _PROVEN_INT_TYPES else None


def _match_add_var(
    expr: ast.expr,
    var: str,
    scale: int,
    constexpr_values: Mapping[str, int],
) -> ast.expr | None:
    """Match ``base + var * scale`` (or ``base + var`` when ``scale == 1``),
    returning ``base``."""
    if not isinstance(expr, ast.BinOp) or not isinstance(expr.op, ast.Add):
        return None
    for candidate_var, candidate_base in (
        (expr.right, expr.left),
        (expr.left, expr.right),
    ):
        if scale == 1:
            if _is_name_or_cast(candidate_var, var):
                return candidate_base
        elif isinstance(candidate_var, ast.BinOp) and isinstance(
            candidate_var.op, ast.Mult
        ):
            for a, b in (
                (candidate_var.left, candidate_var.right),
                (candidate_var.right, candidate_var.left),
            ):
                if (
                    _is_name_or_cast(a, var)
                    and _int_const(b, constexpr_values) == scale
                ):
                    return candidate_base
    return None


def _match_lt_constant(
    expr: ast.expr,
    offsets_name: str,
    constexpr_values: Mapping[str, int],
) -> int | None:
    """Match ``offsets < C`` (or ``C > offsets``) for constant ``1 <= C <= INT32_MAX``."""
    if not isinstance(expr, ast.Compare) or len(expr.ops) != 1:
        return None
    op = expr.ops[0]
    right = expr.comparators[0]
    if isinstance(op, ast.Lt) and _is_name_or_cast(expr.left, offsets_name):
        c = _int_const(right, constexpr_values)
        return c if c is not None and 1 <= c <= _INT32_MAX else None
    if isinstance(op, ast.Gt) and _is_name_or_cast(right, offsets_name):
        c = _int_const(expr.left, constexpr_values)
        return c if c is not None and 1 <= c <= _INT32_MAX else None
    return None


def _is_layout_attr(node: ast.AST, tensor_names: set[str]) -> bool:
    """Whether ``node`` is ``T.layout.stride[k]`` or ``T.shape[k]``."""
    if not (
        isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Constant)
        and type(node.slice.value) is int
    ):
        return False
    val = node.value
    if (
        isinstance(val, ast.Attribute)
        and val.attr == "stride"
        and isinstance(val.value, ast.Attribute)
        and val.value.attr == "layout"
        and isinstance(val.value.value, ast.Name)
        and val.value.value.id in tensor_names
    ):
        return True
    return bool(
        isinstance(val, ast.Attribute)
        and val.attr == "shape"
        and isinstance(val.value, ast.Name)
        and val.value.id in tensor_names
    )


def _match_quotient_of_offsets(
    node: ast.AST,
    offsets_name: str,
    constexpr_values: Mapping[str, int],
) -> int | None:
    """Match ``offsets // D`` or ``cutlass.Uint32(offsets) // cutlass.Uint32(D)``
    for constant ``D >= 2``."""
    if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.FloorDiv)):
        return None
    if not _is_name_or_cast(node.left, offsets_name):
        return None
    d = _int_const(node.right, constexpr_values)
    if d is None or d < 2 or d > _MAX_DIVISOR:
        return None
    return d


def _analyze_straddle_expr(
    expr: ast.expr,
    *,
    offsets_name: str,
    offsets_type: str | None,
    straddle_defs: Mapping[str, _StraddleDef],
    loop_written: set[str],
    tensor_names: set[str],
    constexpr_values: Mapping[str, int],
) -> set[int] | None:
    """Return the set of quotients ``D`` (from ``offsets // D`` or referenced
    ``straddle_defs``) that ``expr`` depends on if ``expr`` is a pure integer
    function of those quotients and loop-invariant names, else ``None``.

    Rejects any direct use of ``offsets_name`` outside ``offsets_name // D``,
    any quotient whose result scalar type cannot be proven, any non-constant
    division/modulo, any memory access or unknown call, and any other variable
    written inside the loop.
    """
    divisors: set[int] = set()

    def visit(node: ast.AST) -> bool:
        if isinstance(node, ast.Constant):
            return type(node.value) is int
        if isinstance(node, ast.Name):
            if node.id == offsets_name:
                return False
            if node.id in straddle_defs:
                divisors.add(straddle_defs[node.id].divisor)
                return True
            return node.id not in loop_written
        if _is_layout_attr(node, tensor_names):
            return True
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return visit(node.operand)
        if isinstance(node, ast.BinOp):
            q = _match_quotient_of_offsets(node, offsets_name, constexpr_values)
            if q is not None:
                if _quotient_result_type(node, offsets_type) is None:
                    return False
                divisors.add(q)
                return True
            if isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
                return visit(node.left) and visit(node.right)
            if isinstance(node.op, (ast.FloorDiv, ast.Mod)):
                c = _int_const(node.right, constexpr_values)
                if c is None or c <= 0:
                    return False
                return visit(node.left)
            return False
        if isinstance(node, ast.Call):
            path = call_path_str(node.func)
            if path in _INT_CAST_CALLS and len(node.args) == 1 and not node.keywords:
                return visit(node.args[0])
            if path == "_cute_python_mod" and len(node.args) == 2 and not node.keywords:
                c = _int_const(node.args[1], constexpr_values)
                if c is None or c <= 0:
                    return False
                return visit(node.args[0])
            return False
        return False

    if not visit(expr):
        return None
    return divisors


def _common_base_divisor(divisors: set[int], span: int, vec_width: int) -> int | None:
    """When every divisor in ``divisors`` is a positive multiple of the
    smallest divisor ``D`` and ``D >= span`` with ``D % vec_width != 0``,
    return ``D``, else ``None``."""
    if not divisors:
        return None
    base_d = min(divisors)
    if base_d < span or base_d > _MAX_DIVISOR or base_d % vec_width == 0:
        return None
    if any(d % base_d != 0 for d in divisors):
        return None
    return base_d


def _specialize_straddle_expr(
    expr: ast.expr,
    *,
    offsets_name: str,
    offsets_type: str | None,
    base_d: int,
    q_name: str,
    straddle_subst: Mapping[str, str],
    constexpr_values: Mapping[str, int],
) -> ast.expr:
    """Clone ``expr`` replacing every ``offsets // (m * base_d)`` with
    ``q_name`` (or ``q_name // m``) and every earlier straddle variable with
    its hoisted ``_0`` / ``_1`` copy."""

    class _Subst(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id in straddle_subst:
                return ast.Name(id=straddle_subst[node.id], ctx=ast.Load())
            return node

        def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
            q_d = _match_quotient_of_offsets(node, offsets_name, constexpr_values)
            if q_d is not None:
                mult = q_d // base_d
                result_type = _quotient_result_type(node, offsets_type)
                assert result_type is not None
                q_ref: ast.expr = ast.Name(id=q_name, ctx=ast.Load())
                if mult > 1:
                    q_ref = ast.BinOp(
                        left=q_ref,
                        op=ast.FloorDiv(),
                        right=parse_expr(f"cutlass.Uint32({mult})"),
                    )
                if result_type == "cutlass.Uint32":
                    return q_ref
                return ast.Call(
                    func=parse_expr(result_type),
                    args=[q_ref],
                    keywords=[],
                )
            return self.generic_visit(node)

    out = _Subst().visit(deep_clone(expr))
    assert isinstance(out, ast.expr)
    return out


def _match_scalar_load(
    expr: ast.expr,
    tensor_names: set[str],
    tensors: Mapping[str, torch.Tensor],
    masks: Mapping[str, tuple[str, int | None]],
) -> (
    tuple[
        str,
        ast.expr,
        str,
        str | None,
        int | None,
        ast.expr,
        tuple[ast.expr, ast.expr] | None,
    ]
    | None
):
    """Match ``(T.iterator + offset).load()``,
    ``_cute_scalar_policy_load(T.iterator + offset, dtype, policy)``, or either
    wrapped in ``... if mask else <constant fill>``.

    Returns ``(tensor, pointer, mask_kind, mask_name, mask_bound, zero_expr,
    policy_args)``.
    """
    mask_kind = "none"
    mask_name: str | None = None
    mask_bound: int | None = None
    zero_expr: ast.expr | None = None
    load_call = expr
    if isinstance(expr, ast.IfExp):
        if not _is_pure_constant_fill(expr.orelse):
            return None
        load_call = expr.body
        zero_expr = expr.orelse
        if isinstance(expr.test, ast.Constant) and expr.test.value is True:
            mask_kind = "true"
        elif isinstance(expr.test, ast.Name) and expr.test.id in masks:
            mask_kind, mask_bound = masks[expr.test.id]
            mask_name = expr.test.id
        else:
            return None
    if not isinstance(load_call, ast.Call):
        return None
    policy_args: tuple[ast.expr, ast.expr] | None = None
    if (
        not load_call.args
        and not load_call.keywords
        and isinstance(load_call.func, ast.Attribute)
        and load_call.func.attr == "load"
    ):
        pointer = load_call.func.value
    elif (
        call_path_str(load_call.func) == _SCALAR_POLICY_LOAD
        and len(load_call.args) == 3
        and not load_call.keywords
    ):
        pointer = load_call.args[0]
        policy_args = (load_call.args[1], load_call.args[2])
    else:
        return None
    roots = _address_roots(pointer, tensor_names)
    if roots is None or len(roots) != 1:
        return None
    tensor = next(iter(roots))
    if zero_expr is None:
        dtype_name = CUTLASS_DTYPE_NAME.get(tensors[tensor].dtype)
        if dtype_name is None:
            return None
        zero_expr = parse_expr(f"{dtype_name}(0)")
    return (tensor, pointer, mask_kind, mask_name, mask_bound, zero_expr, policy_args)


def _pointer_offset(pointer: ast.expr, tensor: str) -> ast.expr | None:
    """Extract the offset expression from ``T.iterator + off1 + off2 ...``."""
    if (
        isinstance(pointer, ast.Attribute)
        and pointer.attr == "iterator"
        and isinstance(pointer.value, ast.Name)
        and pointer.value.id == tensor
    ):
        return ast.Constant(value=0)
    if isinstance(pointer, ast.BinOp) and isinstance(pointer.op, (ast.Add, ast.Sub)):
        left_off = _pointer_offset(pointer.left, tensor)
        if left_off is None:
            return None
        if isinstance(left_off, ast.Constant) and left_off.value == 0:
            if isinstance(pointer.op, ast.Add):
                return pointer.right
            return ast.UnaryOp(op=ast.USub(), operand=pointer.right)
        return ast.BinOp(left=left_off, op=pointer.op, right=pointer.right)
    return None


def _loop_write_roots(
    loop: ast.For,
    tensor_names: set[str],
    rmem_names: set[str],
    trace_lists: set[str],
) -> set[str] | None:
    """Return the set of kernel tensor names written in ``loop`` if every call
    and store in ``loop`` is safe to hoist loads across, else ``None``."""
    written: set[str] = set()
    for node in ast.walk(ast.Module(body=loop.body, type_ignores=[])):
        if isinstance(
            node,
            (ast.Break, ast.Continue, ast.Return, ast.Raise, ast.Try, ast.While),
        ):
            return None
        if isinstance(node, ast.Call):
            path = call_path_str(node.func)
            if _is_store_call(node):
                if _is_atomic_call(node):
                    return None
                roots = call_write_roots(
                    node, lambda ptr: _address_roots(ptr, tensor_names)
                )
                if roots is None:
                    return None
                written.update(roots)
            elif path == "operator.getitem" or not (
                _is_proven_relocatable_call(node, allow_load=True)
                or path in _POLICY_LOAD_CALLS
                or _is_private_store_staging_append(node)
                or path in _LOOP_CALLS
                or (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "append"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in trace_lists
                )
            ):
                return None
        elif isinstance(node, (ast.Subscript, ast.Attribute)) and isinstance(
            node.ctx, (ast.Store, ast.Del)
        ):
            root = _store_root(node)
            if not (isinstance(root, ast.Name) and root.id in rmem_names):
                return None
    return written


def _collect_rmem_and_lists(body: list[ast.stmt]) -> tuple[set[str], set[str]]:
    rmem: set[str] = set()
    lists: set[str] = set()
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(node, ast.Assign):
            decl = _rmem_declaration(node)
            if decl is not None:
                rmem.add(decl[0])
            elif (
                len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.List)
                and not node.value.elts
            ):
                lists.add(node.targets[0].id)
    return rmem, lists


def _try_hoist_loop(
    v_loop: ast.For,
    vec_width: int,
    *,
    outer_loop: ast.For | None,
    lane_base_name: str | None,
    lane_base_rhs: ast.expr | None,
    base_expr: ast.expr,
    span: int,
    outer_reads: frozenset[str],
    env: Mapping[str, tuple[int, int, str | None]],
    tensors: Mapping[str, torch.Tensor],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]],
    constexpr_values: Mapping[str, int],
    launch: LaunchExtents | None,
    rmem_names: set[str],
    trace_lists: set[str],
    new_var: Callable[[str], str],
    hoisted: set[str],
) -> list[ast.stmt] | None:
    """Attempt to hoist straddling broadcast loads out of ``outer_loop`` (when
    given, Form B) or ``v_loop`` (Form A).  Mutates ``v_loop.body`` in place
    and returns the hoisted prefix statements on success, else ``None``; adds
    the lanes' names for what they loaded to ``hoisted``."""
    hoist_loop = outer_loop if outer_loop is not None else v_loop
    tensor_names = set(tensors)
    hoist_written = names_stored_or_deleted(hoist_loop) | {
        name.id for name in loop_target_names(hoist_loop)
    }

    # 1. Prove base is loop-invariant and in [0, 2^31 - 1 - (span - 1)] so
    #    base + elem_off never wraps Int32 or Uint32.
    if not names_read(base_expr).isdisjoint(hoist_written):
        return None
    bounds = _eval_bounds(base_expr, env, constexpr_values, launch)
    if bounds is None or bounds[0] < 0 or bounds[1] + (span - 1) > _INT32_MAX:
        return None

    # 2. Prove the hoisted-over loop has only recognized side effects and gather
    #    its written kernel tensors.
    written_tensors = _loop_write_roots(
        hoist_loop, tensor_names, rmem_names, trace_lists
    )
    if written_tensors is None:
        return None

    # 3. Find `offsets = lane_base + vec_lane` in `v_loop.body`.
    assert isinstance(v_loop.target, ast.Name)
    vec_var = v_loop.target.id
    # Count writes inside the hoisted-over loop to ensure single-assignment.
    write_counts: dict[str, int] = {}
    for node in ast.walk(hoist_loop):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            write_counts[node.id] = write_counts.get(node.id, 0) + 1
    if outer_loop is not None:
        if (
            lane_base_name is None
            or lane_base_rhs is None
            or write_counts.get(lane_base_name, 0) != 1
        ):
            return None

    offsets_name: str | None = None
    offsets_rhs: ast.expr | None = None
    offsets_stmt_idx = -1
    for idx, stmt in enumerate(v_loop.body):
        assigned = name_assignment(stmt)
        if assigned is None:
            continue
        target, rhs = assigned
        matched_base = _match_add_var(rhs, vec_var, 1, constexpr_values)
        if matched_base is None:
            continue
        if outer_loop is not None:
            if not (
                isinstance(matched_base, ast.Name) and matched_base.id == lane_base_name
            ):
                continue
        elif ast.dump(matched_base) != ast.dump(base_expr):
            continue
        if write_counts.get(target, 0) != 1:
            continue
        offsets_name = target
        offsets_rhs = rhs
        offsets_stmt_idx = idx
        break
    if offsets_name is None or offsets_rhs is None:
        return None

    # Infer the exact scalar type of `offsets` from its definition expression.
    type_env = dict(env)
    if outer_loop is not None:
        assert isinstance(outer_loop.target, ast.Name)
        assert lane_base_name is not None and lane_base_rhs is not None
        type_env[outer_loop.target.id] = (0, span // vec_width - 1, None)
        lb_bounds = _eval_bounds(lane_base_rhs, type_env, constexpr_values, launch)
        if lb_bounds is None:
            return None
        type_env[lane_base_name] = lb_bounds
    type_env[vec_var] = (0, vec_width - 1, None)
    off_bounds = _eval_bounds(offsets_rhs, type_env, constexpr_values, launch)
    offsets_type = off_bounds[2] if off_bounds is not None else _UNKNOWN_TYPE

    # 4. Scan `v_loop.body` for masks, straddle index expressions, and eligible
    #    broadcast scalar loads.
    # For Form B, nothing outside `v_loop` (in `outer_loop` or after `outer_loop`)
    # may read a hoisted load's target.
    outside_v_reads = set(outer_reads)
    if outer_loop is not None:
        for stmt in outer_loop.body:
            if stmt is not v_loop:
                outside_v_reads |= names_read(stmt)

    masks: dict[str, tuple[str, int | None]] = {}
    straddle_defs: dict[str, _StraddleDef] = {}
    hoist_loads: list[_HoistLoad] = []
    seen_reads_before: set[str] = set()

    for idx, stmt in enumerate(v_loop.body):
        stmt_reads = names_read(stmt)
        assigned = name_assignment(stmt)
        if assigned is None or idx <= offsets_stmt_idx:
            seen_reads_before |= stmt_reads
            continue
        target, rhs = assigned
        if write_counts.get(target, 0) != 1 or target in seen_reads_before:
            seen_reads_before |= stmt_reads
            continue

        # Check mask definitions: `mask = True` or `mask = offsets < C`.
        if isinstance(rhs, ast.Constant) and rhs.value is True:
            masks[target] = ("true", None)
            seen_reads_before |= stmt_reads
            continue
        lt_bound = _match_lt_constant(rhs, offsets_name, constexpr_values)
        if lt_bound is not None:
            masks[target] = ("lt", lt_bound)
            seen_reads_before |= stmt_reads
            continue

        # Check eligible scalar load BEFORE straddle_def (loads are not pure ints).
        matched_load = _match_scalar_load(rhs, tensor_names, tensors, masks)
        if matched_load is not None and target not in outside_v_reads:
            (
                tensor,
                pointer,
                mask_kind,
                mask_name,
                mask_bound,
                zero_expr,
                policy_args,
            ) = matched_load
            if (
                names_read(zero_expr).isdisjoint(hoist_written)
                and (
                    policy_args is None
                    or (
                        names_read(policy_args[0]).isdisjoint(hoist_written)
                        and names_read(policy_args[1]).isdisjoint(hoist_written)
                    )
                )
                and not tensor_roots_may_alias(
                    frozenset((tensor,)),
                    frozenset(written_tensors),
                    proven_disjoint_tensor_pairs,
                )
            ):
                offset_expr = _pointer_offset(pointer, tensor)
                if offset_expr is not None:
                    divs = _analyze_straddle_expr(
                        offset_expr,
                        offsets_name=offsets_name,
                        offsets_type=offsets_type,
                        straddle_defs=straddle_defs,
                        loop_written=hoist_written,
                        tensor_names=tensor_names,
                        constexpr_values=constexpr_values,
                    )
                    base_d = (
                        _common_base_divisor(divs, span, vec_width)
                        if divs is not None
                        else None
                    )
                    if base_d is not None:
                        hoist_loads.append(
                            _HoistLoad(
                                stmt_index=idx,
                                target=target,
                                pointer=pointer,
                                divisor=base_d,
                                mask_kind=mask_kind,
                                mask_name=mask_name,
                                mask_bound=mask_bound,
                                zero_expr=zero_expr,
                                policy_args=policy_args,
                            )
                        )
                        seen_reads_before |= stmt_reads
                        continue

        # Check pure straddle index definition.
        divs = _analyze_straddle_expr(
            rhs,
            offsets_name=offsets_name,
            offsets_type=offsets_type,
            straddle_defs=straddle_defs,
            loop_written=hoist_written,
            tensor_names=tensor_names,
            constexpr_values=constexpr_values,
        )
        if divs:
            base_d = _common_base_divisor(divs, span, vec_width)
            if base_d is not None:
                straddle_defs[target] = _StraddleDef(
                    divisor=base_d, expr=rhs, stmt_index=idx
                )
        seen_reads_before |= stmt_reads

    if not hoist_loads:
        return None

    # 5. Emit hoisted preamble per active base divisor D.
    # Collapse any active divisor that is a multiple of a smaller active divisor
    # so `offsets // (m * D)` shares the single division by `D`.
    raw_divisors = sorted({item.divisor for item in hoist_loads})
    active_divisors: list[int] = []
    for d in raw_divisors:
        if not any(d % prev == 0 for prev in active_divisors):
            active_divisors.append(d)

    def resolve_div(d: int) -> int:
        for base_d in active_divisors:
            if d % base_d == 0:
                return base_d
        raise AssertionError(f"no base divisor for {d} in {active_divisors}")

    prefix: list[ast.stmt] = []
    # Map divisor -> (q0_var, q1_var, r0_var, cross_var, use1_var)
    div_vars: dict[int, tuple[str, str, str, str, str]] = {}
    for d in active_divisors:
        q0_var = new_var("_straddle_q0")
        q1_var = new_var("_straddle_q1")
        r0_var = new_var("_straddle_r0")
        cross_var = new_var("_straddle_cross")
        use1_var = new_var("_straddle_use1")
        div_vars[d] = (q0_var, q1_var, r0_var, cross_var, use1_var)
        base_u32 = ast.Call(
            func=parse_expr("cutlass.Uint32"),
            args=[deep_clone(base_expr)],
            keywords=[],
        )
        prefix.extend(
            [
                ast.Assign(
                    targets=[ast.Name(id=q0_var, ctx=ast.Store())],
                    value=ast.BinOp(
                        left=base_u32,
                        op=ast.FloorDiv(),
                        right=parse_expr(f"cutlass.Uint32({d})"),
                    ),
                ),
                ast.Assign(
                    targets=[ast.Name(id=r0_var, ctx=ast.Store())],
                    value=ast.Call(
                        func=parse_expr("cutlass.Int32"),
                        args=[
                            ast.BinOp(
                                left=deep_clone(base_u32),
                                op=ast.Sub(),
                                right=ast.BinOp(
                                    left=ast.Name(id=q0_var, ctx=ast.Load()),
                                    op=ast.Mult(),
                                    right=parse_expr(f"cutlass.Uint32({d})"),
                                ),
                            )
                        ],
                        keywords=[],
                    ),
                ),
                ast.Assign(
                    targets=[ast.Name(id=q1_var, ctx=ast.Store())],
                    value=ast.BinOp(
                        left=ast.Name(id=q0_var, ctx=ast.Load()),
                        op=ast.Add(),
                        right=parse_expr("cutlass.Uint32(1)"),
                    ),
                ),
                ast.Assign(
                    targets=[ast.Name(id=cross_var, ctx=ast.Store())],
                    value=ast.Compare(
                        left=ast.Name(id=r0_var, ctx=ast.Load()),
                        ops=[ast.GtE()],
                        comparators=[parse_expr(f"cutlass.Int32({d - (span - 1)})")],
                    ),
                ),
            ]
        )

    # Hoist all straddle_defs needed by any hoisted load (in definition order).
    needed_sdefs: set[str] = set()
    work = [
        name
        for item in hoist_loads
        for name in names_read(item.pointer)
        if name in straddle_defs
    ]
    while work:
        nm = work.pop()
        if nm in needed_sdefs:
            continue
        needed_sdefs.add(nm)
        for dep in names_read(straddle_defs[nm].expr):
            if dep in straddle_defs:
                work.append(dep)

    sdef_0: dict[str, str] = {}
    sdef_1: dict[str, str] = {}
    for nm in sorted(needed_sdefs, key=lambda n: straddle_defs[n].stmt_index):
        sd = straddle_defs[nm]
        base_d = resolve_div(sd.divisor)
        q0_var, q1_var, _, _, _ = div_vars[base_d]
        v0 = new_var(f"_straddle_{nm}_0")
        v1 = new_var(f"_straddle_{nm}_1")
        expr0 = _specialize_straddle_expr(
            sd.expr,
            offsets_name=offsets_name,
            offsets_type=offsets_type,
            base_d=base_d,
            q_name=q0_var,
            straddle_subst=sdef_0,
            constexpr_values=constexpr_values,
        )
        expr1 = _specialize_straddle_expr(
            sd.expr,
            offsets_name=offsets_name,
            offsets_type=offsets_type,
            base_d=base_d,
            q_name=q1_var,
            straddle_subst=sdef_1,
            constexpr_values=constexpr_values,
        )
        prefix.extend(
            [
                ast.Assign(targets=[ast.Name(id=v0, ctx=ast.Store())], value=expr0),
                ast.Assign(targets=[ast.Name(id=v1, ctx=ast.Store())], value=expr1),
            ]
        )
        sdef_0[nm] = v0
        sdef_1[nm] = v1

    # Cache hoisted (mask0, mask1) per (divisor, bound) for `"lt"` masked loads.
    lt_masks: dict[tuple[int, int], tuple[str, str]] = {}

    def get_lt_masks(d: int, bound: int) -> tuple[str, str]:
        key = (d, bound)
        if key not in lt_masks:
            q0_var, _, _, cross_var, _ = div_vars[d]
            m0 = new_var("_straddle_m0")
            m1 = new_var("_straddle_m1")
            # First straddling element has offset (q0 + 1) * d; it is < bound
            # iff q0 < (bound - 1) // d (always non-negative, zero overflow).
            q_limit = (bound - 1) // d
            prefix.extend(
                [
                    ast.Assign(
                        targets=[ast.Name(id=m0, ctx=ast.Store())],
                        value=ast.Compare(
                            left=ast.Call(
                                func=parse_expr("cutlass.Int32"),
                                args=[deep_clone(base_expr)],
                                keywords=[],
                            ),
                            ops=[ast.Lt()],
                            comparators=[parse_expr(f"cutlass.Int32({bound})")],
                        ),
                    ),
                    ast.Assign(
                        targets=[ast.Name(id=m1, ctx=ast.Store())],
                        value=ast.BinOp(
                            left=ast.Name(id=cross_var, ctx=ast.Load()),
                            op=ast.BitAnd(),
                            right=ast.Compare(
                                left=ast.Name(id=q0_var, ctx=ast.Load()),
                                ops=[ast.Lt()],
                                comparators=[parse_expr(f"cutlass.Uint32({q_limit})")],
                            ),
                        ),
                    ),
                ]
            )
            lt_masks[key] = (m0, m1)
        return lt_masks[key]

    # Hoist each broadcast load's two values.
    load_replacements: dict[int, ast.stmt] = {}
    hoist_load_by_idx: dict[int, str] = {}
    hoisted_val_div: dict[str, int] = {}
    hoisted_h0: dict[str, str] = {}
    hoisted_h1: dict[str, str] = {}
    for item in hoist_loads:
        base_d = resolve_div(item.divisor)
        q0_var, q1_var, _, cross_var, use1_var = div_vars[base_d]
        # The address as it is written, ``T.iterator + off1 + off2``: each offset moves
        # the pointer by itself, and the sum of two Int32 offsets may wrap.
        ptr0 = _specialize_straddle_expr(
            item.pointer,
            offsets_name=offsets_name,
            offsets_type=offsets_type,
            base_d=base_d,
            q_name=q0_var,
            straddle_subst=sdef_0,
            constexpr_values=constexpr_values,
        )
        ptr1 = _specialize_straddle_expr(
            item.pointer,
            offsets_name=offsets_name,
            offsets_type=offsets_type,
            base_d=base_d,
            q_name=q1_var,
            straddle_subst=sdef_1,
            constexpr_values=constexpr_values,
        )

        def make_load(
            ptr: ast.expr,
            policy_args: tuple[ast.expr, ast.expr] | None = item.policy_args,
        ) -> ast.Call:
            if policy_args is not None:
                return ast.Call(
                    func=ast.Name(id=_SCALAR_POLICY_LOAD, ctx=ast.Load()),
                    args=[
                        ptr,
                        deep_clone(policy_args[0]),
                        deep_clone(policy_args[1]),
                    ],
                    keywords=[],
                )
            return ast.Call(
                func=ast.Attribute(value=ptr, attr="load", ctx=ast.Load()),
                args=[],
                keywords=[],
            )

        h0 = new_var(f"_hoist_{item.target}_0")
        h1 = new_var(f"_hoist_{item.target}_1")
        if item.mask_kind == "lt":
            assert item.mask_bound is not None and item.mask_name is not None
            m0_var, m1_var = get_lt_masks(base_d, item.mask_bound)
            rhs0: ast.expr = ast.IfExp(
                test=ast.Name(id=m0_var, ctx=ast.Load()),
                body=make_load(ptr0),
                orelse=deep_clone(item.zero_expr),
            )
            rhs1: ast.expr = ast.IfExp(
                test=ast.Name(id=m1_var, ctx=ast.Load()),
                body=make_load(ptr1),
                orelse=deep_clone(item.zero_expr),
            )
            sel: ast.expr = ast.IfExp(
                test=ast.Name(id=item.mask_name, ctx=ast.Load()),
                body=_make_use1_select(use1_var, h1, h0),
                orelse=deep_clone(item.zero_expr),
            )
        else:
            rhs0 = make_load(ptr0)
            rhs1 = ast.IfExp(
                test=ast.Name(id=cross_var, ctx=ast.Load()),
                body=make_load(ptr1),
                orelse=deep_clone(item.zero_expr),
            )
            sel = _make_use1_select(use1_var, h1, h0)
            hoist_load_by_idx[item.stmt_index] = item.target
            hoisted_val_div[item.target] = base_d
            hoisted_h0[item.target] = h0
            hoisted_h1[item.target] = h1
        prefix.extend(
            [
                ast.Assign(targets=[ast.Name(id=h0, ctx=ast.Store())], value=rhs0),
                ast.Assign(targets=[ast.Name(id=h1, ctx=ast.Store())], value=rhs1),
            ]
        )
        load_replacements[item.stmt_index] = ast.Assign(
            targets=[ast.Name(id=item.target, ctx=ast.Store())],
            value=sel,
        )

    # 5b. Hoist pure, non-trapping broadcast computation chains (e.g. dtype
    #     casts, `+ eps`, `cute.math.rsqrt`) whose loop-defined inputs come
    #     exclusively from hoisted unmasked/always-true broadcast values of one
    #     base divisor.  Only expressions that transitively feed a remaining
    #     non-hoisted statement are emitted, avoiding dead hoisted work.
    sdef_indices = {sd.stmt_index for sd in straddle_defs.values()}
    cand_exprs: list[_HoistExpr] = []
    cand_div = dict(hoisted_val_div)
    expr_seen_reads: set[str] = set()
    for idx, stmt in enumerate(v_loop.body):
        stmt_reads = names_read(stmt)
        assigned = name_assignment(stmt)
        if (
            assigned is None
            or idx <= offsets_stmt_idx
            or idx in load_replacements
            or idx in sdef_indices
        ):
            expr_seen_reads |= stmt_reads
            continue
        target, rhs = assigned
        if (
            target in masks
            or target in rmem_names
            or target in trace_lists
            or target in outside_v_reads
            or write_counts.get(target, 0) != 1
            or target in expr_seen_reads
        ):
            expr_seen_reads |= stmt_reads
            continue
        if _is_safe_hoist_broadcast_expr(rhs):
            rhs_reads = names_read(rhs)
            loop_deps = [nm for nm in rhs_reads if nm in hoist_written]
            if loop_deps and all(nm in cand_div for nm in loop_deps):
                dep_divs = {cand_div[nm] for nm in loop_deps}
                if len(dep_divs) == 1:
                    (d_expr,) = dep_divs
                    cand_exprs.append(_HoistExpr(idx, target, rhs, d_expr))
                    cand_div[target] = d_expr
        expr_seen_reads |= stmt_reads

    cand_expr_by_idx = {e.stmt_index: e for e in cand_exprs}
    cand_expr_by_name = {e.target: e for e in cand_exprs}
    # Keep only candidate broadcast expressions reachable from a non-hoisted
    # statement in `v_loop.body`.
    live_from_body: set[str] = set()
    for idx, stmt in enumerate(v_loop.body):
        if (
            idx not in load_replacements
            and idx not in sdef_indices
            and idx not in cand_expr_by_idx
        ):
            live_from_body |= names_read(stmt)
    needed_exprs: set[str] = set()
    expr_work = [nm for nm in live_from_body if nm in cand_expr_by_name]
    while expr_work:
        nm = expr_work.pop()
        if nm in needed_exprs:
            continue
        needed_exprs.add(nm)
        for dep in names_read(cand_expr_by_name[nm].rhs):
            if dep in cand_expr_by_name:
                expr_work.append(dep)

    expr_replacements: dict[int, ast.stmt] = {}
    hoist_expr_by_idx: dict[int, str] = {}
    for item in cand_exprs:
        if item.target not in needed_exprs:
            continue
        _, _, _, _, use1_var = div_vars[item.divisor]
        e0 = new_var(f"_hoist_{item.target}_0")
        e1 = new_var(f"_hoist_{item.target}_1")
        rhs0_expr = rename_names(deep_clone(item.rhs), hoisted_h0, loads_only=True)
        rhs1_expr = rename_names(deep_clone(item.rhs), hoisted_h1, loads_only=True)
        assert isinstance(rhs0_expr, ast.expr) and isinstance(rhs1_expr, ast.expr)
        prefix.extend(
            [
                ast.Assign(
                    targets=[ast.Name(id=e0, ctx=ast.Store())],
                    value=rhs0_expr,
                ),
                ast.Assign(
                    targets=[ast.Name(id=e1, ctx=ast.Store())],
                    value=rhs1_expr,
                ),
            ]
        )
        hoisted_h0[item.target] = e0
        hoisted_h1[item.target] = e1
        hoist_expr_by_idx[item.stmt_index] = item.target
        expr_replacements[item.stmt_index] = ast.Assign(
            targets=[ast.Name(id=item.target, ctx=ast.Store())],
            value=_make_use1_select(use1_var, e1, e0),
        )

    # 6. Rewrite `v_loop.body`: insert `_straddle_use1` per active divisor,
    #    replace hoisted loads and pure broadcast expressions with selects, and
    #    drop any hoisted select whose target is no longer read in the loop.
    use1_stmts: list[ast.stmt] = []
    for d in active_divisors:
        _, _, r0_var, _, use1_var = div_vars[d]
        if outer_loop is not None:
            assert isinstance(outer_loop.target, ast.Name)
            elem_off_src = f"{outer_loop.target.id} * {vec_width} + {vec_var}"
        else:
            elem_off_src = vec_var
        # Both loop vars are trace-time Python ints from range_constexpr, so
        # `d - (elem_off)` folds to an immediate constant at trace time.
        use1_stmts.append(
            ast.Assign(
                targets=[ast.Name(id=use1_var, ctx=ast.Store())],
                value=ast.Compare(
                    left=ast.Name(id=r0_var, ctx=ast.Load()),
                    ops=[ast.GtE()],
                    comparators=[parse_expr(f"cutlass.Int32({d} - ({elem_off_src}))")],
                ),
            )
        )

    # Build provisional body with loads and pure broadcast expressions replaced
    # so we can drop selects that only fed hoisted expressions.
    sdef_by_idx = {straddle_defs[nm].stmt_index: nm for nm in needed_sdefs}
    droppable_by_idx = {**sdef_by_idx, **hoist_load_by_idx, **hoist_expr_by_idx}
    provisional: list[ast.stmt] = []
    for idx, stmt in enumerate(v_loop.body):
        if idx in load_replacements:
            provisional.append(load_replacements[idx])
        elif idx in expr_replacements:
            provisional.append(expr_replacements[idx])
        elif idx in sdef_by_idx:
            nm = sdef_by_idx[idx]
            _, _, _, _, use1_var = div_vars[resolve_div(straddle_defs[nm].divisor)]
            provisional.append(
                ast.Assign(
                    targets=[ast.Name(id=nm, ctx=ast.Store())],
                    value=_make_use1_select(use1_var, sdef_1[nm], sdef_0[nm]),
                )
            )
        else:
            provisional.append(stmt)

    # Drop any hoisted select whose name is no longer read by any non-hoisted
    # statement in `v_loop.body` (or outside `v_loop`).
    still_read = set(outside_v_reads)
    for idx, stmt in enumerate(provisional):
        if idx not in droppable_by_idx:
            still_read |= names_read(stmt)
    final_body: list[ast.stmt] = []
    inserted_use1 = False
    for idx, stmt in enumerate(provisional):
        if idx in droppable_by_idx and droppable_by_idx[idx] not in still_read:
            continue
        if not inserted_use1 and idx > offsets_stmt_idx:
            final_body.extend(use1_stmts)
            inserted_use1 = True
        final_body.append(stmt)
    if not inserted_use1:
        final_body.extend(use1_stmts)

    v_loop.body = final_body
    hoisted |= {*hoisted_h0, *(item.target for item in hoist_loads)}
    return prefix


def _find_form_b_base(
    outer_loop: ast.For,
    v_idx: int,
    v_loop: ast.For,
    vec_width: int,
    constexpr_values: Mapping[str, int],
) -> tuple[str, ast.expr, ast.expr] | None:
    """Match the lane base ``offsets`` reads in ``v_loop``, returning
    ``(lane_base_name, lane_base_rhs, outer_base_expr)``; a rebound name is
    rejected."""
    assert isinstance(outer_loop.target, ast.Name)
    assert isinstance(v_loop.target, ast.Name)
    lane_bases: dict[str, tuple[ast.expr, ast.expr] | None] = {}
    for pre in outer_loop.body[:v_idx]:
        assigned = name_assignment(pre)
        if assigned is None:
            continue
        name, rhs = assigned
        matched = _match_add_var(rhs, outer_loop.target.id, vec_width, constexpr_values)
        if matched is not None and name not in lane_bases:
            lane_bases[name] = (rhs, matched)
        else:
            # Reassigned or bound to something else: invalidate.
            lane_bases[name] = None
    # Match the `offsets = lane_base + vec_lane` actually used inside `v_loop`.
    for s in v_loop.body:
        assigned = name_assignment(s)
        if assigned is None:
            continue
        b = _match_add_var(assigned[1], v_loop.target.id, 1, constexpr_values)
        if isinstance(b, ast.Name):
            entry = lane_bases.get(b.id)
            if entry is not None:
                return b.id, entry[0], entry[1]
    return None


def hoist_vector_broadcast_loads(
    body: list[ast.stmt],
    *,
    tensors: Mapping[str, torch.Tensor],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]],
    constexpr_values: Mapping[str, int],
    launch: LaunchExtents | None,
    new_var: Callable[[str], str],
    hoisted: set[str] | None = None,
) -> list[ast.stmt]:
    """Hoist straddling broadcast scalar loads out of flattened vector loops.
    ``hoisted`` takes the names that a lane now selects instead of loading."""
    if hoisted is None:
        hoisted = set()
    rmem_names, trace_lists = _collect_rmem_and_lists(body)

    def rewrite_block(
        stmts: list[ast.stmt],
        env: dict[str, tuple[int, int, str | None]],
        enclosing_reads: frozenset[str],
    ) -> list[ast.stmt]:
        # Maintain remaining reads across the tail in O(total reads) time and
        # O(distinct names) space, materializing a frozenset only at loops/ifs:
        # the reads up to the first of those are never asked for.
        first = next(
            (i for i, s in enumerate(stmts) if isinstance(s, (ast.For, ast.If))),
            len(stmts),
        )
        stmt_read_sets = [
            names_read(s) if i > first else set() for i, s in enumerate(stmts)
        ]
        remaining: Counter[str] = Counter()
        for rs in stmt_read_sets:
            remaining.update(rs)

        out: list[ast.stmt] = []
        local_env = dict(env)
        for index, (stmt, rs) in enumerate(zip(stmts, stmt_read_sets, strict=True)):
            for name in rs:
                if remaining[name] <= 1:
                    del remaining[name]
                else:
                    remaining[name] -= 1
            if isinstance(stmt, ast.For):
                after_reads = enclosing_reads | frozenset(remaining)
                # Form B: blocked outer constexpr lane loop containing a single
                # inner constexpr vector loop with contiguous stride == V.
                hoisted_outer = False
                outer_len = loop_extent(stmt, kinds=("constexpr",), minimum=2)
                if outer_len is not None:
                    inner_vloops = [
                        (j, s, vw)
                        for j, s in enumerate(stmt.body)
                        if isinstance(s, ast.For)
                        and (vw := loop_extent(s, kinds=("constexpr",), minimum=2))
                        is not None
                    ]
                    if len(inner_vloops) == 1:
                        v_idx, v_loop, vec_width = inner_vloops[0]
                        matched_b = _find_form_b_base(
                            stmt, v_idx, v_loop, vec_width, constexpr_values
                        )
                        if matched_b is not None:
                            lb_name, lb_rhs, outer_base = matched_b
                            prefix = _try_hoist_loop(
                                v_loop,
                                vec_width,
                                outer_loop=stmt,
                                lane_base_name=lb_name,
                                lane_base_rhs=lb_rhs,
                                base_expr=outer_base,
                                span=outer_len * vec_width,
                                outer_reads=after_reads,
                                env=local_env,
                                tensors=tensors,
                                proven_disjoint_tensor_pairs=proven_disjoint_tensor_pairs,
                                constexpr_values=constexpr_values,
                                launch=launch,
                                rmem_names=rmem_names,
                                trace_lists=trace_lists,
                                new_var=new_var,
                                hoisted=hoisted,
                            )
                            if prefix is not None:
                                out.extend(prefix)
                                out.append(stmt)
                                hoisted_outer = True

                # Form A: standalone inner constexpr vector loop.
                if not hoisted_outer:
                    vec_width_a = loop_extent(stmt, kinds=("constexpr",), minimum=2)
                    if vec_width_a is not None:
                        assert isinstance(stmt.target, ast.Name)
                        v_base: ast.expr | None = None
                        for s in stmt.body:
                            assigned = name_assignment(s)
                            if assigned is not None:
                                b = _match_add_var(
                                    assigned[1], stmt.target.id, 1, constexpr_values
                                )
                                if b is not None:
                                    v_base = b
                                    break
                        if v_base is not None:
                            prefix = _try_hoist_loop(
                                stmt,
                                vec_width_a,
                                outer_loop=None,
                                lane_base_name=None,
                                lane_base_rhs=None,
                                base_expr=v_base,
                                span=vec_width_a,
                                outer_reads=after_reads,
                                env=local_env,
                                tensors=tensors,
                                proven_disjoint_tensor_pairs=proven_disjoint_tensor_pairs,
                                constexpr_values=constexpr_values,
                                launch=launch,
                                rmem_names=rmem_names,
                                trace_lists=trace_lists,
                                new_var=new_var,
                                hoisted=hoisted,
                            )
                            if prefix is not None:
                                out.extend(prefix)
                                out.append(stmt)
                                hoisted_outer = True

                written_in_stmt = names_stored_or_deleted(stmt) | {
                    name.id for name in loop_target_names(stmt)
                }
                if not hoisted_outer:
                    loop_env = {
                        k: v for k, v in local_env.items() if k not in written_in_stmt
                    }
                    ext = loop_extent(stmt)
                    if ext is not None and isinstance(stmt.target, ast.Name):
                        var_type: str | None = (
                            None
                            if is_constexpr_range(stmt)
                            else (
                                "cutlass.Int32"
                                if ext - 1 <= _INT32_MAX
                                else _UNKNOWN_TYPE
                            )
                        )
                        loop_env[stmt.target.id] = (0, ext - 1, var_type)
                    loop_body_reads = (
                        after_reads | names_read(stmt.iter) | exposed_reads(stmt.body)
                    )
                    stmt.body = rewrite_block(stmt.body, loop_env, loop_body_reads)
                    out.append(stmt)

                for written_name in written_in_stmt:
                    local_env.pop(written_name, None)
                continue

            if isinstance(stmt, ast.If):
                after_reads = enclosing_reads | frozenset(remaining)
                stmt.body = rewrite_block(stmt.body, local_env, after_reads)
                stmt.orelse = rewrite_block(stmt.orelse, local_env, after_reads)
                # (by its place: one statement object can stand at two of them)
                if index + 1 < len(stmts):
                    for written_name in names_stored_or_deleted(stmt):
                        local_env.pop(written_name, None)
                out.append(stmt)
                continue

            assigned = name_assignment(stmt)
            if assigned is not None:
                target, rhs = assigned
                b = _eval_bounds(rhs, local_env, constexpr_values, launch)
                if b is not None:
                    local_env[target] = b
                else:
                    local_env.pop(target, None)
            else:
                for written_name in names_stored_or_deleted(stmt):
                    local_env.pop(written_name, None)
            out.append(stmt)
        return out

    rewritten = rewrite_block(body, {}, frozenset())
    ast.fix_missing_locations(ast.Module(body=rewritten, type_ignores=[]))
    return rewritten
