"""Hoist transposed outer-axis vector loads across nested constexpr V-loops.

When a pointwise transpose config vectorizes BOTH the load's contiguous tile
(outer ``vec_lane_A`` of width ``V_A``) and the store's contiguous tile (inner
``vec_lane_B`` of width ``V_B``), single-axis vectorization only packs the
innermost loop's stores and leaves the outer-axis loads scalar::

    for lane_1 in range(1):
        lane_base_1 = (
            tile_offset_1
            + cutlass.Int32(cute.arch.thread_idx()[0]) * 16
            + cutlass.Int32(lane_1) * 16
        )
        for vec_lane_1 in cutlass.range_constexpr(16):
            indices_1 = lane_base_1 + cutlass.Int32(vec_lane_1)
            for lane_2 in range(1):
                lane_base_2 = (
                    tile_offset_2
                    + cutlass.Int32(cute.arch.thread_idx()[1]) * 4
                    + cutlass.Int32(lane_2) * 4
                )
                _tile_store_vals_2_0 = []
                for vec_lane_2 in cutlass.range_constexpr(4):
                    indices_2 = lane_base_2 + cutlass.Int32(vec_lane_2)
                    mask_2 = (
                        cutlass.Int32(cute.arch.thread_idx()[1]) < 16
                        and indices_2 < 196
                    )
                    load = (
                        (
                            in0.iterator
                            + ...
                            + indices_1 * stride[1]
                            + indices_2 * stride[2]
                        ).load()
                        if mask_2
                        else cutlass.BFloat16(0)
                    )
                    ...
                    _tile_store_vals_2_0.append(...)
                if mask_2:
                    _cute_store_u16_vec(
                        out0.iterator + ... + lane_base_2 * stride[2],
                        _tile_store_vals_2_0,
                    )

This pass recognizes scalar loads inside ``vec_lane_B`` whose address advances
by unit stride along ``indices_A`` (with every other stride and ``lane_base_A``
proven aligned to ``V_A``, and ``tensor.size(dim_A) % V_A == 0``), hoists
``V_B`` vector loads of width ``V_A`` ahead of ``for vec_lane_A``, and extracts
``_reg2d_vec[vec_lane_B][vec_lane_A]`` inside the inner loop.  When every
hoisted load and every store inside ``vec_lane_A`` share a mask that is uniform
across ``vec_lane_B`` (e.g. ``196 % 4 == 0`` so ``indices_2 < 196`` equals
``lane_base_2 < 196``), the pass hoists ``if <uniform_guard>:`` around both the
packet loads and the compute/store loop so the loads lower to unmasked wide
vector instructions (e.g. ``LDG.E.256`` on SM100+) with zero shared memory and
zero barriers::

    lane_base_1 = (
        tile_offset_1
        + cutlass.Int32(cute.arch.thread_idx()[0]) * 16
        + cutlass.Int32(0) * 16
    )
    lane_base_2 = (
        tile_offset_2
        + cutlass.Int32(cute.arch.thread_idx()[1]) * 4
        + cutlass.Int32(0) * 4
    )
    if cutlass.Int32(cute.arch.thread_idx()[1]) < 16 and lane_base_2 < 196:
        _reg2d_vec_0 = []
        for vec_lane_2 in cutlass.range_constexpr(4):
            indices_2 = lane_base_2 + cutlass.Int32(vec_lane_2)
            _reg2d_vec_0.append(
                cute.arch.load(
                    in0.iterator
                    + ...
                    + lane_base_1 * stride[1]
                    + indices_2 * stride[2],
                    ir.VectorType.get([16], cutlass.Uint16.mlir_type),
                )
            )
        for vec_lane_1 in cutlass.range_constexpr(16):
            indices_1 = lane_base_1 + cutlass.Int32(vec_lane_1)
            _tile_store_vals_2_0 = []
            for vec_lane_2 in cutlass.range_constexpr(4):
                indices_2 = lane_base_2 + cutlass.Int32(vec_lane_2)
                load = cutlass.Uint16(_reg2d_vec_0[vec_lane_2][vec_lane_1]).bitcast(
                    cutlass.BFloat16
                )
                ...
                _tile_store_vals_2_0.append(...)
            _cute_store_u16_vec(
                out0.iterator + ... + lane_base_2 * stride[2], _tile_store_vals_2_0
            )

Otherwise (non-uniform masks or unguarded stores), each hoisted load uses the
predicated packet helper ``_cute_load_v{4,8,16,32}b_if`` so out-of-bounds lanes
never fault and zero-fill cleanly.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..ast_extension import statement_from_string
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
from ._ast_pass_utils import tensor_roots_may_alias
from .cache_policy_loads import MASKED_PACKET_LOAD_HELPERS
from .cache_policy_loads import CachePolicy
from .cache_policy_loads import element_packet_policy
from .dtypes import CUTLASS_DTYPE_NAME
from .emitters.lane_packets import _CUTE_VECTOR_UNROLL_CARRIER
from .fuse_two_pass_loads import _is_store_call
from .hoist_lane_invariant_loads import _address_roots
from .hoist_lane_invariant_reductions import _is_atomic_call
from .hoist_lane_invariant_reductions import _rmem_declaration
from .packet_access import call_write_roots
from .packet_access import render_masked_packet_load
from .packet_access import render_packet_load

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Mapping

    import torch

_INT_CAST_CALLS = frozenset(("cutlass.Int32", "cutlass.Uint32", "cutlass.Int64"))
_SCALAR_POLICY_LOAD = "_cute_scalar_policy_load"
_MAX_HOISTED_BYTES = 256


@dataclass(frozen=True)
class _TransposedLoad:
    """One scalar load inside ``vec_lane_B`` eligible for outer-axis packet hoisting."""

    stmt_index: int
    target: str
    tensor_name: str
    dtype: torch.dtype
    carrier: str
    nbytes: int
    pointer_at_base: ast.expr
    pred: ast.expr | None
    zero_expr: ast.expr | None
    zero_is_literal_zero: bool
    scalar_policy: str | None = None


def _unwrap_cast(node: ast.expr) -> ast.expr:
    while (
        isinstance(node, ast.Call)
        and len(node.args) == 1
        and not node.keywords
        and call_path_str(node.func) in _INT_CAST_CALLS
    ):
        node = node.args[0]
    return node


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


def _expr_divisible_by(
    expr: ast.expr,
    divisor: int,
    defs: Mapping[str, ast.expr],
    constexpr_values: Mapping[str, int],
    *,
    seen: frozenset[str] = frozenset(),
) -> bool:
    """True when ``expr`` is provably an integer multiple of ``divisor``."""
    if divisor <= 1:
        return True
    c = _int_const(expr, constexpr_values)
    if c is not None:
        return c % divisor == 0
    expr = _unwrap_cast(expr)
    if isinstance(expr, ast.Name):
        if expr.id in seen or expr.id not in defs:
            return False
        return _expr_divisible_by(
            defs[expr.id],
            divisor,
            defs,
            constexpr_values,
            seen=seen | {expr.id},
        )
    if isinstance(expr, ast.BinOp):
        if isinstance(expr.op, (ast.Add, ast.Sub)):
            return _expr_divisible_by(
                expr.left, divisor, defs, constexpr_values, seen=seen
            ) and _expr_divisible_by(
                expr.right, divisor, defs, constexpr_values, seen=seen
            )
        if isinstance(expr.op, ast.Mult):
            return _expr_divisible_by(
                expr.left, divisor, defs, constexpr_values, seen=seen
            ) or _expr_divisible_by(
                expr.right, divisor, defs, constexpr_values, seen=seen
            )
    return False


def _match_affine_step1(stmt: ast.stmt, loop_var: str) -> tuple[str, str] | None:
    """Match ``idx = base + cutlass.Int32(loop_var)`` or ``idx = base + loop_var``."""
    assigned = name_assignment(stmt)
    if assigned is None:
        return None
    target, rhs = assigned
    if not isinstance(rhs, ast.BinOp) or not isinstance(rhs.op, ast.Add):
        return None
    left, right = _unwrap_cast(rhs.left), _unwrap_cast(rhs.right)
    if isinstance(left, ast.Name) and isinstance(right, ast.Name):
        if right.id == loop_var and left.id != loop_var:
            return target, left.id
        if left.id == loop_var and right.id != loop_var:
            return target, right.id
    return None


def _split_add_terms(expr: ast.expr) -> list[ast.expr]:
    """Flatten ``a + b + c`` into additive terms."""
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return _split_add_terms(expr.left) + _split_add_terms(expr.right)
    return [expr]


def _match_tensor_stride(
    expr: ast.expr,
    tensor_name: str,
    proven_strides: Mapping[tuple[str, int], int],
    constexpr_values: Mapping[str, int],
) -> tuple[int | None, int | None]:
    """Resolve ``cutlass.Int32(<tensor>.layout.stride[d])`` or constant stride.

    Returns ``(stride_value, dim_index_or_None)``.
    """
    c = _int_const(expr, constexpr_values)
    if c is not None:
        return c, None
    inner = _unwrap_cast(expr)
    # Match <tensor>.layout.stride[<dim>]
    if (
        isinstance(inner, ast.Subscript)
        and isinstance(inner.value, ast.Attribute)
        and inner.value.attr == "stride"
        and isinstance(inner.value.value, ast.Attribute)
        and inner.value.value.attr == "layout"
        and isinstance(inner.value.value.value, ast.Name)
        and inner.value.value.value.id == tensor_name
    ):
        dim = _int_const(inner.slice, constexpr_values)
        if dim is not None:
            val = proven_strides.get((tensor_name, dim))
            return val, dim
    return None, None


def _is_literal_zero(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Constant) and expr.value in (0, 0.0, False):
        return True
    return (
        isinstance(expr, ast.Call)
        and len(expr.args) == 1
        and not expr.keywords
        and isinstance(expr.args[0], ast.Constant)
        and expr.args[0].value in (0, 0.0, False)
    )


def _match_scalar_load_rhs(
    rhs: ast.expr,
) -> tuple[ast.expr, ast.expr | None, ast.expr | None, str | None] | None:
    """Match ``ptr.load()`` or ``_cute_scalar_policy_load(ptr, dtype, policy)``,
    optionally wrapped in ``load if pred else zero``.

    Returns ``(ptr, pred, zero, scalar_policy_name)``.
    """
    pred: ast.expr | None = None
    zero: ast.expr | None = None
    core = rhs
    if isinstance(rhs, ast.IfExp):
        pred = rhs.test
        zero = rhs.orelse
        core = rhs.body
    if (
        isinstance(core, ast.Call)
        and not core.args
        and not core.keywords
        and isinstance(core.func, ast.Attribute)
        and core.func.attr == "load"
    ):
        return core.func.value, pred, zero, None
    if (
        isinstance(core, ast.Call)
        and call_path_str(core.func) == _SCALAR_POLICY_LOAD
        and len(core.args) == 3
        and not core.keywords
        and isinstance(core.args[2], ast.Constant)
        and isinstance(core.args[2].value, str)
    ):
        return core.args[0], pred, zero, core.args[2].value
    return None


def _match_iterator_ptr(ptr: ast.expr) -> tuple[str, list[ast.expr]] | None:
    """Match ``<tensor>.iterator + offset_terms...``."""
    terms = _split_add_terms(ptr)
    if not terms:
        return None
    head = terms[0]
    if (
        isinstance(head, ast.Attribute)
        and head.attr == "iterator"
        and isinstance(head.value, ast.Name)
    ):
        return head.value.id, terms[1:]
    return None


def _replace_name(node: ast.expr, old: str, new: str) -> ast.expr:
    cloned = deep_clone(node)

    class _Repl(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id == old:
                return ast.Name(id=new, ctx=node.ctx)
            return node

    return _Repl().visit(cloned)


def _expand_local_names(
    expr: ast.expr,
    local_defs: Mapping[str, ast.expr],
    *,
    seen: frozenset[str] = frozenset(),
) -> ast.expr:
    """Substitute local variable names defined in ``local_defs`` inside ``expr``."""
    cloned = deep_clone(expr)

    class _Expander(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if (
                isinstance(node.ctx, ast.Load)
                and node.id in local_defs
                and node.id not in seen
            ):
                return _expand_local_names(
                    local_defs[node.id], local_defs, seen=seen | {node.id}
                )
            return node

    return _Expander().visit(cloned)


def _count_name_stores(stmts: list[ast.stmt], target: str) -> int:
    count = 0
    for st in stmts:
        for node in ast.walk(st):
            if (
                isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Store)
                and node.id == target
            ):
                count += 1
    return count


def _rewrite_mask_for_base(
    pred: ast.expr,
    idx_var: str,
    base_var: str,
    width: int,
    defs: Mapping[str, ast.expr],
    constexpr_values: Mapping[str, int],
    forbidden_bound_names: Collection[str] = (),
) -> ast.expr | None:
    """If ``pred`` depends on ``idx_var`` only through ``idx_var < E`` where
    ``E`` is lane-invariant (reads neither ``idx_var`` nor any name in
    ``forbidden_bound_names``) and ``E % width == 0`` (with ``base_var``
    already a multiple of ``width``), return ``pred`` with the left-hand
    ``idx_var`` replaced by ``base_var``; else None.
    """
    if idx_var not in names_read(pred):
        return deep_clone(pred)
    if isinstance(pred, ast.BoolOp) and isinstance(pred.op, ast.And):
        parts = []
        for v in pred.values:
            sub = _rewrite_mask_for_base(
                v,
                idx_var,
                base_var,
                width,
                defs,
                constexpr_values,
                forbidden_bound_names,
            )
            if sub is None:
                return None
            parts.append(sub)
        return ast.BoolOp(op=ast.And(), values=parts)
    if (
        isinstance(pred, ast.Compare)
        and len(pred.ops) == 1
        and len(pred.comparators) == 1
    ):
        lhs = _unwrap_cast(pred.left)
        rhs = pred.comparators[0]
        bound_reads = names_read(rhs)
        if (
            isinstance(pred.ops[0], ast.Lt)
            and isinstance(lhs, ast.Name)
            and lhs.id == idx_var
            and idx_var not in bound_reads
            and not (bound_reads & set(forbidden_bound_names))
            and _expr_divisible_by(rhs, width, defs, constexpr_values)
        ):
            return ast.Compare(
                left=_replace_name(pred.left, idx_var, base_var),
                ops=[ast.Lt()],
                comparators=[deep_clone(rhs)],
            )
    return None


def _stmt_is_pure_expr_assign(stmt: ast.stmt) -> bool:
    """True if ``stmt`` is a simple ``x = expr`` with no memory ops or side effects."""
    assigned = name_assignment(stmt)
    if assigned is None:
        return False
    _, rhs = assigned
    for node in ast.walk(rhs):
        if isinstance(node, ast.Call):
            if _is_store_call(node) or _is_atomic_call(node):
                return False
            if isinstance(node.func, ast.Attribute) and node.func.attr == "load":
                return False
            path = call_path_str(node.func)
            if path == _SCALAR_POLICY_LOAD:
                return False
            if not _is_proven_relocatable_call(node, allow_load=False):
                return False
    return True


def _collect_write_roots(
    stmts: list[ast.stmt],
    tensor_names: set[str],
    trace_lists: Collection[str] = (),
) -> tuple[set[str], bool]:
    """Return ``(written_tensor_roots, has_unknown_write)`` across ``stmts``."""
    roots: set[str] = set()
    unknown = False
    lists = set(trace_lists)
    for stmt in stmts:
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.List)
                and not node.value.elts
            ):
                lists.add(node.targets[0].id)
    for stmt in stmts:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call):
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "append"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in lists
                ):
                    continue
                if _is_atomic_call(node):
                    unknown = True
                    continue
                if _is_store_call(node):
                    wroots = call_write_roots(
                        node, lambda ptr: _address_roots(ptr, tensor_names)
                    )
                    if wroots is None:
                        unknown = True
                    else:
                        roots.update(wroots)
                    continue
                if not _is_proven_relocatable_call(node, allow_load=True):
                    path = call_path_str(node.func)
                    if path not in (
                        "cutlass.range_constexpr",
                        "range",
                        _SCALAR_POLICY_LOAD,
                    ) and not (
                        isinstance(node.func, ast.Attribute)
                        and node.func.attr == "bitcast"
                    ):
                        unknown = True
    return roots, unknown


def _all_effects_guarded_by(
    stmts: list[ast.stmt],
    mask_var: str,
    tensor_names: set[str],
    trace_lists: Collection[str] = (),
) -> bool:
    """True when every store/side-effect in ``stmts`` sits directly inside
    ``if <mask_var>: ... else: pass`` (or empty else), and ``mask_var`` is not
    mutated before the guard in a way that disagrees."""
    lists = set(trace_lists)
    for stmt in stmts:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.List)
            and not stmt.value.elts
        ):
            lists.add(stmt.targets[0].id)
            continue
        if isinstance(stmt, ast.If):
            if (
                isinstance(stmt.test, ast.Name)
                and stmt.test.id == mask_var
                and all(isinstance(s, ast.Pass) for s in stmt.orelse)
            ):
                continue
            return False
        if isinstance(stmt, ast.For):
            if not _all_effects_guarded_by(stmt.body, mask_var, tensor_names, lists):
                return False
            continue
        if isinstance(stmt, ast.Pass):
            continue
        if _rmem_declaration(stmt) is not None:
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            if (
                isinstance(stmt.value.func, ast.Attribute)
                and stmt.value.func.attr == "append"
                and isinstance(stmt.value.func.value, ast.Name)
                and stmt.value.func.value.id in lists
            ):
                continue
            return False
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            wroots, unk = _collect_write_roots([stmt], tensor_names, lists)
            if wroots or unk:
                return False
            continue
        return False
    return True


def _strip_guard_if(stmts: list[ast.stmt], mask_var: str) -> list[ast.stmt]:
    out: list[ast.stmt] = []
    for stmt in stmts:
        if (
            isinstance(stmt, ast.If)
            and isinstance(stmt.test, ast.Name)
            and stmt.test.id == mask_var
            and all(isinstance(s, ast.Pass) for s in stmt.orelse)
        ):
            out.extend(stmt.body)
        elif isinstance(stmt, ast.For):
            stmt.body = _strip_guard_if(stmt.body, mask_var)
            out.append(stmt)
        else:
            out.append(stmt)
    return out


def _is_range_one_loop(stmt: ast.stmt) -> str | None:
    """If ``stmt`` is ``for <var> in range(1):`` (no orelse), return ``<var>``."""
    if (
        isinstance(stmt, ast.For)
        and not stmt.orelse
        and isinstance(stmt.target, ast.Name)
        and isinstance(stmt.iter, ast.Call)
        and call_path_str(stmt.iter.func) in ("range", "cutlass.range_constexpr")
        and len(stmt.iter.args) == 1
        and isinstance(stmt.iter.args[0], ast.Constant)
        and stmt.iter.args[0].value == 1
    ):
        return stmt.target.id
    return None


def _replace_name_with_const(stmt: ast.stmt, name: str, val: int) -> ast.stmt:
    cloned = deep_clone(stmt)

    class _Repl(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id == name and isinstance(node.ctx, ast.Load):
                return ast.Constant(value=val)
            return node

    return _Repl().visit(cloned)


def _try_hoist_outer_vloop(
    outer_loop: ast.For,
    trailing_stmts: list[ast.stmt],
    outer_defs: Mapping[str, ast.expr],
    *,
    tensors: Mapping[str, torch.Tensor],
    base_aligned: Callable[[torch.Tensor, int], bool],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]],
    proven_tensor_stride_values: Mapping[tuple[str, int], int],
    constexpr_values: Mapping[str, int],
    packet_policies: Mapping[str, CachePolicy | None],
    max_packet_bytes: int,
    wide_packets: bool,
    new_var: Callable[[str], str],
) -> list[ast.stmt] | None:
    """Attempt to hoist transposed outer-axis vector loads from ``outer_loop``."""
    if outer_loop.orelse or not isinstance(outer_loop.target, ast.Name):
        return None
    if not is_constexpr_range(outer_loop):
        return None
    v_a = loop_extent(outer_loop)
    if v_a is None or v_a < 2:
        return None
    vec_var_a = outer_loop.target.id

    # Locate ``idx_var_a = base_var_a + cutlass.Int32(vec_var_a)`` near the top
    # of outer_loop.body, and find the inner loop nest.
    idx_var_a: str | None = None
    base_var_a: str | None = None
    # Pure prefix assignments other than ``idx_var_a`` itself (leaving
    # ``idx_var_a`` out lets ``_expand_local_names`` expand ``mask_1`` while
    # preserving ``idx_var_a < E`` for ``_rewrite_mask_for_base``).
    outer_prefix_defs: dict[str, ast.expr] = {}
    prefix_targets: set[str] = {vec_var_a}
    inner_container_idx: int | None = None
    for i, st in enumerate(outer_loop.body):
        m = _match_affine_step1(st, vec_var_a)
        if m is not None and idx_var_a is None:
            idx_var_a, base_var_a = m
            prefix_targets.add(idx_var_a)
            continue
        if isinstance(st, ast.For):
            inner_container_idx = i
            break
        if _stmt_is_pure_expr_assign(st):
            assigned = name_assignment(st)
            assert assigned is not None
            outer_prefix_defs[assigned[0]] = assigned[1]
            prefix_targets.add(assigned[0])
            continue
        return None

    if idx_var_a is None or base_var_a is None or inner_container_idx is None:
        return None
    if base_var_a not in outer_defs:
        return None
    if not _expr_divisible_by(
        outer_defs[base_var_a], v_a, outer_defs, constexpr_values
    ):
        return None

    # Every name stored inside outer_loop (including loop targets that may lack
    # Store context) cannot be referenced by hoisted setup statements, pointers,
    # predicates, or guards — and base_var_a itself must not be modified inside
    # outer_loop.
    outer_all_stored = names_stored_or_deleted(outer_loop) | {
        n.id for n in loop_target_names(outer_loop)
    }
    if base_var_a in outer_all_stored:
        return None
    a_local_vars = set(prefix_targets)

    # Peel trivial ``for lane_k in range(1):`` wrappers to locate inner_vloop.
    # Record any hoisted setup assignments (like ``lane_base_2 = ...``) whose
    # RHS depends ONLY on names already defined outside ``outer_loop`` (never
    # on ``prefix_targets`` or any name mutated later inside ``outer_loop``).
    hoisted_b_setup: list[ast.stmt] = []
    hoisted_setup_names: set[str] = set()
    b_setup_defs: dict[str, ast.expr] = dict(outer_defs)
    inner_vloop: ast.For | None = None
    inner_vloop_parent_body: list[ast.stmt] | None = None
    inner_vloop_idx_in_parent: int | None = None

    cur_body = outer_loop.body
    cur_idx = inner_container_idx
    peeled_lane_one = False
    while True:
        st = cur_body[cur_idx]
        lane1_var = _is_range_one_loop(st)
        if lane1_var is not None:
            assert isinstance(st, ast.For)
            next_for_idx: int | None = None
            local_setup: list[ast.stmt] = []
            for j, sub in enumerate(st.body):
                if isinstance(sub, ast.For):
                    next_for_idx = j
                    break
                if (
                    isinstance(sub, ast.Assign)
                    and len(sub.targets) == 1
                    and isinstance(sub.targets[0], ast.Name)
                    and isinstance(sub.value, ast.List)
                    and not sub.value.elts
                ):
                    # Store staging list stays inside vec_lane_A.
                    continue
                if _stmt_is_pure_expr_assign(sub):
                    sub_const = _replace_name_with_const(sub, lane1_var, 0)
                    assigned = name_assignment(sub_const)
                    assert assigned is not None
                    # Setup stmt moves above outer_loop: it must not read any
                    # name stored inside outer_loop (except previously hoisted
                    # setup names), nor be reassigned later inside outer_loop.
                    rhs_reads = names_read(assigned[1])
                    forbidden = outer_all_stored - hoisted_setup_names
                    if (
                        rhs_reads & forbidden
                        or _count_name_stores(outer_loop.body, assigned[0]) != 1
                    ):
                        return None
                    local_setup.append(sub_const)
                    hoisted_setup_names.add(assigned[0])
                    b_setup_defs[assigned[0]] = assigned[1]
                    continue
                return None
            if next_for_idx is None:
                return None
            hoisted_b_setup.extend(local_setup)
            cur_body = st.body
            cur_idx = next_for_idx
            peeled_lane_one = True
            continue
        if (
            isinstance(st, ast.For)
            and not st.orelse
            and isinstance(st.target, ast.Name)
            and is_constexpr_range(st)
        ):
            inner_vloop = st
            inner_vloop_parent_body = cur_body
            inner_vloop_idx_in_parent = cur_idx
            break
        return None

    assert inner_vloop is not None
    assert inner_vloop_parent_body is not None
    assert inner_vloop_idx_in_parent is not None
    v_b = loop_extent(inner_vloop)
    if v_b is None or v_b < 2:
        return None
    assert isinstance(inner_vloop.target, ast.Name)
    vec_var_b = inner_vloop.target.id
    if vec_var_b == vec_var_a:
        return None

    # Collect all written tensor roots in outer_loop (so we never hoist a load
    # of a tensor written or potentially aliased in outer_loop).
    tensor_name_set = set(tensors.keys())
    written_roots, has_unknown_write = _collect_write_roots(
        outer_loop.body, tensor_name_set
    )
    if has_unknown_write:
        return None

    # Walk inner_vloop.body up to the first memory write to collect pure
    # B-index/mask definitions and eligible transposed loads.
    # Track ``unmovable`` transitively: anything stored in outer_loop outside
    # hoisted setup / emitted B-pure defs, plus any skipped inner-body target
    # or anything depending on them.
    b_body_pure_stmts: list[ast.stmt] = []
    b_body_defs: dict[str, ast.expr] = {}
    b_all_defs: dict[str, ast.expr] = dict(b_setup_defs)
    unmovable: set[str] = set(prefix_targets) | (
        outer_all_stored - hoisted_setup_names - {vec_var_b}
    )
    idx_var_b: str | None = None
    base_var_b: str | None = None
    candidates: list[_TransposedLoad] = []
    total_hoisted_bytes = 0

    # Collect trace lists defined in outer_loop so inner_vloop appends are recognized.
    outer_trace_lists: set[str] = set()
    for node in ast.walk(outer_loop):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.List)
            and not node.value.elts
        ):
            outer_trace_lists.add(node.targets[0].id)

    for j, st in enumerate(inner_vloop.body):
        # Stop scanning once a memory write appears inside vec_lane_B (no load
        # after a write may move above the loop).
        wroots, unk = _collect_write_roots([st], tensor_name_set, outer_trace_lists)
        if wroots or unk:
            break

        m_b = _match_affine_step1(st, vec_var_b)
        if (
            m_b is not None
            and idx_var_b is None
            and m_b[1] not in unmovable
            and _count_name_stores(inner_vloop.body, m_b[0]) == 1
        ):
            idx_var_b, base_var_b = m_b
            b_body_pure_stmts.append(st)
            b_body_defs[idx_var_b] = st.value  # type: ignore[attr-defined]
            b_all_defs[idx_var_b] = st.value  # type: ignore[attr-defined]
            unmovable.discard(idx_var_b)
            continue

        assigned = name_assignment(st)
        if assigned is None:
            # Non-simple assignment / control flow / AugAssign kills any stored
            # names from b_body_defs and marks them unmovable.
            killed = names_stored_or_deleted(st)
            unmovable.update(killed)
            for nm in killed:
                b_body_defs.pop(nm, None)
                b_all_defs.pop(nm, None)
            continue
        target, rhs = assigned
        matched_load = _match_scalar_load_rhs(rhs)
        if matched_load is None:
            if (
                _stmt_is_pure_expr_assign(st)
                and not (names_read(rhs) & unmovable)
                and _count_name_stores(inner_vloop.body, target) == 1
            ):
                b_body_pure_stmts.append(st)
                b_body_defs[target] = rhs
                b_all_defs[target] = rhs
                unmovable.discard(target)
            else:
                unmovable.add(target)
                b_body_defs.pop(target, None)
                b_all_defs.pop(target, None)
            continue

        # Any load result stays unmovable (it is not available to later loads
        # hoisted in the same phase unless we only hoist independent loads).
        unmovable.add(target)
        b_body_defs.pop(target, None)
        b_all_defs.pop(target, None)

        ptr_expr, pred_expr, zero_expr, scalar_policy = matched_load
        ptr_match = _match_iterator_ptr(ptr_expr)
        if ptr_match is None:
            continue
        tensor_name, offset_terms = ptr_match
        if tensor_name not in tensors:
            continue
        # Aliasing check against every written tensor in outer_loop.
        if written_roots and tensor_roots_may_alias(
            frozenset({tensor_name}),
            frozenset(written_roots),
            proven_disjoint_tensor_pairs,
        ):
            continue

        tensor = tensors[tensor_name]
        dtype = tensor.dtype
        carrier = _CUTE_VECTOR_UNROLL_CARRIER.get(dtype)
        if carrier is None:
            continue
        nbytes = v_a * dtype.itemsize
        if nbytes not in MASKED_PACKET_LOAD_HELPERS or nbytes > max_packet_bytes:
            continue
        if not base_aligned(tensor, nbytes):
            continue
        numel = tensor.numel()
        if not isinstance(numel, int) or numel < v_a:
            continue

        # Verify offset_terms: exactly one stride-1 term on idx_var_a, every
        # other term unmovable-free and its static stride/factor divisible by V_A.
        a_term_idx: int | None = None
        a_dim: int | None = None
        valid_terms = True
        for t_idx, term in enumerate(offset_terms):
            t_reads = names_read(term)
            if t_reads & a_local_vars:
                non_tensor_reads = t_reads - {tensor_name, "cutlass"}
                if a_term_idx is not None or non_tensor_reads != {idx_var_a}:
                    valid_terms = False
                    break
                # Must be idx_var_a (or cast) * stride==1, or bare idx_var_a.
                u = _unwrap_cast(term)
                if isinstance(u, ast.Name) and u.id == idx_var_a:
                    s_val, s_dim = 1, None
                elif isinstance(u, ast.BinOp) and isinstance(u.op, ast.Mult):
                    ul, ur = _unwrap_cast(u.left), _unwrap_cast(u.right)
                    if isinstance(ul, ast.Name) and ul.id == idx_var_a:
                        s_val, s_dim = _match_tensor_stride(
                            u.right,
                            tensor_name,
                            proven_tensor_stride_values,
                            constexpr_values,
                        )
                    elif isinstance(ur, ast.Name) and ur.id == idx_var_a:
                        s_val, s_dim = _match_tensor_stride(
                            u.left,
                            tensor_name,
                            proven_tensor_stride_values,
                            constexpr_values,
                        )
                    else:
                        valid_terms = False
                        break
                else:
                    valid_terms = False
                    break
                if s_val != 1:
                    valid_terms = False
                    break
                a_term_idx = t_idx
                a_dim = s_dim
            else:
                if t_reads & unmovable:
                    valid_terms = False
                    break
                term_ok = False
                if _expr_divisible_by(term, v_a, b_all_defs, constexpr_values):
                    term_ok = True
                elif isinstance(term, ast.BinOp) and isinstance(term.op, ast.Mult):
                    sl, _ = _match_tensor_stride(
                        term.left,
                        tensor_name,
                        proven_tensor_stride_values,
                        constexpr_values,
                    )
                    sr, _ = _match_tensor_stride(
                        term.right,
                        tensor_name,
                        proven_tensor_stride_values,
                        constexpr_values,
                    )
                    if (sl is not None and sl % v_a == 0) or (
                        sr is not None and sr % v_a == 0
                    ):
                        term_ok = True
                if not term_ok:
                    valid_terms = False
                    break
                allowed_names = (
                    set(b_all_defs)
                    | {tensor_name, vec_var_b, "cutlass", "cute"}
                    | set(constexpr_values)
                )
                if not (t_reads <= allowed_names):
                    valid_terms = False
                    break

        if not valid_terms or a_term_idx is None:
            continue

        # Bounds check along tensor's stride-1 dim: tensor.size(a_dim) must be
        # a static int divisible by V_A so aligned packets never straddle the dim.
        if a_dim is None:
            s1_dims = [
                d
                for d in range(tensor.ndim)
                if proven_tensor_stride_values.get((tensor_name, d)) == 1
            ]
            if len(s1_dims) != 1:
                continue
            a_dim = s1_dims[0]
        dim_size = tensor.size(a_dim)
        if not isinstance(dim_size, int) or dim_size % v_a != 0:
            continue

        # Rewrite predicate (if any) so it depends only on outer / movable B-body
        # vars and base_var_a (never on unmovable names or vec_var_a / idx_var_a).
        hoisted_pred: ast.expr | None = None
        if pred_expr is not None:
            pred_reads = names_read(pred_expr)
            if pred_reads & a_local_vars:
                expanded = _expand_local_names(pred_expr, outer_prefix_defs)
                hoisted_pred = _rewrite_mask_for_base(
                    expanded,
                    idx_var_a,
                    base_var_a,
                    v_a,
                    b_all_defs,
                    constexpr_values,
                    forbidden_bound_names=a_local_vars | unmovable,
                )
                if hoisted_pred is None or (names_read(hoisted_pred) & unmovable):
                    continue
                allowed_pred_names = (
                    set(b_all_defs)
                    | {base_var_a, vec_var_b, "cutlass", "cute"}
                    | set(constexpr_values)
                )
                if not (names_read(hoisted_pred) <= allowed_pred_names):
                    continue
            else:
                if pred_reads & unmovable:
                    continue
                allowed_pred_names = (
                    set(b_all_defs)
                    | {vec_var_b, "cutlass", "cute"}
                    | set(constexpr_values)
                )
                if not (pred_reads <= allowed_pred_names):
                    continue
                hoisted_pred = deep_clone(pred_expr)

        # Register budget guard.
        if total_hoisted_bytes + v_b * nbytes > _MAX_HOISTED_BYTES:
            continue
        total_hoisted_bytes += v_b * nbytes

        ptr_at_base = _replace_name(ptr_expr, idx_var_a, base_var_a)
        candidates.append(
            _TransposedLoad(
                stmt_index=j,
                target=target,
                tensor_name=tensor_name,
                dtype=dtype,
                carrier=carrier,
                nbytes=nbytes,
                pointer_at_base=ptr_at_base,
                pred=hoisted_pred,
                zero_expr=zero_expr,
                zero_is_literal_zero=zero_expr is not None
                and _is_literal_zero(zero_expr),
                scalar_policy=scalar_policy,
            )
        )

    if not candidates:
        return None

    # Check whether we can apply the uniform-guard fast path:
    # 1) Every hoisted load uses the exact same single mask variable ``mask_var``
    #    defined in ``b_body_defs`` (e.g. ``mask_2 = tid < 16 and indices_2 < 196``),
    # 2) ``base_var_b`` is divisible by ``v_b``, and ``b_body_defs[mask_var]``
    #    rewrites cleanly to an expression reading ONLY outer/setup defs (never
    #    any ``b_body_defs`` variable, ``vec_var_b``, ``idx_var_b``, or unmovable),
    # 3) Every store/effect in ``outer_loop.body`` is directly guarded by
    #    ``if <mask_var>: ...``,
    # 4) No variable written inside ``outer_loop`` is read by ``trailing_stmts``.
    uniform_guard_expr: ast.expr | None = None
    uniform_mask_var: str | None = None
    if (
        idx_var_b is not None
        and base_var_b is not None
        and base_var_b in b_setup_defs
        and _expr_divisible_by(
            b_setup_defs[base_var_b], v_b, b_setup_defs, constexpr_values
        )
        and all(
            c.pred is not None
            and isinstance(c.pred, ast.Name)
            and c.pred.id in b_body_defs
            for c in candidates
        )
    ):
        mask_names = {c.pred.id for c in candidates if isinstance(c.pred, ast.Name)}
        if len(mask_names) == 1:
            mvar = next(iter(mask_names))
            # Expand any pure inner-body definitions (other than idx_var_b)
            # before checking that every name is outer/setup-defined.
            expand_map = {k: v for k, v in b_body_defs.items() if k != idx_var_b}
            expanded_mask = _expand_local_names(b_body_defs[mvar], expand_map)
            rewritten = _rewrite_mask_for_base(
                expanded_mask,
                idx_var_b,
                base_var_b,
                v_b,
                b_setup_defs,
                constexpr_values,
                forbidden_bound_names={vec_var_b, idx_var_b}
                | set(b_body_defs)
                | unmovable,
            )
            allowed_guard_names = (
                set(b_setup_defs) | {"cutlass", "cute"} | set(constexpr_values)
            )
            if (
                rewritten is not None
                and _count_name_stores(outer_loop.body, mvar) == 1
                and names_read(rewritten) <= allowed_guard_names
                and not (names_read(rewritten) & unmovable)
                and _all_effects_guarded_by(outer_loop.body, mvar, tensor_name_set)
                and not (
                    names_stored_or_deleted(outer_loop) & exposed_reads(trailing_stmts)
                )
            ):
                uniform_guard_expr = rewritten
                uniform_mask_var = mvar

    # Build the hoisted load statements!
    list_vars = [new_var("_reg2d_vec") for _ in candidates]
    hoist_init: list[ast.stmt] = [
        statement_from_string(f"{lv} = []") for lv in list_vars
    ]
    hoist_loop_body: list[ast.stmt] = []
    needed_names: set[str] = set()
    for c in candidates:
        needed_names.update(names_read(c.pointer_at_base))
        if uniform_guard_expr is None and c.pred is not None:
            needed_names.update(names_read(c.pred))
    changed = True
    while changed:
        changed = False
        for nm in list(needed_names):
            if nm in b_body_defs:
                for dep in names_read(b_body_defs[nm]):
                    if dep not in needed_names:
                        needed_names.add(dep)
                        changed = True
    for st in b_body_pure_stmts:
        assigned = name_assignment(st)
        if assigned is not None and assigned[0] in needed_names:
            hoist_loop_body.append(deep_clone(st))

    for c, lv in zip(candidates, list_vars, strict=True):
        policy = (
            CachePolicy.tunable(c.scalar_policy)
            if c.scalar_policy is not None
            else element_packet_policy(packet_policies, c.tensor_name)
        )
        ptr_src = ast.unparse(c.pointer_at_base)
        if uniform_guard_expr is not None or c.pred is None:
            load_src = render_packet_load(
                ptr_src,
                v_a,
                c.carrier,
                helper=policy.vector_helper(c.nbytes, wide_packets=wide_packets),
                kwargs=policy.load_kwargs,
            )
        else:
            load_src = render_masked_packet_load(
                MASKED_PACKET_LOAD_HELPERS[c.nbytes],
                ptr_src,
                ast.unparse(c.pred),
                v_a,
                c.carrier,
                policy.masked_priority,
            )
        hoist_loop_body.append(statement_from_string(f"{lv}.append({load_src})"))

    hoist_for = ast.For(
        target=ast.Name(id=vec_var_b, ctx=ast.Store()),
        iter=deep_clone(inner_vloop.iter),
        body=hoist_loop_body,
        orelse=[],
    )

    # Rewrite the scalar loads inside inner_vloop.body to extract from _reg2d_vec!
    for c, lv in zip(candidates, list_vars, strict=True):
        dtype_name = CUTLASS_DTYPE_NAME[c.dtype]
        elem = f"{c.carrier}({lv}[{vec_var_b}][{vec_var_a}])"
        extract = f"{elem}.bitcast({dtype_name})" if c.carrier != dtype_name else elem
        if uniform_guard_expr is not None or c.pred is None or c.zero_is_literal_zero:
            new_rhs = parse_expr(extract)
        else:
            assert c.zero_expr is not None
            new_rhs = parse_expr(
                f"{extract} if {ast.unparse(c.pred)} else {ast.unparse(c.zero_expr)}"
            )
        orig_stmt = inner_vloop.body[c.stmt_index]
        assert isinstance(orig_stmt, ast.Assign)
        orig_stmt.value = new_rhs

    # Keep the single-trip ``for lane_k in range(1):`` wrapper intact inside
    # ``outer_loop`` (CuTe DSL lowers ``range(1)`` with zero overhead, and
    # downstream passes/tests expect ``lane_k`` to stay around its store list),
    # removing only the setup assignments that were hoisted above ``outer_loop``.
    if peeled_lane_one:
        hoisted_names = {
            assigned[0]
            for s in hoisted_b_setup
            if (assigned := name_assignment(s)) is not None
        }
        wrapper = outer_loop.body[inner_container_idx]
        assert isinstance(wrapper, ast.For)
        wrapper.body = [
            sub
            for sub in wrapper.body
            if not (
                (assigned := name_assignment(sub)) is not None
                and assigned[0] in hoisted_names
            )
        ]

    if uniform_guard_expr is not None:
        assert uniform_mask_var is not None
        outer_loop.body = _strip_guard_if(outer_loop.body, uniform_mask_var)
        guarded_body = [*hoist_init, hoist_for, outer_loop]
        return [
            *hoisted_b_setup,
            ast.If(test=uniform_guard_expr, body=guarded_body, orelse=[]),
        ]

    return [*hoisted_b_setup, *hoist_init, hoist_for, outer_loop]


def _rewrite_block(
    stmts: list[ast.stmt],
    outer_defs: dict[str, ast.expr],
    *,
    tensors: Mapping[str, torch.Tensor],
    base_aligned: Callable[[torch.Tensor, int], bool],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]],
    proven_tensor_stride_values: Mapping[tuple[str, int], int],
    constexpr_values: Mapping[str, int],
    packet_policies: Mapping[str, CachePolicy | None],
    max_packet_bytes: int,
    wide_packets: bool,
    new_var: Callable[[str], str],
) -> list[ast.stmt]:
    defs = dict(outer_defs)
    out: list[ast.stmt] = []
    for idx, stmt in enumerate(stmts):
        assigned = name_assignment(stmt)
        if assigned is not None:
            defs[assigned[0]] = assigned[1]
            out.append(stmt)
            continue
        if isinstance(stmt, ast.For):
            rewritten = _try_hoist_outer_vloop(
                stmt,
                stmts[idx + 1 :],
                defs,
                tensors=tensors,
                base_aligned=base_aligned,
                proven_disjoint_tensor_pairs=proven_disjoint_tensor_pairs,
                proven_tensor_stride_values=proven_tensor_stride_values,
                constexpr_values=constexpr_values,
                packet_policies=packet_policies,
                max_packet_bytes=max_packet_bytes,
                wide_packets=wide_packets,
                new_var=new_var,
            )
            if rewritten is not None:
                out.extend(rewritten)
                for nm in names_stored_or_deleted(stmt) | {
                    n.id for n in loop_target_names(stmt)
                }:
                    defs.pop(nm, None)
                continue
            # Otherwise recurse into the loop body (tracking range(1) -> 0).
            child_defs = dict(defs)
            lane1_var = _is_range_one_loop(stmt)
            if lane1_var is not None:
                child_defs[lane1_var] = ast.Constant(value=0)
            else:
                for nm in names_stored_or_deleted(stmt) | {
                    n.id for n in loop_target_names(stmt)
                }:
                    child_defs.pop(nm, None)
            stmt.body = _rewrite_block(
                stmt.body,
                child_defs,
                tensors=tensors,
                base_aligned=base_aligned,
                proven_disjoint_tensor_pairs=proven_disjoint_tensor_pairs,
                proven_tensor_stride_values=proven_tensor_stride_values,
                constexpr_values=constexpr_values,
                packet_policies=packet_policies,
                max_packet_bytes=max_packet_bytes,
                wide_packets=wide_packets,
                new_var=new_var,
            )
            if stmt.orelse:
                stmt.orelse = _rewrite_block(
                    stmt.orelse,
                    defs,
                    tensors=tensors,
                    base_aligned=base_aligned,
                    proven_disjoint_tensor_pairs=proven_disjoint_tensor_pairs,
                    proven_tensor_stride_values=proven_tensor_stride_values,
                    constexpr_values=constexpr_values,
                    packet_policies=packet_policies,
                    max_packet_bytes=max_packet_bytes,
                    wide_packets=wide_packets,
                    new_var=new_var,
                )
            for nm in names_stored_or_deleted(stmt) | {
                n.id for n in loop_target_names(stmt)
            }:
                defs.pop(nm, None)
            out.append(stmt)
            continue
        if isinstance(stmt, ast.If):
            stmt.body = _rewrite_block(
                stmt.body,
                defs,
                tensors=tensors,
                base_aligned=base_aligned,
                proven_disjoint_tensor_pairs=proven_disjoint_tensor_pairs,
                proven_tensor_stride_values=proven_tensor_stride_values,
                constexpr_values=constexpr_values,
                packet_policies=packet_policies,
                max_packet_bytes=max_packet_bytes,
                wide_packets=wide_packets,
                new_var=new_var,
            )
            if stmt.orelse:
                stmt.orelse = _rewrite_block(
                    stmt.orelse,
                    defs,
                    tensors=tensors,
                    base_aligned=base_aligned,
                    proven_disjoint_tensor_pairs=proven_disjoint_tensor_pairs,
                    proven_tensor_stride_values=proven_tensor_stride_values,
                    constexpr_values=constexpr_values,
                    packet_policies=packet_policies,
                    max_packet_bytes=max_packet_bytes,
                    wide_packets=wide_packets,
                    new_var=new_var,
                )
            for nm in names_stored_or_deleted(stmt) | {
                n.id for n in loop_target_names(stmt)
            }:
                defs.pop(nm, None)
            out.append(stmt)
            continue
        # Kill any names modified by AugAssign, Delete, or compound targets so
        # stale definitions cannot be used for later alignment proofs.
        for nm in names_stored_or_deleted(stmt):
            defs.pop(nm, None)
        out.append(stmt)
    return out


def hoist_transposed_vector_loads(
    body: list[ast.stmt],
    *,
    tensors: Mapping[str, torch.Tensor],
    base_aligned: Callable[[torch.Tensor, int], bool],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]],
    proven_tensor_stride_values: Mapping[tuple[str, int], int],
    constexpr_values: Mapping[str, int],
    packet_policies: Mapping[str, CachePolicy | None],
    max_packet_bytes: int,
    wide_packets: bool = False,
    new_var: Callable[[str], str],
) -> list[ast.stmt]:
    """Hoist transposed outer-axis vector loads across nested constexpr V-loops."""
    return _rewrite_block(
        body,
        {},
        tensors=tensors,
        base_aligned=base_aligned,
        proven_disjoint_tensor_pairs=proven_disjoint_tensor_pairs,
        proven_tensor_stride_values=proven_tensor_stride_values,
        constexpr_values=constexpr_values,
        packet_policies=packet_policies,
        max_packet_bytes=max_packet_bytes,
        wide_packets=wide_packets,
        new_var=new_var,
    )
