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
from collections import Counter
from dataclasses import dataclass
from functools import cache
from functools import partial
from typing import TYPE_CHECKING
from typing import Any

from ..ast_extension import statement_from_string
from ..ast_read_writes import ReadWrites
from ..ast_read_writes import binding_targets
from ..ast_read_writes import target_names
from ._ast_pass_utils import COMPARISON_CALLS
from ._ast_pass_utils import _is_proven_relocatable_call
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import deep_clone
from ._ast_pass_utils import exposed_reads
from ._ast_pass_utils import is_constexpr_range
from ._ast_pass_utils import loop_extent
from ._ast_pass_utils import name_assignment
from ._ast_pass_utils import names_read
from ._ast_pass_utils import parse_expr
from ._ast_pass_utils import statement_lists
from ._ast_pass_utils import tensor_roots_may_alias
from .cache_policy_loads import MASKED_PACKET_LOAD_HELPERS
from .cache_policy_loads import CachePolicy
from .cache_policy_loads import element_packet_policy
from .dtypes import CUTLASS_DTYPE_NAME
from .emitters.lane_packets import _CUTE_VECTOR_UNROLL_CARRIER
from .fuse_two_pass_loads import _is_store_call
from .hoist_lane_invariant_loads import _address_roots
from .hoist_lane_invariant_loads import _binary
from .hoist_lane_invariant_loads import _integral
from .hoist_lane_invariant_loads import _store_root
from .hoist_lane_invariant_loads import integral_bound_names
from .hoist_lane_invariant_reductions import _is_atomic_call
from .packet_access import call_write_roots
from .packet_access import render_masked_packet_load
from .packet_access import render_packet_load
from .reduce_call import _SCALAR_SCOPES
from .reduce_call import GROUPED_REDUCE_HELPERS
from .scalar_policy_loads import integer_tensor_names

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterator
    from collections.abc import Mapping

    import torch

_INT_CAST_CALLS = frozenset(("cutlass.Int32", "cutlass.Uint32", "cutlass.Int64"))
_SCALAR_POLICY_LOAD = "_cute_scalar_policy_load"
_MAX_HOISTED_BYTES = 256
_EARLY_EXITS = (
    ast.Break,
    ast.Continue,
    ast.Return,
    ast.Raise,
    ast.Try,
    ast.While,
)

# What generated code computes an index or a mask with. An expression with anything else,
# such as ``*values`` or ``n in values``, stays in its place.
_PLAIN = (
    ast.Name,
    ast.Constant,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
    ast.Tuple,
    ast.List,
    ast.Call,
    ast.keyword,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.IfExp,
    ast.Compare,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.operator,
    ast.unaryop,
    ast.boolop,
    ast.expr_context,
)
# Calls that take a list or a register tensor and keep no reference to it
_READS_VALUES = GROUPED_REDUCE_HELPERS | {"len"}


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


class _Definitions(dict[str, ast.expr]):
    """The value of each name at one place of the kernel, as the expression that it was
    bound to.

    That expression reads its names as they were. ``limit`` in
        n = 1
        limit = n
        n = 4
    is 1 and no multiple of 4. So once ``n`` is bound again, ``limit`` stands for itself:
    it is known at this place, and nothing is known about its value.

    ``integers`` gives the names that are integers wherever the kernel reads them, and
    ``integer_tensors`` are the tensors of integers."""

    def __init__(
        self,
        outer: _Definitions | None,
        integers: Callable[[], set[str]],
        integer_tensors: set[str],
    ) -> None:
        super().__init__(outer or {})
        # For each name those whose values read it, and maybe some whose older values did,
        # as ``(last, (the one before, ...))``: nearly every value reads ``cutlass``, and
        # each block of the kernel takes a copy.
        self._readers: dict[str, tuple[str, Any]] = (
            dict(outer._readers) if outer else {}
        )
        self._integers = integers
        self._integer_tensors = integer_tensors

    def copy(self) -> _Definitions:
        return _Definitions(self, self._integers, self._integer_tensors)

    def bind(self, name: str, value: ast.expr) -> None:
        self.forget({name})
        self[name] = value
        for read in names_read(value):
            self._readers[read] = (name, self._readers.get(read))

    def forget(self, names: set[str]) -> None:
        for name in names:
            self.pop(name, None)
        for read in names:
            readers = self._readers.pop(read, None)
            while readers is not None:
                name, readers = readers
                if name in self and read in names_read(self[name]):
                    self[name] = ast.Name(id=name, ctx=ast.Load())

    def _values_behind(self, expr: ast.expr) -> list[tuple[str, ast.expr]]:
        """The names that the value of ``expr`` rests on, in the order in which they were
        bound: each value reads only names that stand before it."""
        found: set[str] = set()
        left = names_read(expr)
        while left:
            name = left.pop()
            if name in self and name not in found:
                found.add(name)
                left |= names_read(self[name])
        if not found:
            return []
        return [(name, value) for name, value in self.items() if name in found]

    def is_multiple(
        self, expr: ast.expr, divisor: int, constexpr_values: Mapping[str, int]
    ) -> bool:
        """Whether ``expr`` is provably an integer multiple of ``divisor``."""
        if divisor <= 1:
            return True
        values = self._values_behind(expr)
        needs_integers = False

        def proven(integers: set[str]) -> bool:
            multiples: set[str] = set()

            def is_integer(part: ast.expr) -> bool:
                return _is_integer(part, integers, self._integer_tensors)

            def is_multiple(part: ast.expr) -> bool:
                nonlocal needs_integers
                c = _int_const(part, constexpr_values)
                if c is not None:
                    return c % divisor == 0
                part = _unwrap_cast(part)
                if isinstance(part, ast.Name):
                    return part.id in multiples
                if isinstance(part, ast.BinOp):
                    left, right = part.left, part.right
                    if isinstance(part.op, (ast.Add, ast.Sub)):
                        return is_multiple(left) and is_multiple(right)
                    if isinstance(part.op, ast.Mult):
                        for factor, other in ((left, right), (right, left)):
                            if is_multiple(factor):
                                # 0.25 * 4 is no multiple of 4.
                                if is_integer(other):
                                    return True
                                needs_integers = True
                return False

            for name, value in values:
                if is_integer(value):
                    integers.add(name)
                if is_multiple(value):
                    multiples.add(name)
            return is_multiple(expr)

        # (To find the names that are integers everywhere takes longer.)
        return proven(set()) or (needs_integers and proven({*self._integers()}))


def _written(node: ast.AST) -> Iterator[str]:
    """Each name that a statement under ``node`` binds, and that of each array or list
    whose elements it changes: ``keep`` for ``keep[0] = 0`` and ``values`` for
    ``values.append(v)``. (A generated target can carry no Store context.)"""
    for child in ast.walk(node):
        if (
            isinstance(child, ast.Call)
            and isinstance(child.func, ast.Attribute)
            and child.func.attr == "append"
            and isinstance(child.func.value, ast.Name)
        ):
            yield child.func.value.id
        for target in binding_targets(child):
            root = _store_root(target)
            if isinstance(root, ast.Name):
                yield root.id


def _surely_bound(stmt: ast.AST) -> set[str]:
    """The names that ``stmt`` binds whenever it runs."""

    def by_all(stmts: list[ast.stmt]) -> set[str]:
        return {name for stmt in stmts for name in _surely_bound(stmt)}

    if isinstance(stmt, ast.For):
        if loop_extent(stmt) is None or _exits_early(stmt):
            return set()
        assert isinstance(stmt.target, ast.Name)
        return {stmt.target.id} | by_all(stmt.body)
    if isinstance(stmt, ast.If):
        return by_all(stmt.body) & by_all(stmt.orelse)
    assigned = name_assignment(stmt)
    return set() if assigned is None else {assigned[0]}


def _reads(node: ast.AST) -> set[str]:
    # (A generated target without Store context is no read.)
    assigned = name_assignment(node)
    return {*ReadWrites.from_ast(node if assigned is None else assigned[1]).reads}


def _may_read(stmts: list[ast.stmt]) -> frozenset[str]:
    """The names that ``stmts`` may read before they bind them."""
    return exposed_reads(stmts, reads=_reads, defines=_surely_bound, loops="runs_once")


def _makes_registers(value: ast.expr) -> bool:
    return (
        isinstance(value, ast.Call)
        and call_path_str(value.func) == "cute.make_rmem_tensor"
    )


def _always_bound_to(
    nodes: list[ast.AST], bound: Counter[str], makes: Callable[[ast.expr], bool]
) -> Counter[str]:
    """The names that hold what ``makes`` accepts wherever the kernel binds them, and how
    often it does. ``bound`` counts all bindings in ``nodes``."""
    made = Counter(
        assigned[0]
        for node in nodes
        if (assigned := name_assignment(node)) and makes(assigned[1])
    )
    return Counter(
        {name: count for name, count in made.items() if bound[name] == count}
    )


def _private_arrays(
    nodes: list[ast.AST],
    targets: list[ast.AST],
    lists: Counter[str],
    registers: Counter[str],
    is_number: Callable[[ast.expr], bool],
) -> set[str]:
    """The ``lists`` and the register tensors ``registers`` that have one name only. Behind
        keep = cute.make_rmem_tensor(1, cutlass.Int32)
        alias = keep
    a statement can change ``keep`` without naming it. Known not to give an array another
    name are the statement that makes it, a store to it, an element of it, a slice of a
    list, which is a new list, ``append()``, ``len()``, a store of its values and a
    reduction of them. ``targets`` are what ``nodes`` assign to."""
    made = lists + registers
    stores = {id(target) for target in targets}
    used: Counter[str] = Counter()
    named: Counter[str] = Counter()
    for node in nodes:
        uses: list[ast.expr] = []
        if isinstance(node, ast.Name):
            named[node.id] += 1
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            # (Not one that makes a view of a register tensor)
            if node.value.id in lists or id(node) in stores or is_number(node):
                uses = [node.value]
        elif isinstance(node, ast.Attribute) and node.attr == "append":
            uses = [node.value]
        elif isinstance(node, ast.Call) and (
            call_path_str(node.func) in _READS_VALUES or _is_store_call(node)
        ):
            uses = node.args
        used.update(use.id for use in uses if isinstance(use, ast.Name))
    return {name for name in made if named[name] == made[name] + used[name]}


def _exits_early(loop: ast.For) -> bool:
    return any(isinstance(node, _EARLY_EXITS) for node in ast.walk(loop))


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


def _is_integer(expr: ast.expr, integers: set[str], integer_tensors: set[str]) -> bool:
    """``_integral()``, also for the ``min()`` in the launch of grouped tiles."""
    if isinstance(expr, ast.Call) and call_path_str(expr.func) in ("min", "max"):
        return all(_is_integer(arg, integers, integer_tensors) for arg in expr.args)
    return _integral(expr, integers, integer_tensors)


def _is_number(
    expr: ast.expr, numbers: Collection[str], registers: Collection[str]
) -> bool:
    """Whether ``expr`` is a number, or a vector of them, and no list or tensor, whose
    elements can change. ``numbers`` are the names that hold one, and ``registers`` those
    of register tensors."""
    if isinstance(expr, ast.Constant):
        return isinstance(expr.value, (int, float))
    if isinstance(expr, ast.Name):
        return expr.id in numbers
    if isinstance(expr, ast.Compare):
        return True
    parts: list[ast.expr]
    if isinstance(expr, ast.Subscript):
        container, index = expr.value, expr.slice
        if not (isinstance(container, ast.Name) and container.id in registers):
            return not _holds_elements(container)
        # keep[0, None] and keep[:] are views of a register tensor.
        parts = index.elts if isinstance(index, ast.Tuple) else [index]
    elif isinstance(expr, ast.Call):
        path = call_path_str(expr.func) or ""
        # operator.add(a, b), min(a, b) and math.prod([a]) can give a list.
        if not (path.startswith(("operator.", "math.")) or path in ("min", "max")):
            return (
                path == _SCALAR_POLICY_LOAD
                or path in _SCALAR_SCOPES
                or _is_proven_relocatable_call(
                    expr, allow_load=True, allow_reduction=True
                )
            )
        if expr.keywords:
            return False
        parts = expr.args
    elif isinstance(expr, (ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.IfExp)):
        parts = [
            part for part in ast.iter_child_nodes(expr) if isinstance(part, ast.expr)
        ]
    else:
        return False
    return all(_is_number(part, numbers, registers) for part in parts)


def _holds_elements(container: ast.expr) -> bool:
    """Whether what a subscript of ``container`` gives can change: not a stride, nor
    ``cute.arch.thread_idx()[0]``."""
    if isinstance(container, ast.Attribute):
        return container.attr not in ("shape", "stride")
    if isinstance(container, ast.Call):
        return not (call_path_str(container.func) or "").startswith("cute.arch.")
    return True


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
    # A conversion keeps a zero, as in cutlass.Float32(0). math.exp(0.0) is 1.
    if (
        isinstance(expr, ast.Call)
        and call_path_str(expr.func) in CUTLASS_DTYPE_NAME.values()
        and len(expr.args) == 1
        and not expr.keywords
    ):
        expr = expr.args[0]
    return isinstance(expr, ast.Constant) and expr.value in (0, 0.0, False)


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
    return sum(name == target for st in stmts for name in _written(st))


def _rewrite_mask_for_base(
    pred: ast.expr,
    idx_var: str,
    base_var: str,
    width: int,
    defs: _Definitions,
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
            and defs.is_multiple(rhs, width, constexpr_values)
        ):
            return ast.Compare(
                left=_replace_name(pred.left, idx_var, base_var),
                ops=[ast.Lt()],
                comparators=[deep_clone(rhs)],
            )
    return None


def _reads_lists(node: ast.AST, is_number: Callable[[ast.expr], bool]) -> bool:
    """Whether ``node`` may read each element of a list, as these do: ``a == b``,
    ``min(a, b)``, ``a + b``, ``a * 1``, ``"%s" % a`` and ``math.prod(a)``."""
    parts: list[ast.expr] = []
    lists = 0  # As many of ``parts`` can be lists, and none is read.
    if (binary := _binary(node)) is not None:
        op, *parts = binary
        if isinstance(op, ast.Add):
            lists = 1  # A list and a number have no sum.
        elif isinstance(op, ast.Mod):
            parts = parts[:1]
        elif not isinstance(op, ast.Mult):
            return False
    elif isinstance(node, ast.Compare):
        parts, lists = [node.left, *node.comparators], 1
    elif isinstance(node, ast.Call):
        path = call_path_str(node.func) or ""
        if path.startswith("math."):
            parts = node.args
        elif path in COMPARISON_CALLS or path in ("min", "max"):
            parts, lists = node.args, 1
            if len(parts) < 2 or node.keywords:
                return True
    return sum(not is_number(part) for part in parts) > lists


def _has_no_effect(expr: ast.expr) -> bool:
    return all(
        _is_proven_relocatable_call(node, allow_load=False)
        for node in ast.walk(expr)
        if isinstance(node, ast.Call)
    )


def _is_pure(
    expr: ast.expr,
    arrays: Callable[[], set[str]],
    is_number: Callable[[ast.expr], bool],
) -> bool:
    """Whether ``expr`` keeps its value for as long as its names keep theirs and
    ``arrays`` their elements: it reads no memory."""

    def is_memory(container: ast.expr) -> bool:
        if isinstance(container, ast.Name):
            return container.id not in arrays()
        return _holds_elements(container) and not isinstance(
            container, (ast.Tuple, ast.List)
        )

    for node in ast.walk(expr):
        if not isinstance(node, _PLAIN) or _reads_lists(node, is_number):
            return False
        # ``pointer[0]`` loads, as ``tensor[0]`` does.
        if isinstance(node, ast.Subscript) and is_memory(node.value):
            return False
        if isinstance(node, ast.Call):
            if not _is_proven_relocatable_call(node, allow_load=False):
                return False
            if call_path_str(node.func) == "operator.getitem" and is_memory(
                node.args[0]
            ):
                return False
    return True


def _new_list(stmt: ast.AST) -> str | None:
    """``vals`` for ``vals = []``."""
    assigned = name_assignment(stmt)
    if assigned is None or not isinstance(assigned[1], ast.List) or assigned[1].elts:
        return None
    return assigned[0]


def _appends_to(call: ast.Call, lists: Collection[str]) -> bool:
    return (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "append"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id in lists
    )


def _collect_write_roots(
    stmts: list[ast.stmt],
    tensor_names: set[str],
    arrays: Callable[[], set[str]],
    lists: Collection[str],
    is_number: Callable[[ast.expr], bool],
) -> tuple[set[str], bool]:
    """Return ``(written_tensor_roots, has_unknown_write)`` across ``stmts``.

    An element of ``arrays`` is no memory. An element of another list or register tensor,
    and one of what such an element holds, is an unknown write, and so is what the loops
    append to a list that is none of ``lists``, their own, also as ``kept += [v]``."""
    roots: set[str] = set()
    unknown = False
    for stmt in stmts:
        for node in ast.walk(stmt):
            for target in binding_targets(node):
                stored = target.value if isinstance(target, ast.Subscript) else None
                name = stored.id if isinstance(stored, ast.Name) else None
                if name is not None and name in tensor_names:
                    roots.add(name)
                    continue
                # ``kept += [v]`` changes the list, which can have other names.
                grows = isinstance(node, ast.AugAssign) and not is_number(node.target)
                stores = _store_root(target) is not target and name not in arrays()
                unknown = unknown or grows or stores
            if isinstance(node, ast.Call):
                if _appends_to(node, lists):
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
                path = call_path_str(node.func)
                if node.keywords and path in ("min", "max"):
                    # ``min(a, key=out.iterator.store)`` stores.
                    unknown = True
                elif not _is_proven_relocatable_call(node, allow_load=True):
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
    arrays: Callable[[], set[str]],
    lists: Collection[str],
    is_number: Callable[[ast.expr], bool],
) -> bool:
    """True when every store/side-effect in ``stmts`` sits directly inside
    ``if <mask_var>: ... else: pass`` (or empty else), and ``mask_var`` is not
    mutated before the guard in a way that disagrees."""

    def writes(stmt: ast.stmt) -> bool:
        roots, unknown = _collect_write_roots(
            [stmt], tensor_names, arrays, lists, is_number
        )
        return bool(roots) or unknown

    for stmt in stmts:
        if isinstance(stmt, ast.If):
            if (
                isinstance(stmt.test, ast.Name)
                and stmt.test.id == mask_var
                and all(isinstance(s, ast.Pass) for s in stmt.orelse)
            ):
                continue
            return False
        if isinstance(stmt, ast.For):
            # ``for k in (out.iterator.store(v),)`` stores ahead of its body.
            if writes(ast.For(stmt.target, stmt.iter, [], [])) or (
                not _all_effects_guarded_by(
                    stmt.body, mask_var, tensor_names, arrays, lists, is_number
                )
            ):
                return False
            continue
        if isinstance(stmt, ast.Pass):
            continue
        appends = (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and _appends_to(stmt.value, lists)
        )
        assigns = isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
        if not (appends or assigns) or writes(stmt):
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
    outer_defs: _Definitions,
    reads_after: Callable[[], frozenset[str]],
    *,
    tensors: Mapping[str, torch.Tensor],
    arrays: Callable[[], set[str]],
    is_number: Callable[[ast.expr], bool],
    base_aligned: Callable[[torch.Tensor, int], bool],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]],
    proven_tensor_stride_values: Mapping[tuple[str, int], int],
    constexpr_values: Mapping[str, int],
    packet_policies: Mapping[str, CachePolicy | None],
    max_packet_bytes: int,
    wide_packets: bool,
    new_var: Callable[[str], str],
) -> list[ast.stmt] | None:
    """Attempt to hoist transposed outer-axis vector loads from ``outer_loop``.

    ``reads_after`` gives the names that the kernel may still read behind the loop, as
    the loop leaves them."""
    if outer_loop.orelse or not isinstance(outer_loop.target, ast.Name):
        return None
    if not is_constexpr_range(outer_loop):
        return None
    if not any(isinstance(st, ast.For) for st in outer_loop.body):
        return None
    v_a = loop_extent(outer_loop)
    if v_a is None or v_a < 2:
        return None
    vec_var_a = outer_loop.target.id

    # Locate ``idx_var_a = base_var_a + cutlass.Int32(vec_var_a)`` near the top
    # of outer_loop.body, and find the inner loop nest.
    idx_var_a: str | None = None
    base_var_a: str | None = None
    # Prefix assignments without an effect, other than ``idx_var_a`` itself (leaving
    # ``idx_var_a`` out lets ``_expand_local_names`` expand ``mask_1`` while
    # preserving ``idx_var_a < E`` for ``_rewrite_mask_for_base``).
    outer_prefix_defs: dict[str, ast.expr] = {}
    prefix_targets: set[str] = {vec_var_a}
    prefix_reads: set[str] = set()
    inner_container_idx: int | None = None
    for i, st in enumerate(outer_loop.body):
        bound = set(_written(st))
        # Behind the index, after ``ia = ia + 4``, the loads have other rows than a packet
        # at base_a.
        if not bound.isdisjoint((vec_var_a, idx_var_a)):
            return None
        # A mask is written with a value of the prefix only if that is the one value of
        # its name: bound once, and ahead of what reads it. (Nothing that reads another
        # name moves.)
        for name in bound:
            outer_prefix_defs.pop(name, None)
        if isinstance(st, ast.For):
            inner_container_idx = i
            break
        assigned = name_assignment(st)
        if assigned is None or not _has_no_effect(assigned[1]):
            return None
        target, value = assigned
        reads = names_read(value)
        first = target not in prefix_targets | prefix_reads | reads
        prefix_reads |= reads
        prefix_targets.add(target)
        m = _match_affine_step1(st, vec_var_a)
        if m is not None and idx_var_a is None:
            if not first:
                return None
            idx_var_a, base_var_a = m
        elif first:
            outer_prefix_defs[target] = value

    if idx_var_a is None or base_var_a is None or inner_container_idx is None:
        return None
    # A load behind a ``break`` may never run, and its packet could leave the tensor.
    if _exits_early(outer_loop):
        return None

    # Every name stored inside outer_loop (including loop targets that may lack
    # Store context) cannot be referenced by hoisted setup statements, pointers,
    # predicates, or guards — and base_var_a itself must not be modified inside
    # outer_loop.  What such a name was ahead of the loop says nothing about it here.
    outer_all_stored = set(_written(outer_loop))
    outer_defs = outer_defs.copy()
    outer_defs.forget(outer_all_stored)
    if base_var_a not in outer_defs:
        return None
    if not outer_defs.is_multiple(outer_defs[base_var_a], v_a, constexpr_values):
        return None
    a_local_vars = set(prefix_targets)

    # Peel trivial ``for lane_k in range(1):`` wrappers to locate inner_vloop.
    # Record any hoisted setup assignments (like ``lane_base_2 = ...``) whose
    # RHS depends ONLY on names already defined outside ``outer_loop`` (never
    # on ``prefix_targets`` or any name mutated later inside ``outer_loop``).
    hoisted_b_setup: list[ast.stmt] = []
    hoisted_setup_names: set[str] = set()
    b_setup_defs = outer_defs.copy()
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
                if _new_list(sub) is not None:
                    # Store staging list stays inside vec_lane_A.
                    continue
                sub_const = _replace_name_with_const(sub, lane1_var, 0)
                assigned = name_assignment(sub_const)
                if assigned is not None and _is_pure(assigned[1], arrays, is_number):
                    # Setup stmt moves above outer_loop: it must not read any
                    # name stored inside outer_loop (except previously hoisted
                    # setup names), nor be reassigned later inside outer_loop,
                    # nor give the prefix another value to read.
                    rhs_reads = names_read(assigned[1])
                    forbidden = outer_all_stored - hoisted_setup_names
                    if (
                        rhs_reads & forbidden
                        or assigned[0] in prefix_reads
                        or _count_name_stores(outer_loop.body, assigned[0]) != 1
                    ):
                        return None
                    local_setup.append(sub_const)
                    hoisted_setup_names.add(assigned[0])
                    b_setup_defs.bind(*assigned)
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
    # The loads become reads of packet vec_var_b, and the loop that loads the packets
    # binds this name ahead of the prefix.
    if vec_var_b in prefix_reads or _count_name_stores(inner_vloop.body, vec_var_b):
        return None

    # Collect all written tensor roots in outer_loop (so we never hoist a load
    # of a tensor written or potentially aliased in outer_loop).
    tensor_name_set = set(tensors.keys())
    lists = arrays() & {_new_list(node) for node in ast.walk(outer_loop)}
    written_roots, has_unknown_write = _collect_write_roots(
        outer_loop.body, tensor_name_set, arrays, lists, is_number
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
    b_all_defs = b_setup_defs.copy()
    b_reads = set(prefix_reads)
    unmovable: set[str] = set(prefix_targets) | (
        outer_all_stored - hoisted_setup_names - {vec_var_b}
    )
    idx_var_b: str | None = None
    base_var_b: str | None = None
    candidates: list[_TransposedLoad] = []
    total_hoisted_bytes = 0

    for j, st in enumerate(inner_vloop.body):
        # Stop scanning once a memory write appears inside vec_lane_B (no load
        # after a write may move above the loop).
        wroots, unk = _collect_write_roots(
            [st], tensor_name_set, arrays, lists, is_number
        )
        if wroots or unk:
            break

        # A definition moves ahead of the loops, so nothing may read its name before
        # it: that would be the value from before the loops.
        bound = set(_written(st))
        read_before = not bound.isdisjoint(b_reads)
        assigned = name_assignment(st)
        b_reads |= _reads(st)

        m_b = _match_affine_step1(st, vec_var_b)
        if (
            m_b is not None
            and idx_var_b is None
            and m_b[1] not in unmovable
            and not read_before
            and _count_name_stores(inner_vloop.body, m_b[0]) == 1
        ):
            idx_var_b, base_var_b = m_b
            b_body_pure_stmts.append(st)
            b_body_defs[idx_var_b] = st.value  # type: ignore[attr-defined]
            b_all_defs.bind(idx_var_b, st.value)  # type: ignore[attr-defined]
            unmovable.discard(idx_var_b)
            continue

        if assigned is None:
            # Non-simple assignment / control flow / AugAssign kills any stored
            # names from b_body_defs and marks them unmovable.
            unmovable.update(bound)
            for nm in bound:
                b_body_defs.pop(nm, None)
            b_all_defs.forget(bound)
            continue
        target, rhs = assigned
        matched_load = _match_scalar_load_rhs(rhs)
        if matched_load is None:
            if (
                not (names_read(rhs) & unmovable)
                and not read_before
                and _count_name_stores(inner_vloop.body, target) == 1
                and _is_pure(rhs, arrays, is_number)
            ):
                b_body_pure_stmts.append(st)
                b_body_defs[target] = rhs
                b_all_defs.bind(target, rhs)
                unmovable.discard(target)
            else:
                unmovable.add(target)
                b_body_defs.pop(target, None)
                b_all_defs.forget(bound)
            continue

        # Any load result stays unmovable (it is not available to later loads
        # hoisted in the same phase unless we only hoist independent loads).
        unmovable.add(target)
        b_body_defs.pop(target, None)
        b_all_defs.forget(bound)

        ptr_expr, pred_expr, zero_expr, scalar_policy = matched_load
        # The memory that an offset or a mask reads could change in the loops.
        if not all(
            expr is None or _is_pure(expr, arrays, is_number)
            for expr in (ptr_expr, pred_expr)
        ):
            continue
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
                if b_all_defs.is_multiple(term, v_a, constexpr_values):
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
                    | arrays()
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
                if not _is_pure(expanded, arrays, is_number):
                    continue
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
                    | arrays()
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
                    | arrays()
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
    # 4) No variable written inside ``outer_loop`` is read behind it, in this block or
    #    in one around it.
    uniform_guard_expr: ast.expr | None = None
    uniform_mask_var: str | None = None
    if (
        idx_var_b is not None
        and base_var_b is not None
        and base_var_b in b_setup_defs
        and b_setup_defs.is_multiple(b_setup_defs[base_var_b], v_b, constexpr_values)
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
                set(b_setup_defs)
                | arrays()
                | {"cutlass", "cute"}
                | set(constexpr_values)
            )
            if (
                rewritten is not None
                and _count_name_stores(outer_loop.body, mvar) == 1
                and names_read(rewritten) <= allowed_guard_names
                and not (names_read(rewritten) & unmovable)
                and _all_effects_guarded_by(
                    outer_loop.body, mvar, tensor_name_set, arrays, lists, is_number
                )
                and not (outer_all_stored & reads_after())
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
        new_rhs = parse_expr(extract)
        if not (
            uniform_guard_expr is not None or c.pred is None or c.zero_is_literal_zero
        ):
            assert c.zero_expr is not None
            new_rhs = ast.IfExp(
                test=deep_clone(c.pred), body=new_rhs, orelse=deep_clone(c.zero_expr)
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
    defs: _Definitions,
    reads_after: Callable[[], frozenset[str]],
    *,
    repeats: bool = False,
    tensors: Mapping[str, torch.Tensor],
    arrays: Callable[[], set[str]],
    is_number: Callable[[ast.expr], bool],
    base_aligned: Callable[[torch.Tensor, int], bool],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]],
    proven_tensor_stride_values: Mapping[tuple[str, int], int],
    constexpr_values: Mapping[str, int],
    packet_policies: Mapping[str, CachePolicy | None],
    max_packet_bytes: int,
    wide_packets: bool,
    new_var: Callable[[str], str],
) -> None:
    """Rewrite ``stmts``, one block of the kernel, in place.

    ``defs`` holds at its start. ``reads_after`` gives the names that may be read behind
    it, and it ``repeats`` where a loop runs it more than once."""
    rewrite = partial(
        _rewrite_block,
        tensors=tensors,
        arrays=arrays,
        is_number=is_number,
        base_aligned=base_aligned,
        proven_disjoint_tensor_pairs=proven_disjoint_tensor_pairs,
        proven_tensor_stride_values=proven_tensor_stride_values,
        constexpr_values=constexpr_values,
        packet_policies=packet_policies,
        max_packet_bytes=max_packet_bytes,
        wide_packets=wide_packets,
        new_var=new_var,
    )
    behind = 0

    def reads_behind() -> frozenset[str]:
        """The names that may be read behind the current statement, as it leaves them."""
        again = _may_read(stmts) if repeats else frozenset()
        return again | _may_read(stmts[behind:]) | reads_after()

    while behind < len(stmts):
        stmt = stmts[behind]
        behind += 1
        lane1_var = _is_range_one_loop(stmt)
        repeated = isinstance(stmt, ast.For) and lane1_var is None
        # Kill any names modified by loops, branches, AugAssign, Delete, or compound
        # targets so stale definitions cannot be used for later alignment proofs.
        # (Behind the last statement nothing asks for them. A hoist takes statements out
        # of the loop, so they are read ahead of it.)
        written = set(_written(stmt)) if repeated or behind < len(stmts) else set()
        assigned = name_assignment(stmt)
        if assigned is not None:
            defs.forget(written)
            defs.bind(*assigned)
            continue
        if isinstance(stmt, ast.For):
            rewritten = _try_hoist_outer_vloop(
                stmt,
                defs,
                reads_behind,
                tensors=tensors,
                arrays=arrays,
                is_number=is_number,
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
                stmts[behind - 1 : behind] = rewritten
                behind += len(rewritten) - 1
            else:
                # Otherwise recurse into the loop body (tracking range(1) -> 0).
                child_defs = defs.copy()
                if lane1_var is not None:
                    child_defs.bind(lane1_var, ast.Constant(value=0))
                else:
                    child_defs.forget(written)
                rewrite(stmt.body, child_defs, reads_behind, repeats=repeated)
        elif isinstance(stmt, ast.If):
            rewrite(stmt.body, defs.copy(), reads_behind)
            rewrite(stmt.orelse, defs.copy(), reads_behind)
        defs.forget(written)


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
    integer_names: Collection[str],
    float_names: Collection[str],
    rename_groups: Mapping[str, str],
    new_var: Callable[[str], str],
) -> list[ast.stmt]:
    """Hoist transposed outer-axis vector loads across nested constexpr V-loops.

    ``integer_names`` and ``float_names`` are the kernel's parameters of these kinds."""
    # A load moves only out of a ``range_constexpr`` loop that holds another one. This is
    # asked first, as what follows reads the whole kernel several times.
    if not any(
        is_constexpr_range(inner)
        for block in statement_lists(body)
        for loop in block
        if isinstance(loop, ast.For) and is_constexpr_range(loop)
        for nested in statement_lists(loop.body)
        for inner in nested
    ):
        return body
    nodes = [node for stmt in body for node in ast.walk(stmt)]
    # What these bind and read is not looked for. No generated kernel has a ``:=`` or a
    # loop with an ``else``.
    if any(
        isinstance(node, ast.NamedExpr) or (isinstance(node, ast.For) and node.orelse)
        for node in nodes
    ):
        return body
    body = [*body]
    parameters = {*tensors, *constexpr_values, *integer_names, *float_names}
    # Nothing is known about a parameter behind ``x = y``.
    targets = [target for node in nodes for target in binding_targets(node)]
    bound = Counter(name for target in targets for name in target_names(target))
    tensors = {name: tensor for name, tensor in tensors.items() if name not in bound}
    constexpr_values = {n: v for n, v in constexpr_values.items() if n not in bound}
    integer_tensors = {
        *integer_tensor_names({name: tensor.dtype for name, tensor in tensors.items()})
    }

    @cache
    def integers() -> set[str]:
        return integral_bound_names(
            body,
            integer_names=integer_names,
            noninteger_names=float_names,
            integer_tensors=integer_tensors,
            rename_groups=rename_groups,
            integer_value=_is_integer,
            nodes=nodes,
        )

    # An element of a register tensor is a number, and one of a list can be a list.
    registers = _always_bound_to(nodes, bound, _makes_registers)

    @cache
    def numbers() -> set[str]:
        return integral_bound_names(
            body,
            integer_names=parameters - {*tensors},
            noninteger_names=(),
            integer_tensors={*registers},
            rename_groups=rename_groups,
            integer_value=_is_number,
            nodes=nodes,
        )

    def is_number(expr: ast.expr) -> bool:
        # (To find the names that are numbers everywhere takes longer.)
        return _is_number(expr, (), registers) or _is_number(expr, numbers(), registers)

    @cache
    def arrays() -> set[str]:
        lists = _always_bound_to(
            nodes, bound, lambda value: isinstance(value, ast.List)
        )
        private = _private_arrays(nodes, targets, lists, registers, is_number)
        return private - parameters

    _rewrite_block(
        body,
        _Definitions(None, integers, integer_tensors),
        frozenset,
        tensors=tensors,
        arrays=arrays,
        is_number=is_number,
        base_aligned=base_aligned,
        proven_disjoint_tensor_pairs=proven_disjoint_tensor_pairs,
        proven_tensor_stride_values=proven_tensor_stride_values,
        constexpr_values=constexpr_values,
        packet_policies=packet_policies,
        max_packet_bytes=max_packet_bytes,
        wide_packets=wide_packets,
        new_var=new_var,
    )
    return body
