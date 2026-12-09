"""Vector loads and stores over the consecutive elements of a masked lane loop.

A thread walks the lanes of a block wider than its threads in a lane loop
(``lane_fold.is_lane_loop``), one element per access.  Where consecutive
lanes read or write consecutive elements of a buffer under a mask, Metal
doesn't move them together: a masked load's address (``mask ? offset : 0``,
``msl_ast_walker.select_masked_loads``) hides that the lanes' elements are
consecutive.  Four lanes can move their elements as one ``vec<T, 4>``
access instead.  Unmasked accesses are left as they are: Metal moves an
unmasked run's consecutive elements itself.

:func:`vector_lane_accesses` runs a lane loop ``for L in range(E)``, ``E`` a
multiple of four, as runs of four lanes.  For a load ``n = tl.load(buf +
offset, mask, other)`` and a store ``tl.store(out + offset2, value, mask2)``::

    n_run_aligned = _helion_valigned4(buf, offset(0))
    out_v_aligned = _helion_valigned4(out, offset2(0))
    for L_run in range(0, E, 4):
        n_run = _metal_lane_array("half", 4)
        _helion_vload4(
            n_run,
            buf,
            offset(L_run),
            n_run_aligned,
            mask(L_run),
            mask(L_run + 1),
            mask(L_run + 2),
            mask(L_run + 3),
            other,
        )
        out_v = _metal_lane_array("half", 4)
        for L in range(L_run, L_run + 4):
            n = n_run[L - L_run]
            ...
            _metal_lane_put(out_v, L - L_run, value)
        _helion_vstore4(
            out,
            offset2(L_run),
            out_v_aligned,
            out_v,
            mask2(L_run),
            mask2(L_run + 1),
            mask2(L_run + 2),
            mask2(L_run + 3),
        )

Every qualifying offset steps by exactly one element per lane, which the
pass proves from the offset's expression (``_lane_step``).  So a run's four
elements are always consecutive, and every run is aligned to a vector
exactly when the loop's first element is; that is checked once per thread,
before the runs.  At run time a run moves as one vector access when the
first element is aligned and its four masks hold
(:data:`VECTOR_PREAMBLE`); otherwise each lane accesses its own element,
as before.  The values are the same either way.

What qualifies:

- a masked load ``n = tl.load(buf + offset, mask, other)`` at the top level
  of the loop's body, assigned once there, of a ``half``, ``bfloat`` (moved
  as its bits), ``float``, ``int`` or ``uint`` buffer, whose value has the
  buffer's type: an integer fill, or a ``float`` buffer's fill;
- a masked store ``tl.store(buf + offset, value, mask)`` at the top level
  of the body, of a buffer of floats or of integers up to 32 bits;
- each with an offset and a mask computed from the lane, from names the
  body doesn't assign, and from the body's earlier assignments of such
  values, each assigned once, the offset stepping one element per lane;
- in a body of straight-line assignments, stores and lane-array writes whose
  calls compute per lane (``masked_branch.lane_call``): no control flow,
  nested loop, collective, barrier or atomic.

A run moves its loads ahead of its other lanes and its stores after them.
So every buffer the body stores is stored once in it, isn't loaded in it,
and is proven apart from every other argument (``unshared``); the loop keeps
its lanes otherwise.
"""

from __future__ import annotations

import ast
import copy
from typing import TYPE_CHECKING

from .lane_fold import LANE_PUT
from .lane_fold import is_lane_loop
from .lane_fold import lane_extent
from .lane_fold import load_mask_other
from .lane_fold import names_in
from .lane_fold import pointer_base
from .lane_fold import tl_load
from .lane_fold import tl_store
from .masked_branch import lane_call
from .msl_expr import PURE_CALLS

if TYPE_CHECKING:
    from collections.abc import Collection

#: The lanes one vector access moves: ``vec<T, 4>``, the widest vector of
#: each MSL scalar.
VECTOR_LANES = 4
VECTOR_LOAD = "_helion_vload4"
#: A vector load whose lanes, when they can't move together, each load at a
#: safe index and select the fill after, as ``select_masked_loads`` does for
#: a buffer every thread only reads.
VECTOR_LOAD_SELECTED = "_helion_vload4_selected"
VECTOR_LOADS = frozenset({VECTOR_LOAD, VECTOR_LOAD_SELECTED})
VECTOR_STORE = "_helion_vstore4"
VECTOR_ALIGNED = "_helion_valigned4"
#: A ``bfloat`` pointer as ``ushort`` bits in its own address space: a
#: ``bfloat`` run moves its elements' bits, since Metal can lower scalar
#: ``bfloat`` accesses in vector staging through float, which flushes
#: subnormals and canonicalizes NaN payloads.  (The bfloat-into-``ushort``
#: miscompile that ``lane_fold.widen_bfloat_lane_arrays`` works around needs
#: large per-thread arrays; a run stages 8 bytes.)
VECTOR_BF16_BITS = "_helion_bf16_bits"
#: The element types whose runs load as one vector: those a masked load's
#: fill keeps (``m ? v : 0`` of a narrower integer is an ``int``; of an
#: ``int`` or ``uint`` it keeps the element's type), and ``bfloat``, as its
#: bits (:data:`VECTOR_BF16_BITS`).
_VECTOR_TYPES = frozenset({"half", "bfloat", "float", "int", "uint"})
#: The element types whose runs store as one vector: a store converts its
#: value to the element type, as a run's array does.
_STORE_TYPES = _VECTOR_TYPES | frozenset({"char", "uchar", "short", "ushort"})
#: The lane-array accesses a run's body may make besides per-lane calls
#: (``lane_reduction``'s register stash, ``mpp_matmul``'s staged loads).
_LANE_ARRAY_CALLS = frozenset({LANE_PUT, "_metal_lane_get"})

VECTOR_PREAMBLE = """template <typename P>
inline bool _helion_valigned4(P base, long o) {
    return (((ulong)base + (ulong)o * sizeof(base[0])) & (4 * sizeof(base[0]) - 1)) == 0;
}
// Read a vector in the pointer's own address space: MLX binds a short input
// in constant memory.
template <typename T, typename E>
inline vec<T, 4> _helion_vread4(device const E* p) {
    return *(device const vec<T, 4>*)p;
}
template <typename T, typename E>
inline vec<T, 4> _helion_vread4(constant E* p) {
    return *(constant vec<T, 4>*)p;
}
template <typename T, typename P, typename O>
inline void _helion_vload4(thread T (&v)[4], P base, long o, bool aligned, bool k0,
                           bool k1, bool k2, bool k3, O other) {
    if (aligned && k0 && k1 && k2 && k3) {
        vec<T, 4> w = _helion_vread4<T>(base + o);
        v[0] = w[0];
        v[1] = w[1];
        v[2] = w[2];
        v[3] = w[3];
    } else {
        v[0] = k0 ? T(base[o]) : T(other);
        v[1] = k1 ? T(base[o + 1]) : T(other);
        v[2] = k2 ? T(base[o + 2]) : T(other);
        v[3] = k3 ? T(base[o + 3]) : T(other);
    }
}
template <typename T, typename P, typename O>
inline void _helion_vload4_selected(thread T (&v)[4], P base, long o, bool aligned,
                                    bool k0, bool k1, bool k2, bool k3, O other) {
    if (aligned && k0 && k1 && k2 && k3) {
        vec<T, 4> w = _helion_vread4<T>(base + o);
        v[0] = w[0];
        v[1] = w[1];
        v[2] = w[2];
        v[3] = w[3];
    } else {
        const T e0 = base[k0 ? o : 0];
        const T e1 = base[k1 ? o + 1 : 0];
        const T e2 = base[k2 ? o + 2 : 0];
        const T e3 = base[k3 ? o + 3 : 0];
        v[0] = k0 ? e0 : T(other);
        v[1] = k1 ? e1 : T(other);
        v[2] = k2 ? e2 : T(other);
        v[3] = k3 ? e3 : T(other);
    }
}
template <typename P, typename T>
inline void _helion_vstore4(P base, long o, bool aligned, thread T (&v)[4], bool k0,
                            bool k1, bool k2, bool k3) {
    if (aligned && k0 && k1 && k2 && k3) {
        *(device vec<T, 4>*)(base + o) = vec<T, 4>(v[0], v[1], v[2], v[3]);
    } else {
        if (k0) {
            base[o] = v[0];
        }
        if (k1) {
            base[o + 1] = v[1];
        }
        if (k2) {
            base[o + 2] = v[2];
        }
        if (k3) {
            base[o + 3] = v[3];
        }
    }
}
inline device ushort* _helion_bf16_bits(device bfloat* p) {
    return reinterpret_cast<device ushort*>(p);
}
inline device const ushort* _helion_bf16_bits(device const bfloat* p) {
    return reinterpret_cast<device const ushort*>(p);
}
inline constant ushort* _helion_bf16_bits(constant bfloat* p) {
    return reinterpret_cast<constant ushort*>(p);
}"""


def vector_lane_accesses(
    stmts: list[ast.stmt],
    tensor_types: dict[str, str],
    unshared: frozenset[str],
    read_only: frozenset[str],
    *,
    reserved: Collection[str],
) -> list[ast.stmt]:
    """*stmts* with each lane loop that qualifies run four lanes at a time,
    its consecutive loads and stores one vector access per run (the module
    docstring).  ``tensor_types`` maps each buffer argument to its MSL
    element type; ``unshared`` names those the call proves apart from every
    other argument (a run loads before it stores), and ``read_only`` those
    with an element 0 that the kernel only loads, which no other argument
    may write, whose runs that can't move together load each lane at a safe
    index and select its fill after, as
    ``msl_ast_walker.select_masked_loads`` loads them.  A run's temporaries
    take names that neither ``reserved`` (the parameters and the shader's
    other declarations) nor the body uses."""
    taken = set(reserved) | names_in(stmts)

    def rewrite(body: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for stmt in body:
            if isinstance(stmt, ast.For) and is_lane_loop(stmt):
                loop = _LaneLoop(stmt, tensor_types, unshared, read_only, taken)
                out.extend(loop.runs() or [stmt])
                continue
            if isinstance(stmt, (ast.For, ast.While, ast.If)):
                stmt = copy.copy(stmt)
                stmt.body = rewrite(stmt.body)
                stmt.orelse = rewrite(stmt.orelse)
            out.append(stmt)
        return out

    return rewrite(stmts)


class _LaneLoop:
    """One lane loop's vector accesses (:meth:`runs`)."""

    def __init__(
        self,
        loop: ast.For,
        tensor_types: dict[str, str],
        unshared: frozenset[str],
        read_only: frozenset[str],
        taken: set[str],
    ) -> None:
        assert isinstance(loop.target, ast.Name)
        self.loop = loop
        self.lane = loop.target.id
        self.tensor_types = tensor_types
        self.unshared = unshared
        self.read_only = read_only
        #: The names the shader uses, which a run's temporaries avoid.
        self.taken = taken
        #: The names the body assigns, with how many times.
        self.assigned: dict[str, int] = {}
        for stmt in loop.body:
            for node in ast.walk(stmt):
                targets = (
                    node.targets
                    if isinstance(node, ast.Assign)
                    else [node.target]
                    if isinstance(node, ast.AugAssign)
                    else []
                )
                for target in targets:
                    if isinstance(target, ast.Name):
                        self.assigned[target.id] = self.assigned.get(target.id, 0) + 1

    def _fresh(self, name: str) -> str:
        while name in self.taken:
            name += "_"
        self.taken.add(name)
        return name

    def runs(self) -> list[ast.stmt] | None:
        """The loop as runs of :data:`VECTOR_LANES` lanes, or None where it
        doesn't qualify or has no access to move as a vector."""
        extent = lane_extent(self.loop)
        if (
            extent is None
            or extent < VECTOR_LANES
            or extent % VECTOR_LANES
            or self.loop.orelse
            or not self._straight_line()
            or not self._stores_apart()
        ):
            return None
        run = self._fresh(f"{self.lane}_run")
        # Before the runs: each access's alignment, the same in every run.
        aligned: list[ast.stmt] = []
        before: list[ast.stmt] = []
        body: list[ast.stmt] = []
        after: list[ast.stmt] = []
        # The pure values the body has assigned so far: name -> expression.
        values: dict[str, ast.expr] = {}
        for index, stmt in enumerate(self.loop.body):
            if (
                (load := _vector_load(stmt, self.tensor_types)) is not None
                and self.assigned.get(load[0]) == 1
                and (lanes := self._lanes(load[2], load[3], values, run)) is not None
            ):
                name, buf, _, _, other = load
                element, pointer, bits = self._staging(buf)
                array = self._fresh(f"{name}_run")
                is_aligned = self._fresh(f"{array}_aligned")
                aligned.append(_aligned(is_aligned, buf, lanes[0]))
                before.extend(
                    [
                        _array(array, element),
                        ast.Expr(
                            _call(
                                VECTOR_LOAD_SELECTED
                                if buf in self.read_only
                                else VECTOR_LOAD,
                                [
                                    _name(array),
                                    pointer,
                                    lanes[1],
                                    _name(is_aligned),
                                    *lanes[2:],
                                    _to_bits(other) if bits else other,
                                ],
                            )
                        ),
                    ]
                )
                element = ast.Subscript(_name(array), self._in_run(run), ast.Load())
                body.append(
                    ast.Assign(
                        targets=[ast.Name(name, ast.Store())],
                        value=_call("as_type", [_name("bfloat"), element])
                        if bits
                        else element,
                        lineno=0,
                    )
                )
            elif (store := _vector_store(stmt, self.tensor_types)) is not None and (
                lanes := self._lanes(store[1], store[3], values, run)
            ) is not None:
                buf, _, value, _ = store
                element, pointer, bits = self._staging(buf)
                array = self._fresh(f"{run}_v{index}")
                is_aligned = self._fresh(f"{array}_aligned")
                aligned.append(_aligned(is_aligned, buf, lanes[0]))
                before.append(_array(array, element))
                put = _to_bits(value) if bits else value
                body.append(
                    ast.Expr(_call(LANE_PUT, [_name(array), self._in_run(run), put]))
                )
                after.append(
                    ast.Expr(
                        _call(
                            VECTOR_STORE,
                            [
                                pointer,
                                lanes[1],
                                _name(is_aligned),
                                _name(array),
                                *lanes[2:],
                            ],
                        )
                    )
                )
            else:
                body.append(stmt)
                if (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(target := stmt.targets[0], ast.Name)
                    and self.assigned.get(target.id) == 1
                    and self._pure(stmt.value, values)
                ):
                    values[target.id] = stmt.value
        if not aligned:
            return None
        lanes_loop = ast.For(
            target=ast.Name(self.lane, ast.Store()),
            iter=_call(
                "range",
                [
                    _name(run),
                    ast.BinOp(_name(run), ast.Add(), ast.Constant(VECTOR_LANES)),
                ],
            ),
            body=body,
            orelse=[],
            lineno=0,
        )
        runs = _call(
            "range", [ast.Constant(0), ast.Constant(extent), ast.Constant(VECTOR_LANES)]
        )
        return [
            *aligned,
            ast.For(
                target=ast.Name(run, ast.Store()),
                iter=runs,
                body=[*before, lanes_loop, *after],
                orelse=[],
                lineno=0,
            ),
        ]

    def _in_run(self, run: str) -> ast.expr:
        """The lane's position in its run, ``lane - run``."""
        return ast.BinOp(_name(self.lane), ast.Sub(), _name(run))

    def _straight_line(self) -> bool:
        """Whether the body is assignments, stores and lane-array writes
        whose calls compute per lane."""
        for stmt in self.loop.body:
            if isinstance(stmt, ast.Assign):
                if not all(isinstance(t, ast.Name) for t in stmt.targets):
                    return False
            elif isinstance(stmt, ast.AugAssign):
                if not isinstance(stmt.target, ast.Name):
                    return False
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                call = stmt.value
                if tl_store(call) is None and not (
                    isinstance(call.func, ast.Name) and call.func.id == LANE_PUT
                ):
                    return False
            else:
                return False
            for node in ast.walk(stmt):
                if (
                    isinstance(node, ast.Call)
                    and not lane_call(node)
                    and not (
                        isinstance(node.func, ast.Name)
                        and node.func.id in _LANE_ARRAY_CALLS
                    )
                ):
                    return False
        return True

    def _staging(self, buf: str) -> tuple[str, ast.expr, bool]:
        """A run's element type for *buf*, the pointer it accesses *buf*
        through, and whether it moves bits: a ``bfloat`` buffer's runs stage
        ``ushort`` bits through :data:`VECTOR_BF16_BITS`."""
        if self.tensor_types[buf] == "bfloat":
            return "ushort", _bits_of(buf), True
        return self.tensor_types[buf], _name(buf), False

    def _stores_apart(self) -> bool:
        """Whether each buffer the body stores is stored once, isn't loaded,
        and is apart from every other argument (``unshared``)."""
        stored: list[str] = []
        loaded: set[str] = set()
        for stmt in self.loop.body:
            for node in ast.walk(stmt):
                if (store := tl_store(node)) is not None:
                    base = pointer_base(store.args[0])
                    if base is None:
                        return False
                    stored.append(base)
                elif (load := tl_load(node)) is not None:
                    base = pointer_base(load.args[0])
                    if base is None:
                        return False
                    loaded.add(base)
        return (
            len(stored) == len(set(stored))
            and not set(stored) & loaded
            and set(stored) <= self.unshared
        )

    def _pure(self, expr: ast.expr, values: dict[str, ast.expr]) -> bool:
        """Whether *expr* is computed from the lane, from names the body
        doesn't assign and from the pure values it assigned so far, with
        register arithmetic and casts only."""
        for node in ast.walk(expr):
            if isinstance(node, ast.Name):
                if (
                    node.id != self.lane
                    and node.id in self.assigned
                    and node.id not in values
                ):
                    return False
            elif isinstance(node, ast.Call):
                if not (isinstance(node.func, ast.Name) and node.func.id in PURE_CALLS):
                    return False
            elif isinstance(node, ast.Subscript):
                if not (
                    isinstance(node.value, ast.Name)
                    and node.value.id not in self.assigned
                    and isinstance(node.slice, ast.Constant)
                ):
                    return False
            elif not isinstance(
                node,
                (
                    ast.Constant,
                    ast.BinOp,
                    ast.UnaryOp,
                    ast.BoolOp,
                    ast.Compare,
                    ast.IfExp,
                    ast.operator,
                    ast.unaryop,
                    ast.boolop,
                    ast.cmpop,
                    ast.expr_context,
                ),
            ):
                return False
        return True

    def _lanes(
        self,
        offset: ast.expr,
        mask: ast.expr,
        values: dict[str, ast.expr],
        run: str,
    ) -> list[ast.expr] | None:
        """The offset at the loop's first lane, the offset at the run's first
        lane ``run``, then the masks of the run's four lanes; or None when the
        offset or the mask isn't pure (:meth:`_pure`) or the offset doesn't
        step by one element per lane, so that a run's elements are never
        consecutive.  With that step, the run's first element is aligned
        to a vector exactly when the loop's first is."""
        if not self._pure(offset, values) or not self._pure(mask, values):
            return None
        lane = ast.Name(self.lane, ast.Load())
        if _lane_step(_inline(offset, values, self.lane, lane), self.lane) != 1:
            return None
        masks = [
            _inline(
                mask,
                values,
                self.lane,
                ast.BinOp(_name(run), ast.Add(), ast.Constant(r)),
            )
            for r in range(VECTOR_LANES)
        ]
        return [
            _inline(offset, values, self.lane, ast.Constant(0)),
            _inline(offset, values, self.lane, _name(run)),
            *masks,
        ]


def _vector_load(
    stmt: ast.stmt, tensor_types: dict[str, str]
) -> tuple[str, str, ast.expr, ast.expr, ast.expr] | None:
    """``(name, buffer, offset, mask, fill)`` of a statement
    ``name = tl.load(buffer + offset, mask, fill)``, masked, whose value has
    the buffer's element type, a vector type's."""
    if not (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(target := stmt.targets[0], ast.Name)
    ):
        return None
    load = tl_load(stmt.value)
    if load is None or any(k.arg != "other" for k in load.keywords):
        return None
    ptr = load.args[0]
    if not (
        isinstance(ptr, ast.BinOp)
        and isinstance(ptr.op, ast.Add)
        and isinstance(ptr.left, ast.Name)
        and ptr.left.id in tensor_types
    ):
        return None
    buf = ptr.left.id
    dtype = tensor_types[buf]
    if dtype not in _VECTOR_TYPES:
        return None
    masked = load_mask_other(load)
    if masked is None or _always(masked[0]):
        # Metal moves an unmasked run's consecutive elements itself.
        return None
    mask, other = masked
    # A masked load without a fill is the per-lane walker's to refuse.
    if not isinstance(other, ast.Constant) or not (
        type(other.value) is int or dtype == "float" and type(other.value) is float
    ):
        return None
    return target.id, buf, ptr.right, mask, other


def _vector_store(
    stmt: ast.stmt, tensor_types: dict[str, str]
) -> tuple[str, ast.expr, ast.expr, ast.expr] | None:
    """``(buffer, offset, value, mask)`` of a statement
    ``tl.store(buffer + offset, value, mask)``, masked, of a
    :data:`_STORE_TYPES` buffer."""
    if not isinstance(stmt, ast.Expr) or (store := tl_store(stmt.value)) is None:
        return None
    if len(store.args) < 2 or store.keywords:
        return None
    ptr = store.args[0]
    if not (
        isinstance(ptr, ast.BinOp)
        and isinstance(ptr.op, ast.Add)
        and isinstance(ptr.left, ast.Name)
        and ptr.left.id in tensor_types
        and tensor_types[ptr.left.id] in _STORE_TYPES
    ):
        return None
    if len(store.args) < 3 or _always(mask := store.args[2]):
        # Metal moves an unmasked run's consecutive elements itself.
        return None
    return ptr.left.id, ptr.right, store.args[1], mask


def _always(mask: ast.expr) -> bool:
    """Whether *mask* is no mask: ``None`` or ``True``."""
    return isinstance(mask, ast.Constant) and mask.value in (None, True)


def _lane_step(expr: ast.expr, lane: str) -> int | None:
    """How much *expr* grows from one lane to the next, where it is affine in
    the lane with an integer step: sums and differences of terms, each free of
    the lane or a product of the lane's affine terms with an integer
    constant.  None otherwise."""

    def free(node: ast.expr) -> bool:
        return not any(isinstance(n, ast.Name) and n.id == lane for n in ast.walk(node))

    def step(node: ast.expr) -> int | None:
        if free(node):
            return 0
        if isinstance(node, ast.Name):
            return 1
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            left, right = step(node.left), step(node.right)
            if left is None or right is None:
                return None
            return left + right if isinstance(node.op, ast.Add) else left - right
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for factor, other in ((node.left, node.right), (node.right, node.left)):
                if isinstance(factor, ast.Constant) and type(factor.value) is int:
                    inner = step(other)
                    return None if inner is None else inner * factor.value
        return None

    return step(expr)


def _inline(
    expr: ast.expr, values: dict[str, ast.expr], lane: str, at: ast.expr
) -> ast.expr:
    """*expr* with the body's pure values substituted, recursively, and the
    lane replaced by *at*."""

    class Inline(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.expr:
            if node.id == lane:
                return copy.deepcopy(at)
            if node.id in values:
                return self.visit(copy.deepcopy(values[node.id]))
            return node

    return Inline().visit(copy.deepcopy(expr))


def _aligned(name: str, buf: str, offset: ast.expr) -> ast.stmt:
    """``name = _helion_valigned4(buf, offset)``: whether ``buf + offset``
    is aligned to a vector of four elements."""
    return ast.Assign(
        targets=[ast.Name(name, ast.Store())],
        value=_call(VECTOR_ALIGNED, [_name(buf), offset]),
        lineno=0,
    )


def _array(name: str, dtype: str) -> ast.stmt:
    """``name = _metal_lane_array(dtype, VECTOR_LANES)``."""
    return ast.Assign(
        targets=[ast.Name(name, ast.Store())],
        value=_call(
            "_metal_lane_array", [ast.Constant(dtype), ast.Constant(VECTOR_LANES)]
        ),
        lineno=0,
    )


def run_buffer(arg: ast.expr) -> ast.expr:
    """The buffer a run's vector access names: *arg*, or the ``bfloat``
    buffer it reaches as bits (``_helion_bf16_bits(buf)``)."""
    if (
        isinstance(arg, ast.Call)
        and isinstance(arg.func, ast.Name)
        and arg.func.id == VECTOR_BF16_BITS
        and len(arg.args) == 1
    ):
        return arg.args[0]
    return arg


def _bits_of(buf: str) -> ast.expr:
    """``_helion_bf16_bits(buf)``: the ``bfloat`` buffer as ``ushort`` bits."""
    return _call(VECTOR_BF16_BITS, [_name(buf)])


def _to_bits(value: ast.expr) -> ast.expr:
    """The bits of *value* converted to ``bfloat`` as a store converts it."""
    return _call(
        "as_type", [_name("ushort"), _call("static_cast", [_name("bfloat"), value])]
    )


def _call(name: str, args: list[ast.expr]) -> ast.Call:
    return ast.Call(func=_name(name), args=args, keywords=[])


def _name(name: str) -> ast.Name:
    return ast.Name(name, ast.Load())
