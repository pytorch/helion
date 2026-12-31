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

Straight-line runs (:func:`vector_straight_runs`): a thread's steps of an
unrolled loop (``hl.static_range``) are statements, not lanes, and Metal
moves a masked step's element alone, as it does a masked lane loop's.  Four
masked loads ``n_i = tl.load(buf + (base + c + i), mask_i, other)`` of one
block, or four masked stores ``tl.store(buf + (base + c + i), value_i,
mask_i)``, are a run, and move as one vector access where ``base + c`` is a
multiple of four elements for every value of its names (``_residue``), so
that the vector is aligned wherever the buffer is.  A run-time test and
fallback around each run cost what the vector saves, measured on a
quantize of 6656- and 19968-wide rows.  So the top-level statement that
holds a block's runs is versioned on one test of its buffers' alignment
instead, uniform over the threads::

    if (_helion_valigned4(buf, 0) && _helion_valigned4(out, 0)) {
        ...
        n_run = _helion_vrun4_at(buf, base + c, mask, other)
        ...
        n_0 = n_run[0]
        ...
        out_v0 = value_0
        ...
        out_v3 = value_3
        _helion_vstore_run4(out, base2 + c2, mask, ..., mask, out_v0, ..., out_v3)
    } else {
        ... the statement as it was
    }

The vectors are registers of the buffer's element type, not per-thread
arrays.  A run of a buffer every thread only reads, with a vector at
element 0 and one mask, reads its vector where its mask holds and at
element 0 elsewhere, as ``select_masked_loads`` reads a step's element;
another run's vector access is under its masks, its elements' own accesses
where one fails.  A
load run's vector load goes as early in its block as the statements before
it let it, so that the block's loads are in flight together rather than each
behind the stores before it, which Metal doesn't move a device load across;
each load then reads its element where it was.  A store run takes each value
where it was, and its vector store goes after its base's last store, side
by side with that base's other runs (past the statements after them, the
quantize measured slower).  So the statements a run moves across may only
compute per lane (no collective, barrier, atomic or control flow), keep the
values of the run's offset, masks and fill and store none of the buffers
they read, and store a loaded buffer only if it shares neither storage nor,
as far as the call can tell, memory with another argument; a stored buffer
must share neither, and be accessed there by no other than its base's
stores of other elements.  The element types are a lane loop's and ``bfloat``, whose masked
load keeps its type too (``m ? v : 0`` is a ``bfloat``).

Both passes read the integer arguments the shader bakes in (``constants``:
``metal_jit``'s ``constexpr int`` declarations, among them a dynamic-shape
kernel's strides, which its launch plan keys on) as the values they are.
A step ``x4_stride_3`` is then the step 1 it is, and a base of multiples of
``x4_stride_1`` the multiple of four it is: such a kernel's runs are the
ones its static-shape twin moves.  The accesses keep their names: only the
analysis reads the values.  An export computes some of those arguments
from its inputs' shapes at each call (``runtime_sizes``), so each pass
records in ``reads`` the names its moved accesses rest on: a step's value
itself (modulus 0), an aligned base's modulo :data:`VECTOR_LANES`, which
the export's guards keep.
"""

from __future__ import annotations

import ast
import copy
import math
from types import MappingProxyType
from typing import TYPE_CHECKING
from typing import cast

from ..ast_extension import clone_ast
from .lane_fold import LANE_PUT
from .lane_fold import is_lane_loop
from .lane_fold import lane_extent
from .lane_fold import load_mask_other
from .lane_fold import names_in
from .lane_fold import pointer_base
from .lane_fold import subscript_read
from .lane_fold import tl_load
from .lane_fold import tl_store
from .loop_counter import NARROW_RANGE
from .masked_branch import lane_call
from .msl_expr import PURE_CALLS

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Mapping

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

#: No baked integer arguments: the passes' and helpers' default.
_NO_CONSTANTS: Mapping[str, int] = MappingProxyType({})
#: The element types whose runs load as one vector: those a masked load's
#: fill keeps (``m ? v : 0`` of a narrower integer is an ``int``; of an
#: ``int`` or ``uint`` it keeps the element's type), and ``bfloat``, as its
#: bits (:data:`VECTOR_BF16_BITS`).
_VECTOR_TYPES = frozenset({"half", "bfloat", "float", "int", "uint"})
#: The element types whose runs store as one vector: a store converts its
#: value to the element type, as a run's array does.
_STORE_TYPES = _VECTOR_TYPES | frozenset({"char", "uchar", "short", "ushort"})
#: The element types whose straight-line runs load as one vector: a lane
#: loop's, and ``bfloat``, whose masked load keeps its type too
#: (:func:`vector_straight_runs`).
_RUN_LOAD_TYPES = _VECTOR_TYPES | frozenset({"bfloat"})
#: The element types whose straight-line runs store as one vector.
_RUN_STORE_TYPES = _STORE_TYPES | frozenset({"bfloat"})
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

#: A straight-line run's vector load (:func:`vector_straight_runs`), its
#: buffer the first argument: the run's elements as a vector, each where its
#: mask holds and the fill elsewhere.
RUN_LOAD = "_helion_vrun4"
#: :data:`RUN_LOAD` of a buffer every thread only reads, with a vector at
#: element 0, under one mask: one read at the run's offset where the mask
#: holds and at 0 elsewhere, then the fill selected.
RUN_LOAD_AT = "_helion_vrun4_at"
RUN_LOADS = frozenset({RUN_LOAD, RUN_LOAD_AT})
#: A straight-line run's vector store, its buffer the first argument.
RUN_STORE = "_helion_vstore_run4"
#: The straight-line runs' helpers, whose offsets are aligned to a vector
#: (the version's test): vectors in the buffer's own element type, held in
#: registers, never a per-thread array (which Metal miscompiles for bfloat,
#: ``lane_fold.widen_bfloat_lane_arrays``).
RUN_PREAMBLE = """template <typename E, typename O>
inline vec<E, 4> _helion_vrun4_at(device const E* base, long o, bool k, O other) {
    vec<E, 4> w = *(device const vec<E, 4>*)(base + (k ? o : 0));
    return vec<E, 4>(k ? w[0] : E(other), k ? w[1] : E(other), k ? w[2] : E(other),
                     k ? w[3] : E(other));
}
template <typename E, typename O>
inline vec<E, 4> _helion_vrun4_at(constant E* base, long o, bool k, O other) {
    vec<E, 4> w = *(constant vec<E, 4>*)(base + (k ? o : 0));
    return vec<E, 4>(k ? w[0] : E(other), k ? w[1] : E(other), k ? w[2] : E(other),
                     k ? w[3] : E(other));
}
template <typename E, typename O>
inline vec<E, 4> _helion_vrun4(device const E* base, long o, bool k0, bool k1, bool k2,
                               bool k3, O other) {
    if (k0 && k1 && k2 && k3) {
        return *(device const vec<E, 4>*)(base + o);
    }
    return vec<E, 4>(k0 ? base[o] : E(other), k1 ? base[o + 1] : E(other),
                     k2 ? base[o + 2] : E(other), k3 ? base[o + 3] : E(other));
}
template <typename E, typename O>
inline vec<E, 4> _helion_vrun4(constant E* base, long o, bool k0, bool k1, bool k2,
                               bool k3, O other) {
    if (k0 && k1 && k2 && k3) {
        return *(constant vec<E, 4>*)(base + o);
    }
    return vec<E, 4>(k0 ? base[o] : E(other), k1 ? base[o + 1] : E(other),
                     k2 ? base[o + 2] : E(other), k3 ? base[o + 3] : E(other));
}
template <typename E, typename V0, typename V1, typename V2, typename V3>
inline void _helion_vstore_run4(device E* base, long o, bool k0, bool k1, bool k2,
                                bool k3, V0 v0, V1 v1, V2 v2, V3 v3) {
    if (k0 && k1 && k2 && k3) {
        *(device vec<E, 4>*)(base + o) = vec<E, 4>(E(v0), E(v1), E(v2), E(v3));
    } else {
        if (k0) {
            base[o] = v0;
        }
        if (k1) {
            base[o + 1] = v1;
        }
        if (k2) {
            base[o + 2] = v2;
        }
        if (k3) {
            base[o + 3] = v3;
        }
    }
}"""


def vector_lane_accesses(
    stmts: list[ast.stmt],
    tensor_types: dict[str, str],
    unshared: frozenset[str],
    read_only: frozenset[str],
    *,
    reserved: Collection[str],
    constants: Mapping[str, int] = _NO_CONSTANTS,
    reads: dict[str, int] | None = None,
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
    other declarations) nor the body uses.  ``constants`` are the integer
    arguments the shader bakes in, and ``reads`` collects those the moved
    loops' steps read (the module docstring)."""
    taken = set(reserved) | names_in(stmts)
    known: dict[str, ast.expr] = {n: ast.Constant(v) for n, v in constants.items()}

    def rewrite(body: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for stmt in body:
            if isinstance(stmt, ast.For) and is_lane_loop(stmt):
                loop = _LaneLoop(stmt, tensor_types, unshared, read_only, taken, known)
                moved = loop.runs()
                if moved is not None and reads is not None:
                    _record(reads, loop.stepped, 0)
                out.extend(moved or [stmt])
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
        known: dict[str, ast.expr],
    ) -> None:
        assert isinstance(loop.target, ast.Name)
        self.loop = loop
        #: The baked integer arguments, as constants: a step reads them.
        self.known = known
        #: Those the steps of the loop's moved accesses read.
        self.stepped: set[str] = set()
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
        if extent < 2**31:
            # Each complete run ends at most at extent.
            assert isinstance(lanes_loop.iter, ast.Call)
            lanes_loop.iter.keywords.append(
                ast.keyword(NARROW_RANGE, ast.Constant(True))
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
        stepped = _inline(offset, {**self.known, **values}, self.lane, lane)
        if _lane_step(stepped, self.lane) != 1:
            return None
        inlined = _inline(offset, values, self.lane, lane)
        self.stepped |= _lane_step_names(inlined, self.lane) & self.known.keys()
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


def vector_straight_runs(
    stmts: list[ast.stmt],
    tensor_types: dict[str, str],
    unshared: frozenset[str],
    read_only: frozenset[str],
    wide: frozenset[str],
    *,
    reserved: Collection[str],
    constants: Mapping[str, int] = _NO_CONSTANTS,
    reads: dict[str, int] | None = None,
) -> list[ast.stmt]:
    """*stmts* with each top-level statement that holds straight-line runs
    versioned on its buffers' alignment (:func:`is_alignment_version`):
    where every one of them is aligned to a vector, a copy that moves each
    run as one vector access, and the statement as it was otherwise (the
    module docstring).  The kernel's whole body is versioned when its top
    level holds a run.  ``unshared`` names the buffers that share neither a
    storage nor, as far as the call can tell, memory with another argument
    (``metal_jit``), across whose accesses a run may move; ``wide`` the
    buffers with at least a vector's elements from their first; the others
    are :func:`vector_lane_accesses`'s arguments, ``constants`` and
    ``reads`` among them."""
    taken = set(reserved) | names_in(stmts)
    assigned = _assignment_counts(stmts)

    def vectorized(
        body: list[ast.stmt],
    ) -> tuple[list[ast.stmt], set[str], list[set[str]] | None]:
        """*body* with its runs and its compound statements' runs moved, the
        buffers of all of them, and those of each statement's own, or None
        where the block itself holds a run (its statements then move)."""
        out: list[ast.stmt] = []
        each: list[set[str]] = []
        for stmt in body:
            inner: set[str] = set()
            if isinstance(stmt, (ast.For, ast.While, ast.If)):
                stmt = copy.copy(stmt)
                stmt.body, in_body, _ = vectorized(stmt.body)
                stmt.orelse, in_else, _ = vectorized(stmt.orelse)
                inner = in_body | in_else
            out.append(stmt)
            each.append(inner)
        block = _Block(
            out, tensor_types, unshared, read_only & wide, assigned, taken, constants
        )
        out = block.runs()
        if reads is not None:
            for name, modulus in block.reads.items():
                _record(reads, {name}, modulus)
        buffers = set().union(*each, block.buffers)
        return out, buffers, None if block.buffers else each

    def versioned(
        body: list[ast.stmt], buffers: set[str], original: list[ast.stmt]
    ) -> ast.stmt:
        tests: list[ast.expr] = [
            _call(VECTOR_ALIGNED, [_name(buf), ast.Constant(0)])
            for buf in sorted(buffers)
        ]
        test = tests[0] if len(tests) == 1 else ast.BoolOp(ast.And(), tests)
        # The copy shares the statements it left as they were: each version
        # takes its own, which later passes rewrite in place.
        return ast.If(
            test=test,
            body=cast("list[ast.stmt]", clone_ast(body)),
            orelse=original,
            lineno=0,
        )

    body, buffers, each = vectorized(stmts)
    if each is None:
        return [versioned(body, buffers, stmts)]
    return [
        versioned([new], inner, [stmt]) if inner else stmt
        for stmt, new, inner in zip(stmts, body, each, strict=True)
    ]


def is_alignment_version(stmt: ast.stmt) -> bool:
    """Whether *stmt* is :func:`vector_straight_runs`'s version of a
    statement: an ``if`` on buffers' alignment at element 0, its body the
    vector copy and its ``else`` the statement as it was."""
    if not isinstance(stmt, ast.If):
        return False
    tests = (
        stmt.test.values
        if isinstance(stmt.test, ast.BoolOp) and isinstance(stmt.test.op, ast.And)
        else [stmt.test]
    )
    return all(
        isinstance(t, ast.Call)
        and isinstance(t.func, ast.Name)
        and t.func.id == VECTOR_ALIGNED
        and len(t.args) == 2
        and isinstance(t.args[1], ast.Constant)
        and t.args[1].value == 0
        for t in tests
    )


def _assignment_counts(stmts: list[ast.stmt]) -> dict[str, int]:
    """How many times *stmts* assign each name, loop targets included."""
    counts: dict[str, int] = {}
    for stmt in stmts:
        for node in ast.walk(stmt):
            targets = (
                node.targets
                if isinstance(node, ast.Assign)
                else [node.target]
                if isinstance(node, (ast.AugAssign, ast.For))
                else []
            )
            for target in targets:
                if isinstance(target, ast.Name):
                    counts[target.id] = counts.get(target.id, 0) + 1
    return counts


class _Access:
    """One masked load or store of a straight-line run's element: its
    statement's position in the block, the element's offset from the run's
    base, the loaded name or the stored value, and its mask."""

    def __init__(
        self,
        at: int,
        step: int,
        name_or_value: ast.expr | str,
        mask: ast.expr,
        step_names: frozenset[str],
    ) -> None:
        self.at, self.step, self.item, self.mask = at, step, name_or_value, mask
        #: The names ``step`` reads the values of (:func:`_split_step`).
        self.step_names = step_names


class _Block:
    """One block's straight-line runs (:meth:`runs`)."""

    def __init__(
        self,
        body: list[ast.stmt],
        tensor_types: dict[str, str],
        unshared: frozenset[str],
        read_only: frozenset[str],
        assigned: dict[str, int],
        taken: set[str],
        constants: Mapping[str, int],
    ) -> None:
        self.body = body
        self.tensor_types = tensor_types
        self.unshared = unshared
        self.read_only = read_only
        self.assigned = assigned
        self.taken = taken
        #: The baked integer arguments: the steps and residues read them.
        self.constants = constants
        #: Those the moved runs rest on, with the modulus each must keep
        #: (the module docstring).
        self.reads: dict[str, int] = {}
        #: The buffers of the runs :meth:`runs` moves as vectors.
        self.buffers: set[str] = set()

    def _fresh(self, name: str) -> str:
        while name in self.taken:
            name += "_"
        self.taken.add(name)
        return name

    def runs(self) -> list[ast.stmt]:
        """The block with each run that qualifies moved as one vector access,
        the others as they were."""
        # (kind, buffer, base, fill) -> the accesses, in the block's order
        found: dict[tuple[str, str, str, str], list[_Access]] = {}
        parts: dict[tuple[str, str, str, str], tuple[ast.expr, ast.expr | None]] = {}
        for at, stmt in enumerate(self.body):
            if (
                load := _vector_load(stmt, self.tensor_types, _RUN_LOAD_TYPES)
            ) is not None:
                name, buf, offset, mask, other = load
                if self.assigned.get(name) != 1:
                    continue
                base, step, names = _split_step(offset, self.constants)
                key = ("load", buf, ast.dump(base), ast.dump(other))
                found.setdefault(key, []).append(_Access(at, step, name, mask, names))
                parts[key] = (base, other)
            elif (
                store := _vector_store(stmt, self.tensor_types, _RUN_STORE_TYPES)
            ) is not None:
                buf, offset, value, mask = store
                base, step, names = _split_step(offset, self.constants)
                key = ("store", buf, ast.dump(base), "")
                found.setdefault(key, []).append(_Access(at, step, value, mask, names))
                parts[key] = (base, None)
        before: dict[int, list[ast.stmt]] = {}
        after: dict[int, list[ast.stmt]] = {}
        replace: dict[int, list[ast.stmt]] = {}
        for key, accesses in found.items():
            kind, buf = key[0], key[1]
            base, other = parts[key]
            residue = _residue(base, self.constants)
            if residue is None:
                continue
            by_step = {a.step: a for a in accesses}
            if len(by_step) != len(accesses):
                continue  # one element accessed twice
            used: set[int] = set()
            for first in sorted(by_step):
                run = [
                    a
                    for r in range(VECTOR_LANES)
                    if (a := by_step.get(first + r)) is not None and a.step not in used
                ]
                # The run's vector is aligned wherever its buffer is.
                if len(run) < VECTOR_LANES or not _aligned_at(residue, first):
                    continue
                # The same base's other elements: stores that never overlap
                # the run's, which its vector store may move past, up to the
                # last of them.
                apart = {
                    a.at for a in accesses if not first <= a.step < first + VECTOR_LANES
                }
                span = self._span(
                    kind, buf, base, other, run, apart, max(a.at for a in accesses)
                )
                if span is None:
                    continue
                used.update(a.step for a in run)
                self.buffers.add(buf)
                # Every step of the base's accesses, not just the run's: a
                # store run moves past the base's other stores, apart from
                # its own elements only while their steps keep their values,
                # and the check that no element repeats reads them all.
                stepped = frozenset().union(*(a.step_names for a in accesses))
                _record(self.reads, stepped & self.constants.keys(), 0)
                _record(self.reads, _names(base) & self.constants.keys(), VECTOR_LANES)
                self._emit(kind, buf, base, other, run, span, before, after, replace)
        if not replace:
            return self.body
        out: list[ast.stmt] = []
        for at, stmt in enumerate(self.body):
            out.extend(before.get(at, []))
            out.extend(replace.get(at, [stmt]))
            out.extend(after.get(at, []))
        return out

    def _fixed(
        self, base: ast.expr, other: ast.expr | None, run: list[_Access]
    ) -> tuple[set[str], set[str]]:
        """The names *run*'s offset, masks and fill read, and the buffers
        they read: a scalar tensor's ``idx[0]`` (``lane_fold.subscript_read``)
        and a load's."""
        exprs = [base, *(a.mask for a in run), *([] if other is None else [other])]
        nodes = [n for e in exprs for n in ast.walk(e)]
        names = {n.id for n in nodes if isinstance(n, ast.Name)}
        buffers = {b for n in nodes if (b := subscript_read(n)) is not None} | {
            b
            for n in nodes
            if (load := tl_load(n)) is not None
            and (b := pointer_base(load.args[0])) is not None
        }
        return names, buffers

    def _keeps(
        self,
        kind: str,
        buf: str,
        fixed: tuple[set[str], set[str]],
        at: int,
        own: set[int],
    ) -> bool:
        """Whether statement *at* lets a run of *kind* over *buf* move across
        it: it computes per lane, assigns none of the names the run's
        offset, masks and fill read and stores none of the buffers they
        read (nothing at all where one of those may share memory), stores
        no loaded buffer that could share its storage, and touches a stored
        buffer only by a store of *own*: the run's, or another of the run's
        base that never overlaps them."""
        names, buffers = fixed
        stmt = self.body[at]
        if not _per_lane(stmt) or names & set(_assignment_counts([stmt])):
            return False
        for node in ast.walk(stmt):
            if (store := tl_store(node)) is not None:
                target = pointer_base(store.args[0])
                if target in buffers or not buffers <= self.unshared:
                    return False
                if kind == "load" and (target == buf or buf not in self.unshared):
                    return False
                if kind == "store" and target == buf and at not in own:
                    return False
            elif (load := tl_load(node)) is not None:
                if kind == "store" and pointer_base(load.args[0]) == buf:
                    return False
            elif kind == "store" and subscript_read(node) == buf:
                return False
        return True

    def _span(
        self,
        kind: str,
        buf: str,
        base: ast.expr,
        other: ast.expr | None,
        run: list[_Access],
        apart: set[int],
        last: int,
    ) -> tuple[int, int] | None:
        """Where *run*'s vector access goes: ``(start, end)``, the statement
        a load run's vector load precedes and the one a store run's vector
        store follows; or None where the run can't move as one.  Every
        statement between the run's first and last access must keep it
        (:meth:`_keeps`), and a stored buffer share storage with no other
        argument.  A load run starts as early as the statements before it
        keep it, and a store run ends at its base's last store (*last*) if the
        statements up to it keep it: the block's vector loads are then in
        flight together and its stores of a base side by side, rather than
        each load behind the stores before it, which Metal doesn't move a
        device load across.  A store moved further, past the statements that
        follow its base's last one, measured slower."""
        lo, hi = min(a.at for a in run), max(a.at for a in run)
        if kind == "store" and buf not in self.unshared:
            return None
        fixed = self._fixed(base, other, run)
        own = {a.at for a in run} | (apart if kind == "store" else set())
        if not all(self._keeps(kind, buf, fixed, at, own) for at in range(lo, hi + 1)):
            return None
        if kind == "store":
            end = hi
            while end < last and self._keeps(kind, buf, fixed, end + 1, own):
                end += 1
            return lo, end if end == last else hi
        while lo > 0 and self._keeps(kind, buf, fixed, lo - 1, own):
            lo -= 1
        return lo, hi

    def _emit(
        self,
        kind: str,
        buf: str,
        base: ast.expr,
        other: ast.expr | None,
        run: list[_Access],
        span: tuple[int, int],
        before: dict[int, list[ast.stmt]],
        after: dict[int, list[ast.stmt]],
        replace: dict[int, list[ast.stmt]],
    ) -> None:
        """The statements that move *run* as one access over *span*
        (:meth:`_span`, the module docstring), added to *before*, *after* and
        *replace* by position.  The vector is aligned (the version's test),
        so each access is a vector where its masks hold."""
        lo, hi = span
        offset = (
            base
            if run[0].step == 0
            else ast.BinOp(_copy(base), ast.Add(), ast.Constant(run[0].step))
        )
        masks = [_copy(a.mask) for a in run]
        if kind == "load":
            assert isinstance(run[0].item, str) and other is not None
            vector = self._fresh(f"{run[0].item}_run")
            if buf in self.read_only and all(
                ast.dump(m) == ast.dump(masks[0]) for m in masks
            ):
                # One read, masked or not: no branch around the vector.
                load = _call(RUN_LOAD_AT, [_name(buf), offset, masks[0], _copy(other)])
            else:
                load = _call(RUN_LOAD, [_name(buf), offset, *masks, _copy(other)])
            before.setdefault(lo, []).append(_assign(vector, load))
            for r, a in enumerate(run):
                assert isinstance(a.item, str)
                replace[a.at] = [
                    _assign(
                        a.item,
                        ast.Subscript(_name(vector), ast.Constant(r), ast.Load()),
                    )
                ]
            return
        values = []
        for r, a in enumerate(run):
            assert not isinstance(a.item, str)
            value = self._fresh(f"{buf}_v{r}")
            values.append(_name(value))
            replace[a.at] = [_assign(value, a.item)]
        after.setdefault(hi, []).append(
            ast.Expr(_call(RUN_STORE, [_name(buf), offset, *masks, *values]))
        )


def _per_lane(stmt: ast.stmt) -> bool:
    """Whether *stmt* is an assignment, a store or a lane-array write whose
    calls compute per lane: no control flow, collective, barrier or atomic."""
    if isinstance(stmt, ast.Assign):
        if not all(isinstance(t, ast.Name) for t in stmt.targets):
            return False
    elif isinstance(stmt, ast.AugAssign):
        if not isinstance(stmt.target, ast.Name):
            return False
    elif not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)):
        return False
    return all(
        lane_call(node)
        or (isinstance(node.func, ast.Name) and node.func.id in _LANE_ARRAY_CALLS)
        for node in ast.walk(stmt)
        if isinstance(node, ast.Call)
    )


def _split_step(
    offset: ast.expr, constants: Mapping[str, int] = _NO_CONSTANTS
) -> tuple[ast.expr, int, frozenset[str]]:
    """*offset* as ``(base, step, names)``, its integer constant terms summed
    into ``step``: ``base + 3 * 1`` is ``(base, 3, {})``, an offset without
    one ``(offset, 0, {})``; a name of *constants* is its value, and
    ``names`` are those the step reads."""
    if isinstance(offset, ast.BinOp) and isinstance(offset.op, (ast.Add, ast.Sub)):
        constant = _constant(offset.right, constants)
        if constant is not None:
            base, step, names = _split_step(offset.left, constants)
            step += constant if isinstance(offset.op, ast.Add) else -constant
            return base, step, names | _names(offset.right)
    return offset, 0, frozenset()


def _constant(
    expr: ast.expr, constants: Mapping[str, int] = _NO_CONSTANTS
) -> int | None:
    """*expr*'s value if it is integer constants, names of *constants*
    among them, under ``+``, ``-`` and ``*``, else None."""
    if isinstance(expr, ast.Constant) and type(expr.value) is int:
        return expr.value
    if isinstance(expr, ast.Name) and expr.id in constants:
        return constants[expr.id]
    if isinstance(expr, ast.BinOp) and isinstance(
        expr.op, (ast.Add, ast.Sub, ast.Mult)
    ):
        left = _constant(expr.left, constants)
        right = _constant(expr.right, constants)
        if left is None or right is None:
            return None
        if isinstance(expr.op, ast.Add):
            return left + right
        return left - right if isinstance(expr.op, ast.Sub) else left * right
    return None


def _residue(
    expr: ast.expr, constants: Mapping[str, int] = _NO_CONSTANTS
) -> tuple[int, int] | None:
    """``(modulus, value)`` with *expr* equal to ``value`` modulo ``modulus``
    for every value of its names, where it is sums, differences and integer
    multiples of names (a modulus of 0: the constant ``value``, which a name
    of *constants* is); None where it is anything else."""
    if isinstance(expr, ast.Constant) and type(expr.value) is int:
        return 0, expr.value
    if isinstance(expr, ast.Name) and expr.id in constants:
        return 0, constants[expr.id]
    if isinstance(expr, (ast.Name, ast.Subscript)):
        return 1, 0
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub)):
        left = _residue(expr.left, constants)
        right = _residue(expr.right, constants)
        if left is None or right is None:
            return None
        value = (
            left[1] + right[1] if isinstance(expr.op, ast.Add) else left[1] - right[1]
        )
        return math.gcd(left[0], right[0]), value
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
        left = _residue(expr.left, constants)
        right = _residue(expr.right, constants)
        if left is None or right is None:
            return None
        for (m, v), (n, c) in ((left, right), (right, left)):
            if n == 0:  # times the constant c
                return m * abs(c), v * c
        return 1, 0
    return None


def _record(reads: dict[str, int], names: Collection[str], modulus: int) -> None:
    """Note in *reads* that the passes rest on *names*' values modulo
    *modulus*, 0 for the values themselves, which a modulus already noted
    for a name keeps if it is 0."""
    for name in names:
        reads[name] = 0 if reads.get(name, modulus) == 0 else modulus


def _names(expr: ast.expr) -> frozenset[str]:
    """Every name *expr* mentions."""
    return frozenset(n.id for n in ast.walk(expr) if isinstance(n, ast.Name))


def _lane_step_names(expr: ast.expr, lane: str) -> frozenset[str]:
    """The names whose values decide how *expr* grows from one lane to the
    next (:func:`_lane_step`): those of a lane term's other factors, and
    every name of a term the lane enters other than by sums and products."""

    def has_lane(node: ast.expr) -> bool:
        return any(isinstance(n, ast.Name) and n.id == lane for n in ast.walk(node))

    if not has_lane(expr) or isinstance(expr, ast.Name):
        return frozenset()
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub)):
        return _lane_step_names(expr.left, lane) | _lane_step_names(expr.right, lane)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
        for factor, other in ((expr.left, expr.right), (expr.right, expr.left)):
            if has_lane(factor) and not has_lane(other):
                return _names(other) | _lane_step_names(factor, lane)
    return _names(expr) - {lane}


def _aligned_at(residue: tuple[int, int], step: int) -> bool:
    """Whether an offset of *residue* plus *step* is a multiple of
    :data:`VECTOR_LANES` for every value of its names."""
    modulus, value = residue
    return modulus % VECTOR_LANES == 0 and (value + step) % VECTOR_LANES == 0


def _vector_load(
    stmt: ast.stmt,
    tensor_types: dict[str, str],
    types: frozenset[str] = _VECTOR_TYPES,
) -> tuple[str, str, ast.expr, ast.expr, ast.expr] | None:
    """``(name, buffer, offset, mask, fill)`` of a statement
    ``name = tl.load(buffer + offset, mask, fill)``, masked, of a buffer of
    one of *types*, whose value has the buffer's element type where that is
    a lane loop's vector type (:data:`_VECTOR_TYPES`)."""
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
    if dtype not in types:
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
    stmt: ast.stmt,
    tensor_types: dict[str, str],
    types: frozenset[str] = _STORE_TYPES,
) -> tuple[str, ast.expr, ast.expr, ast.expr] | None:
    """``(buffer, offset, value, mask)`` of a statement
    ``tl.store(buffer + offset, value, mask)``, masked, of a buffer of one
    of *types*."""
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
        and tensor_types[ptr.left.id] in types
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


def _assign(name: str, value: ast.expr) -> ast.stmt:
    return ast.Assign(targets=[ast.Name(name, ast.Store())], value=value, lineno=0)


def _copy(expr: ast.expr) -> ast.expr:
    return cast("ast.expr", clone_ast(expr))


def _call(name: str, args: list[ast.expr]) -> ast.Call:
    return ast.Call(func=_name(name), args=args, keywords=[])


def _name(name: str) -> ast.Name:
    return ast.Name(name, ast.Load())
