"""MSL side of ticketed ``hl.barrier()`` phases (``ticketed_phases.py``):
the device helpers and the kernel-body rewrites ``metal_jit`` applies."""

from __future__ import annotations

import ast
import re
from typing import TYPE_CHECKING
from typing import cast

from ..ast_read_writes import ast_rename
from .lane_fold import LANE_SUFFIX
from .lane_fold import is_store
from .lane_fold import load_mask_other
from .lane_fold import names_in
from .lane_fold import pointer_base
from .lane_fold import tl_load

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Mapping

#: The MSL namespace of the phase helpers; a kernel that names it gets
#: :data:`PHASE_PREAMBLE`, and ``coherent(device)`` access to the buffers
#: :func:`coherent_buffers` picks.
PHASE_NAMESPACE = "helion_phase"

#: ``int32`` words between two counters of the phase state: each counter
#: (the ticket and every phase's) on its own 128-byte line, so polling one
#: does not contend with updates to another.
COUNTER_STRIDE = 32

PHASE_PREAMBLE = f"""\
namespace helion_phase {{
// Ticketed phases of a flat launch; see helion/_compiler/metal/ticketed_phases.py.
// Counter 0 hands out tickets, counter 1 + p counts the finished tasks of phase p, and the
// last of them raises flag p (counter phases + p), which later phases poll.
constant constexpr uint STRIDE = {COUNTER_STRIDE};
inline bool leader(uint3 tid) {{ return tid.x == 0 && tid.y == 0 && tid.z == 0; }}
inline uint3 layout(uint flat, uint x, uint y) {{ return uint3(flat % x, flat / x % y, flat / (x * y)); }}
inline device atomic_uint* counter(device int* state, uint i) {{
  return reinterpret_cast<device atomic_uint*>(state + i * STRIDE);
}}
inline uint ticket(device int* state, threadgroup uint* slot, uint3 tid) {{
  if (leader(tid)) {{
    slot[0] = atomic_fetch_add_explicit(counter(state, 0), 1u, memory_order_relaxed);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return slot[0];
}}
inline void wait(device int* state, uint phases, uint phase, uint3 tid) {{
  if (leader(tid)) {{
    device atomic_uint* flag = counter(state, phases + phase);
    // Poll with a read-modify-write: on an M4 Pro a relaxed atomic load kept
    // returning a stale 0 for up to a second after the flag was raised
    // (about 1 in 20 launches stalled), while the RMW reads the current value.
    while (atomic_fetch_add_explicit(flag, 0u, memory_order_relaxed) == 0u) {{
    }}
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  }}
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
}}
inline void arrive(device int* state, uint phases, uint phase, uint count, uint3 tid) {{
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (leader(tid)) {{
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (atomic_fetch_add_explicit(counter(state, 1 + phase), 1u, memory_order_relaxed) == count - 1u) {{
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      atomic_fetch_add_explicit(counter(state, phases + phase), 1u, memory_order_relaxed);
    }}
  }}
}}
// Per-tile completion (tile_completion.py): count this task on its group's counter `key`;
// returns, to every thread, whether it completed the group's `count`.  Writers release at
// device scope (each thread fences its own coherent(device) stores) before the leader's
// increment; the last arriver acquires before any thread reads the group's hand-off, and
// resets the counter for the next launch.
inline bool arrive_tile(device int* state, threadgroup uint* slot, uint key, uint count, uint3 tid) {{
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (leader(tid)) {{
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    device atomic_uint* c = reinterpret_cast<device atomic_uint*>(state + key);
    bool last = atomic_fetch_add_explicit(c, 1u, memory_order_relaxed) == count - 1u;
    if (last) {{
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      atomic_store_explicit(c, 0u, memory_order_relaxed);
    }}
    slot[0] = last ? 1u : 0u;
  }}
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  bool last = slot[0] != 0u;
  if (last) {{
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  }}
  return last;
}}
// Between two tasks one threadgroup runs one after another
// (ticketed_phases.serialize_tiles): the next reuses its threadgroup memory.
inline void sync_threadgroup() {{
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
}}
// Four consecutive elements of a coherent(device) buffer from an index the compiler proved
// a multiple of 4 (vector_coherent_loads): one vector load where the buffer's base is aligned
// for it, else four.  A load from coherent memory is an intrinsic the Metal compiler doesn't
// merge, so lanes read one element each unless the code asks for the vector.
template <typename T, typename I>
inline vec<T, 4> load4(device coherent(device) T* p, I i) {{
  if ((reinterpret_cast<ulong>(p) & (sizeof(vec<T, 4>) - 1)) == 0) {{
    return *reinterpret_cast<device coherent(device) vec<T, 4>*>(p + i);
  }}
  return vec<T, 4>(p[i], p[i + 1], p[i + 2], p[i + 3]);
}}
template <typename T, typename I, typename O>
inline vec<T, 4> load4(device coherent(device) T* p, I i, bool m0, bool m1, bool m2, bool m3,
                       O other) {{
  if (m0 && m1 && m2 && m3) {{
    return load4(p, i);
  }}
  return vec<T, 4>(m0 ? p[i] : T(other), m1 ? p[i + 1] : T(other), m2 ? p[i + 2] : T(other),
                   m3 ? p[i + 3] : T(other));
}}
template <typename T> inline T lane4(vec<T, 4> v, uint k) {{ return v[k]; }}
}}  // namespace helion_phase
"""


#: The generated module global (``ticketed_phases._record_phase_access``)
#: mapping each tensor argument of a phased kernel to the phases that read it
#: and the phases that store to it.
PHASE_ACCESS_GLOBAL = "_METAL_PHASE_ACCESS"

#: The generated module global (``ticketed_phases.order_phases``) naming a
#: phased kernel's state argument: the ``int32`` ticket counters, which the
#: launch needs zeroed and writes through atomics (``PHASE_PREAMBLE``).
PHASE_STATE_GLOBAL = "_METAL_PHASE_STATE"

#: The generated module global (``multi_root.record_repeated_reads``) mapping
#: each tensor argument that a store writes on several threads at once to the
#: tensor arguments it depends on loading: through its value, mask, index, or
#: the tests and loop ranges around it (``multi_root.GuardResult.
#: repeated_reads``).  Emitted only for a kernel that has such a store.
REPEATED_READS_GLOBAL = "_METAL_REPEATED_READS"

#: The generated module global (``ticketed_phases.relayout_roots``) mapping
#: each reduction and ``torch.topk`` site of a phased launch whose roots lay
#: their threads out differently to its root's layout, which sizes the
#: site's collective.
SITE_DIMS_GLOBAL = "_METAL_SITE_DIMS"


def coherent_buffers(
    access: dict[str, tuple[tuple[int, ...], tuple[int, ...]]],
    storage_of: dict[str, int],
) -> set[str]:
    """The tensor arguments to access through ``coherent(device)`` pointers:
    every buffer that a phase writes and a later phase reads or writes.

    Within one dispatch, Metal makes a threadgroup's device-memory accesses
    visible to other threadgroups only for ``coherent(device)`` memory,
    written and read through such pointers; the fences of ``wait`` and
    ``arrive`` order those accesses but do not make plain ones visible, and
    plain writes are only published when the dispatch ends.  So the writer
    and every later phase reach such a buffer through its coherent alias
    (:func:`coherent_param_prologue`).  A read in a phase before the write
    needs nothing, since the reading phase finished before the writing one
    began, and neither do accesses within one phase, since two threadgroups
    of a phase are unordered anyway.  Views of one storage (``storage_of``)
    are one buffer.
    """
    groups: dict[int, tuple[set[int], set[int]]] = {}
    for name, (reads, writes) in access.items():
        if name in storage_of:
            group = groups.setdefault(storage_of[name], (set(), set()))
            group[0].update(reads)
            group[1].update(writes)
    handed_on = {
        ptr
        for ptr, (reads, writes) in groups.items()
        if any(w < a for w in writes for a in reads | writes)
    }
    return {name for name, ptr in storage_of.items() if ptr in handed_on}


def coherent_param_prologue(
    body_stmts: list[ast.stmt],
    coherent: set[str],
    metal_dtypes: dict[str, str],
    param_names: list[str],
) -> tuple[list[ast.stmt], list[str]]:
    """Route every access to the ``coherent`` buffers (:func:`coherent_buffers`)
    through a ``coherent(device)`` alias, so a phase sees another
    threadgroup's writes from an earlier phase.  Each alias is named apart
    from every parameter and every name of the body.  Returns the renamed
    body and the MSL declarations of the aliases, which open the kernel
    body.  An MPP matmul stages every operand of a buffer codegen sees an
    earlier phase write (``mpp_matmul._order_memory``), here through the
    alias.  An operand whose storage only the call shares with such a buffer
    stays a device view, which ``metal_jit._reject_coherent_views``
    refuses."""
    taken = set(param_names) | names_in(body_stmts)
    renames: dict[str, str] = {}
    for name in sorted(coherent):
        alias = base = f"{name}__coherent"
        suffix = 0
        while alias in taken:
            suffix += 1
            alias = f"{base}{suffix}"
        taken.add(alias)
        renames[name] = alias

    renamed = [ast_rename(stmt, renames) for stmt in body_stmts]
    decls = [
        f"device coherent(device) {metal_dtypes[name]}* {alias} = "
        f"reinterpret_cast<device coherent(device) {metal_dtypes[name]}*>({name});"
        for name, alias in renames.items()
    ]
    return renamed, decls


def coherent_alias_types(decls: list[str]) -> dict[str, str]:
    """Each alias :func:`coherent_param_prologue` declared, to its element
    type."""
    result: dict[str, str] = {}
    for decl in decls:
        match = re.match(r"device coherent\(device\) (\w+)\* (\w+) = ", decl)
        assert match is not None, decl
        result[match.group(2)] = match.group(1)
    return result


def stored_params(body_stmts: list[ast.stmt], params: set[str]) -> set[str]:
    """The tensor parameters the body writes: every one named in a
    ``tl.store``'s address.  Its base is the one it writes; counting any
    other errs toward a coherent buffer, never away from one."""
    stored: set[str] = set()
    for node in ast.walk(ast.Module(body=body_stmts, type_ignores=[])):
        if is_store(node):
            stored.update(
                name.id
                for name in ast.walk(node.args[0])
                if isinstance(name, ast.Name) and name.id in params
            )
    return stored


def read_params(body_stmts: list[ast.stmt], params: set[str]) -> set[str]:
    """The tensor parameters the body reads: named anywhere but as the base
    of a ``tl.store``'s address, the tensor it writes."""
    read: set[str] = set()

    class _Reads(ast.NodeVisitor):
        def visit_Call(self, node: ast.Call) -> None:
            if is_store(node):
                written = pointer_base(node.args[0])
                read.update(
                    name.id
                    for name in ast.walk(node.args[0])
                    if isinstance(name, ast.Name)
                    and name.id in params
                    and name.id != written
                )
                for arg in [*node.args[1:], *(k.value for k in node.keywords)]:
                    self.visit(arg)
                return
            self.generic_visit(node)

        def visit_Name(self, node: ast.Name) -> None:
            if node.id in params:
                read.add(node.id)

    visitor = _Reads()
    for stmt in body_stmts:
        visitor.visit(stmt)
    return read


def uses_phases(body_stmts: list[ast.stmt]) -> bool:
    """Whether the kernel body calls the phase helpers."""
    return PHASE_NAMESPACE in names_in(body_stmts)


#: The element types a coherent lane load may read four at a time
#: (:func:`vector_coherent_loads`): 2- and 4-byte ones, whose ``vec<T, 4>``
#: MSL has.
_VECTOR_TYPES = frozenset({"float", "half", "int", "uint", "short", "ushort"})
_WIDTH = 4


def vector_coherent_loads(
    body_stmts: list[ast.stmt],
    coherent: Mapping[str, str],
    constants: Mapping[str, object],
    params: Iterable[str],
) -> list[ast.stmt]:
    """Read each run of four lane loads ``x__lane<k>`` from consecutive
    elements of a coherent alias (``coherent``: alias -> element type) as one
    vector (``helion_phase::load4``), when the first lane's index is provably
    a multiple of 4 and the four are all masked, with one fill value, or all
    unmasked; a masked group reads elementwise unless all four masks hold.

    Device memory a phase hands on is read through ``coherent(device)``
    pointers (:func:`coherent_buffers`), and the Metal compiler emits every
    such load as its own intrinsic, never merged into a vector load the way
    it merges plain ones; a lane-blocked tile then reads one element per
    load.  ``constants`` are the kernel's module constants (block sizes),
    which the index arithmetic may name, and ``params`` its parameters.  A
    vector takes the name ``x__vec<k>`` unless the kernel has a name of that
    spelling, then one with ``_`` appended until no name has it.
    """
    taken = names_in(body_stmts) | set(constants) | set(params)

    def linear(
        expr: ast.expr, env: dict[str, object], depth: int = 0
    ) -> tuple[dict[str, int], int] | None:
        """``expr`` as integer coefficients of opaque atoms plus a constant,
        or None, at a point whose reaching definitions are ``env`` (name ->
        its one value there, :data:`_LOOP` for a loop target, or
        :data:`_MULTI` where it may have several).  A name with one value
        expands to it, or is an atom; loop targets and thread positions are
        atoms, fixed within one loop iteration."""
        if depth > 64:
            return None
        if isinstance(expr, ast.Constant) and type(expr.value) is int:
            return {}, expr.value
        if isinstance(expr, ast.Name):
            value = constants.get(expr.id)
            if type(value) is int:
                return {}, value
            reaching = env.get(expr.id)
            if reaching is _LOOP:
                return {expr.id: 1}, 0
            if isinstance(reaching, ast.expr):
                return linear(reaching, env, depth + 1) or ({expr.id: 1}, 0)
            return None
        if (
            isinstance(expr, ast.Subscript)
            and isinstance(expr.value, ast.Name)
            and expr.value.id in ("tid", "tgid")
        ):
            return {ast.dump(expr): 1}, 0
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub)):
            left = linear(expr.left, env, depth + 1)
            right = linear(expr.right, env, depth + 1)
            if left is None or right is None:
                return None
            sign = 1 if isinstance(expr.op, ast.Add) else -1
            terms = dict(left[0])
            for atom, coeff in right[0].items():
                terms[atom] = terms.get(atom, 0) + sign * coeff
            return terms, left[1] + sign * right[1]
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
            left = linear(expr.left, env, depth + 1)
            right = linear(expr.right, env, depth + 1)
            if left is None or right is None:
                return None
            for scale, other in ((left, right), (right, left)):
                if not scale[0]:
                    k = scale[1]
                    return {a: k * c for a, c in other[0].items()}, k * other[1]
            return None
        return None

    def lane_load(stmt: ast.stmt) -> tuple[str, int, str, ast.expr, str] | None:
        """``(name, lane, alias, index, fill)`` of a lane load from a
        coherent alias: ``name__lane<k> = tl.load(alias + index, mask)``."""
        if not (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            return None
        name, sep, lane = stmt.targets[0].id.rpartition(LANE_SUFFIX)
        load = tl_load(stmt.value)
        if not sep or not lane.isdecimal() or load is None:
            return None
        if any(keyword.arg != "other" for keyword in load.keywords):
            return None
        ptr = load.args[0]
        if not (
            isinstance(ptr, ast.BinOp)
            and isinstance(ptr.op, ast.Add)
            and isinstance(ptr.left, ast.Name)
            and ptr.left.id in coherent
            and coherent[ptr.left.id] in _VECTOR_TYPES
        ):
            return None
        mask_other = load_mask_other(load)
        other = (
            "unmasked"
            if mask_other is None
            else ast.dump(mask_other[1] or ast.Constant(value=0))
        )
        return name, int(lane), ptr.left.id, ptr.right, other

    def group(stmts: list[ast.stmt], env: dict[str, object]) -> list[ast.stmt] | None:
        loads = [lane_load(stmt) for stmt in stmts]
        if any(x is None for x in loads):
            return None
        first = loads[0]
        assert first is not None
        name, lane, alias, index, mask = first
        if lane % _WIDTH:
            return None
        base = linear(index, env)
        if (
            base is None
            or base[1] % _WIDTH
            or any(c % _WIDTH for c in base[0].values())
        ):
            return None
        written = {f"{name}{LANE_SUFFIX}{lane + j}" for j in range(_WIDTH)}
        for j, other in enumerate(loads):
            assert other is not None
            if other[:3] != (name, lane + j, alias) or other[4] != mask:
                return None
            form = linear(other[3], env)
            if form is None or (_nonzero(form[0]), form[1]) != (
                _nonzero(base[0]),
                base[1] + j,
            ):
                return None
        masks = [
            load_mask_other(cast("ast.Call", tl_load(cast("ast.Assign", stmt).value)))
            for stmt in stmts
        ]
        if any(
            isinstance(n, ast.Name) and n.id in written
            for mask_other in masks
            if mask_other is not None
            for n in ast.walk(mask_other[0])
        ):
            return None
        vector = f"{name}__vec{lane}"
        while vector in taken:
            vector += "_"
        taken.add(vector)
        args: list[ast.expr] = [ast.Name(id=alias, ctx=ast.Load()), index]
        if masks[0] is not None:
            # The fill value is the same for all four (``lane_load``).
            args += [mask_other[0] for mask_other in cast("list", masks)]
            args.append(masks[0][1] or ast.Constant(value=0))
        call = ast.Call(
            func=ast.Attribute(
                value=ast.Name(id=PHASE_NAMESPACE, ctx=ast.Load()),
                attr="load4",
                ctx=ast.Load(),
            ),
            args=args,
            keywords=[],
        )
        out: list[ast.stmt] = [
            ast.Assign(targets=[ast.Name(id=vector, ctx=ast.Store())], value=call)
        ]
        for j in range(_WIDTH):
            out.append(
                ast.Assign(
                    targets=[
                        ast.Name(id=f"{name}{LANE_SUFFIX}{lane + j}", ctx=ast.Store())
                    ],
                    value=ast.Call(
                        func=ast.Attribute(
                            value=ast.Name(id=PHASE_NAMESPACE, ctx=ast.Load()),
                            attr="lane4",
                            ctx=ast.Load(),
                        ),
                        args=[
                            ast.Name(id=vector, ctx=ast.Load()),
                            ast.Constant(value=j),
                        ],
                        keywords=[],
                    ),
                )
            )
        return out

    def rewrite(stmts: list[ast.stmt], env: dict[str, object]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        i = 0
        while i < len(stmts):
            vectorized = (
                group(stmts[i : i + _WIDTH], env) if i + _WIDTH <= len(stmts) else None
            )
            taken = (
                stmts[i : i + _WIDTH] if vectorized is not None else stmts[i : i + 1]
            )
            for stmt in taken:
                _enter(stmt, env, rewrite)
            out.extend(vectorized if vectorized is not None else taken)
            i += len(taken)
        return out

    return rewrite(body_stmts, {})


#: :func:`vector_coherent_loads`'s reaching-definition markers: a loop
#: target (one value per iteration), and a name with several.
_LOOP = object()
_MULTI = object()


def _assigned(stmts: list[ast.stmt]) -> set[str]:
    return {
        name.id
        for stmt in stmts
        for node in ast.walk(stmt)
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.For))
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        for name in ast.walk(target)
        if isinstance(name, ast.Name)
    }


def _enter(
    stmt: ast.stmt,
    env: dict[str, object],
    rewrite: Callable[[list[ast.stmt], dict[str, object]], list[ast.stmt]],
) -> None:
    """Record ``stmt``'s definitions in ``env`` (after rewriting its nested
    blocks with what reaches them).  A name assigned again, in a nested
    block or a later statement, or anywhere in a loop that reads it from
    before the loop, has several values."""
    if isinstance(stmt, ast.Assign):
        for target in stmt.targets:
            for name in ast.walk(target):
                if isinstance(name, ast.Name):
                    env[name.id] = (
                        _MULTI
                        if name.id in env or not isinstance(target, ast.Name)
                        else stmt.value
                    )
        return
    if isinstance(stmt, (ast.AugAssign, ast.AnnAssign)):
        for name in ast.walk(stmt.target):
            if isinstance(name, ast.Name):
                env[name.id] = _MULTI
        return
    blocks = [
        field
        for field in ("body", "orelse")
        if isinstance(getattr(stmt, field, None), list) and getattr(stmt, field)
    ]
    if not blocks:
        return
    inner_assigned = set().union(*(_assigned(getattr(stmt, f)) for f in blocks))
    loop = isinstance(stmt, (ast.For, ast.While))
    inner = dict(env)
    if loop:
        for name in inner_assigned & set(env):
            inner[name] = _MULTI
    if isinstance(stmt, ast.For):
        for name in ast.walk(stmt.target):
            if isinstance(name, ast.Name):
                inner[name.id] = _LOOP
    for field in blocks:
        setattr(stmt, field, rewrite(getattr(stmt, field), dict(inner)))
    for name in inner_assigned & set(env):
        env[name] = _MULTI


def _nonzero(terms: dict[str, int]) -> dict[str, int]:
    return {atom: coeff for atom, coeff in terms.items() if coeff}
