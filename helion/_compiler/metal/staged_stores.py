"""Threadgroup-staged byte stores (:func:`stage_lane_stores`).

A SIMD group whose lanes each store one byte of a buffer's 32-byte row, row
after row in straight-line code, writes each row as 32 one-byte device
stores: the fused 8da4w producers write their int8 codes that way, each lane
one column of a group's rows (``x4 [R, K / 256, 8, 32]``, the lanes last).
Staged, the SIMD group puts the rows' bytes in a threadgroup tile of its own
and writes them back 8 bytes a lane, one device store per lane and 8 bytes::

    tl.store(xq + (base + 32 * r + lane), v_r, mask)      r = 0 .. n - 1

becomes, at each store's place and after the last::

    _helion_stage_put(_helion_stage, at + 32 r + lane, v_r)
    _helion_stage_flush8(xq, base, _helion_stage, at, lane, 4 n, mask)

where ``lane`` is ``tid[0]`` (the threadgroup's x extent is the SIMD width,
so the lane in the SIMD group) and ``at = region + sg * 32 n`` the SIMD
group's rows in the tile: ``sg`` the SIMD group in the threadgroup, and
``region`` where the group's rows start.
The flush waits for the SIMD group's puts (``simdgroup_barrier``), then each
lane copies its 8-byte chunks to the buffer when ``mask`` holds, as 8-byte
stores where the chunk's device address is aligned to 8 bytes (a test
uniform over the SIMD group) and byte by byte elsewhere; a second barrier
keeps a later put from overwriting the tile before every lane has read it.
The bytes written are the stores' own: the outputs are the same bits.  On
the M5 Max the four production producers ran 0.86-1.01x as long with their
codes staged (medians of interleaved rounds at the 4-508 rows they run at,
a dependent chain of launches).

A buffer's stores are staged where it is proven that the SIMD group writes
whole rows and nothing else sees them before the flush:

- the buffer holds bytes (``char`` or ``uchar``), every mention of it in the
  kernel is the pointer of one of these stores, and it shares neither storage
  nor, as far as the call can tell, memory with another argument;
- each store is ``tl.store(buf + offset, value, mask)`` in one block with the
  offset ``base + c + lane``: ``c`` an integer constant, ``lane`` the name
  assigned ``tid[0]``, ``base`` free of the lane and a multiple of 8 for
  every value of its names (``lane_vectors._residue``);
- the stores share their base and mask, which read no memory and whose
  names nothing between the first store and the flush assigns (the flush
  computes them); their constants, less the least, are
  ``0, 32, ..., 32 (n - 1)`` for some n >= 8 (each lane flushes one chunk or
  more), so the SIMD group's rows tile the n * 32 bytes from the least; and
  they are the buffer's only group;
- the mask and every condition and loop bound around the block are free of
  the lane: the SIMD group takes the barriers together.

The tile is one per kernel, with a region for each group: 32 bytes a row
for each SIMD group of the threadgroup.  It takes threadgroup memory beside
the kernel's planned buffers, and no store is staged when it would not fit
in the ``budget`` bytes they leave.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from .fragment_mma import LANE as FRAGMENT_LANE
from .lane_fold import names_in
from .lane_fold import tl_store
from .lane_vectors import _assignment_counts
from .lane_vectors import _call
from .lane_vectors import _constant
from .lane_vectors import _copy
from .lane_vectors import _name
from .lane_vectors import _residue
from .mpp_registers import LANE as REGISTER_LANE

if TYPE_CHECKING:
    from collections.abc import Collection

#: A staged byte's put into the tile (``tile[i] = E(v)``).
STAGE_PUT = "_helion_stage_put"
#: A SIMD group's flush of its staged rows to the buffer.
STAGE_FLUSH = "_helion_stage_flush8"
#: The tile's name, made unique against the kernel's names.
STAGE_TILE = "_helion_stage"
STAGE_HELPERS = frozenset({STAGE_PUT, STAGE_FLUSH})
#: The SIMD width: a row is one byte a lane.
_LANES = 32
#: The fewest rows a group stages: 8 rows of 32 bytes give every lane an
#: 8-byte chunk of its own.
_MIN_ROWS = 8
_BYTE_TYPES = frozenset({"char", "uchar"})

STAGE_PREAMBLE = """template <typename T, typename V>
inline void _helion_stage_put(threadgroup T* tile, uint i, V v) {
    tile[i] = static_cast<T>(v);
}
template <typename E, typename T>
inline void _helion_stage_flush8(device E* buf, long o, threadgroup T* tile, uint t,
                                 uint lane, uint chunks, bool k) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (k) {
        device E* dst = buf + o;
        threadgroup T* src = tile + t;
        if ((((ulong)dst) & 7) == 0) {
            for (uint q = lane; q < chunks; q += 32) {
                ((device uint2*)dst)[q] = ((threadgroup uint2*)src)[q];
            }
        } else {
            for (uint q = lane; q < chunks; q += 32) {
                for (uint b = 0; b < 8; b++) {
                    dst[8 * q + b] = static_cast<E>(src[8 * q + b]);
                }
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}"""


def stage_lane_stores(
    stmts: list[ast.stmt],
    tensor_types: dict[str, str],
    candidates: frozenset[str],
    threads: tuple[int, int, int],
    budget: int,
    *,
    reserved: Collection[str],
) -> tuple[list[ast.stmt], tuple[str, str, int] | None]:
    """*stmts* with the byte stores of each buffer in *candidates* that the
    pattern proves staged (the module docstring), and the tile to declare,
    ``(type, name, bytes)``, or None when nothing is staged.  *candidates*
    are the buffers that share neither storage nor memory with another
    argument; *threads* the threadgroup's extents, whose x must be the SIMD
    width; *budget* the threadgroup memory the tile may take."""
    tx, ty, tz = threads
    if tx != _LANES:
        return stmts, None
    lanes = _lane_names(stmts)
    if not lanes:
        return stmts, None
    varying = _lane_dependent(stmts, lanes)
    groups: list[_Group] = []
    for block in _uniform_blocks(stmts, varying):
        groups += _groups(block, tensor_types, candidates, lanes, varying)
    groups = _whole_buffers(stmts, groups)
    if not groups:
        return stmts, None
    types = {tensor_types[g.buf] for g in groups}
    if len(types) != 1:  # one tile, one element type
        return stmts, None
    # Each group has a region of its own, so that no group's puts land in
    # rows another has yet to flush, wherever their stores sit.
    simdgroups = ty * tz
    size = sum(_LANES * g.rows * simdgroups for g in groups)
    if size > budget:
        return stmts, None
    tile = STAGE_TILE
    taken = set(reserved) | names_in(stmts)
    while tile in taken:
        tile += "_"
    sg: ast.expr = _tid(1)
    if tz > 1:
        sg = ast.BinOp(sg, ast.Add(), ast.BinOp(ast.Constant(ty), ast.Mult(), _tid(2)))
    edits: dict[int, dict[int, list[ast.stmt]]] = {}
    region = 0
    for g in groups:
        # this SIMD group's rows in the group's region
        sg_base: ast.expr = ast.BinOp(
            _copy(sg), ast.Mult(), ast.Constant(_LANES * g.rows)
        )
        if region:
            sg_base = ast.BinOp(ast.Constant(region), ast.Add(), sg_base)
        region += _LANES * g.rows * simdgroups
        edit = edits.setdefault(id(g.block), {})
        for at, row, value in g.stores:
            idx = ast.BinOp(
                ast.BinOp(_copy(sg_base), ast.Add(), ast.Constant(_LANES * row)),
                ast.Add(),
                _name(g.lane),
            )
            edit[at] = [ast.Expr(_call(STAGE_PUT, [_name(tile), idx, value]))]
        flush = ast.Expr(
            _call(
                STAGE_FLUSH,
                [
                    _name(g.buf),
                    g.base,
                    _name(tile),
                    _copy(sg_base),
                    _name(g.lane),
                    ast.Constant(g.rows * _LANES // 8),
                    g.mask,
                ],
            )
        )
        last = max(at for at, _, _ in g.stores)
        edit[last] = [*edit[last], flush]

    def rewrite(block: list[ast.stmt]) -> list[ast.stmt]:
        edit = edits.get(id(block), {})
        out: list[ast.stmt] = []
        for at, stmt in enumerate(block):
            if at in edit:
                out += edit[at]
                continue
            if isinstance(stmt, (ast.For, ast.While, ast.If)):
                stmt.body = rewrite(stmt.body)
                stmt.orelse = rewrite(stmt.orelse)
            out.append(stmt)
        return out

    return rewrite(stmts), (types.pop(), tile, size)


class _Group:
    """One buffer's staged stores in one block: their positions, rows and
    values, the base of the rows and the mask."""

    def __init__(
        self,
        block: list[ast.stmt],
        buf: str,
        lane: str,
        base: ast.expr,
        mask: ast.expr,
        stores: list[tuple[int, int, ast.expr]],
    ) -> None:
        self.block, self.buf, self.lane, self.base, self.mask = (
            block,
            buf,
            lane,
            base,
            mask,
        )
        self.stores = stores
        self.rows = len(stores)


def _tid(axis: int) -> ast.expr:
    return ast.Subscript(_name("tid"), ast.Constant(axis), ast.Load())


def _lane_names(stmts: list[ast.stmt]) -> set[str]:
    """The names assigned ``tid[0]`` once in the kernel and nowhere else."""
    counts = _assignment_counts(stmts)
    return {
        target.id
        for stmt in stmts
        for node in ast.walk(stmt)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(target := node.targets[0], ast.Name)
        and _is_tid0(node.value)
        and counts[target.id] == 1
    }


def _is_tid0(expr: ast.expr) -> bool:
    return (
        isinstance(expr, ast.Subscript)
        and isinstance(expr.value, ast.Name)
        and expr.value.id == "tid"
        and isinstance(expr.slice, ast.Constant)
        and expr.slice.value == 0
    )


def _lane_dependent(stmts: list[ast.stmt], lanes: set[str]) -> set[str]:
    """The names whose value can differ between the lanes of a SIMD group:
    the lanes and the other per-lane builtins, and every name assigned from
    one of them or from ``tid[0]`` (:func:`_reads`), or under a condition or
    in a loop that is."""
    varying = set(lanes) | _LANE_BUILTINS
    assigns: list[tuple[set[str], frozenset[str]]] = []

    def collect(block: list[ast.stmt], ctx: frozenset[str]) -> None:
        for stmt in block:
            if isinstance(stmt, (ast.Assign, ast.AugAssign)):
                targets = (
                    stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                )
                names = {
                    n.id
                    for t in targets
                    for n in ast.walk(t)
                    if isinstance(n, ast.Name)
                }
                assigns.append((names, ctx | _reads(stmt.value)))
            elif (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Call)
                and tl_store(stmt.value) is None
            ):
                # A call other than a store may write an argument (a lane
                # array's put): each name it is given takes everything the
                # call reads.
                call = stmt.value
                names = {a.id for a in call.args if isinstance(a, ast.Name)}
                assigns.append((names, ctx | _reads(call)))
            elif isinstance(stmt, ast.For):
                names = {n.id for n in ast.walk(stmt.target) if isinstance(n, ast.Name)}
                assigns.append((names, ctx | _reads(stmt.iter)))
                collect(stmt.body, ctx | _reads(stmt.iter))
                collect(stmt.orelse, ctx)
            elif isinstance(stmt, (ast.If, ast.While)):
                inner = ctx | _reads(stmt.test)
                collect(stmt.body, inner)
                collect(stmt.orelse, inner)

    collect(stmts, frozenset())
    changed = True
    while changed:
        changed = False
        for names, reads in assigns:
            if not names <= varying and reads & (varying | {_TID0}):
                varying |= names
                changed = True
    return varying


#: The reads that differ between a SIMD group's lanes (:func:`_reads`):
#: ``tid[0]``, or ``tid`` itself, passed whole.
_TID0 = "tid[0]"
#: The names of other builtins that differ between the lanes.
_LANE_BUILTINS = frozenset({FRAGMENT_LANE, REGISTER_LANE})


def _reads(expr: ast.AST) -> frozenset[str]:
    """The names *expr* reads, and :data:`_TID0` where it reads ``tid``
    other than as ``tid[1]`` or ``tid[2]``, which a threadgroup 32 threads
    wide holds the same over a SIMD group."""
    uniform = {
        id(node.value)
        for node in ast.walk(expr)
        if isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == "tid"
        and isinstance(node.slice, ast.Constant)
        and node.slice.value in (1, 2)
    }
    out = set()
    for node in ast.walk(expr):
        if isinstance(node, ast.Name):
            out.add(node.id)
            if node.id == "tid" and id(node) not in uniform:
                out.add(_TID0)
    return frozenset(out)


def _lane_free(expr: ast.AST, varying: set[str]) -> bool:
    """Whether *expr* has one value over the lanes of a SIMD group."""
    return not _reads(expr) & (varying | {_TID0})


def _uniform_blocks(stmts: list[ast.stmt], varying: set[str]) -> list[list[ast.stmt]]:
    """The statement lists every lane of a SIMD group runs together: the
    kernel's, and those of loops and conditions whose bounds and tests read
    no lane-dependent name."""
    out = [stmts]
    for stmt in stmts:
        if isinstance(stmt, ast.For) and _lane_free(stmt.iter, varying):
            out += _uniform_blocks(stmt.body, varying)
        elif isinstance(stmt, (ast.If, ast.While)) and _lane_free(stmt.test, varying):
            out += _uniform_blocks(stmt.body, varying) + _uniform_blocks(
                stmt.orelse, varying
            )
    return out


def _groups(
    block: list[ast.stmt],
    tensor_types: dict[str, str],
    candidates: frozenset[str],
    lanes: set[str],
    varying: set[str],
) -> list[_Group]:
    """The block's groups of byte stores whose rows tile ``n * 32`` bytes."""
    found: dict[
        tuple[str, str, str, str], list[tuple[int, int, ast.expr, ast.expr, ast.expr]]
    ] = {}
    for at, stmt in enumerate(block):
        parsed = _lane_store(stmt, tensor_types, candidates, lanes, varying)
        if parsed is None:
            continue
        buf, lane, base, c, value, mask = parsed
        key = (buf, lane, ast.dump(base), ast.dump(mask))
        found.setdefault(key, []).append((at, c, value, base, mask))
    groups = []
    for (buf, lane, _, _), stores in found.items():
        least = min(c for _, c, _, _, _ in stores)
        rows = sorted(c - least for _, c, _, _, _ in stores)
        if len(stores) < _MIN_ROWS or rows != [_LANES * r for r in range(len(stores))]:
            continue
        base = stores[0][3]
        if least:
            base = ast.BinOp(_copy(base), ast.Add(), ast.Constant(least))
        residue = _residue(base)
        if residue is None or residue[0] % 8 or residue[1] % 8:
            continue
        # The flush computes the base and mask after the last store: they read
        # no memory, and nothing between the first store and the flush may
        # assign the names they read.
        mask = stores[0][4]
        first, last = min(at for at, *_ in stores), max(at for at, *_ in stores)
        if _reads_memory(base) or _reads_memory(mask):
            continue
        if (_reads(base) | _reads(mask)) & _assigned(block[first : last + 1]):
            continue
        groups.append(
            _Group(
                block,
                buf,
                lane,
                base,
                stores[0][4],
                [(at, (c - least) // _LANES, value) for at, c, value, _, _ in stores],
            )
        )
    return groups


def _lane_store(
    stmt: ast.stmt,
    tensor_types: dict[str, str],
    candidates: frozenset[str],
    lanes: set[str],
    varying: set[str],
) -> tuple[str, str, ast.expr, int, ast.expr, ast.expr] | None:
    """``(buf, lane, base, c, value, mask)`` of ``tl.store(buf + (base + c +
    lane), value, mask)`` of a byte buffer in *candidates*, the base and mask
    free of the lane."""
    if not isinstance(stmt, ast.Expr) or (store := tl_store(stmt.value)) is None:
        return None
    if store.keywords or len(store.args) < 2:
        return None
    ptr = store.args[0]
    if not (
        isinstance(ptr, ast.BinOp)
        and isinstance(ptr.op, ast.Add)
        and isinstance(ptr.left, ast.Name)
        and ptr.left.id in candidates
        and tensor_types.get(ptr.left.id) in _BYTE_TYPES
    ):
        return None
    terms = _terms(ptr.right)
    if terms is None:
        return None
    lane_terms = [t for t in terms if _lane_of(t) in lanes]
    if len(lane_terms) != 1:
        return None
    c, rest = 0, []
    for term in terms:
        if term is lane_terms[0]:
            continue
        value = _constant(term)
        if value is not None:
            c += value
        else:
            rest.append(term)
    if not rest:
        return None
    base = rest[0]
    for term in rest[1:]:
        base = ast.BinOp(base, ast.Add(), term)
    mask = store.args[2] if len(store.args) > 2 else ast.Constant(True)
    if isinstance(mask, ast.Constant) and mask.value is None:
        mask = ast.Constant(True)
    if not (_lane_free(base, varying) and _lane_free(mask, varying)):
        return None
    lane = _lane_of(lane_terms[0])
    assert lane is not None
    return ptr.left.id, lane, base, c, store.args[1], mask


def _terms(expr: ast.expr) -> list[ast.expr] | None:
    """*expr*'s terms where it is a sum, None where a non-constant term is
    subtracted."""
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        left, right = _terms(expr.left), _terms(expr.right)
        return None if left is None or right is None else left + right
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Sub):
        left, value = _terms(expr.left), _constant(expr.right)
        if left is None or value is None:
            return None
        return [*left, ast.Constant(-value)]
    return [expr]


def _lane_of(term: ast.expr) -> str | None:
    """The name *term* is, through ``0 + x`` and ``x * 1``, if it is one."""
    while True:
        if isinstance(term, ast.Name):
            return term.id
        if isinstance(term, ast.BinOp) and isinstance(term.op, ast.Mult):
            if _constant(term.right) == 1:
                term = term.left
                continue
            if _constant(term.left) == 1:
                term = term.right
                continue
        if isinstance(term, ast.BinOp) and isinstance(term.op, ast.Add):
            if _constant(term.left) == 0:
                term = term.right
                continue
            if _constant(term.right) == 0:
                term = term.left
                continue
        return None


def _reads_memory(expr: ast.expr) -> bool:
    """Whether *expr* may read memory: a subscript other than of ``tid``, or a
    call (a load)."""
    return any(
        isinstance(node, ast.Call)
        or (
            isinstance(node, ast.Subscript)
            and not (isinstance(node.value, ast.Name) and node.value.id == "tid")
        )
        for node in ast.walk(expr)
    )


def _assigned(stmts: list[ast.stmt]) -> set[str]:
    """The names *stmts* may assign: targets, loop targets, and the names
    given to a call made as a statement, other than a store (a lane array's
    put)."""
    out: set[str] = set()
    for stmt in stmts:
        for node in ast.walk(stmt):
            if isinstance(node, (ast.Assign, ast.AugAssign, ast.For)):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                out |= {
                    n.id
                    for t in targets
                    for n in ast.walk(t)
                    if isinstance(n, ast.Name)
                }
            elif (
                isinstance(node, ast.Expr)
                and isinstance(call := node.value, ast.Call)
                and tl_store(call) is None
            ):
                out |= {a.id for a in call.args if isinstance(a, ast.Name)}
    return out


def _whole_buffers(stmts: list[ast.stmt], groups: list[_Group]) -> list[_Group]:
    """The groups of buffers that have one group and that the kernel mentions
    only as the pointers of its stores: nothing reads them, and nothing else
    stores to them while their rows are staged."""
    mentions: dict[str, int] = {}
    for stmt in stmts:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name):
                mentions[node.id] = mentions.get(node.id, 0) + 1
    count: dict[str, int] = {}
    for g in groups:
        count[g.buf] = count.get(g.buf, 0) + 1
    return [
        g
        for g in groups
        if count[g.buf] == 1 and mentions.get(g.buf, 0) == len(g.stores)
    ]
