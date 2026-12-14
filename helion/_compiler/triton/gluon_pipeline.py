"""Triton's software pipeliner (``num_stages``) for gluon kernels: loads feeding
a dot issue ahead as ``cp.async`` copies into shared-memory rings, in a ring
kernel's body partition too (``GluonBackend.pipeline_loops``, which
``DeviceFunction`` runs on the finalized kernel body)."""

from __future__ import annotations

import ast
import collections
from typing import TYPE_CHECKING
from typing import TypeVar
from typing import cast

from ..ast_extension import clone_ast
from ..ast_extension import create
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..ast_read_writes import ast_rename
from ..cross_loop_codegen import DESCRIPTOR_LOADS
from ..cross_loop_codegen import _all_names
from ..cross_loop_codegen import _argument_allocations
from ..cross_loop_codegen import _effect_kind
from ..cross_loop_codegen import _hoist_read_only
from ..cross_loop_codegen import _is_tl_call
from ..cross_loop_codegen import _is_volatile
from ..cross_loop_codegen import _may_write
from ..cross_loop_codegen import _named_allocations
from ..cross_loop_codegen import _plain_write
from ..cross_loop_codegen import _ReadOnlyHoist
from ..cross_loop_codegen import _stored_names
from . import gluon_ops
from .gluon_layout import range_bounds
from .gluon_ring import _MODULES
from .gluon_ring import ALIAS
from .gluon_ring import _arg
from .gluon_ring import _arg_index
from .gluon_ring import _blocks
from .gluon_ring import _call
from .gluon_ring import _given
from .gluon_ring import _name
from .gluon_ring import _names
from .gluon_ring import _slice

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterator

    from ..device_function import DeviceFunction


def software_pipeline(
    body: list[ast.stmt], device_function: DeviceFunction
) -> list[ast.stmt]:
    """Triton's software pipeliner (``num_stages``), in a ring kernel's body
    partition too: in an innermost ``range`` loop, the loads feeding a dot (every
    load, under the loop's own ``num_stages``) whose addresses need no value the
    loop loads or carries issue ``num_stages - 1`` steps ahead as ``cp.async``
    copies into shared-memory rings (``gluon_ops.pipe_*``).  A tcgen05 dot of two
    such loads reads their slots, its MMAs async (a step's free its slots);
    other MMAs reading memory in place (a slot, a TMA copy) complete
    synchronously (``_synchronous``).  A load of memory the loop writes stays
    in program order."""
    num_stages = device_function.config.num_stages
    allocations = _argument_allocations(device_function)
    loops = iter(range(1 << 30))
    stores = collections.Counter(
        n.id
        for s in body
        for n in ast.walk(s)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    )

    hoist = _ReadOnlyHoist.of(device_function)
    prologues: list[list[ast.stmt]] = []

    class Pipeline(ast.NodeTransformer):
        def visit_For(self, node: ast.For) -> ast.AST | list[ast.stmt]:
            self.generic_visit(node)
            hoisted = _hoisted(node, stores, next(loops))
            ahead, behind = _carried_in_tmem(node, stores)
            pipelined = _pipelined(node, num_stages, next(loops), allocations)
            if pipelined and hoist is not None:
                # Rings of read-only memory: their prologue issues before the
                # compiler waits it does not need (``_hoist_read_only``).
                prologue = pipelined[: pipelined.index(node)]
                rings = [
                    _named_allocations(call.args[0], allocations)
                    for statement in prologue
                    for call in ast.walk(statement)
                    if _is_tl_call(call, frozenset(["pipe_alloc"]), (gluon_ops.ALIAS,))
                ]
                if rings and all(ring and ring <= hoist.read_only for ring in rings):
                    prologues.append(prologue)
            return [*hoisted, *ahead, *(pipelined or [node]), *behind]

    body = Pipeline().visit(create(ast.Module, body=body, type_ignores=[])).body
    if prologues and hoist is not None:
        body = _hoist_read_only(body, hoist, allocations, {}, groups=prologues)
    # The TMA copies MMAs read in place (``gluon_ops._descriptor_load``,
    # ``_descriptor_gather``).
    copies = {
        name
        for s in body
        for st in ast.walk(s)
        if isinstance(st, ast.stmt)
        and (read := gluon_ops.read_in_place(st)) is not None
        and _is_tl_call(read, DESCRIPTOR_LOADS)
        for name in _stored_names([st])
    }
    _synchronous(body, copies)
    sink_waits(body, allocations, device_function.sync_names("stamp"))
    _implied_waits(body)
    return body


def _global_writes(
    statement: ast.stmt, allocations: dict[str, int]
) -> frozenset[int] | None:
    """The tensor arguments ``statement`` may write (``_plain_write``), None if
    unknown; the Gluon lowering's own helpers touch on-chip memory only."""
    written: set[int] = set()
    for call in (c for c in ast.walk(statement) if isinstance(c, ast.Call)):
        if _is_tl_call(call, None, (gluon_ops.ALIAS,)):
            continue
        if (write := _plain_write(call, allocations)) is None:
            return None
        written |= write
    return frozenset(written)


def sink_waits(
    body: list[ast.stmt], allocations: dict[str, int], stamps: Collection[str] = ()
) -> None:
    """Each wait (``gluon_ops.WaitRecord``: an accumulator ring's take, an
    asynchronous MMA's read) moves down its block to the first statement that
    reads the wait's result or arguments, might write the memory it copies, or
    (a blocking wait) might wait: the statements between hide its latency.
    A TMA copy (``DESCRIPTOR_LOADS``) issues where it stands, its wait
    (``gluon_ops.copy_wait``) split off where it would move: copies issued
    together land together.  The last wait moves first, so the waits before
    it pass where it was; waits stopping at one statement keep their order.
    No timeline stamp (``stamps``: the names their statements assign) stops a
    wait, and a wait moves with the stamps after it and lands ahead of the
    statement it stops at's (``gluon_ops.Stamp``): a profiled kernel runs the
    served order.  (Lowerings share statements between blocks, barrier mode's
    phase loops: each block splits a copy of its own.)"""

    def stamp(st: ast.stmt, before: bool | None = None) -> bool:
        anchor = getattr(st, "_plan", None)
        if before is not None:
            return isinstance(anchor, gluon_ops.Stamp) and anchor.before == before
        stored = _stored_names([st]) if isinstance(st, ast.Assign) else set()
        return bool(stored) and stored <= set(stamps)

    for block in _blocks(ast.Module(body=body, type_ignores=[])):
        sunk: set[int] = set()
        for st in reversed([*block]):
            if not (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(target := st.targets[0], ast.Name)
            ):
                continue
            call = cast("ast.Call", st.value)
            wait = next(
                (
                    c
                    for c in ast.walk(call)
                    if isinstance(c, ast.Call) and gluon_ops.wait_record(c)
                ),
                None,
            )
            copy = (
                wait is None
                and _is_tl_call(call, DESCRIPTOR_LOADS)
                and all(k.arg != "DEFER" for k in call.keywords)
            )
            if wait is None and not copy:
                continue
            record = (
                gluon_ops.WaitRecord(
                    copied=frozenset(_named_allocations(call.args[0], allocations))
                )
                if copy
                else cast(
                    "gluon_ops.WaitRecord",
                    gluon_ops.wait_record(cast("ast.Call", wait)),
                )
            )
            at = block.index(st)
            moved = 1
            while at + moved < len(block) and stamp(block[at + moved], False):
                moved += 1
            moved += record.counter is not None and _stored_names(
                block[at + moved : at + moved + 1]
            ) == _names(cast("ast.Call", wait).args[record.counter])
            moved += record.freed and _frees(block[at + moved : at + moved + 1], wait)
            guards = {target.id}.union(*map(_names, wait.args if wait else []))
            stop = next(
                (
                    i
                    for i in range(at + moved, len(block))
                    if not stamp(block[i])
                    and (
                        guards & _names(block[i])
                        or (record.blocking and not _waits_for_nothing(block[i]))
                        or (
                            record.copied is not None
                            and (
                                (written := _global_writes(block[i], allocations))
                                is None
                                or written & record.copied
                            )
                        )
                    )
                ),
                len(block),
            )
            while stop > at + moved and (
                id(block[stop - 1]) in sunk or stamp(block[stop - 1], True)
            ):
                stop -= 1
            if stop == at + moved:
                continue
            moving = block[at : at + moved]
            if copy:
                block[at] = cast("ast.Assign", clone_ast(st))
                block[at].value.keywords.append(  # pyrefly: ignore [missing-attribute]
                    ast.keyword("DEFER", ast.Constant(True))
                )
                transposed = next(
                    (k.value for k in call.keywords if k.arg == "TRANSPOSED"),
                    ast.Constant(None),
                )
                moving = [
                    statement_from_string(
                        f"{target.id} = {gluon_ops.ALIAS}.copy_wait({target.id}, {{t}})",
                        t=transposed,
                    )
                ]
                moving[0].value._plan = record  # pyrefly: ignore [missing-attribute]
                block.insert(stop, moving[0])
            else:
                block[at:stop] = [*block[at + moved : stop], *moving]
            sunk.update(map(id, moving))


def _frees(statements: list[ast.stmt], wait: ast.Call | None) -> bool:
    """Whether ``statements`` is the free of a barrier ``wait`` waits on
    (``gluon_ops.WaitRecord.freed``)."""
    return (
        wait is not None
        and len(statements) == 1
        and isinstance(st := statements[0], ast.Expr)
        and isinstance(call := st.value, ast.Call)
        and _is_tl_call(call, frozenset(["acc_free"]), _MODULES)
        and len(wait.args) > 1
        and bool(_names(call) & _names(wait.args[1]))
    )


# The body's on-chip writes, which wait for nothing but their own stores.
_STORES = frozenset(["acc_put", "carry_ready", "carry_store"])


def _waits_for_nothing(statement: ast.stmt) -> bool:
    """Whether ``statement`` assigns pure values and plain loads, or writes
    on-chip memory (``_STORES``)."""
    return isinstance(statement, ast.Assign | ast.Expr) and all(
        _effect_kind(c) == "pure"
        or (_is_tl_call(c, frozenset(["load"])) and not _is_volatile(c))
        or _is_tl_call(c, _STORES, _MODULES)
        for c in ast.walk(statement.value)
        if isinstance(c, ast.Call)
    )


def _synchronous(
    body: list[ast.stmt], names: Collection[str], released: Collection[ast.AST] = ()
) -> None:
    """MMAs reading ``names`` in place complete synchronously (as Triton's
    unpipelined MMAs do), but ``released`` (the pipeline frees their slots
    after them): nothing else orders that memory's next write (the next step's
    copy) after an asynchronous MMA's read."""
    sync = gluon_ops.tmem_dot.arg_names.index("SYNC")  # pyrefly: ignore [missing-attribute]
    for call in (c for s in body for c in ast.walk(s)):
        if (
            _is_tl_call(call, frozenset(["tmem_dot"]), _MODULES)
            and call not in released
            and (_names(call.args[0]) | _names(call.args[1])) & set(names)
        ):
            call.args[sync] = ast.Constant(True)


def _implied_waits(body: list[ast.stmt]) -> None:
    """A wait for an MMA (a restage's, a read's) that an earlier wait in its block
    implies is dropped: tcgen05 commits complete in issue order, so once a step
    has waited for an MMA it issued, every MMA issued before that one (earlier
    in the step, or in an earlier step) has completed.  A read keeping its MMA's
    operands live keeps its wait (``gluon_ops.acc_get``)."""
    for block in _blocks(ast.Module(body=body, type_ignores=[])):
        # Each MMA barrier's latest MMA (by statement); every MMA issued before
        # statement ``complete`` (and before the block) has completed.
        issued: dict[str, int] = {}
        complete = -1
        for at, st in enumerate(block):
            calls = [c for c in ast.walk(st) if isinstance(c, ast.Call)]
            for wait in calls if isinstance(st, ast.Expr | ast.Assign) else ():
                stage = _is_tl_call(wait, frozenset(["stage"]), _MODULES)
                if not stage and not _is_tl_call(
                    wait, frozenset(["acc_get"]), _MODULES
                ):
                    continue
                if _given(wait, "count") is None:
                    continue
                latest = issued.get(ast.unparse(_arg(wait, "done")), -1)
                if latest < complete and stage:
                    # (No MMA before number 0.)
                    wait.args[_arg_index(wait, "count")] = ast.Constant(0)
                elif latest < complete and _given(wait, "operands") is None:
                    del wait.args[_arg_index(wait, "done") :]
                elif latest >= 0:
                    complete = max(complete, latest + 1)
            for mma in (
                c for c in calls if _is_tl_call(c, frozenset(["tmem_dot"]), _MODULES)
            ):
                for name in ("done", "own"):
                    if (barrier := _given(mma, name)) is not None:
                        issued[ast.unparse(barrier)] = at
                if (
                    isinstance(st, ast.Expr | ast.Assign)
                    and ast.unparse(_arg(mma, "SYNC")) == "True"
                ):
                    complete = at + 1


def _carried_in_tmem(
    loop: ast.For, stores: collections.Counter[str]
) -> tuple[list[ast.stmt], list[ast.stmt]]:
    """Triton's HoistTMEMAlloc: an accumulator ``loop`` carries in registers only
    to rescale it into its next MMA (``acc_get`` after the dot, read before its
    ``acc_put``) stays in tensor memory: the rescale reads it there; the loop's
    ends store it once and read it once (statements ahead of and behind it).
    So does a carried accumulator the MMA partition accumulates onto
    (``carry_take`` after its ``acc_put``, the MMA elsewhere): the read, now
    at the first use, waits for the previous step's MMAs there.  Legality is a
    fact of the partitioned body, not of FX: which partition kept the MMAs,
    whether anything else (a nested loop) touches the tensor memory, and the
    copies of the carried value the loop's lowering emits."""
    ahead: list[ast.stmt] = []
    behind: list[ast.stmt] = []
    for get in [st for st in loop.body if isinstance(st, ast.Assign)]:
        value, target = get.value, get.targets[0]
        carried = _is_tl_call(value, frozenset(["carry_take"]), _MODULES)
        if not (
            (carried or _is_tl_call(value, frozenset(["acc_get"]), _MODULES))
            and isinstance(target, ast.Name)
            and stores[target.id] > 1  # carried: also assigned ahead of the loop
            and isinstance(tm := cast("ast.Call", value).args[0], ast.Name)
            # (A read keeping its MMA's operands live stays in their step.)
            and _given(cast("ast.Call", value), "operands") is None
        ):
            continue
        body = loop.body
        # The carried value and its copies at the top of the body.
        chain, copies = {target.id}, []
        for st in body[: body.index(get)]:
            if (
                isinstance(st, ast.Assign)
                and isinstance(st.value, ast.Name)
                and st.value.id in chain
            ):
                chain.add(cast("ast.Name", st.targets[0]).id)
                copies.append(st)
        uses = [st for st in body if st not in copies and _names(st) & chain]
        touches = [st for st in body if tm.id in _names(st)]
        puts = [
            st
            for st in touches
            if isinstance(st, ast.Expr)
            and _is_tl_call(st.value, frozenset(["acc_put"]), _MODULES)
        ]
        mmas = [st for st in touches if _is_mma(st)]
        if (
            len(puts) != 1
            # Its put, MMAs (a chain's, ``gluon_ops.chained``; a carried
            # accumulator's, the MMA partition's), read only.
            or (not mmas) != carried
            or touches != [puts[0], *mmas, get]
            or not uses
            or uses[-1] is not get
            or any(body.index(u) > body.index(puts[0]) for u in uses[:-1])
            or len(read := _names(uses[0]) & chain) != 1
            # (A copy made ahead of the read would keep the first value.)
            or any(_names(u) & chain - read for u in uses[:-1])
            or sum(1 for st in body if target.id in _stored_names([st])) != 1
        ):
            continue
        body.remove(get)
        (name,) = read
        body.insert(
            body.index(uses[0]),
            statement_from_string(
                f"{name} = {{x}}", x=cast("ast.expr", clone_ast(value))
            ),
        )
        ahead.append(
            statement_from_string(f"{gluon_ops.ALIAS}.acc_put({tm.id}, {target.id})")
        )
        # (Behind the loop the read no longer follows its MMA: it stays there.)
        value._plan = None  # pyrefly: ignore [missing-attribute]
        behind.append(get)
    return ahead, behind


def _hoisted(loop: ast.For, stores: collections.Counter[str], n: int) -> list[ast.stmt]:
    """Triton's LICM of a local_alloc (Gluon runs none; LLVM hoists register math
    itself): an MMA operand ``loop`` does not vary is staged once ahead of it, with
    the pure assignments it is computed from (each name assigned once in the
    kernel, not read before), into one allocation for the MMAs staging it alike."""
    varying, read = _stored_names([loop]), set()
    for st in loop.body:
        target = st.targets[0] if isinstance(st, ast.Assign) else None
        if (
            isinstance(target, ast.Name)
            and len(cast("ast.Assign", st).targets) == 1
            and stores[target.id] == 1
            and target.id not in read
            and _pure(st)
            and not _names(cast("ast.Assign", st).value) & varying
        ):
            varying.discard(target.id)
        read |= _names(st)
    # (Without the completion an in-loop restage waits on: none once hoisted.)
    staged = [
        (
            c,
            create(
                ast.Call, func=c.func, args=c.args[: _arg_index(c, "done")], keywords=[]
            ),
        )
        for s in loop.body
        for c in ast.walk(s)
        if _is_tl_call(c, frozenset(["stage"]), _MODULES)
        and not set().union(*map(_names, c.args[: _arg_index(c, "done")])) & varying
    ]
    hoisted = _slice(loop.body, set().union(*(_names(op) for _, op in staged)))
    loop.body = [st for st in loop.body if st not in hoisted]
    names: dict[str, str] = {}
    for c, operand in staged:
        if (name := names.get(key := ast.dump(operand))) is None:
            name = names[key] = f"_helion_staged{n}_{len(names)}"
            hoisted.append(statement_from_string(f"{name} = {{x}}", x=operand))
        loop.body = [_replaced(s, c, _name(name)) for s in loop.body]
    return hoisted


def _unconditional_nodes(node: ast.AST) -> Iterator[ast.AST]:
    """The nodes a generated expression evaluates regardless of branch choices."""
    yield node
    if isinstance(node, ast.IfExp):
        yield from _unconditional_nodes(node.test)
    elif isinstance(node, ast.BoolOp):
        yield from _unconditional_nodes(node.values[0])
    elif isinstance(node, ast.Compare):
        for operand in (node.left, node.comparators[0]):
            yield from _unconditional_nodes(operand)
    else:
        for child in ast.iter_child_nodes(node):
            yield from _unconditional_nodes(child)


def _pipelined(
    loop: ast.For, default: int, n: int, allocations: dict[str, int]
) -> list[ast.stmt] | None:
    call, iv = loop.iter, loop.target
    if (
        not _is_tl_call(call, frozenset(["range"]))
        or not isinstance(iv, ast.Name)
        or loop.orelse
        or any(
            isinstance(x, ast.For | ast.While) for s in loop.body for x in ast.walk(s)
        )
    ):
        return None  # Triton pipelines innermost loops only
    stages = next((k.value for k in call.keywords if k.arg == "num_stages"), None)
    if stages is not None and not isinstance(stages, ast.Constant):
        return None
    S = default if stages is None else cast("int", stages.value)
    # Triton unrolls (``loop_unroll_factor``) before it pipelines: its stages are
    # unrolled steps.
    unroll = next(
        (k.value for k in call.keywords if k.arg == "loop_unroll_factor"), None
    )
    S = (S - 1) * cast(
        "int", unroll.value if isinstance(unroll, ast.Constant) else 1
    ) + 1
    stored = _stored_names(loop.body)
    written = {
        a
        for s in loop.body
        for c in ast.walk(s)
        if isinstance(c, ast.Call) and _may_write(c)
        for a in _named_allocations(c, allocations)
    }
    pipes: list[tuple[ast.Assign, ast.Call, list[ast.stmt]]] = []
    for i, st in enumerate(loop.body):
        if S < 2 or not isinstance(st, ast.Assign):
            continue
        for load in _unconditional_nodes(st.value):
            if not _is_tl_call(load, frozenset(["load"])) or len(load.args) > 3:
                continue
            other = _load_args(load)[2]
            if (
                _is_volatile(load)
                or _named_allocations(load, allocations) & written
                or not (isinstance(other, ast.Constant) and other.value in (None, 0))
            ):
                continue  # (cp.async fills masked lanes with zeros)
            if stages is None and _plan(load) is None:
                continue  # feeds no dot (``gluon_ops.dot_input``)
            reads = _names(load)
            needs = _defining(loop.body[:i], reads)
            if needs is not None and not _inputs(reads, needs, iv.id) & stored:
                pipes.append((st, load, needs))
    if not pipes:
        return None
    G = gluon_ops.ALIAS
    first, stop, stride, index, freed, *rings = (
        f"_helion_pipe{n}_{x}" for x in ["lb", "ub", "st", "i", "e", *range(len(pipes))]
    )
    # The MMA operands read in place: their slots in ``stage``'s layout.
    operand = {
        ring: ast.Constant(_plan(load)[0])  # pyrefly: ignore [unsupported-operation]
        for ring, (st, load, _) in zip(rings, pipes, strict=True)
        if gluon_ops.read_in_place(st) is load
    }
    names = {
        cast("ast.Name", st.targets[0]).id: ring
        for ring, (st, _, _) in zip(rings, pipes, strict=True)
        if ring in operand
    }
    dots = _slot_dots(loop.body, names)
    # Another MMA reading a slot in place would read it after its refill.
    _synchronous(loop.body, names.keys(), dots)
    mma = any(
        _is_tl_call(c, frozenset(["tmem_dot", "tmem_dot_scaled"]), _MODULES)
        and _names(c) & names.keys()
        for s in loop.body
        for c in ast.walk(s)
    )
    asynchronous = {names[a.args[0].id] for d in dots for a in d.args[:2]}  # pyrefly: ignore [missing-attribute]
    needed = [s for s in loop.body if any(s in ss for *_, ss in pipes)]
    # A slot read once its step's MMAs or loads complete is free then (Triton's
    # S - 1 buffers); an asynchronous MMA's frees one step later.
    slots = {ring: S if ring in asynchronous else S - 1 for ring in rings}
    # The slots a step reads and fills S - 1 steps ahead: indices the loop carries
    # and wraps (Triton's), no modulo per step; by (slots, first value).
    counters: dict[tuple[int, int], str] = {}

    def slot(ring: str, ahead: int) -> str:
        key = (slots[ring], ahead % slots[ring])
        return counters.setdefault(key, f"_helion_pipe{n}_s{len(counters)}")

    def issue(at: str, step: int | None, suffix: str, alloc: bool) -> list[ast.stmt]:
        """The copies of step number ``step`` (the loop's: None; ``iv`` = ``at``)."""
        renames = {v: v + suffix for v in {iv.id, *_stored_names(needed)}}
        out = [statement_from_string(f"{iv.id}{suffix} = {at}")]
        out += [ast_rename(cast("ast.stmt", clone_ast(s)), renames) for s in needed]
        for ring, (_, load, _) in zip(rings, pipes, strict=True):
            ptr, mask = (
                ast_rename(cast("ast.expr", clone_ast(a)), renames)
                for a in _load_args(load)[:2]
            )
            if alloc:
                out.append(statement_from_string(
                    f"{ring} = {G}.pipe_alloc({{p}}, {{m}}, {slots[ring]}, {{o}}, {ring in asynchronous})", p=ptr, m=mask,
                    o=operand.get(ring, ast.Constant(None)),
                ))  # fmt: skip
            to = slot(ring, S - 1) if step is None else step % slots[ring]
            put = f"{G}.pipe_put({ring}, {{p}}, {{m}}, {iv.id}{suffix} < {stop}, {to})"
            out.append(statement_from_string(put, p=ptr, m=mask))
            cast("ast.Call", cast("ast.Expr", out[-1]).value).keywords = [
                k for k in load.keywords if k.arg in _CACHE_KEYS
            ]
        return [*out, statement_from_string(f"{G}.pipe_commit()")]

    for ring, (st, load, _) in zip(rings, pipes, strict=True):
        take = _call(
            "pipe_take",
            [_name(ring), _name(slot(ring, 0)), *_load_args(load)],  # pyrefly: ignore [bad-argument-type]
        )
        take.func = cast("ast.expr", expr_from_string(f"{G}.pipe_take"))
        take.keywords = [k for k in load.keywords if k.arg in _CACHE_KEYS]
        st.value = cast("ast.expr", _replaced(st.value, load, take))
    for d in dots:
        # Asynchronous, the slots freed on ``freed`` per step, beside the dot's
        # own completion (its result's read waits for that).
        if _given(d, "own") is None:
            d.args.append(d.args[_arg_index(d, "done")])
        for name, value in (
            ("done", _name(freed)),
            ("count", _name(index)),
            ("S", ast.Constant(S)),
            ("SYNC", ast.Constant(False)),
        ):
            d.args[_arg_index(d, name)] = value
    steps = f"({stop} - {first} + {stride} - 1) // {stride}"
    loop.body = [
        *([statement_from_string(f"{index} = ({iv.id} - {first}) // {stride}")] if dots else []),
        statement_from_string(f"{G}.pipe_wait({S - 2}, {mma})"),
        *loop.body,
        *([statement_from_string(f"{G}.pipe_release({freed}, {index}, {S})")] if dots else []),
        *issue(f"{iv.id} + {S - 1} * {stride}", None, f"_pipe{n}", False),
        *(statement_from_string(f"{c} = tl.where({c} == {k - 1}, 0, {c} + 1)") for (k, _), c in counters.items()),
    ]  # fmt: skip
    lb, ub, step = range_bounds(call.args, ast.Constant(0), ast.Constant(1))
    return [
        *(statement_from_string(f"{x} = {{v}}", v=v) for x, v in ((first, lb), (stop, ub), (stride, step))),
        *([statement_from_string(f"{freed} = {ALIAS}.ring_barriers({S}, {len(dots)})")] if dots else []),
        *(st for k in range(S - 1) for st in issue(f"{first} + {k} * {stride}", k, f"_pipe{n}_{k}", k == 0)),
        *(statement_from_string(f"{c} = {start}") for (_, start), c in counters.items()),
        loop,
        statement_from_string(f"{G}.pipe_wait(0, False)"),
        *([statement_from_string(f"{G}.pipe_release({freed}, {steps}, {S}, True)")] if dots else []),
    ]  # fmt: skip


_CACHE_KEYS = ("cache_modifier", "eviction_policy")


_Node = TypeVar("_Node", bound=ast.AST)


def _replaced(tree: _Node, old: ast.AST, new: ast.expr) -> _Node:
    class Replace(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.AST:
            return new if node is old else self.generic_visit(node)

    return cast("_Node", Replace().visit(tree))


def _load_args(load: ast.Call) -> list[ast.expr]:
    """A ``tl.load``'s pointer, mask and other (None if not given), positional
    or keyword."""
    names = ["pointer", "mask", "other"]
    given = dict(zip(names, load.args, strict=False))
    given.update({k.arg: k.value for k in load.keywords if k.arg in names})  # pyrefly: ignore [no-matching-overload]
    return [given.get(name, ast.Constant(None)) for name in names]


def _plan(load: ast.AST) -> gluon_ops.LoadPlan | None:
    """A load's ``gluon_ops.dot_input`` (``plan_load`` put it on the load's code)."""
    return cast("gluon_ops.LoadPlan | None", getattr(load, "_plan", None))


def _slot_dots(body: list[ast.stmt], names: Collection[str]) -> list[ast.Call]:
    """The asynchronous tcgen05 dots (``SYNC`` false: a loop's,
    ``gluon_ops.codegen_tmem_dot``) whose two operands are pipelined loads read
    in place (``names``) only such dots read."""
    calls = [n for s in body for n in ast.walk(s) if isinstance(n, ast.Call)]
    # The calls each name is an argument of.
    uses = {
        v: {
            id(c)
            for c in calls
            for a in c.args
            if isinstance(a, ast.Name) and a.id == v
        }
        for v in names
    }
    dots = [
        c
        for c in calls
        if _is_tl_call(c, frozenset(["tmem_dot"]), _MODULES)
        and not cast("ast.Constant", _arg(c, "SYNC")).value
        and all(
            _is_tl_call(a, frozenset(["stage"]), _MODULES)
            and isinstance(a.args[0], ast.Name)  # pyrefly: ignore [missing-attribute]
            and a.args[0].id in names  # pyrefly: ignore [missing-attribute]
            for a in c.args[:2]
        )
    ]
    while True:
        staged = {id(a) for c in dots for a in c.args[:2]}
        ok = {v for v in names if uses[v] <= staged}
        kept = [c for c in dots if all(a.args[0].id in ok for a in c.args[:2])]  # pyrefly: ignore [missing-attribute]
        if len(kept) == len(dots):
            return dots
        dots = kept


def _is_mma(statement: ast.stmt) -> bool:
    """Whether ``statement`` issues a tcgen05 MMA (its operands named for the
    read that frees them, ``gluon_ops.acc_get``, or not)."""
    return isinstance(statement, ast.Expr | ast.Assign) and _is_tl_call(
        statement.value, frozenset(["tmem_dot", "tmem_dot_scaled"]), _MODULES
    )


def _pure(statement: ast.stmt) -> bool:
    """Whether ``statement`` assigns pure calls."""
    return isinstance(statement, ast.Assign) and all(
        _effect_kind(c) == "pure"
        for c in ast.walk(statement.value)
        if isinstance(c, ast.Call)
    )


def _defining(body: list[ast.stmt], names: set[str]) -> list[ast.stmt] | None:
    """The pure assignments of ``body`` the values of ``names`` depend on, in order;
    None if one of them is not pure."""
    kept = _slice(body, names)
    return kept if all(map(_pure, kept)) else None


def _inputs(names: set[str], statements: list[ast.stmt], var: str) -> set[str]:
    """What ``names`` and their defining ``statements`` (``_defining``) read from
    outside them, but the loop variable ``var``."""
    return (names | _all_names(statements)) - _stored_names(statements) - {var}
