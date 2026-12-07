"""The guarded packets of a companion task: nothing for a row that stores
nothing, and a row's loads first.

A producer that reads rows through device addresses walks a thread's packets
of a row one lane at a time, each packet under the run-time checks of its
address (``cute_pointer_packets``)::

    for lane in range(N):
        <index arithmetic>
        if <guard>:
            packet = cute.arch.load(<pointer>, <vector>)
            <stores of the packet>
        else:
            <the element-wise form>

A task space is sized for the rows a launch may hold, and a launch with fewer
still runs the tasks past them.  Their guard fails for every lane, so every
lane walks the element-wise form with each element masked off: some thousand
instructions of a warp per row, which the worklist's first tiles wait for.
Where a mask of the guard also masks every store of the element-wise form,
the loop stores nothing without it and goes under that mask
(``skip_rows_that_store_nothing``)::

    if <mask>:
        for lane in range(N):
            ...

A lane's stores follow its load, so a thread keeps one load in flight.  As a
kernel of its own the producer gives a row as many threads as its config
names; a companion warp has 32, and a row read over a link then takes one
round trip per packet of a thread.  ``cute_lane_unroll = U`` asks for the
loads of ``U`` lanes ahead of the first lane's stores
(``unroll_lane_loads.py``), but that pass moves no load from under a guard:
for this loop the knob changes nothing.  This module gives the task the order
the knob names::

    for lane_block in range(N // U):
        lane_loads = []
        for lane_copy in cutlass.range_constexpr(U):
            lane = lane_block * U + lane_copy
            <index arithmetic>
            lane_loads.append(cute.arch.load(
                <pointer> if <guard> else <anchor pointer>, <vector>))
        for lane_copy in cutlass.range_constexpr(U):
            lane = lane_block * U + lane_copy
            <index arithmetic>
            if <guard>:
                packet = lane_loads[lane_copy]
                <stores of the packet>
            else:
                <the element-wise form>

A lane whose guard fails loads a packet from the anchor, an aligned address
every thread of the launch may read (the launch state), and never uses it:
the spelling of a masked packet load (``emitters/lane_packets.py``).  The
order is the tile program's, in which a tile's load precedes everything after
it for the whole tile; the guard, the index arithmetic and the pointer are
register arithmetic, evaluated again where they are needed.

A row then costs its warp the round trips of its loads, one after another:
the row's address, then its packets, which wait for the address.  A thread
that has the registers keeps several rows of a ticket in flight
(``keep_rows_in_flight``): the task takes ``R`` consecutive rows, reads what
every one of them reads ahead of its loop (the addresses), then issues every
row's packets, then runs every row's stores::

    states = []
    for row in cutlass.range_constexpr(R):
        <what the task computes and reads ahead of the loop, for row ``pid + row``>
        states.append([<the names it bound>])
    packets = []
    for row in cutlass.range_constexpr(R):
        <the names of states[row]>
        lane_loads = []
        <the block's loads>
        packets.append(lane_loads)
    for row in cutlass.range_constexpr(R):
        <the names of states[row]>
        lane_loads = packets[row]
        if <mask>:
            <the block's stores>

The tasks of a launch are the blocks of the producer's own grid, which run
in no order: a row's loads may stand ahead of another row's stores.  A row
whose mask fails loads its packets from the anchor.

A task that is no such block still starts with what it computes and reads
(its *head*: a row's bounds, its address, for a mover of one word a thread
the word itself) and ends with what it stores.  Its rows are kept in flight
by the depth of their loads: a load that needs nothing loaded is in the
first pass, a load at an address another load returned in the pass behind
that one, and what the head computes from a pass's loads is computed in the
next, behind every row's loads of that pass::

    states_1 = []
    for row in cutlass.range_constexpr(R):
        <the head's first loads, and what they need, for row ``pid + row``>
        states_1.append([<the names bound>])
    states_2 = []
    for row in cutlass.range_constexpr(R):
        <the names of states_1[row]>
        <the loads at what the first returned, and what they need>
        states_2.append([<the names bound>])
    ...
    for row in cutlass.range_constexpr(R):
        <the names of every pass>
        <what the head computes from its last loads>
        <what the task does behind its head>

The loop is matched as rendered source and rewritten only when every piece
is what this docstring names.  Any other task is returned as it is: it runs
its rows as the kernel on its own does, and the knob means there what it
means for that kernel.

The tasks past the rows a launch holds store nothing, and they are seldom
scattered: the rows are a prefix of the tasks, or of each plane of a slab
whose planes are sized for the rows one of them may hold.  A task then
carries the proof in its first statements, a mask ``index < bound`` over
everything it stores whose index is the task's place in its plane and whose
bound is the same for the tasks of a plane: from a task whose mask is off to
the end of its plane no task stores anything.  ``idle_end_function`` reads
that off the task and writes the function a companion warp asks before it
runs a ticket (``companion_device.py``, Idle tails), so the tickets of such
tasks cost the launch a claim for all of them instead of a claim and a count
each.
"""

from __future__ import annotations

import ast
import collections
import dataclasses
import re

from ...autotuner.config_spec import _CUTE_LANE_UNROLL_CHOICES

# Unrolled lanes: the knob's choices, deepest first.
_DEPTHS = sorted(
    (depth for depth in _CUTE_LANE_UNROLL_CHOICES if depth > 1), reverse=True
)
# The lists of ``unroll_lane_loads.py``: where that pass fired, the knob is
# served.
_UNROLLED = "_lane_unroll_loads_"
# Calls of register arithmetic: casts, comparisons and the thread's index.
_ARITHMETIC = re.compile(
    r"^(?:cutlass\.(?:Int|Uint|Float|BFloat|Boolean)\w*|operator\.\w+|min|max|"
    r"cute\.arch\.thread_idx|cute\.arch\.lane_idx)$"
)
_MAKE_POINTER = "cute.make_ptr"
_LOAD = "cute.arch.load"
_VECTOR_TYPE = "ir.VectorType.get"
_RANGES = ("range", "cutlass.range_constexpr")


def _calls(node: ast.AST) -> list[ast.Call]:
    return [call for call in ast.walk(node) if isinstance(call, ast.Call)]


def _is_arithmetic(node: ast.AST) -> bool:
    return all(
        _ARITHMETIC.match(ast.unparse(call.func)) is not None for call in _calls(node)
    )


def _pointer_base(pointer: ast.expr) -> ast.Call | None:
    """The ``cute.make_ptr(element, address, space)`` of a pointer that is
    register arithmetic around that one call."""
    bases = [
        call for call in _calls(pointer) if ast.unparse(call.func) == _MAKE_POINTER
    ]
    if len(bases) != 1 or len(bases[0].args) != 3 or bases[0].keywords:
        return None
    (base,) = bases
    others = all(
        _ARITHMETIC.match(ast.unparse(call.func)) is not None
        for call in _calls(pointer)
        if call is not base
    )
    constant = not _calls(base.args[0]) and not _calls(base.args[2])
    return base if others and constant else None


def _names(node: ast.AST, context: type[ast.expr_context]) -> set[str]:
    return {
        name.id
        for name in ast.walk(node)
        if isinstance(name, ast.Name) and isinstance(name.ctx, context)
    }


def _guarded_load(loop: ast.For) -> ast.Call | None:
    """The packet load of ``loop`` when it is the lane loop of the module
    docstring."""
    if not (
        not loop.orelse
        and isinstance(loop.target, ast.Name)
        and isinstance(loop.iter, ast.Call)
        and ast.unparse(loop.iter.func) == "range"
        and len(loop.iter.args) == 1
        and not loop.iter.keywords
        and isinstance(loop.iter.args[0], ast.Constant)
        and type(loop.iter.args[0].value) is int
        and isinstance(guard := loop.body[-1], ast.If)
        and guard.orelse
        and len(guard.body) > 1
    ):
        return None
    setup, load = loop.body[:-1], guard.body[0]
    if not (
        all(
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
            and _is_arithmetic(statement.value)
            for statement in setup
        )
        and _is_arithmetic(guard.test)
        and isinstance(load, ast.Assign)
        and len(load.targets) == 1
        and isinstance(load.targets[0], ast.Name)
        and isinstance(call := load.value, ast.Call)
        and ast.unparse(call.func) == _LOAD
        and len(call.args) == 2
        and not call.keywords
        and _pointer_base(call.args[0]) is not None
        and all(ast.unparse(c.func) == _VECTOR_TYPE for c in _calls(call.args[1]))
    ):
        return None
    # What moves ahead of the block's stores reads the lane, names bound
    # outside the loop and the index arithmetic of its own lane: nothing an
    # earlier lane, or its own lane's guarded body, leaves behind.
    written = _names(loop, ast.Store) - {loop.target.id}
    bound: set[str] = set()
    for statement in setup:
        assert isinstance(statement, ast.Assign)
        if _names(statement.value, ast.Load) & (written - bound):
            return None
        bound |= _names(statement.targets[0], ast.Store)
    if any(
        _names(node, ast.Load) & (written - bound) for node in (guard.test, *call.args)
    ):
        return None
    # The index arithmetic is bound once a lane, and the packet by its load.
    stores = [
        name.id
        for name in ast.walk(loop)
        if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store)
    ]
    if any(stores.count(name) != 1 for name in (*bound, load.targets[0].id)):
        return None
    # The loop moves as lines: the guard and the load are one line each, and
    # no string spans lines (its text would move with them).
    one_line: list[ast.expr | ast.stmt] = [guard.test, load]
    one_line += [
        node
        for node in ast.walk(loop)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    if any(node.lineno != node.end_lineno for node in one_line):
        return None
    return call


def _lane_loops(
    source: str, task: str
) -> tuple[ast.FunctionDef, list[tuple[ast.For, ast.Call]]]:
    """The function ``task`` of ``source`` and its lane loops, each with its
    packet load: one loop when the function is the task of the module
    docstring."""
    (function,) = (
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == task
    )
    return function, [
        (loop, load)
        for loop in ast.walk(function)
        if isinstance(loop, ast.For) and (load := _guarded_load(loop)) is not None
    ]


def _conjuncts(test: ast.expr) -> list[ast.expr]:
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return [part for value in test.values for part in _conjuncts(value)]
    return [test]


def _call_reads(call: ast.Call, pure: frozenset[str] = frozenset()) -> bool:
    """Whether ``call`` itself computes in registers or reads memory; ``pure``
    names further calls that compute in registers."""
    name = ast.unparse(call.func)
    if _ARITHMETIC.match(name) is not None or name in pure:
        return True
    if name in (_MAKE_POINTER, _LOAD, _VECTOR_TYPE):
        return True
    # ``<pointer>.load()``.
    return (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "load"
        and not call.args
        and not call.keywords
    )


def _reads(node: ast.AST, pure: frozenset[str] = frozenset()) -> bool:
    """Whether ``node`` computes in registers and reads memory, nothing more.
    ``pure`` names further calls that compute in registers."""
    return all(_call_reads(call, pure) for call in _calls(node))


def _stores_nothing_without(
    statements: list[ast.stmt], mask: str, pure: frozenset[str] = frozenset()
) -> bool:
    """Whether ``statements`` leave nothing behind while ``mask`` is false:
    they bind names to what they compute and read, and whatever else they do
    is under a test that ``mask`` is a conjunct of.  ``pure`` names calls
    that compute in registers beyond the arithmetic this module knows."""
    for statement in statements:
        if isinstance(statement, ast.Pass):
            continue
        if isinstance(statement, ast.Assign):
            if not (
                all(isinstance(target, ast.Name) for target in statement.targets)
                and _reads(statement.value, pure)
            ):
                return False
        elif isinstance(statement, ast.For):
            if not (
                not statement.orelse
                and isinstance(statement.target, ast.Name)
                and isinstance(statement.iter, ast.Call)
                and ast.unparse(statement.iter.func) in _RANGES
                and not statement.iter.keywords
                and all(_is_arithmetic(bound) for bound in statement.iter.args)
                and _stores_nothing_without(statement.body, mask, pure)
            ):
                return False
        elif isinstance(statement, ast.If):
            masked = any(
                isinstance(part, ast.Name) and part.id == mask
                for part in _conjuncts(statement.test)
            )
            if not (
                _is_arithmetic(statement.test)
                and (masked or _stores_nothing_without(statement.body, mask, pure))
                and _stores_nothing_without(statement.orelse, mask, pure)
            ):
                return False
        else:
            return False
    return True


def skip_rows_that_store_nothing(source: str, task: str) -> str:
    """``source`` with the lane loop of the function ``task`` under the masks
    of its guard without which the loop stores nothing.

    Such a mask is a name the loop does not bind, a conjunct of the guard (no
    packet without it) and of the test of everything the element-wise form
    does but compute and read.  Returns ``source`` itself when the function
    holds no such loop (or several), when the guard holds no such mask, and
    when the function reads a name the loop binds, which a skipped loop would
    leave unbound.
    """
    function, loops = _lane_loops(source, task)
    if len(loops) != 1:
        return source
    ((loop, _),) = loops
    guard = loop.body[-1]
    assert isinstance(guard, ast.If) and loop.end_lineno is not None
    bound = _names(loop, ast.Store)
    elsewhere = {
        name.id
        for name in ast.walk(function)
        if isinstance(name, ast.Name)
        and isinstance(name.ctx, ast.Load)
        and not loop.lineno <= name.lineno <= loop.end_lineno
    }
    if bound & elsewhere:
        return source
    # The masks the loop is under already, alone in its test's body.
    tested = {
        part.id
        for node in ast.walk(function)
        if isinstance(node, ast.If) and len(node.body) == 1 and node.body[0] is loop
        for part in _conjuncts(node.test)
        if isinstance(part, ast.Name)
    }
    masks = [
        part.id
        for part in _conjuncts(guard.test)
        if isinstance(part, ast.Name)
        and part.id not in bound | tested
        and _stores_nothing_without(guard.orelse, part.id)
    ]
    if not masks:
        return source
    lines = source.splitlines(keepends=True)
    pad = " " * loop.col_offset
    # No string of the loop spans lines (``_guarded_load``): its lines move.
    lines[loop.lineno - 1 : loop.end_lineno] = [
        f"{pad}if {' and '.join(dict.fromkeys(masks))}:\n",
        *(
            "    " + line if line.strip() else line
            for line in lines[loop.lineno - 1 : loop.end_lineno]
        ),
    ]
    return "".join(lines)


def _block(lines: list[str], statements: list[ast.stmt], indent: int) -> list[str]:
    """The source lines of ``statements``, with the comments between them,
    moved to ``indent`` spaces."""
    if not statements:
        return []
    own, last = statements[0].col_offset, statements[-1].end_lineno
    assert last is not None
    result = []
    for line in lines[statements[0].lineno - 1 : last]:
        text = line.rstrip()
        # A continuation line or a comment may sit left of its statement.
        cut = min(own, len(text) - len(text.lstrip()))
        result.append(" " * indent + text[cut:] if text else "")
    return result


def issue_guarded_loads_first(source: str, task: str, depth: int, anchor: str) -> str:
    """``source`` with the guarded packet loads of the function ``task``
    issued ``depth`` lanes at a time: the largest of the knob's choices
    within ``depth`` that divides the lane loop.

    ``anchor`` names an ``Int64`` address in the function's scope: readable
    bytes of a packet, aligned as one.  Returns ``source`` itself when the
    function holds no such loop (or several), when the unroll pass served the
    knob, and when no choice divides the loop.
    """
    function, loops = _lane_loops(source, task)
    lines = source.splitlines(keepends=True)
    assert function.end_lineno is not None
    if _UNROLLED in "".join(lines[function.lineno - 1 : function.end_lineno]):
        return source
    if len(loops) != 1:
        return source
    ((loop, load),) = loops
    assert isinstance(loop.iter, ast.Call) and isinstance(loop.target, ast.Name)
    trips = loop.iter.args[0]
    assert isinstance(trips, ast.Constant) and type(trips.value) is int
    lanes = trips.value
    unroll = next((u for u in _DEPTHS if u <= depth and lanes % u == 0), None)
    if unroll is None:
        return source
    guard = loop.body[-1]
    assert isinstance(guard, ast.If) and loop.end_lineno is not None
    bind = guard.body[0]
    assert isinstance(bind, ast.Assign) and isinstance(bind.targets[0], ast.Name)

    def text(node: ast.AST) -> str:
        segment = ast.get_source_segment(source, node)
        assert segment is not None
        return segment

    base = _pointer_base(load.args[0])
    assert base is not None
    element, _, space = (text(argument) for argument in base.args)
    pointer, vector = (text(argument) for argument in load.args)
    test = text(guard.test)
    packet = bind.targets[0].id
    lane = loop.target.id
    block, copy, loads = f"{lane}_block", f"{lane}_copy", f"{lane}_loads"
    used = {node.id for node in ast.walk(function) if isinstance(node, ast.Name)}
    used |= {node.arg for node in ast.walk(function) if isinstance(node, ast.arg)}
    if used & {block, copy, loads}:
        return source
    head = [
        f"    for {copy} in cutlass.range_constexpr({unroll}):",
        f"        {lane} = {block} * {unroll} + {copy}",
        *_block(lines, loop.body[:-1], 8),
    ]
    result = [
        f"for {block} in range({lanes // unroll}):",
        f"    {loads} = []",
        *head,
        (
            f"        {loads}.append({_LOAD}(({pointer}) if ({test}) else "
            f"{_MAKE_POINTER}({element}, {anchor}, {space}), {vector}))"
        ),
        *head,
        f"        if {test}:",
        f"            {packet} = {loads}[{copy}]",
        *_block(lines, guard.body[1:], 12),
        "        else:",
        *_block(lines, guard.orelse, 12),
    ]
    pad = " " * loop.col_offset
    lines[loop.lineno - 1 : loop.end_lineno] = [
        pad + line + "\n" if line else "\n" for line in result
    ]
    return "".join(lines)


def _constexpr_trips(loop: ast.stmt) -> str | None:
    """The trip count of a ``for name in cutlass.range_constexpr(count)``."""
    if not (
        isinstance(loop, ast.For)
        and not loop.orelse
        and isinstance(loop.target, ast.Name)
        and isinstance(loop.iter, ast.Call)
        and ast.unparse(loop.iter.func) == _RANGES[1]
        and len(loop.iter.args) == 1
        and not loop.iter.keywords
        and isinstance(loop.iter.args[0], ast.Constant)
        and type(loop.iter.args[0].value) is int
    ):
        return None
    return ast.unparse(loop.iter.args[0])


def _binds_what_it_reads(
    statements: list[ast.stmt], bound: set[str], seen: set[str]
) -> bool:
    """Whether ``statements`` read no name of ``bound`` (the names they bind)
    ahead of binding it on every path: run a second time, they see nothing
    of the first.  ``seen`` holds the names bound on the way in and gains
    those bound on the way out."""
    for statement in statements:
        if isinstance(statement, ast.Pass):
            continue
        if isinstance(statement, (ast.Assign, ast.Expr)):
            targets = statement.targets if isinstance(statement, ast.Assign) else []
            if any(
                _names(node, ast.Load) & (bound - seen)
                for node in (statement.value, *targets)
            ):
                return False
            for target in targets:
                seen |= _names(target, ast.Store)
        elif isinstance(statement, ast.For):
            if statement.orelse or _names(statement.iter, ast.Load) & (bound - seen):
                return False
            # What a loop binds stays its own: it may not run.
            inner = seen | _names(statement.target, ast.Store)
            if not _binds_what_it_reads(statement.body, bound, inner):
                return False
        elif isinstance(statement, ast.If):
            if _names(statement.test, ast.Load) & (bound - seen):
                return False
            taken, other = set(seen), set(seen)
            if not (
                _binds_what_it_reads(statement.body, bound, taken)
                and _binds_what_it_reads(statement.orelse, bound, other)
            ):
                return False
            seen |= taken & other
        else:
            return False
    return True


@dataclasses.dataclass
class _Flight:
    """The pieces of a task ``keep_rows_in_flight`` reorders."""

    preamble: list[ast.stmt]
    mask: ast.If | None
    block: ast.For
    packets: ast.Assign
    issue: ast.For
    use: ast.For


def _excerpt(statement: ast.stmt) -> str:
    line = ast.unparse(statement).splitlines()[0]
    return f"line {statement.lineno}: {line[:80]}"


def _flight(
    function: ast.FunctionDef, pure: frozenset[str] = frozenset()
) -> _Flight | str:
    """``function`` as the pieces ``keep_rows_in_flight`` reorders, or why it
    is not of that form.  ``pure`` names the module's helpers that compute in
    registers (``_python_mods``)."""
    if not function.args.args:
        return "the task takes no program id"
    *preamble, last = function.body
    mask = None
    if isinstance(last, ast.If) and not last.orelse and len(last.body) == 1:
        mask, last = last, last.body[0]
    if not (
        isinstance(last, ast.For)
        and not last.orelse
        and isinstance(last.target, ast.Name)
    ):
        return (
            "the task does not end with its lane loop, alone or under one "
            f"mask that has no else ({_excerpt(last)})"
        )
    if ast.unparse(last.iter) != "range(1)" or len(last.body) != 3:
        return (
            "the lane loop is not one block of loads-first lanes, which "
            "`issue_guarded_loads_first` leaves where `cute_lane_unroll` "
            f"covers a thread's guarded packets ({_excerpt(last)})"
        )
    packets, issue, use = last.body
    if not (
        isinstance(packets, ast.Assign)
        and len(packets.targets) == 1
        and isinstance(packets.targets[0], ast.Name)
        and ast.unparse(packets.value) == "[]"
        and _constexpr_trips(issue) is not None
        and _constexpr_trips(issue) == _constexpr_trips(use)
    ):
        return (
            "the block of lanes is not a list of packets, the loop of their "
            f"loads and the loop of their stores ({_excerpt(packets)})"
        )
    assert isinstance(issue, ast.For) and isinstance(use, ast.For)
    loads = packets.targets[0].id
    *head, append = issue.body
    for statement in head:
        if not (
            isinstance(statement, ast.Assign)
            and all(isinstance(target, ast.Name) for target in statement.targets)
            and _is_arithmetic(statement.value)
        ):
            return (
                "the loads' loop holds more than index arithmetic ahead of "
                f"its load ({_excerpt(statement)})"
            )
    if not (
        isinstance(append, ast.Expr)
        and isinstance(call := append.value, ast.Call)
        and ast.unparse(call.func) == f"{loads}.append"
        and len(call.args) == 1
        and not call.keywords
        and _reads(call.args[0])
    ):
        return f"the loads' loop does not end with one load ({_excerpt(append)})"
    # The stores' loop computes a lane's indices again: it reads nothing
    # the loads' loop left behind but the packets.
    if [ast.unparse(statement) for statement in use.body[: len(head)]] != [
        ast.unparse(statement) for statement in head
    ]:
        return (
            "the stores' loop does not start with the index arithmetic of "
            f"the loads' loop ({_excerpt(use)})"
        )
    if mask is not None and not _is_arithmetic(mask.test):
        return f"the mask of the lane loop is no register arithmetic ({_excerpt(mask)})"
    if mask is not None:
        # Every row's loads are issued ahead of every row's mask.  A lane
        # whose guard is off points its load at the anchor, and so does every
        # lane of a row whose mask is off where the guard holds the mask (as
        # it holds the masks ``skip_rows_that_store_nothing`` lifts out of
        # it).  Under any other mask a row that is off would read at its
        # lanes' addresses, which the task as written never does.
        load = call.args[0]
        pointer = load.args[0] if isinstance(load, ast.Call) and load.args else None
        guard = (
            {ast.unparse(part) for part in _conjuncts(pointer.test)}
            if isinstance(pointer, ast.IfExp)
            else set()
        )
        if not {ast.unparse(part) for part in _conjuncts(mask.test)} <= guard:
            return (
                "the mask of the lane loop is not part of the guard of its "
                "loads: a row the mask turns off would still read at its "
                f"lanes' addresses ({_excerpt(mask)})"
            )
    for statement in preamble:
        if not (
            isinstance(statement, ast.Assign)
            and all(isinstance(target, ast.Name) for target in statement.targets)
            and _reads(statement.value, pure)
            and not any(
                isinstance(node, ast.Constant) and isinstance(node.value, str)
                for node in ast.walk(statement)
            )
        ):
            return (
                "a statement ahead of the lane loop is no assignment of "
                "names that only computes and reads, and every row runs "
                f"what stands there ahead of every row's loads ({_excerpt(statement)})"
            )
    # A row's pass over each piece starts from nothing the row before it
    # left in a name: the pieces run once per row, in one scope.
    pieces: list[tuple[str, list[ast.stmt]]] = [
        ("the statements ahead of the lane loop", preamble),
        ("the loads' loop", [issue]),
        ("the stores' loop", [use]),
    ]
    for name, piece in pieces:
        if not _binds_what_it_reads(
            piece, _names(ast.Module(piece, []), ast.Store), set()
        ):
            return (
                f"{name} read a name ahead of binding it, or hold a statement "
                "that is no assignment, loop or branch: run for a second row "
                "they would see the first row's"
            )
    pid = function.args.args[0].arg
    top = mask if mask is not None else last
    after = {
        name.id
        for name in ast.walk(top)
        if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Load)
    }
    if pid in after or pid in _names(function, ast.Store):
        return (
            f"the lane loop reads the program id ({pid}) or the task assigns "
            "it: only the statements ahead of the loop may read it"
        )
    lane = last.target.id.removesuffix("_block")
    used = {node.id for node in ast.walk(function) if isinstance(node, ast.Name)}
    used |= {node.arg for node in ast.walk(function) if isinstance(node, ast.arg)}
    if used & {f"{lane}_row", f"{lane}_row_states", f"{lane}_row_loads"}:
        return f"the task uses a name of the rows' pass ({lane}_row...)"
    return _Flight(
        preamble=preamble, mask=mask, block=last, packets=packets, issue=issue, use=use
    )


def _task_function(source: str, task: str) -> ast.FunctionDef:
    (function,) = (
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == task
    )
    return function


# Python's modulo in registers (``integer_helpers.python_mod``), by the module
# and the name a rendered kernel imports it from.
_PYTHON_MOD = ("helion._compiler.cute.integer_helpers", "python_mod")


def _python_mods(module: ast.Module) -> frozenset[str]:
    """The names ``module`` imports Python's modulo under."""
    return frozenset(
        alias.asname or alias.name
        for node in module.body
        if isinstance(node, ast.ImportFrom) and node.module == _PYTHON_MOD[0]
        for alias in node.names
        if alias.name == _PYTHON_MOD[1]
    )


# The names of the rows' pass over a task without a block of lanes.
_ROW = "_helion_companion_row"
_ROW_STATES = "_helion_companion_row_states"


def _loads(node: ast.AST) -> bool:
    """Whether ``node`` reads memory."""
    return any(
        ast.unparse(call.func) == _LOAD
        or (isinstance(call.func, ast.Attribute) and call.func.attr == "load")
        for call in _calls(node)
    )


@dataclasses.dataclass
class _Straight:
    """The pieces of a task without a block of loads-first lanes that
    ``keep_rows_in_flight`` reorders (module docstring): its head, the pass
    each statement of the head runs in (1 for the first; the pass behind the
    last load's holds what the head computes from the last loads) and the
    statements behind the head."""

    head: list[ast.Assign]
    passes: list[int]
    tail: list[ast.stmt]


def _straight(
    function: ast.FunctionDef, pure: frozenset[str] = frozenset()
) -> _Straight | str:
    """``function`` as a head that computes and reads and what it does behind
    it, or why its rows are not kept in flight by the depth of the head's
    loads."""
    if not function.args.args:
        return "the task takes no program id"
    pid = function.args.args[0].arg
    head: list[ast.Assign] = []
    for statement in function.body:
        if not (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
            and _reads(statement.value, pure)
            and not any(
                isinstance(node, ast.Constant) and isinstance(node.value, str)
                for node in ast.walk(statement)
            )
        ):
            break
        head.append(statement)
    tail = function.body[len(head) :]
    if not tail or not any(_loads(statement.value) for statement in head):
        return (
            "the task does not start with names bound to what it reads and "
            "end with something else: no load of a row stands ahead of what "
            "the task stores"
        )
    after = ast.Module(tail, [])
    if pid in _names(after, ast.Load) or pid in _names(function, ast.Store):
        return (
            f"the task reads its program id ({pid}) behind its first loads, "
            "or assigns it"
        )
    pieces: list[tuple[str, list[ast.stmt]]] = [
        ("its head", [*head]),
        ("what follows its head", tail),
    ]
    for name, piece in pieces:
        if not _binds_what_it_reads(
            piece, _names(ast.Module(piece, []), ast.Store), set()
        ):
            return (
                f"{name} reads a name ahead of binding it, or holds a statement "
                "that is no assignment, loop or branch: run for a second row "
                "it would see the first row's"
            )
    bound = [name for statement in head for name in _names(statement, ast.Store)]
    if len(set(bound)) != len(bound):
        # The passes reorder the head: a name has one value in it.
        return "the task's head binds a name twice"
    used = {node.id for node in ast.walk(function) if isinstance(node, ast.Name)}
    used |= {node.arg for node in ast.walk(function) if isinstance(node, ast.arg)}
    if any(name.startswith(_ROW) for name in used):
        return f"the task uses a name of the rows' pass ({_ROW}...)"
    # A load runs in the pass of its depth: one more than the deepest load
    # it needs.  What is computed from a pass's loads waits for them, so it
    # runs in the next pass, behind every row's loads of that one.
    depth: dict[str, int] = {}
    passes = []
    for statement in head:
        needs = max(
            (depth.get(name, 0) for name in _names(statement.value, ast.Load)),
            default=0,
        )
        loads = _loads(statement.value)
        assert isinstance(statement.targets[0], ast.Name)
        depth[statement.targets[0].id] = needs + loads
        passes.append(needs + 1)
    return _Straight(head=head, passes=passes, tail=tail)


def _keep_straight_rows_in_flight(
    source: str, function: ast.FunctionDef, form: _Straight, rows: int
) -> str:
    """``keep_rows_in_flight`` for a task of the form ``_straight`` names."""
    pid = function.args.args[0].arg
    own = re.compile(rf"\b{re.escape(pid)}\b")
    each = f"for {_ROW} in cutlass.range_constexpr({rows}):"
    last = max(form.passes)
    # The pass behind the last loads holds no load: it is the tail's.
    loading = [
        number
        for number in range(1, last + 1)
        if any(
            _loads(statement.value)
            for statement, at in zip(form.head, form.passes, strict=True)
            if at == number
        )
    ]
    final: list[ast.stmt] = [
        statement
        for statement, at in zip(form.head, form.passes, strict=True)
        if at > loading[-1]
    ]
    result: list[str] = []
    # Where a pass left a name of the head: its list and the name's place.
    kept: dict[str, str] = {}

    def restore(statements: list[ast.stmt]) -> list[str]:
        """A row's names of the passes before, those ``statements`` read."""
        read = _names(ast.Module(statements, []), ast.Load)
        return [f"    {name} = {place}" for name, place in kept.items() if name in read]

    for number in loading:
        # The passes without a load of their own run with the next load's.
        low = loading[loading.index(number) - 1] if number != loading[0] else 0
        statements: list[ast.stmt] = [
            statement
            for statement, at in zip(form.head, form.passes, strict=True)
            if low < at <= number
        ]
        names = []
        for statement in statements:
            assert isinstance(statement, ast.Assign)
            assert isinstance(statement.targets[0], ast.Name)
            names.append(statement.targets[0].id)
        states = f"{_ROW_STATES}_{number}"
        result += [
            f"{states} = []",
            each,
            *restore(statements),
            *(
                "    " + own.sub(f"({pid} + {_ROW})", ast.unparse(statement))
                for statement in statements
            ),
            f"    {states}.append([{', '.join(names)}])",
        ]
        kept |= {name: f"{states}[{_ROW}][{index}]" for index, name in enumerate(names)}
    lines = source.splitlines(keepends=True)
    result += [
        each,
        *restore([*final, *form.tail]),
        *(
            "    " + own.sub(f"({pid} + {_ROW})", ast.unparse(statement))
            for statement in final
        ),
        *_block(lines, form.tail, 4),
    ]
    assert function.end_lineno is not None
    pad = " " * function.body[0].col_offset
    lines[form.head[0].lineno - 1 : function.end_lineno] = [
        pad + line + "\n" if line else "\n" for line in result
    ]
    return "".join(lines)


def rows_in_flight_refusal(source: str, task: str) -> str | None:
    """Why ``keep_rows_in_flight`` leaves the function ``task`` of ``source``
    as it is (``cute_companion_rows`` then runs its rows one after another),
    or None for a task whose rows it keeps in flight."""
    function = _task_function(source, task)
    pure = _python_mods(ast.parse(source))
    form = _flight(function, pure)
    if not isinstance(form, str):
        return None
    straight = _straight(function, pure)
    return f"{form}; and {straight}" if isinstance(straight, str) else None


def keep_rows_in_flight(source: str, task: str, rows: int) -> str:
    """``source`` with the function ``task`` running ``rows`` consecutive
    tasks, the first of them its program id, every load of them issued ahead
    of the first one's stores (the module docstring's last form).

    The function must be one the two rewrites above left as a preamble that
    computes and reads, then one block of loads-first lanes, under a mask or
    not; its program id (its first parameter) must be read by the preamble
    alone, and no piece may read a name it binds ahead of binding it (the
    rows share the function's scope).  A function without such a block that
    starts with what it computes and reads keeps the loads of that head in
    flight, by their depth (``_straight``).  Returns ``source`` itself for
    any other function (``rows_in_flight_refusal`` says what it lacks): its
    caller then runs the tasks one after another.
    """
    if rows == 1:
        return source
    function = _task_function(source, task)
    pure = _python_mods(ast.parse(source))
    form = _flight(function, pure)
    if isinstance(form, str):
        straight = _straight(function, pure)
        if isinstance(straight, str):
            return source
        return _keep_straight_rows_in_flight(source, function, straight, rows)
    preamble, mask, last = form.preamble, form.mask, form.block
    packets, issue, use = form.packets, form.issue, form.use
    assert isinstance(last.target, ast.Name)
    assert isinstance(packets.targets[0], ast.Name)
    block, loads = last.target.id, packets.targets[0].id
    pid = function.args.args[0].arg
    top = mask if mask is not None else last
    assert top.end_lineno is not None
    lane = block.removesuffix("_block")
    row, states, flight = f"{lane}_row", f"{lane}_row_states", f"{lane}_row_loads"
    names: list[str] = []
    for statement in preamble:
        assert isinstance(statement, ast.Assign)
        names += [
            target.id for target in statement.targets if isinstance(target, ast.Name)
        ]
    bound = list(dict.fromkeys(names))
    lines = source.splitlines(keepends=True)
    own = re.compile(rf"\b{re.escape(pid)}\b")

    def of_row(line: str) -> str:
        code, mark, comment = line.partition("#")
        return own.sub(f"({pid} + {row})", code) + mark + comment

    each = f"for {row} in cutlass.range_constexpr({rows}):"
    restore = [
        f"    {name} = {states}[{row}][{index}]" for index, name in enumerate(bound)
    ]
    result = [
        f"{states} = []",
        each,
        *(of_row(line) for line in _block(lines, preamble, 4)),
        f"    {states}.append([{', '.join(bound)}])",
        f"{flight} = []",
        each,
        *restore,
        f"    {block} = 0",
        *_block(lines, [packets, issue], 4),
        f"    {flight}.append({loads})",
        each,
        *restore,
        f"    {block} = 0",
        f"    {loads} = {flight}[{row}]",
    ]
    if mask is None:
        result += _block(lines, [use], 4)
    else:
        segment = ast.get_source_segment(source, mask.test)
        assert segment is not None and "\n" not in segment
        result += [f"    if {segment}:", *_block(lines, [use], 8)]
    first = preamble[0].lineno if preamble else top.lineno
    pad = " " * function.body[0].col_offset
    lines[first - 1 : top.end_lineno] = [
        pad + line + "\n" if line else "\n" for line in result
    ]
    return "".join(lines)


# Integer conversions that keep a task's number (it is not negative and fits
# 31 bits).
_INDEX_CASTS = ("cutlass.Int32", "cutlass.Int64", "cutlass.Uint32", "cutlass.Uint64")
# ``operator`` comparisons that read ``index < bound`` or ``index <= bound``:
# whether the index is the second operand.
_PREFIX_COMPARISONS = {
    "operator.lt": False,
    "operator.le": False,
    "operator.gt": True,
    "operator.ge": True,
}
# How a value depends on the task ``t`` it is computed for (``_TaskValues``):
# the kind, and the tasks of a plane for the kinds that have one.
_Dependence = tuple[str | None, int]
_FIXED: _Dependence = ("fixed", 0)
_TASK: _Dependence = ("task", 0)
_UNKNOWN: _Dependence = (None, 0)


def _join(parts: list[_Dependence]) -> _Dependence:
    """What a value computed from ``parts`` depends on: nothing, or the plane
    of the task where every part depends on at most that."""
    if any(kind not in ("fixed", "plane") for kind, _ in parts):
        return _UNKNOWN
    planes = {plane for kind, plane in parts if kind == "plane"}
    if len(planes) > 1:
        return _UNKNOWN
    return ("plane", planes.pop()) if planes else _FIXED


class _TaskValues:
    """The names a task function binds ahead of everything else it does (its
    *head*: single assignments, each name bound once in the function), and how
    each depends on the task ``t`` the function runs, ``0 <= t < tasks``:

    * ``fixed``: not at all (constants, the launch's arguments, what the
      launch's memory holds at a fixed place);
    * ``task``: it is ``t``;
    * ``local`` with a plane of ``P`` tasks: it is ``t % P``;
    * ``plane`` with ``P``: it is a function of ``t // P`` alone;
    * unknown otherwise (a thread's lane, anything this class does not read).

    Memory counts as fixed: a producer reads no allocation another root of
    its launch stores (``companion_pipeline.py``)."""

    def __init__(
        self, module: ast.Module, function: ast.FunctionDef, tasks: int
    ) -> None:
        self.tasks = tasks
        self.mods = _python_mods(module)
        self.parameters = [argument.arg for argument in function.args.args]
        stores = collections.Counter(
            name.id
            for name in ast.walk(function)
            if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store)
        )
        self.head: dict[str, ast.Assign] = {}
        for statement in function.body:
            if not (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(target := statement.targets[0], ast.Name)
            ):
                break
            if stores[target.id] == 1 and target.id not in self.parameters:
                self.head[target.id] = statement
        # Names the function binds that the head does not explain.
        self.opaque = set(stores) - set(self.head)
        # In the head's order: a value reads the names bound before it.
        self.integers: dict[str, int] = {}
        self.depends: dict[str, _Dependence] = {}
        for name, statement in self.head.items():
            integer = self._integer(statement.value)
            if integer is not None:
                self.integers[name] = integer
            self.depends[name] = self._of(statement.value)

    def _integer(self, node: ast.expr) -> int | None:
        """``node`` as an integer the source states."""
        if isinstance(node, ast.Constant):
            return node.value if type(node.value) is int else None
        if isinstance(node, ast.Name):
            return self.integers.get(node.id)
        if (
            isinstance(node, ast.Call)
            and ast.unparse(node.func) in _INDEX_CASTS
            and len(node.args) == 1
            and not node.keywords
        ):
            return self._integer(node.args[0])
        return None

    def _split(self, remainder: bool, divisor: ast.expr) -> _Dependence:
        """``t % divisor`` (``remainder``) or ``t // divisor``."""
        plane = self._integer(divisor)
        if plane is None or plane <= 0:
            return _UNKNOWN
        if plane >= self.tasks:
            return _TASK if remainder else _FIXED
        return ("local" if remainder else "plane", plane)

    def _of(self, node: ast.expr) -> _Dependence:
        if isinstance(node, ast.Constant):
            return _FIXED if isinstance(node.value, (int, float)) else _UNKNOWN
        if isinstance(node, ast.Name):
            if node.id in self.depends:
                return self.depends[node.id]
            if node.id in self.opaque or node.id in self.head:
                return _UNKNOWN
            return _TASK if node.id == self.parameters[0] else _FIXED
        if isinstance(node, ast.Attribute):
            return _join([self._of(node.value)])
        if isinstance(node, ast.Subscript):
            return _join([self._of(node.value), self._of(node.slice)])
        if isinstance(node, ast.BinOp):
            left = self._of(node.left)
            if left == _TASK and isinstance(node.op, (ast.Mod, ast.FloorDiv)):
                return self._split(isinstance(node.op, ast.Mod), node.right)
            return _join([left, self._of(node.right)])
        if isinstance(node, ast.UnaryOp):
            return _join([self._of(node.operand)])
        if isinstance(node, ast.BoolOp):
            return _join([self._of(value) for value in node.values])
        if isinstance(node, ast.Compare):
            return _join([self._of(part) for part in (node.left, *node.comparators)])
        if isinstance(node, ast.IfExp):
            return _join(
                [self._of(part) for part in (node.test, node.body, node.orelse)]
            )
        if not isinstance(node, ast.Call) or node.keywords:
            return _UNKNOWN
        name = ast.unparse(node.func)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "load":
            # ``<pointer>.load()``: what the launch's memory holds there.
            return _UNKNOWN if node.args else _join([self._of(node.func.value)])
        arguments = [self._of(argument) for argument in node.args]
        if name in _INDEX_CASTS and len(arguments) == 1:
            return arguments[0]
        if name in self.mods and len(arguments) == 2 and arguments[0] == _TASK:
            return self._split(True, node.args[1])
        if name in self.mods or name == _MAKE_POINTER:
            return _join(arguments)
        if _ARITHMETIC.match(name) is not None and not name.startswith("cute.arch."):
            return _join(arguments)
        return _UNKNOWN

    def prefix(self, name: str) -> int | None:
        """The tasks of a plane when the head's ``name`` is a prefix mask of
        the planes: ``name`` is ``index < bound`` (or ``<=``), the index is the
        task's place in its plane and the bound is the same for every task
        of a plane, so a task of a plane where ``name`` is false is followed
        by tasks where it is false to the plane's end.  The task space is one
        plane where the index is the task itself.  None for any other name."""
        value = self.head[name].value
        sides: tuple[ast.expr, ast.expr] | None = None
        if isinstance(value, ast.Call) and len(value.args) == 2 and not value.keywords:
            swapped = _PREFIX_COMPARISONS.get(ast.unparse(value.func))
            if swapped is not None:
                left, right = value.args
                sides = (right, left) if swapped else (left, right)
        elif isinstance(value, ast.Compare) and len(value.ops) == 1:
            if isinstance(value.ops[0], (ast.Lt, ast.LtE)):
                sides = (value.left, value.comparators[0])
            elif isinstance(value.ops[0], (ast.Gt, ast.GtE)):
                sides = (value.comparators[0], value.left)
        if sides is None:
            return None
        index, bound = (self._of(side) for side in sides)
        if index == _TASK and bound == _FIXED:
            return self.tasks
        if index[0] == "local" and bound in (_FIXED, ("plane", index[1])):
            return index[1]
        return None

    def needed(self, name: str) -> list[ast.Assign]:
        """The head's statements that compute ``name``, in their order."""
        names = {name}
        kept = []
        for bound in reversed(self.head):
            if bound in names:
                kept.append(self.head[bound])
                names |= _names(self.head[bound].value, ast.Load)
        return kept[::-1]


def idle_end_function(source: str, task: str, tasks: int, name: str) -> str | None:
    """Source of a ``@cute.jit`` function ``name`` that says where the tasks
    that store nothing end, or None where this module cannot prove it.

    The function takes the parameters of the function ``task`` of ``source``
    (the first is the task ``t``) and returns ``t`` where task ``t`` may store
    something, and otherwise the end ``e > t`` of tasks ``[t, e)`` none of
    which stores anything: the end of ``t``'s plane, at most ``tasks``.

    That is provable where a name of the task's head masks everything the
    task does but compute and read (``_stores_nothing_without``), that name
    is a prefix mask of planes of the task space (``_TaskValues.prefix``),
    and the task writes none of the tensors the name is computed from (what
    it reads of them is then what every task of the launch reads): the
    function computes the name as the task does and returns the plane's end
    where it is false."""
    module = ast.parse(source)
    (function,) = (
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == task
    )
    values = _TaskValues(module, function, tasks)
    # Whatever is neither arithmetic nor a read may write what it names.
    writers = [call for call in _calls(function) if not _call_reads(call, values.mods)]
    for mask in values.head:
        plane = values.prefix(mask)
        if plane is None or not _stores_nothing_without(
            function.body, mask, values.mods
        ):
            continue
        needed = values.needed(mask)
        read = {
            name
            for statement in needed
            for call in _calls(statement)
            if isinstance(call.func, ast.Attribute) and call.func.attr == "load"
            for name in _names(call.func.value, ast.Load)
            if name in values.parameters
        }
        if any(read & _names(call, ast.Load) for call in writers):
            continue
        pid = f"cutlass.Int32({values.parameters[0]})"
        end = f"cutlass.Int32({tasks})"
        if plane < tasks:
            size = f"cutlass.Int32({plane})"
            end = f"min(({pid} // {size} + cutlass.Int32(1)) * {size}, {end})"
        lines = [ast.unparse(statement) for statement in needed]
        lines.append(f"return {pid} if {mask} else {end}")
        body = "".join(f"    {line}\n" for line in lines)
        return f"\n\n@cute.jit\ndef {name}({', '.join(values.parameters)}):\n{body}"
    return None
