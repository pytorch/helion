"""Row values of an MPP op's results, held in registers ("lines").

``fragment_lines`` keeps a fragment group's row values in registers: a
reduction of the accumulator over its N block, element-wise ops of such
values, loop carries of them, the element loops that read them and their
stores.  This module does the same for the groups of an MPP plan whose ops
run at the threadgroup's scope (``mpp_matmul``'s cooperative ops).  The
planner is ``fragment_lines``' own; what differs is the layout: MPP chooses
which thread holds each element of a cooperative tensor, so the rows a
thread holds are read from the op's layout on the GPU
(``coop_layout.destination_elements``) and checked to lie as
``coop_layout.RowLayout`` describes, every thread holding one value per row
slot.  A line reduction then folds each thread's elements of a row in
registers, the lanes of a row by ``simd_shuffle_xor`` and the SIMD groups
of a row through a small threadgroup exchange; an element loop reads a line
at its element's row slot.

Under the kernel's ``fast_math``, which may change NaN behavior, a max or a
min line folds with MSL's own ``max`` and ``min``: no NaN tests, with the
tie-break of +0 against -0 between a row's lanes kept, so they hold one
value.

The layouts are checked when the kernel's launch is known
(:func:`publish_lines`, from ``MetalBackend.launcher_keyword_args``): a
layout that doesn't lie so, or ops over one M block whose rows lie
differently, asks for the kernel again without lines
(``MppLinesUnavailable``), which keeps the row values in the Scalar layout
as before.  The facts the MSL emission needs go into module globals, read
back by ``metal_jit``.
"""

from __future__ import annotations

import ast
from collections import Counter
import math
from typing import TYPE_CHECKING
from typing import cast

from ..ast_extension import statement_from_string
from ._constants import SIMD_WIDTH
from .coop_layout import RowElements
from .coop_layout import RowLayout
from .coop_layout import destination_elements
from .coop_layout import row_layout
from .mask_elision import MppLinesUnavailable
from .mpp_matmul import ELEMENTS
from .mpp_matmul import HOLD_LOOP
from .mpp_matmul import LINE_RED
from .mpp_matmul import LINES
from .mpp_matmul import call_name
from .mpp_registers import LANE as REGISTER_LANE
from .operand_elements import SIMDGROUP

if TYPE_CHECKING:
    from collections.abc import Callable

    from .mpp_matmul import MppPlan
    from .msl_ast_walker import EmitState

#: Module globals that carry an MPP plan's line layouts to MSL emission:
#: ``<LINES_GLOBAL_PREFIX><block> = RowLayout fields`` for each M block whose
#: rows hold lines, ``<ROWS_GLOBAL_PREFIX><gid> = (block, capacity, slots)``
#: for each group's op over such a block.
LINES_GLOBAL_PREFIX = "_METAL_MPP_LINES_"
ROWS_GLOBAL_PREFIX = "_METAL_MPP_ROWS_"
#: The threadgroup buffer of the line reductions' exchanges, sized at MSL
#: emission (``EmitState.line_exchange``).
LINE_EXCHANGE = "_mpp_lx"
#: Its bytes, known before emission (``MppPlan.line_exchange_bytes``), so
#: ``metal_jit`` counts them when it picks the reductions' scratch paths.
EXCHANGE_BYTES_GLOBAL = "_METAL_MPP_LINE_EXCHANGE_BYTES"
#: The lane and SIMD group indices the line code reads.
LINE_LANE = REGISTER_LANE
LINE_GROUP = SIMDGROUP


def publish_lines(plan: MppPlan, block_dims: tuple[int, ...], on_gpu: bool) -> None:
    """Check the layout of every op over each M block whose rows hold lines,
    on the launch's SIMD groups, and record it for MSL emission as module
    globals; raise ``MppLinesUnavailable`` where an op over the block runs
    on register operands or at a SIMD group's scope (no cooperative op over
    the threadgroup), its rows don't lie as ``coop_layout.RowLayout``
    describes, or two ops' rows lie differently."""
    from ..device_function import DeviceFunction

    threads = math.prod(block_dims)
    assert threads % SIMD_WIDTH == 0, block_dims
    simdgroups = threads // SIMD_WIDTH
    blocks = set(plan.lines.values()) | set(plan.line_seeds.values())
    statements = DeviceFunction.current().codegen.module_statements
    rows_of: dict[int, RowLayout] = {}
    for block in sorted(blocks):
        layouts: dict[int, tuple[RowLayout, RowElements]] = {}
        for group in plan.by_matmul.values():
            if group.m_block != block:
                continue
            op = plan.dest_ops.get(group.gid)
            if op is None:
                raise MppLinesUnavailable(
                    f"MPP group {group.gid} runs on registers or a SIMD group's scope"
                )
            found = row_layout(
                destination_elements(op, simdgroups, on_gpu), simdgroups, op.m
            )
            if found is None:
                raise MppLinesUnavailable(
                    f"the rows of MPP group {group.gid}'s {op.m}x{op.n} destination "
                    f"on {simdgroups} SIMD groups keep no row value per thread"
                )
            layouts[group.gid] = found
        if not layouts:
            raise MppLinesUnavailable(f"no cooperative MPP op over block {block}")
        rows = {layout for layout, _ in layouts.values()}
        if len(rows) != 1:
            raise MppLinesUnavailable(
                f"MPP ops over block {block} lay their rows out differently"
            )
        (layout,) = rows
        rows_of[block] = layout
        statements.append(
            statement_from_string(
                f"{LINES_GLOBAL_PREFIX}{block} = {_layout_fields(layout)!r}"
            )
        )
        for gid, (_, elements) in sorted(layouts.items()):
            statements.append(
                statement_from_string(
                    f"{ROWS_GLOBAL_PREFIX}{gid} = "
                    f"{(block, elements.capacity, elements.slots)!r}"
                )
            )
    # Each line reduction over rows that several SIMD groups hold takes its
    # exchange's two halves (:func:`_exchange`), counted in the threadgroup
    # memory before MSL emission (``MetalBackend.finalize_kernel_def``).
    plan.line_exchange_bytes = sum(
        2 * 4 * layout.op_rows * layout.peers
        for node in plan.line_reds
        if (layout := rows_of[plan.lines[node]]).peers > 1
    )
    if plan.line_exchange_bytes:
        statements.append(
            statement_from_string(
                f"{EXCHANGE_BYTES_GLOBAL} = {plan.line_exchange_bytes}"
            )
        )


def _layout_fields(layout: RowLayout) -> tuple[object, ...]:
    return (
        layout.rows,
        layout.offsets,
        layout.lane_weights,
        layout.group_base,
        layout.combine,
        layout.peers,
        layout.rank,
        layout.op_rows,
    )


def read_globals(
    fn_globals: dict[str, object],
) -> tuple[dict[int, RowLayout], dict[int, tuple[int, RowElements]]]:
    """The line layouts :func:`publish_lines` recorded: by M block, and each
    group's elements by gid with its block."""
    lines: dict[int, RowLayout] = {}
    rows: dict[int, tuple[int, RowElements]] = {}
    for name, value in fn_globals.items():
        if name.startswith(LINES_GLOBAL_PREFIX):
            fields = tuple(value)  # type: ignore[arg-type]
            lines[int(name[len(LINES_GLOBAL_PREFIX) :])] = RowLayout(
                *fields  # pyrefly: ignore[bad-argument-type]
            )
        elif name.startswith(ROWS_GLOBAL_PREFIX):
            block, capacity, slots = value  # type: ignore[misc]
            rows[int(name[len(ROWS_GLOBAL_PREFIX) :])] = (
                block,
                RowElements(capacity, tuple(slots)),
            )
    return lines, rows


def root_rows(state: EmitState, root: str) -> tuple[RowLayout, RowElements] | None:
    """The line layout of a cooperative root's block and its elements, when
    lines lie over its rows."""
    if root not in state.coop_group or root in state.fragments:
        return None
    found = state.mpp_rows.get(state.coop_group[root][0])
    if found is None:
        return None
    block, elements = found
    return state.mpp_lines[block], elements


def _table(state: EmitState, ctype: str, entries: tuple[int, ...]) -> str:
    """A ``constant`` table of ``entries`` (``EmitState.tables``)."""
    return state.tables.setdefault(
        (ctype, tuple(map(str, entries))), f"_mpp_line_table{len(state.tables)}"
    )


def row_expr(state: EmitState, layout: RowLayout, slot: int) -> str:
    """MSL for the row of the thread's slot ``slot``."""
    table = _table(state, "short", layout.group_base) if any(layout.group_base) else ""
    return layout.row_expr(slot, LINE_LANE, LINE_GROUP, table)


def _first_holder(state: EmitState, layout: RowLayout) -> str:
    """Whether this thread is the first holder of each of its rows: lane
    bits of ``combine`` clear, and the first of the row's SIMD groups."""
    terms = []
    if layout.combine:
        terms.append(f"({LINE_LANE} & {layout.combine}) == 0")
    if layout.peers > 1:
        terms.append(f"{_table(state, 'ushort', layout.rank)}[{LINE_GROUP}] == 0")
    return " && ".join(terms) or "true"


def element_loop(
    coop: str,
    root: str,
    pad: str,
    state: EmitState,
    body: Callable[[int], list[str]],
) -> list[str]:
    """A loop over the elements of a cooperative root that lines lie over,
    unrolled here: each element slot ``_ei`` and its row slot ``_ls`` are
    constants, so the lines and held values it reads at them stay in
    registers.  The layout gives every thread the same valid slots
    (``coop_layout.row_layout``); an element past a rounded block is
    skipped, as ``msl_ast_walker._element_head`` skips it."""
    found = root_rows(state, root)
    assert found is not None, root
    layout, elements = found
    block_m, block_n = state.coop_tile[root]
    lines = [f"{pad}{{"]
    for e, slot in enumerate(elements.slots):
        if slot is None:
            continue
        inner = pad + "    "
        lines += [
            f"{pad}{{",
            f"{inner}constexpr ushort _ei = {e};",
            f"{inner}constexpr ushort _ls = {slot};",
            f"{inner}auto _it = {coop}.begin() + _ei;",
            f"{inner}auto _md = {coop}.get_multidimensional_index(_it);",
            f"{inner}int _e_n = (int)_md[0];",
            # The row of the slot, as the layout gives it: the same
            # expression for every element of the slot.
            f"{inner}int _e_m = {row_expr(state, layout, slot)};",
        ]
        if root in state.coop_rounded:
            lines.append(f"{inner}if (_e_m < {block_m} && _e_n < {block_n}) {{")
            lines.extend("    " + line for line in body(len(inner)))
            lines.append(f"{inner}}}")
        else:
            lines.extend(body(len(inner)))
        lines.append(f"{pad}}}")
    lines.append(f"{pad}}}")
    return lines


def element_reads(state: EmitState, root: str, loop: ast.AST) -> dict[str, str]:
    """What an element loop over ``root`` reads in place: each line it reads
    at the element's row slot ``_ls``, and each value held of the root or
    of a partner (which holds the same element at each slot) at the
    element's slot ``_ei``."""
    reads = {n.id for n in ast.walk(loop) if isinstance(n, ast.Name)}
    lines = {name: f"{name}[_ls]" for name in state.lines if name in reads}
    roots = {root} | partners_of(loop)
    held = {
        name: f"{name}[_ei]"
        for name, r in state.held.items()
        if r in roots and name in reads
    }
    return lines | held


def reads_rows(state: EmitState, root: str, loop: ast.AST) -> bool:
    """Whether an element loop over ``root`` reads a line or a held value, so
    it runs as :func:`element_loop`."""
    if root_rows(state, root) is None:
        return False
    return bool(element_reads(state, root, loop))


def partners_of(loop: ast.AST) -> set[str]:
    """The roots an element loop names as its partners
    (``mpp_matmul.elementize``'s ``partners``)."""
    if not (isinstance(loop, ast.For) and isinstance(loop.iter, ast.Call)):
        return set()
    return {
        r
        for k in loop.iter.keywords
        if k.arg == "partners"
        for r in ast.literal_eval(k.value)
    }


def _partner_reads(state: EmitState, loop: ast.For) -> dict[str, str]:
    """The partners' names an element-level loop reads at its slot
    ``_ei``."""
    partners = partners_of(loop)
    return {name: f"{r}[_ei]" for name, r in state.coop.items() if r in partners}


def _fenced(loop: ast.For) -> bool:
    """Whether an element-level loop re-runs a staged vector's read, which
    takes a barrier on each side, as ``msl_ast_walker._emit_for`` gives an
    element loop."""
    assert isinstance(loop.iter, ast.Call)
    return any(k.arg == "fenced" for k in loop.iter.keywords)


def emit_line_loop(
    stmt: ast.For,
    parts: list[str],
    indent: int,
    state: EmitState,
    emit_body: Callable[[list[ast.stmt], list[str], int, dict[str, str]], None],
    block: int,
) -> None:
    """``fragment_lines.emit_line_loop`` over an MPP block's rows: per row
    slot ``_ri``, unrolled, with its row in ``_e_m``.  A store's loop
    writes from the first holder of the row (:func:`_first_holder`), and
    only a row inside the M block when the op's rows reach past it."""
    from .fragment_lines import line_subs
    from .msl_ast_walker import _ast_expr_to_msl

    layout = state.mpp_lines[block]
    pad = " " * indent
    inner = pad + "    "
    assert isinstance(stmt.iter, ast.Call)
    _, block_m, targets, is_store = (ast.literal_eval(a) for a in stmt.iter.args)
    rows = layout.rows
    writer = _first_holder(state, layout)
    if layout.op_rows > block_m:
        writer += f" && _e_m < {block_m}"
    *_, last = stmt.body
    for t in targets:
        if not state.is_declared(t):
            assert isinstance(last, ast.Assign)
            if t not in state.slot_types:
                assert isinstance(last.value, ast.Name), ast.unparse(last)
                state.slot_types[t] = state.slot_types[last.value.id]
            parts.append(f"{pad}{state.slot_types[t]} {t}[{rows}];")
            state.declare(t)
        state.lines[t] = rows
    for r in range(rows):
        lines = [
            f"{pad}{{",
            f"{inner}constexpr short _ri = {r};",
            f"{inner}int _e_m = {row_expr(state, layout, r)};",
        ]
        subs = line_subs(state, "_ri")
        *body, last = stmt.body
        with state.isolated_scope():
            state.declare("_e_m")
            emit_body(body, lines, indent + 4, subs)
            if isinstance(last, ast.Assign):
                (target,) = last.targets
                assert isinstance(target, ast.Name) and target.id in targets
                lines.append(
                    f"{inner}{target.id}[_ri] = {_ast_expr_to_msl(last.value, subs=subs)};"
                )
            else:
                assert is_store
                store_lines: list[str] = []
                emit_body([last], store_lines, indent + 8, subs)
                lines += [f"{inner}if ({writer}) {{", *store_lines, f"{inner}}}"]
        parts += [*lines, f"{pad}}}"]


def emit_line_reduce(
    stmt: ast.For,
    parts: list[str],
    indent: int,
    state: EmitState,
    emit_body: Callable[[list[ast.stmt], list[str], int, dict[str, str]], None],
) -> None:
    """``fragment_lines.emit_line_reduce`` over an MPP root: per row slot,
    the thread folds its elements of the row, each re-run by the body
    (:func:`_tree`), then the row's lanes by ``simd_shuffle_xor`` over the
    layout's combine bits
    (a max or a min by ``fragment_lines.LANE_COMBINE``, so every lane ends
    with the same bits; under ``fast_math``, ``EmitState.fast_folds``, by
    ``fragment_lines.FAST_LANE_COMBINE``, MSL's own with the same tie-break
    of +0 against -0 and no NaN test).  Where several SIMD groups hold a row, the first
    lane of the row in each writes its partial into the exchange, a
    threadgroup barrier later every thread folds the row's partials in SIMD
    group order, and the next run of this reduction takes the exchange's
    other half: a thread reaches that run's writes only after every thread
    passed this run's barrier, so after every read of this half, and one
    barrier per run orders both.  A sum :func:`defer_line_sums` deferred
    (``deferred=True``) skips the exchange: its loop's
    :func:`emit_line_exchange` folds the SIMD groups once, after the loop."""
    from .fragment_lines import COMBINE
    from .fragment_lines import FAST_LANE_COMBINE
    from .fragment_lines import IDENTITY
    from .fragment_lines import LANE_COMBINE
    from .fragment_lines import line_subs

    pad = " " * indent
    inner = pad + "    "
    assert isinstance(stmt.iter, ast.Call)
    root_arg, op_arg, target_arg = stmt.iter.args
    assert isinstance(root_arg, ast.Name)
    op, target = ast.literal_eval(op_arg), ast.literal_eval(target_arg)
    root = state.coop[root_arg.id]
    found = root_rows(state, root)
    assert found is not None, root
    layout, elements = found
    block_m, block_n = state.coop_tile[root]
    rounded = root in state.coop_rounded
    bits = state.coop_bits.get(root)
    element = "(*_it)" if bits is None else f"as_type<{bits[0]}>(*_it)"
    fast = state.fast_folds and op in _TREE
    combine = _TREE[op] if fast else COMBINE[op]
    tie = (FAST_LANE_COMBINE if fast else LANE_COMBINE).get(op)
    if _fenced(stmt):
        # After the vector's staging writes.
        state.barrier(parts, pad)
    parts.append(f"{pad}float {target}[{layout.rows}];")
    for r in range(layout.rows):
        lines = [f"{pad}{{"]
        saved = state.line_acc
        subs = {
            **line_subs(state, str(r)),
            **_partner_reads(state, stmt),
            **{n: f"{n}[_ei]" for n, rt in state.held.items() if rt == root},
            **{name: "_fv" for name, rt in state.coop.items() if rt == root},
        }
        terms = []
        for k, e in enumerate(elements.of_slot(r)):
            # Each element's term, the identity where it is masked out
            # (``_helion_mpp_line_acc``), combined as a tree below.
            term = f"_lv{k}"
            terms.append(term)
            state.line_acc = (term, "{b}")
            lines += [
                f"{inner}float {term} = {IDENTITY[op]};",
                f"{inner}{{",
                f"{inner}    constexpr ushort _ei = {e};",
                f"{inner}    auto _it = {root_arg.id}.begin() + _ei;",
                f"{inner}    auto _md = {root_arg.id}.get_multidimensional_index(_it);",
                f"{inner}    int _e_n = (int)_md[0];",
                f"{inner}    int _e_m = {row_expr(state, layout, r)};",
            ]
            body: list[str] = []
            with state.isolated_scope():
                state.declare("_e_m")
                state.declare("_e_n")
                emit_body(stmt.body, body, indent + 8, subs)
            if rounded:
                lines += [
                    f"{inner}    if (_e_m < {block_m} && _e_n < {block_n}) {{",
                    f"{inner}        auto _fv = {element};",
                    *("    " + b for b in body),
                    f"{inner}    }}",
                ]
            else:
                lines += [f"{inner}    auto _fv = {element};", *body]
            lines.append(f"{inner}}}")
        state.line_acc = saved
        lines += [f"{inner}{line}" for line in _tree(op, terms, nan_tests=not fast)]
        if tie is not None and layout.combine:
            lines.append(f"{inner}float _lx;")
        for b in range(SIMD_WIDTH.bit_length() - 1):
            xor = 1 << b
            if not layout.combine & xor:
                continue
            if tie is None:
                lines.append(
                    f"{inner}_lr = {combine.format(a='_lr', b=f'simd_shuffle_xor(_lr, {xor})')};"
                )
            else:
                lines += [
                    f"{inner}_lx = simd_shuffle_xor(_lr, {xor});",
                    f"{inner}_lr = {tie.format(a='_lr', b='_lx')};",
                ]
        lines += [f"{inner}{target}[{r}] = _lr;", f"{pad}}}"]
        parts += lines
    if layout.peers > 1 and not _deferred(stmt):
        parts += _exchange(state, layout, target, combine, pad)
    if _fenced(stmt):
        # Before the next writes to the vector's tile.
        state.barrier(parts, pad)
    state.lines[target] = layout.rows
    state.declare(target)


def _deferred(stmt: ast.For) -> bool:
    """Whether the line reduction's exchange is deferred past its loop
    (:func:`defer_line_sums`)."""
    assert isinstance(stmt.iter, ast.Call)
    return any(k.arg == "deferred" for k in stmt.iter.keywords)


def emit_line_exchange(
    call: ast.Call, parts: list[str], indent: int, state: EmitState
) -> None:
    """``_helion_mpp_line_exchange(root, line)`` after a loop whose line sum
    :func:`defer_line_sums` deferred: fold the line's partials over the SIMD
    groups that hold each row, as the sum's own exchange would have.  A
    fragment root's line reductions exchange nothing."""
    from .fragment_lines import COMBINE

    root_arg, line_arg = call.args
    assert isinstance(root_arg, ast.Name)
    root = state.coop[root_arg.id]
    if root in state.fragments:
        return
    found = root_rows(state, root)
    assert found is not None, root
    layout, _ = found
    if layout.peers > 1:
        parts += _exchange(
            state, layout, ast.literal_eval(line_arg), COMBINE["sum"], " " * indent
        )


#: The max or min of two values, MSL's own, which ignore a NaN: :func:`_tree`
#: tests the terms for one apart; under ``fast_math`` (``EmitState.fast_folds``)
#: also the exchange's combine, with no test, and the lanes' through
#: ``fragment_lines.FAST_LANE_COMBINE``.
_TREE = {"max": "metal::max({a}, {b})", "min": "metal::min({a}, {b})"}


def _tree(op: str, terms: list[str], nan_tests: bool) -> list[str]:
    """``float _lr``, a thread's terms of a row combined pairwise: the
    combines of ``fragment_lines.COMBINE`` in another order, as a
    reduction's adds may take.  A max or a min is NaN where a term is, as
    ``COMBINE``'s are, tested once per pair of terms rather than at every
    combine, unless ``nan_tests`` is off (``fast_math``)."""
    from .fragment_lines import COMBINE
    from .fragment_lines import IDENTITY

    if not terms:
        return [f"float _lr = {IDENTITY[op]};"]
    lines: list[str] = []
    fold = _TREE.get(op, COMBINE[op])
    level = list(terms)
    step = 0
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level) - 1, 2):
            name = f"_lt{step}_{i // 2}"
            lines.append(f"float {name} = {fold.format(a=level[i], b=level[i + 1])};")
            nxt.append(name)
        if len(level) % 2:
            nxt.append(level[-1])
        level, step = nxt, step + 1
    lines.append(f"float _lr = {level[0]};")
    if op in _TREE and nan_tests:
        tests = [
            f"isunordered({terms[i]}, {terms[i + 1]})"
            for i in range(0, len(terms) - 1, 2)
        ]
        if len(terms) % 2:
            tests.append(f"isnan({terms[-1]})")
        lines.append(f"_lr = ({' || '.join(tests)}) ? NAN : _lr;")
    return lines


def _exchange(
    state: EmitState, layout: RowLayout, target: str, combine: str, pad: str
) -> list[str]:
    """Fold each row's partials over the SIMD groups that hold it through a
    half of this site's double-buffered exchange (:func:`emit_line_reduce`)."""
    inner = pad + "    "
    half = layout.op_rows * layout.peers
    offset = state.line_exchange
    state.line_exchange += 2 * half
    phase = f"_mpp_lxp{offset}"
    state.lane_decls.append(f"ushort {phase} = 0;")
    rank = _table(state, "ushort", layout.rank)
    lines = [
        f"{pad}{{",
        f"{inner}threadgroup float* _lxb = {LINE_EXCHANGE} + {offset} + {phase} * {half};",
        f"{inner}if ({_first_holder_lane(layout)}) {{",
    ]
    for r in range(layout.rows):
        lines.append(
            f"{inner}    _lxb[({row_expr(state, layout, r)}) * {layout.peers} + "
            f"{rank}[{LINE_GROUP}]] = {target}[{r}];"
        )
    lines.append(f"{inner}}}")
    state.barrier(lines, inner)
    for r in range(layout.rows):
        row = f"({row_expr(state, layout, r)}) * {layout.peers}"
        lines += [f"{inner}{{", f"{inner}    float _lr = _lxb[{row}];"]
        for j in range(1, layout.peers):
            lines.append(
                f"{inner}    _lr = {combine.format(a='_lr', b=f'_lxb[{row} + {j}]')};"
            )
        lines += [f"{inner}    {target}[{r}] = _lr;", f"{inner}}}"]
    lines += [f"{inner}{phase} ^= 1;", f"{pad}}}"]
    return lines


def _first_holder_lane(layout: RowLayout) -> str:
    """Whether this lane is the first of each of its rows in its SIMD group."""
    if not layout.combine:
        return "true"
    return f"({LINE_LANE} & {layout.combine}) == 0"


def emit_hold_loop(
    stmt: ast.For,
    parts: list[str],
    indent: int,
    state: EmitState,
    emit_body: Callable[[list[ast.stmt], list[str], int, dict[str, str]], None],
) -> None:
    """``fragment_lines.emit_hold_loop`` over an MPP root: ``target`` is
    declared as one value per element slot of the root, written at its slot
    ``_ei`` by :func:`element_loop`, where every element loop over the root
    reads it."""
    assert isinstance(stmt.iter, ast.Call)
    root_arg, target_arg = stmt.iter.args
    assert isinstance(root_arg, ast.Name)
    target = ast.literal_eval(target_arg)
    root = state.coop[root_arg.id]
    found = root_rows(state, root)
    assert found is not None, root
    _, elements = found
    pad = " " * indent
    parts.append(f"{pad}{state.slot_types[target]} {target}[{elements.capacity}];")
    bits = state.coop_bits.get(root)
    element = "(*_it)" if bits is None else f"as_type<{bits[0]}>(*_it)"
    subs = {
        **element_reads(state, root, stmt),
        **_partner_reads(state, stmt),
        **{name: element for name, rt in state.coop.items() if rt == root},
    }

    def body(ind: int) -> list[str]:
        lines: list[str] = []
        saved = state.put
        state.put = f"{target}[_ei]"
        with state.isolated_scope():
            emit_body(stmt.body, lines, ind, subs)
        state.put = saved
        return lines

    fenced = _fenced(stmt)
    if fenced:
        state.barrier(parts, pad)
    parts.extend(element_loop(root_arg.id, root, pad, state, body))
    if fenced:
        state.barrier(parts, pad)
    state.held[target] = root
    state.declare(target)


#: The marker :func:`defer_line_sums` puts after a loop, for
#: :func:`emit_line_exchange`.
LINE_EXCHANGE_CALL = "_helion_mpp_line_exchange"


def defer_line_sums(stmts: list[ast.stmt]) -> list[ast.stmt]:
    """*stmts* with the SIMD groups' exchange of each deferrable line sum
    moved past its loop.

    Online softmax keeps a row sum ``l = l * alpha + sum(p)`` across the K
    loop and reads it only after the loop.  Each run of ``sum(p)`` folds the
    row's lanes, then its SIMD groups through a threadgroup exchange and a
    barrier (:func:`_exchange`).  The recurrence is linear in ``sum(p)`` with
    a factor every SIMD group holds alike, so each SIMD group can carry its
    own partial of ``l`` through the loop and the groups' partials can be
    folded once, after it: the same sum with its adds in another order, and
    the factor applied to each group's partial rather than to their sum.

    A sum ``T = _helion_mpp_line_red(root, 'sum', T)`` in a loop's body is
    deferred when:

    - one statement of the body reads ``T``: a line ``A = X + T`` (or ``T +
      X``), after it, ``X`` and ``T`` its operands themselves;
    - ``X`` is a line ``X = P * U`` (or ``U * P``) of the body that only that
      statement reads, ``P`` a copy of ``A``'s value from the loop's last
      iteration: ``A`` itself or a chain of line copies of it (``C = A``),
      each assigned once;
    - ``A`` and the copies are read in the body by those copies and ``X``
      alone, and ``A`` is assigned there only by ``A = X + T``;
    - ``T``, ``X`` and the copies are read nowhere outside the loop: after
      it, each would hold one SIMD group's partial;
    - ``U`` reads, directly or through the body's lines, none of them,
      ``T``, nor another deferred sum or its line: the factor every SIMD
      group holds alike;
    - before the loop, at the loop's level, ``A`` is last assigned by a line
      ``A = V`` of zero (``V = float(0.0)``, set before it): each SIMD
      group's partial starts at the sum's identity.

    The sum's loop then folds only the row's lanes (``deferred=True``), and
    a ``_helion_mpp_line_exchange(root, A)`` right after the loop folds
    ``A``'s partials over the SIMD groups (:func:`emit_line_exchange`)."""
    reads = Counter(
        n.id
        for s in stmts
        for n in ast.walk(s)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    )
    return _defer(stmts, reads)


def _defer(stmts: list[ast.stmt], reads: Counter[str]) -> list[ast.stmt]:
    """:func:`defer_line_sums` over *stmts*, *reads* counting every name's
    reads in the whole body."""
    out: list[ast.stmt] = []
    for i, s in enumerate(stmts):
        if isinstance(s, ast.If):
            s.body = _defer(s.body, reads)
            s.orelse = _defer(s.orelse, reads)
        elif isinstance(s, ast.For) and call_name(s.iter) not in _LINE_LOOPS:
            s.body = _defer(s.body, reads)
            out.append(s)
            out += [
                ast.Expr(
                    ast.Call(
                        ast.Name(LINE_EXCHANGE_CALL, ast.Load()),
                        [ast.Name(root, ast.Load()), ast.Constant(line)],
                        [],
                    )
                )
                for root, line in _defer_in_loop(s, stmts[:i], reads)
            ]
            continue
        out.append(s)
    return out


#: The loops of line code (``mpp_matmul.elementize``), which hold no K loop.
_LINE_LOOPS = frozenset({LINES, LINE_RED, HOLD_LOOP, ELEMENTS})


def _line_assign(stmt: ast.stmt) -> tuple[str, ast.expr] | None:
    """``(name, value)`` of a line loop assigning one line,
    ``_helion_mpp_lines(..., [name], ...)`` whose body ends ``name =
    value``."""
    if not (isinstance(stmt, ast.For) and call_name(stmt.iter) == LINES and stmt.body):
        return None
    last = stmt.body[-1]
    names = cast("ast.Call", stmt.iter).args[2]
    if not (
        isinstance(names, ast.List)
        and len(names.elts) == 1
        and isinstance(last, ast.Assign)
        and len(last.targets) == 1
        and isinstance(last.targets[0], ast.Name)
        and isinstance(names.elts[0], ast.Constant)
        and names.elts[0].value == last.targets[0].id
    ):
        return None
    return last.targets[0].id, last.value


def _reads(node: ast.AST) -> set[str]:
    return {
        n.id
        for n in ast.walk(node)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }


def _stores(node: ast.AST) -> set[str]:
    return {
        n.id
        for n in ast.walk(node)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }


def _is_zero(value: ast.expr, before: list[ast.stmt]) -> bool:
    """Whether *value* is a zero: a literal ``0``, ``float(...)`` of one, or
    a name last assigned one in *before*."""
    while (
        isinstance(value, ast.Call)
        and call_name(value) == "float"
        and len(value.args) == 1
    ):
        value = value.args[0]
    if isinstance(value, ast.Constant):
        return type(value.value) in (int, float) and value.value == 0
    if isinstance(value, ast.Name):
        for s in reversed(before):
            if value.id in _stores(s):
                return (
                    isinstance(s, ast.Assign)
                    and len(s.targets) == 1
                    and _is_zero(s.value, [])
                )
    return False


def _zero_before(a: str, before: list[ast.stmt]) -> bool:
    """Whether the last statement of *before* that assigns *a* is a line
    ``a = V`` of zero."""
    for i in range(len(before) - 1, -1, -1):
        if a in _stores(before[i]):
            la = _line_assign(before[i])
            return la is not None and la[0] == a and _is_zero(la[1], before[:i])
    return False


def _defer_in_loop(
    loop: ast.For, before: list[ast.stmt], reads: Counter[str]
) -> list[tuple[str, str]]:
    """Mark the deferrable sums of *loop*'s body (:func:`defer_line_sums`)
    and return each one's ``(root, A)``; *before* holds the statements before
    the loop at its level, *reads* every name's reads in the whole body."""
    body = loop.body
    lines = {la[0]: (j, la[1]) for j, s in enumerate(body) if (la := _line_assign(s))}
    assigned: Counter[str] = Counter(n for s in body for n in _stores(s))
    inside: Counter[str] = Counter(
        n.id
        for s in body
        for n in ast.walk(s)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    )

    def readers(name: str) -> list[int]:
        return [j for j, s in enumerate(body) if name in _reads(s)]

    def outside(name: str) -> bool:
        return reads[name] > inside[name]

    def depends(expr: ast.expr, avoid: set[str]) -> bool:
        seen: set[str] = set()
        pending = list(_reads(expr))
        while pending:
            n = pending.pop()
            if n in avoid:
                return True
            if n in seen or n not in lines:
                continue
            seen.add(n)
            pending += _reads(lines[n][1])
        return False

    deferred: list[tuple[str, str]] = []
    taken: set[str] = set()
    for j, s in enumerate(body):
        if not (isinstance(s, ast.For) and call_name(s.iter) == LINE_RED):
            continue
        call = cast("ast.Call", s.iter)
        root, op, target = call.args
        if not (
            isinstance(root, ast.Name)
            and isinstance(op, ast.Constant)
            and op.value == "sum"
            and isinstance(target, ast.Constant)
            and isinstance(target.value, str)
        ):
            continue
        t: str = target.value
        uses = [k for k in readers(t) if k != j]
        if len(uses) != 1 or uses[0] < j or (la := _line_assign(body[uses[0]])) is None:
            continue
        a, value = la
        if not (isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add)):
            continue
        # ``X + T`` or ``T + X``, the operands themselves.
        if isinstance(value.right, ast.Name) and value.right.id == t:
            x = value.left
        elif isinstance(value.left, ast.Name) and value.left.id == t:
            x = value.right
        else:
            continue
        if not (
            isinstance(x, ast.Name)
            and x.id != t
            and x.id in lines
            and readers(x.id) == [uses[0]]
            and assigned[a] == 1
        ):
            continue
        product = lines[x.id][1]
        if not (isinstance(product, ast.BinOp) and isinstance(product.op, ast.Mult)):
            continue
        # A and its copies of the last iteration's value.
        chain = {a}
        grew = True
        while grew:
            grew = False
            for name, (_, v) in lines.items():
                if name not in chain and isinstance(v, ast.Name) and v.id in chain:
                    chain.add(name)
                    grew = True
        p, u = product.left, product.right
        if not (isinstance(p, ast.Name) and p.id in chain):
            p, u = u, p
        if not (isinstance(p, ast.Name) and p.id in chain):
            continue
        copies = {lines[c][0] for c in chain if c != a}
        if (
            not all(set(readers(c)) <= copies | {lines[x.id][0]} for c in chain)
            or any(assigned[c] != 1 for c in chain)
            or any(outside(n) for n in (chain - {a}) | {t, x.id})
            or depends(u, chain | {t} | taken)
            or not _zero_before(a, before)
        ):
            continue
        call.keywords.append(ast.keyword("deferred", ast.Constant(True)))
        deferred.append((root.id, a))
        taken |= chain | {t, x.id}
    return deferred
