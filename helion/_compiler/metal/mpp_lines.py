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
min line folds with MSL's own ``max`` and ``min``: no NaN tests, and no
tie-break of +0 against -0 between a row's lanes.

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
import math
from typing import TYPE_CHECKING

from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ._constants import SIMD_WIDTH
from .coop_layout import RowElements
from .coop_layout import RowLayout
from .coop_layout import destination_elements
from .coop_layout import row_layout
from .mask_elision import MppLinesUnavailable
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
#: Set (True) when the kernel's ``fast_math`` lets max and min lines fold
#: without NaN tests (:func:`fast_folds`).
FAST_GLOBAL = "_METAL_MPP_FAST_FOLDS"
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
    if blocks and CompileEnvironment.current().settings.fast_math:
        statements.append(statement_from_string(f"{FAST_GLOBAL} = True"))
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


def fast_folds(fn_globals: dict[str, object]) -> bool:
    """Whether :func:`publish_lines` recorded that the kernel's
    ``fast_math`` lets max and min lines fold with MSL's ``max`` and
    ``min``."""
    return fn_globals.get(FAST_GLOBAL) is True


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
    with the same bits; by MSL's own under ``fast_math``,
    ``EmitState.fast_folds``).  Where several SIMD groups hold a row, the first
    lane of the row in each writes its partial into the exchange, a
    threadgroup barrier later every thread folds the row's partials in SIMD
    group order, and the next run of this reduction takes the exchange's
    other half: a thread reaches that run's writes only after every thread
    passed this run's barrier, so after every read of this half, and one
    barrier per run orders both."""
    from .fragment_lines import COMBINE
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
    tie = None if fast else LANE_COMBINE.get(op)
    if _fenced(stmt):
        # After the vector's staging writes.
        parts.append(f"{pad}threadgroup_barrier(mem_flags::mem_threadgroup);")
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
    if layout.peers > 1:
        parts += _exchange(state, layout, target, combine, pad)
    if _fenced(stmt):
        # Before the next writes to the vector's tile.
        parts.append(f"{pad}threadgroup_barrier(mem_flags::mem_threadgroup);")
    state.lines[target] = layout.rows
    state.declare(target)


#: The max or min of two values, MSL's own, which ignore a NaN: :func:`_tree`
#: tests the terms for one apart; under ``fast_math`` (``EmitState.fast_folds``)
#: also the lanes' and the exchange's combine, with no test.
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
    lines += [
        f"{inner}}}",
        f"{inner}threadgroup_barrier(mem_flags::mem_threadgroup);",
    ]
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
        parts.append(f"{pad}threadgroup_barrier(mem_flags::mem_threadgroup);")
    parts.extend(element_loop(root_arg.id, root, pad, state, body))
    if fenced:
        parts.append(f"{pad}threadgroup_barrier(mem_flags::mem_threadgroup);")
    state.held[target] = root
    state.declare(target)
