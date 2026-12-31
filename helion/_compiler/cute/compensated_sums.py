"""Take the fp64 sums of fp32 terms in three fp32 registers
(``cute_compensated_sums``).

A kernel that wants more than fp32 from a long sum widens its fp32 terms as
it adds them, one accumulator a thread::

    acc = cutlass.Float64(0.0)
    for offset in range(cutlass.Int32(0), cutlass.Int32(n), cutlass.Int32(B)):
        acc_copy = acc
        ...
        term = cutlass.Float64(value)  # value: fp32
        acc = acc_copy + term

Two fp64 instructions a term.  On a GPU whose fp64 unit runs one warp
instruction where the fp32 units run dozens (a GB300), the loop takes what
the fp64 unit takes, whatever its layout.

The rewrite keeps such a sum in three fp32 registers, ``hi``, ``lo`` and
``ll`` (``compensated_sums_runtime.cs_add``): ``hi`` is the fp32 sum of the
terms, ``lo`` the sum of the rounding errors of ``hi`` and ``ll`` that of
the rounding errors of ``lo``.  The first two additions are error-free
transformations, so ``hi + lo`` and what ``ll`` was given are the terms'
sum exactly; only ``ll`` rounds.  Thirteen fp32 instructions a term, no
branch, and the fp64 unit runs once a window: the loop is cut into windows
of at most ``WINDOW_TERMS`` terms a thread, and behind each the three
registers are widened and added to the accumulator::

    keep = acc
    bad = cutlass.Boolean(False)
    span = <step * W, or less: see below>
    for window in range(start, stop, span):
        hi = <-0.0>
        lo = ll = cutlass.Float32(0.0)
        for offset in range(window, min(window + span, stop), step):
            ...
            hi, lo, ll = _cute_cs_add(hi, lo, ll, value)
        bad = bad | _cute_cs_not_finite(hi, lo, ll)
        acc = acc + _cute_cs_total(hi, lo, ll)
    if bad:
        acc = keep
        <the loop as the kernel wrote it>

``hi`` starts at ``-0.0``, the value that every term leaves as it is, and
``_cute_cs_total`` returns ``hi`` where both errors are zero: a sum of
``-0.0`` alone keeps its sign, as in the statements.

A window's span is a number of steps: ``W`` of them, or as many as the
window counter can take past ``stop`` (``(INT32_MAX - max(stop, 0)) //
step``) where that is fewer, and one at least.  The steps are counted first and
then multiplied, so the span is a multiple of the step that fits 32 bits,
and the windows hold the loop's own trips.  The counter's last value plus
the span, which is also what a window's end is the smaller of with
``stop``, then stays in 32 bits wherever the loop's own counter does: a
window of one step has the loop's own values.  No difference of the bounds
is taken (``stop - window`` leaves 32 bits for a start far below zero).

How good the sum is.  ``hi + lo`` and what ``ll`` was given are the terms'
sum exactly; ``ll``, which holds 24 bits below its own magnitude, is the
one register that rounds.  With ``M`` the largest partial sum of a window
of ``n`` terms, a rounding error of ``hi`` is at most ``2**-24 * M``, so
``lo`` stays below ``n * 2**-24 * M`` and its rounding errors below
``n * 2**-48 * M`` each; ``ll``, their sum, is below ``n**2 * 2**-49 * M``,
and what ``ll`` itself rounds away is at most ``2**-24`` of that an
addition: ``n**3 * 2**-73 * M`` a window, ``2**-43 * M`` for 1024 terms,
where the kernel's fp64 additions round by up to ``n * 2**-53 * M``
(``2**-43 * M``), plus two fp64 roundings a window for its ``n``.  So the
bound of a full window is no better than fp64's, and the registers are not
at least as accurate on every input: nothing is lost only while ``ll``
adds exactly, and once ``lo`` and ``ll`` have grown, ``ll`` rounds away the
error of a term that an fp64 accumulator, which holds 53 bits below its
current value, adds exactly.  One window of ``1.0``, 256 terms of
``2**-24``, 256 of ``2**-40``, ``-255/256`` and 256 of ``2**-56``: the
registers stand at ``2**-8``, ``2**-16`` and ``2**-32``, every ``2**-56``
is half an ulp of ``ll`` and rounds away, and the sum is ``2**-48`` (4096
fp64 ulps) off where the fp64 statements are exact.  It takes neither a
large cancellation nor a wide spread of the terms, only terms that fall as
the registers fill.  ``ll`` can round as early as the fourth term
(``1.0``, ``2**-30``, ``-2**-60``, ``2**-90``: the last is below half an
ulp of ``ll``; an fp64 accumulator rounds the last two away as well).
While ``ll`` adds exactly the registers hold the window's sum exactly,
past the 53 bits of an fp64 accumulator; no size or sign of ``lo`` and
``ll`` ensures that it does.

A partial sum that leaves fp32, and a term that is an infinity or a NaN,
turn ``hi`` into an infinity or a NaN for the rest of its window.  An
error-free addition whose sum stays finite can still pass through an
infinity (``s - hi`` rounds past the largest fp32 number where ``hi`` and
the term have opposite signs and the sum is within a rounding of it), and
its error is then a NaN in ``lo`` and ``ll`` beside a finite ``hi``.  So a
window is tested on all three registers.  The thread whose window fails
the test then runs the kernel's own loop from the accumulators' values
ahead of it (``bad``), so such sums are the kernel's fp64 sums, bit for bit.
That loop is a copy of the statements under other names, so the names of
the first run keep what that run left them (the same values, by the same
statements), and a value the loop carries starts the second run from a
copy taken ahead of the first.  It is a loop, so no compiler turns its fp64
instructions into predicated ones that every thread would execute.

The pass is structural.  It takes a loop

- ``for target in range(start, stop, step)`` with a dynamic ``start``
  (``cutlass.Int32(...)``) and a step that is a positive constant or a
  block size; the bounds read no name the loop stores and call nothing but
  what the loop's statements may call (below);
- whose statements, at every depth, are assignments to names and loops of
  a literal trip count (the lane loops of the trace), and whose calls are
  all proven to compute a value of their operands or to load
  (``_only_computes``): the loop is run a second time by the threads that
  need it, alone, so a store, a barrier or a reduce across the threads of a
  warp or a block may not stand in it;
- that adds at most ``WINDOW_TERMS`` terms to an accumulator in one trip
  (a lane loop of more trips than that would make a window longer than the
  bound above is derived for);
and in it the accumulators ``acc`` that the loop writes only by
``acc = acc + term`` or ``copy = acc`` ... ``acc = copy + term`` (``copy``
bound for that statement alone, ``acc`` not stored in between), that it
reads nowhere else, and that every statement outside the loop that stores
them binds to ``cutlass.Float64(...)``.  ``term`` is
``cutlass.Float64(value)``, possibly under ``... if mask else
cutlass.Float64(0)`` and through the names the lane block binds to these,
with ``value`` an fp32 expression by its spelling (a ``cutlass.Float32``
cast, a load of an fp32 tensor, a select of two such, arithmetic on such,
a name bound once to one) or a bf16 or fp16 one (a cast, a load, a select;
widened to fp32 first, which holds it exactly).  ``value`` and the masks
are read again where the accumulation stood, so each of their names is
bound once, ahead of the statement that read it.
"""

from __future__ import annotations

import ast
import dataclasses
from typing import TYPE_CHECKING

import torch

from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ._ast_pass_utils import _is_proven_relocatable_call
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import deep_clone
from ._ast_pass_utils import loop_extent

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ..device_ir import DeviceIR

_FP64 = "cutlass.Float64"
_FP32 = "cutlass.Float32"
_INT32 = "cutlass.Int32"
# The float types whose values an fp32 register holds exactly.
_EXACT = frozenset({_FP32, "cutlass.BFloat16", "cutlass.Float16"})
_POLICY_LOAD = "_cute_scalar_policy_load"

ADD_HELPER = "_cute_cs_add"
NOT_FINITE_HELPER = "_cute_cs_not_finite"
TOTAL_HELPER = "_cute_cs_total"
_RUNTIME = "helion._compiler.cute.compensated_sums_runtime"
HELPER_IMPORTS = {
    ADD_HELPER: f"from {_RUNTIME} import cs_add as {ADD_HELPER}",
    NOT_FINITE_HELPER: (f"from {_RUNTIME} import cs_not_finite as {NOT_FINITE_HELPER}"),
    TOTAL_HELPER: f"from {_RUNTIME} import cs_total as {TOTAL_HELPER}",
}

_INT32_MAX = 2**31 - 1
_NEGATIVE_ZERO = f"{_INT32}(-2147483648).bitcast({_FP32})"

# The terms a thread adds to one accumulator between two fp64 additions
# (the module docstring has the bound this keeps).
WINDOW_TERMS = 1024

_SUMS = frozenset({torch.ops.aten.sum.dim_IntList, torch.ops.aten.sum.default})
_NARROW = (torch.float32, torch.bfloat16, torch.float16)


def has_compensated_sum_sites(device_ir: DeviceIR) -> bool:
    """Whether the kernel traces an fp64 sum of widened terms: an fp64
    value a loop carries that it adds a widened fp32 (or 16-bit) value to,
    or an fp64 reduction of such values.  What offers
    ``cute_compensated_sums`` to the autotuner.  Structure only; the pass
    proves each sum on the generated code, and a kernel with none renders
    the same either way."""
    # At call time: the tracing operations import the compile environment,
    # which imports this backend.
    from ...language._tracing_ops import _mask_select
    from ...language._tracing_ops import _mask_to
    from ...language._tracing_ops import _new_var

    def fp64(node: torch.fx.Node) -> bool:
        value = node.meta.get("val")
        return isinstance(value, torch.Tensor) and value.dtype is torch.float64

    def widened(node: torch.fx.Node) -> bool:
        """An fp64 value that is an fp32 or 16-bit one, widened, possibly
        under a mask."""
        while node.op == "call_function" and node.target in (_mask_select, _mask_to):
            node = node.all_input_nodes[0]
        return fp64(node) and any(
            isinstance(operand := source.meta.get("val"), torch.Tensor)
            and operand.dtype in _NARROW
            for source in node.all_input_nodes
        )

    def carried(node: torch.fx.Node) -> bool:
        return node.op == "call_function" and node.target is _new_var

    for info in device_ir.graphs:
        for node in info.graph.nodes:
            if not (fp64(node) and node.op == "call_function"):
                continue
            operands = node.all_input_nodes
            if node.target in _SUMS and operands and widened(operands[0]):
                return True
            if (
                node.target is torch.ops.aten.add.Tensor
                and len(operands) == 2
                and any(
                    carried(a) and widened(b) for a, b in (operands, operands[::-1])
                )
            ):
                return True
    return False


class _Index:
    """Where each statement of the kernel sits and which names it stores
    and reads (a compound statement: its own expressions and targets, not
    those of the statements it holds)."""

    def __init__(self, body: list[ast.stmt]) -> None:
        self.block: dict[int, list[ast.stmt]] = {}
        self.owner: dict[int, ast.stmt | None] = {}
        self.stores: dict[str, list[ast.stmt]] = {}
        self.reads: dict[str, list[ast.stmt]] = {}
        self.names: set[str] = set()
        self.loops: list[ast.For] = []
        self._walk(body, None)

    def _walk(self, block: list[ast.stmt], owner: ast.stmt | None) -> None:
        for statement in block:
            self.block[id(statement)] = block
            self.owner[id(statement)] = owner
            if isinstance(statement, ast.For):
                self.loops.append(statement)
            nested = [
                value
                for field in ("body", "orelse", "finalbody")
                if isinstance(value := getattr(statement, field, None), list)
            ]
            inner = {
                id(node) for child in nested for s in child for node in ast.walk(s)
            }
            for node in ast.walk(statement):
                if id(node) in inner or not isinstance(node, ast.Name):
                    continue
                self.names.add(node.id)
                table = self.reads if isinstance(node.ctx, ast.Load) else self.stores
                table.setdefault(node.id, []).append(statement)
            for child in nested:
                self._walk(child, statement)

    def inside(self, statement: ast.stmt, loop: ast.For) -> bool:
        """Whether ``loop`` holds ``statement`` (at any depth), or is it."""
        current: ast.stmt | None = statement
        while current is not None:
            if current is loop:
                return True
            current = self.owner[id(current)]
        return False

    def ahead(self, store: ast.stmt, reader: ast.stmt) -> bool:
        """Whether ``store`` runs ahead of ``reader`` in every trip that
        runs ``reader``: it stands ahead of it, or of a statement that holds
        it, in one statement list."""
        current: ast.stmt | None = reader
        while current is not None:
            if current is store:
                # A loop that holds ``reader``: its target, bound for the trip.
                return current is not reader
            block = self.block[id(current)]
            if self.block[id(store)] is block:
                return _position(block, store) < _position(block, current)
            current = self.owner[id(current)]
        return False


def _expr(template: str, **placeholders: ast.AST) -> ast.expr:
    node = expr_from_string(template, **placeholders)
    assert isinstance(node, ast.expr)
    return node


def _position(block: list[ast.stmt], statement: ast.stmt) -> int:
    for index, member in enumerate(block):
        if member is statement:
            return index
    raise ValueError("statement is not in the block")


def _is_call(node: ast.AST, path: str) -> bool:
    return (
        isinstance(node, ast.Call)
        and call_path_str(node.func) == path
        and len(node.args) == 1
        and not node.keywords
    )


def _is_zero(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and type(node.value) in (int, float)
        and node.value == 0
    )


def _assigned(statement: ast.stmt) -> tuple[str, ast.expr] | None:
    """``(name, value)`` of ``name = value``."""
    if (
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(target := statement.targets[0], ast.Name)
    ):
        return target.id, statement.value
    return None


@dataclasses.dataclass(eq=False)
class _Accumulation:
    """``acc = acc + term`` (``copy`` None) or ``copy = acc`` ...
    ``acc = copy + term``, with ``term`` the widening of the fp32
    expression ``value`` and ``lanes`` trips a trip of the loop."""

    acc: str
    statement: ast.Assign
    copy: ast.Assign | None
    value: ast.expr
    lanes: int


@dataclasses.dataclass(eq=False)
class _Site:
    loop: ast.For
    start: ast.expr
    stop: ast.expr
    step: ast.expr
    accumulations: list[_Accumulation]
    # The names the loop stores, the accumulators aside, and whether each
    # is bound ahead of the loop as well (a value the loop carries).
    stored: dict[str, bool]

    @property
    def accs(self) -> list[str]:
        return list(dict.fromkeys(item.acc for item in self.accumulations))

    def terms(self) -> int:
        """The most terms a trip of the loop adds to one accumulator."""
        return max(
            sum(item.lanes for item in self.accumulations if item.acc == acc)
            for acc in self.accs
        )

    def window(self) -> int:
        """The trips of a window: at most ``WINDOW_TERMS`` terms a thread
        and accumulator (``_Matcher.match`` takes no loop with more than
        that in one trip)."""
        return WINDOW_TERMS // self.terms()


class _Matcher:
    def __init__(
        self, index: _Index, loop: ast.For, tensor_dtypes: Mapping[str, str]
    ) -> None:
        self.index = index
        self.loop = loop
        self.tensor_dtypes = tensor_dtypes
        # The type of each name ``_kind`` has read: an expression may read
        # a name twice, and so may each name it reads (``v = v + v``).
        self.kinds: dict[str, str | None] = {}
        # Every statement the loop holds, with the trips of its statement
        # list a trip of the loop.
        self.statements: list[tuple[ast.stmt, int]] = []

    # -- the loop -----------------------------------------------------------

    def bounds(self) -> tuple[ast.expr, ast.expr, ast.expr] | None:
        loop = self.loop
        call = loop.iter
        if (
            loop.orelse
            or not isinstance(loop.target, ast.Name)
            or not isinstance(call, ast.Call)
            or call_path_str(call.func) != "range"
            or len(call.args) not in (2, 3)
            or call.keywords
        ):
            return None
        start, stop = call.args[:2]
        step = call.args[2] if len(call.args) == 3 else _expr(f"{_INT32}(1)")
        if not _is_call(start, _INT32) or not self._positive(step):
            return None
        # The bounds are read again in the windows and by the second run.
        if not (_only_computes(start) and _only_computes(stop)):
            return None
        return start, stop, step

    def _positive(self, step: ast.expr) -> bool:
        """A positive constant, or a name the kernel does not bind: a block
        size of the module."""
        if _is_call(step, _INT32):
            step = step.args[0]  # type: ignore[attr-defined]
        if isinstance(step, ast.Constant):
            return type(step.value) is int and step.value > 0
        return (
            isinstance(step, ast.Name)
            and step.id.startswith("_BLOCK_SIZE_")
            and step.id not in self.index.stores
        )

    def scan(self, block: list[ast.stmt], lanes: int) -> bool:
        """Whether the statements of ``block`` only compute: assignments to
        names and loops of a literal trip count over such statements."""
        for statement in block:
            self.statements.append((statement, lanes))
            if isinstance(statement, ast.For):
                extent = loop_extent(statement)
                if extent is None or not self.scan(statement.body, lanes * extent):
                    return False
            elif not (
                isinstance(statement, ast.Assign)
                and all(_plain_target(target) for target in statement.targets)
                and _only_computes(statement.value)
            ):
                return False
        return True

    def stored(self, name: str) -> bool:
        """Whether a statement of the loop, or its header, stores ``name``."""
        return any(
            self.index.inside(statement, self.loop)
            for statement in self.index.stores.get(name, ())
        )

    # -- a term -------------------------------------------------------------

    def _bound(self, name: str, reader: ast.stmt) -> ast.Assign | None:
        """The one binding of ``name``, ahead of ``reader`` in the loop."""
        stores = self.index.stores.get(name, [])
        if len(stores) != 1 or _assigned(stores[0]) is None:
            return None
        store = stores[0]
        if not self.index.inside(store, self.loop) or not self.index.ahead(
            store, reader
        ):
            return None
        assert isinstance(store, ast.Assign)
        return store

    def _kept(self, node: ast.expr, reader: ast.stmt) -> bool:
        """Whether ``node`` reads, where the accumulation stands, what it
        read at ``reader``: each of its names is bound outside the loop
        alone, or once, ahead of ``reader``."""
        for name in ast.walk(node):
            if not isinstance(name, ast.Name):
                continue
            stores = self.index.stores.get(name.id, [])
            inside = [s for s in stores if self.index.inside(s, self.loop)]
            if not inside:
                continue
            if len(stores) != 1 or not self.index.ahead(stores[0], reader):
                return False
        return True

    def _fp64_zero(self, node: ast.expr, reader: ast.stmt) -> bool:
        if isinstance(node, ast.Name):
            store = self._bound(node.id, reader)
            return store is not None and self._fp64_zero(store.value, store)
        return _is_call(node, _FP64) and _is_zero(node.args[0])  # type: ignore[attr-defined]

    def _kind(self, node: ast.expr, seen: frozenset[str] = frozenset()) -> str | None:
        """The float type of ``node`` by its spelling, when it is fp32 or a
        16-bit float (whose values fp32 holds exactly): a cast, a load of
        a tensor of the type, a select of two values of one type, fp32
        arithmetic, a name bound once to one of these."""
        if isinstance(node, ast.Name):
            if node.id in self.kinds:
                return self.kinds[node.id]
            stores = self.index.stores.get(node.id, [])
            if node.id in seen or len(stores) != 1:
                return None
            bound = _assigned(stores[0])
            kind = None if bound is None else self._kind(bound[1], seen | {node.id})
            self.kinds[node.id] = kind
            return kind
        if isinstance(node, ast.IfExp):
            kind = self._kind(node.body, seen)
            return kind if kind == self._kind(node.orelse, seen) else None
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return self._kind(node.operand, seen)
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)
        ):
            # 16-bit operands are left out: what their arithmetic rounds to
            # is the trace's business.
            both = self._kind(node.left, seen) == self._kind(node.right, seen) == _FP32
            return _FP32 if both else None
        if not isinstance(node, ast.Call) or node.keywords:
            return None
        path = call_path_str(node.func)
        if path in _EXACT and len(node.args) == 1:
            return path
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "bitcast"
            and len(node.args) == 1
        ):
            # A lane of a packet, read by its bits.
            kind = call_path_str(node.args[0])
            return kind if kind in _EXACT else None
        if path == _POLICY_LOAD and len(node.args) >= 2:
            kind = call_path_str(node.args[1])
            return kind if kind in _EXACT else None
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "load"
            and not node.args
        ):
            return self._pointer(node.func.value)
        return None

    def _pointer(self, node: ast.expr) -> str | None:
        """The element type of ``tensor.iterator + ...``."""
        while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            node = node.left
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "iterator"
            and isinstance(node.value, ast.Name)
        ):
            kind = self.tensor_dtypes.get(node.value.id)
            return kind if kind in _EXACT else None
        return None

    def term(self, node: ast.expr, reader: ast.stmt) -> ast.expr | None:
        """The fp32 expression whose widening ``node`` is, to be read where
        the accumulation stands: ``value``, or ``value if mask else
        cutlass.Float32(0.0)`` for a term selected against an fp64 zero."""
        # Each step drops a name, a cast or a select.
        for _ in range(16):
            if isinstance(node, ast.Name):
                store = self._bound(node.id, reader)
                if store is None:
                    return None
                node, reader = store.value, store
            elif isinstance(node, ast.IfExp):
                if not self._fp64_zero(node.orelse, reader) or not self._kept(
                    node.test, reader
                ):
                    return None
                inner = self.term(node.body, reader)
                if inner is None:
                    return None
                return ast.IfExp(
                    test=deep_clone(node.test),
                    body=inner,
                    orelse=_expr(f"{_FP32}(0.0)"),
                )
            elif _is_call(node, _FP64):
                inner = node.args[0]  # type: ignore[attr-defined]
                kind = self._kind(inner)
                if kind is not None:
                    if not self._kept(inner, reader):
                        return None
                    value = deep_clone(inner)
                    if kind != _FP32:
                        value = _expr(f"{_FP32}({{value}})", value=value)
                    return value
                node = inner
            else:
                return None
        return None

    # -- the accumulators ---------------------------------------------------

    def accumulation(self, statement: ast.stmt, lanes: int) -> _Accumulation | None:
        bound = _assigned(statement)
        if bound is None:
            return None
        acc, value = bound
        if not (
            isinstance(value, ast.BinOp)
            and isinstance(value.op, ast.Add)
            and isinstance(value.left, ast.Name)
        ):
            return None
        assert isinstance(statement, ast.Assign)
        copy: ast.Assign | None = None
        if value.left.id != acc:
            # ``copy = acc``, bound for this statement alone, with no store
            # of ``acc`` between the two.
            copy = self._bound(value.left.id, statement)
            if copy is None or self.index.reads.get(value.left.id) != [statement]:
                return None
            source = copy.value
            block = self.index.block[id(statement)]
            if (
                not (isinstance(source, ast.Name) and source.id == acc)
                or self.index.block[id(copy)] is not block
            ):
                return None
            between = block[_position(block, copy) + 1 : _position(block, statement)]
            if any(
                self.index.inside(store, member)  # type: ignore[arg-type]
                if isinstance(member, ast.For)
                else store is member
                for store in self.index.stores.get(acc, ())
                for member in between
            ):
                return None
        term = self.term(value.right, statement)
        if term is None:
            return None
        return _Accumulation(acc, statement, copy, term, lanes)

    def owned(self, acc: str, items: list[_Accumulation]) -> bool:
        """Whether the loop touches ``acc`` by ``items`` alone, and every
        other store of it binds an fp64 value."""
        writes = {id(item.statement) for item in items}
        reads = {
            id(item.statement if item.copy is None else item.copy) for item in items
        }
        outside = 0
        for store in self.index.stores.get(acc, ()):
            if self.index.inside(store, self.loop):
                if id(store) not in writes:
                    return False
                continue
            bound = _assigned(store)
            if bound is None or not _is_call(bound[1], _FP64):
                return False
            outside += 1
        return outside > 0 and all(
            id(read) in reads
            for read in self.index.reads.get(acc, ())
            if self.index.inside(read, self.loop)
        )

    def match(self) -> _Site | None:
        bounds = self.bounds()
        if bounds is None or not self.scan(self.loop.body, 1):
            return None
        if any(
            self.stored(name.id)
            for bound in bounds
            for name in ast.walk(bound)
            if isinstance(name, ast.Name)
        ):
            return None
        found: dict[str, list[_Accumulation]] = {}
        for statement, lanes in self.statements:
            item = self.accumulation(statement, lanes)
            if item is not None:
                found.setdefault(item.acc, []).append(item)
        accumulations = [
            item
            for acc, items in found.items()
            if self.owned(acc, items)
            for item in items
        ]
        if not accumulations:
            return None
        accs = {item.acc for item in accumulations}
        names: dict[str, bool] = {}
        for name, stores in self.index.stores.items():
            outside = [s for s in stores if not self.index.inside(s, self.loop)]
            if name in accs or len(outside) == len(stores):
                continue
            # Bound ahead of the loop as well: a value the loop carries.
            # A binding that stands neither ahead of the loop nor behind it
            # (in a branch, say) may or may not reach it.
            carried = any(self.index.ahead(s, self.loop) for s in outside)
            if not carried and not all(self.index.ahead(self.loop, s) for s in outside):
                return None
            names[name] = carried
        site = _Site(self.loop, *bounds, accumulations, names)
        if site.terms() > WINDOW_TERMS:
            return None
        return site


def _plain_target(target: ast.expr) -> bool:
    if isinstance(target, ast.Tuple):
        return all(isinstance(element, ast.Name) for element in target.elts)
    return isinstance(target, ast.Name)


def _only_computes(node: ast.expr) -> bool:
    """Whether every call of ``node`` is proven to compute a value of its
    operands or to load: what a thread may run a second time on its own.  A
    call the relocation proofs take for pure or a load, or a packed call
    that the lane pairs put in place of such code.  Not a call by any other
    name, whatever it says: a reduce across the threads of a warp or a
    block, a store, a barrier or an inline-asm block that is not proven
    arithmetic would be run by the threads of the second run alone."""
    # At call time: the backend imports this module, and the lane pairs
    # import the compile environment, which imports the backend.
    from .pair_lane_math import PACKED_LANE_CALLS

    return all(
        _is_proven_relocatable_call(call, allow_load=True)
        or call_path_str(call.func) in PACKED_LANE_CALLS
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
    )


def compensated_sums(
    body: list[ast.stmt], *, tensor_dtypes: Mapping[str, str]
) -> list[ast.stmt]:
    """Rewrite the fp64 accumulations of fp32 terms in ``body`` (the kernel
    definition's statements) and return it.  ``tensor_dtypes`` names the
    element type of each tensor the kernel loads from."""
    # The loops that are settled: tried, rewritten, or written by a rewrite.
    settled: set[int] = set()
    while True:
        index = _Index(body)
        site = None
        # Outermost first: a loop that holds a matched one is not one itself.
        for loop in index.loops:
            if id(loop) in settled:
                continue
            settled.add(id(loop))
            site = _Matcher(index, loop, tensor_dtypes).match()
            if site is not None:
                break
        if site is None:
            return body
        settled.update(id(loop) for loop in _rewrite(body, index, site))


def _fresh(index: _Index, stem: str) -> str:
    name = stem
    count = 0
    while name in index.names:
        count += 1
        name = f"{stem}_{count}"
    index.names.add(name)
    return name


def _rewrite(body: list[ast.stmt], index: _Index, site: _Site) -> list[ast.For]:
    """Rewrite ``site`` in place; returns the loops this wrote."""
    loop = site.loop
    block = index.block[id(loop)]
    accs = site.accs
    window = site.window()
    bad = _fresh(index, "cs_bad")
    start_name = _fresh(index, "cs_window")
    span_name = _fresh(index, "cs_span")
    keep = {acc: _fresh(index, f"{acc}_cs_keep") for acc in accs}
    registers = {
        acc: tuple(_fresh(index, f"{acc}_cs_{part}") for part in ("hi", "lo", "ll"))
        for acc in accs
    }
    # The kernel's own loop, for the threads whose fp32 sums were not
    # finite: under other names, so that each name keeps one binding.
    redo = deep_clone(loop)
    renames = {name: _fresh(index, f"{name}_cs") for name in sorted(site.stored)}
    for node in ast.walk(redo):
        if isinstance(node, ast.Name) and node.id in renames:
            node.id = renames[node.id]
    # What the loop carries starts its second run as it started the first.
    carried = [
        statement_from_string(f"{renames[name]} = {name}")
        for name in sorted(site.stored)
        if site.stored[name]
    ]
    # The accumulations, in the registers.
    for item in site.accumulations:
        hi, lo, ll = registers[item.acc]
        home = index.block[id(item.statement)]
        home[_position(home, item.statement)] = statement_from_string(
            f"{hi}, {lo}, {ll} = {ADD_HELPER}({hi}, {lo}, {ll}, {{value}})",
            value=item.value,
        )
        if item.copy is not None:
            del home[_position(home, item.copy)]
    _drop_dead(body, loop)
    # The windows.
    # A window's span of the loop's range, in 32 bits (the module docstring):
    # ``window`` steps, or as many as the window counter can take past
    # ``stop`` where that is fewer, and one at least, which is the loop's
    # own counter.  The steps are counted before they are multiplied.
    span = statement_from_string(
        f"{span_name} = cute.math.max({_INT32}(1), cute.math.min("
        f"{_INT32}({window}), ({_INT32}({_INT32_MAX}) - "
        f"cute.math.max({{stop}}, {_INT32}(0))) // {{step}})) * {{step}}",
        step=deep_clone(site.step),
        stop=deep_clone(site.stop),
    )
    outer = statement_from_string(
        f"for {start_name} in range({{start}}, {{stop}}, {span_name}):\n    pass",
        start=deep_clone(site.start),
        stop=deep_clone(site.stop),
    )
    assert isinstance(outer, ast.For)
    loop.iter = _expr(
        f"range({start_name}, cute.math.min({start_name} + {span_name}, "
        f"{{stop}}), {{step}})",
        stop=deep_clone(site.stop),
        step=deep_clone(site.step),
    )
    # The sum starts at -0.0, the value that every term leaves as it is,
    # a -0.0 too (``cs_total`` keeps that sign); the errors start at 0.0.
    # The -0.0 is spelled by its bits: the DSL caches a constant by Python
    # equality, under which a 0.0 created ahead of it would stand for it.
    outer.body = [
        statement_from_string(f"{register} = {start}")
        for acc in accs
        for register, start in zip(
            registers[acc],
            (_NEGATIVE_ZERO, f"{_FP32}(0.0)", f"{_FP32}(0.0)"),
            strict=True,
        )
    ]
    outer.body.append(loop)
    for acc in accs:
        hi, lo, ll = registers[acc]
        outer.body.append(
            statement_from_string(
                f"{bad} = {bad} | {NOT_FINITE_HELPER}({hi}, {lo}, {ll})"
            )
        )
        outer.body.append(
            statement_from_string(f"{acc} = {acc} + {TOTAL_HELPER}({hi}, {lo}, {ll})")
        )
    again = statement_from_string(f"if {bad}:\n    pass")
    assert isinstance(again, ast.If)
    again.body = [statement_from_string(f"{acc} = {keep[acc]}") for acc in accs]
    again.body.append(redo)
    at = _position(block, loop)
    block[at : at + 1] = [
        statement_from_string(f"{bad} = cutlass.Boolean(False)"),
        *(statement_from_string(f"{keep[acc]} = {acc}") for acc in accs),
        *carried,
        span,
        outer,
        again,
    ]
    return [outer, *(node for node in ast.walk(redo) if isinstance(node, ast.For))]


def _pure(node: ast.expr) -> bool:
    if isinstance(node, (ast.Name, ast.Constant)):
        return True
    if isinstance(node, ast.IfExp):
        return _pure(node.test) and _pure(node.body) and _pure(node.orelse)
    return _is_call(node, _FP64) and _pure(node.args[0])  # type: ignore[attr-defined]


def _drop_dead(body: list[ast.stmt], loop: ast.For) -> None:
    """Drop the fp64 values of ``loop`` that only the rewritten
    accumulations read: the widenings and their selects, which no statement
    of the kernel reads any more."""
    while True:
        read = set(_Index(body).reads)
        dropped = False
        for holder in ast.walk(loop):
            if not isinstance(holder, ast.For):
                continue
            kept = [
                statement
                for statement in holder.body
                if not (
                    (bound := _assigned(statement)) is not None
                    and bound[0] not in read
                    and _is_fp64_value(bound[1])
                )
            ]
            if len(kept) != len(holder.body):
                holder.body[:] = kept
                dropped = True
        if not dropped:
            return


def _is_fp64_value(node: ast.expr) -> bool:
    """A widening, or a select of widenings: what a term was bound to."""
    if isinstance(node, ast.IfExp):
        return (
            _pure(node.test)
            and _is_fp64_value(node.body)
            and _is_fp64_value(node.orelse)
        )
    return _is_call(node, _FP64) and _pure(node.args[0])  # type: ignore[attr-defined]
