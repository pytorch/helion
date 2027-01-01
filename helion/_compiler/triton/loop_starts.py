"""Starts of loop variables that Triton can tell apart.

Triton's frontend finds the variables that a loop changes by visiting the body
once: a variable whose SSA value behind that visit is the one ahead of the loop
is taken for unchanged (``CodeGenerator._find_carries``).  Names that start from
one value defeat it:

    a = load
    last = load
    for offset_1 in tl.range(0, 4):
        last = a
        a = a + 1

The first pass gives ``last`` the value that it has already, so Triton builds the
loop without ``last``: behind it ``last`` is ``load``, where the source gives it
the value of ``a`` in the last pass.  ``a, b = b, a + b`` from one start is wrong
in the same way, and a loop or a branch inside the loop hides the change as well.

``name_loop_starts_apart`` follows the generated code as Triton does.  A name that
Triton misses gets a start of its own ahead of the loop, if anything needs its
value behind the loop, in the loop's condition or in the next pass:

    last = tl.where(True, last, last)

The select folds away behind the frontend.  Other loops keep their code, unless
the generated code does not tell what Triton will see, as with a cast from a type
that it does not name: a name that needs a start if it is missed gets one there.
"""

from __future__ import annotations

import ast
import functools
from typing import TYPE_CHECKING
from typing import NamedTuple

import torch

from ..ast_extension import ExtendedAST
from ..ast_extension import statement_from_string
from ..ast_read_writes import Liveness
from ..ast_read_writes import ReadWrites
from ..ast_read_writes import binding_names
from ..ast_read_writes import binding_targets
from ..ast_read_writes import target_names

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping

    from ..device_function import DeviceFunction

# Among the sources of a value: it may be any.  As a constant's value: unknown.
_ANY = object()


class InlineStatement:
    """Mark snippet statements in ExtendedAST._plan, which survives
    copying the body into an outlined helper."""


class _WhileResult:
    """A distinct SSA value produced by a while loop."""


class _Value(NamedTuple):
    """What a name holds: one of ``sources``.  A source is the name that has the
    value at the start (of the function, or of a loop's body), or an object for a
    value that is computed later.  ``dtype`` is the type that a cast says it has."""

    sources: frozenset[object]
    dtype: str | None = None

    def may_be(self, other: _Value) -> bool:
        together = self.sources | other.sources
        return _ANY in together or not self.sources.isdisjoint(other.sources)

    def is_surely(self, other: _Value) -> bool:
        together = self.sources | other.sources
        return len(together) == 1 and _ANY not in together

    def or_other(self, *others: _Value) -> _Value:
        return _Value(self.sources.union(*(other.sources for other in others)))


# A name that is not listed has the value that it has at the start.
_Values = dict[str, _Value]


class Surroundings(NamedTuple):
    """What the code around the statements tells.

    ``constants``: what the frontend computes with (``tl.constexpr``), ``None`` for
    one whose value is not known and for a number passed to the kernel, as Triton
    makes a constant of one that is 1.
    ``keeps_its_code``: skip the frontend's SSA analysis for one of two reasons. A loop or
    a branch gives a tile's index another value.  The loads and stores of the tile
    read it as well (KNOWN_GAPS.md, tile-index-written-by-a-loop-or-branch), and
    some are right only because Triton misses the change.  Or a snippet of
    ``hl.inline_triton`` is more than one expression of names, constants and unary
    and binary operators (``is_arithmetic``): the pass knows
    the forms of the code that Helion generates, not all of Triton's language
    (triton-loop-variable-lost-beside-a-snippet)."""

    constants: Mapping[str, object] = {}
    keeps_its_code: bool = False
    # The names known to hold a tensor at a merge, including loop carries.
    tensors: frozenset[str] = frozenset()


def name_loop_starts_apart(
    statements: list[ast.stmt], around: Callable[[], Surroundings] = Surroundings
) -> list[ast.stmt]:
    """``statements`` with a start of its own for each loop variable that Triton
    would take for unchanged."""
    if not any(isinstance(n, _LOOPS) for s in statements for n in ast.walk(s)):
        return statements
    known = around()
    if known.keeps_its_code:
        if known.tensors and any(
            isinstance(n, ast.While) for s in statements for n in ast.walk(s)
        ):
            _LoopStarts(statements, known).zeros_only(statements, set(), set(), set())
        return statements
    return _LoopStarts(statements, known).apart(statements, {})


def surroundings(device_function: DeviceFunction) -> Surroundings:
    """Those of the code of a kernel."""
    indices = {
        name
        for strategy in device_function.tile_strategy.strategies
        for name in strategy.index_vars.values()
    }
    return Surroundings(
        device_function.constexpr_literals(),
        device_function.codegen.device_function.has_snippet_beyond_arithmetic
        # The merge behind a loop or a branch makes one variable of two.
        or not indices.isdisjoint(device_function.variable_renames()),
        frozenset(
            name
            for name, value in device_function.merged_values.items()
            if isinstance(value, torch.Tensor)
        ),
    )


_LOOPS = (ast.For, ast.While)


def is_arithmetic(snippet: ast.expr) -> bool:
    """Whether the pass can follow a kernel with this expression of
    ``hl.inline_triton``: Triton computes all of it, and it does nothing else."""
    return all(isinstance(node, _ARITHMETIC) for node in ast.walk(snippet))


_ARITHMETIC = (
    *(ast.BinOp, ast.Constant, ast.Name, ast.UnaryOp),
    *(ast.expr_context, ast.operator, ast.unaryop),
)


class _LoopStarts:
    def __init__(self, statements: list[ast.stmt], known: Surroundings) -> None:
        self.statements = statements
        self.known = known.constants
        self.tensors = known.tensors
        self.snippet_bindings: set[str] = set()
        # The names in the code that Triton reads as constants, like
        # ``Surroundings.constants``: the counter of a loop that it unrolls.
        self.constants: dict[str, object] = {}
        self.passes: dict[tuple[object, ...], _Values] = {}
        # The names that have a start ahead of a loop: one is enough, also where
        # Triton visits the loop several times.
        self.given: dict[ast.stmt, set[str]] = {}
        # How many more passes to follow one by one: an arm that Triton does not
        # compile may hold a loop of any length.
        self.budget = 10_000

    @functools.cached_property
    def needed(self) -> Liveness:
        # For every pass of the loops that Triton unrolls.
        before = self.constants, self.budget
        self.constants = {}
        needed = _Needed(self)
        needed.ahead(self.statements, set())
        self.constants, self.budget = before
        return needed

    def apart(self, statements: list[ast.stmt], values: _Values) -> list[ast.stmt]:
        """``statements`` with the starts that they need, and in ``values`` what
        Triton takes each name for behind them."""
        result: list[ast.stmt] = []
        for statement in statements:
            if isinstance(statement, _LOOPS):
                unrolled = _is_unrolled(statement)
                if unrolled and (passes := self._unrolled(statement)) is not None:
                    for count in passes:
                        self._start_pass(statement, values, count)
                        statement.body = self.apart(statement.body, values)
                else:
                    changed, needed = self._changed(statement, values)
                    seen = self._seen_to_change(statement, values)
                    inside = dict(values)
                    for name in changed & values.keys():
                        inside[name] = values[name].or_other(_new())
                    _renew(inside, seen | needed)
                    if unrolled:
                        inside.update(dict.fromkeys(_assigned(statement), _ANYTHING))
                    self._start_pass(statement, inside)
                    statement.body = self.apart(statement.body, inside)
                    if not unrolled:
                        result.extend(self._starts(statement, needed, values))
                    self._visit([statement], values, triton=True)
            elif isinstance(statement, ast.If):
                arms = self.arms(statement)
                held = [dict(values) for _arm in arms]
                for arm, arm_values in zip(arms, held, strict=True):
                    arm[:] = self.apart(arm, arm_values)
                self._join(statement, held, values, triton=True)
            else:
                self._visit([statement], values, triton=True)
            result.append(statement)
        return result

    def _starts(
        self, loop: ast.For | ast.While, needed: set[str], values: _Values
    ) -> list[ast.stmt]:
        """New starts for those of the ``needed`` names that Triton may miss."""
        result: list[ast.stmt] = []
        given = self.given.setdefault(loop, set())
        if isinstance(loop, ast.For):
            candidates = {
                name
                for name in self.tensors & values.keys() - given
                if any(isinstance(s, _WhileResult) for s in values[name].sources)
            }
            if candidates:
                overwritten = self._zero_starts(
                    loop,
                    candidates & self.needed.behind.get(loop, set()),
                    set(self.constants),
                )
                given.update(overwritten)
                self._visit([*overwritten.values()], values, triton=True)
                result.extend(overwritten.values())
        needed = needed - given
        while missed := needed - self._seen_to_change(loop, values):
            name = min(missed)
            needed = needed - {name}
            given.add(name)
            values[name] = _new()
            start = f"{name} = tl.where(True, {name}, {name})"
            result.append(statement_from_string(start))
        return result

    def zeros_only(
        self,
        body: list[ast.stmt],
        results: set[str],
        counters: set[str],
        defined: set[str],
    ) -> None:
        """Even beside an opaque snippet, a definite overwrite needs no SSA
        analysis. Follow possible dependencies on a while result through
        assignments, but zero only tensor carries already defined by
        Helion. A snippet's own locals may exist only on some paths.
        Never rewrite the snippet's statements."""
        rewritten = []
        for stmt in body:
            if isinstance(stmt, ExtendedAST) and isinstance(
                stmt._plan, InlineStatement
            ):
                # A snippet can restore the same SSA value, copy it to
                # another name or replace it with a tuple. Bindings can
                # add dependencies but cannot prove that one has ended.
                assigned = binding_names(stmt)
                self.snippet_bindings.update(assigned)
                if not results.isdisjoint(ReadWrites.from_ast(stmt).reads) or any(
                    isinstance(n, ast.While) for n in ast.walk(stmt)
                ):
                    results.update(assigned)
            elif isinstance(stmt, ast.For):
                unrolled = _is_unrolled(stmt)
                if not unrolled and results:
                    rewritten.extend(
                        self._zero_starts(
                            stmt, results & self.tensors & defined, counters
                        ).values()
                    )
                inner = counters | _loop_target(stmt) if unrolled else counters
                after = results - _loop_target(stmt)
                self.zeros_only(stmt.body, after, inner, defined.copy())
                results.update(after)  # The loop may have no trips.
            elif isinstance(stmt, ast.While):
                self.zeros_only(stmt.body, results.copy(), counters, defined.copy())
                results.update(_assigned(*stmt.body))
            elif isinstance(stmt, ast.If):
                other = results.copy()
                right = defined.copy()
                self.zeros_only(stmt.body, results, counters, defined)
                self.zeros_only(stmt.orelse, other, counters, right)
                defined.intersection_update(right)
                results.update(other)
            elif isinstance(stmt, ast.Assign):
                reads = ReadWrites.from_ast(stmt.value).reads
                depends = not results.isdisjoint(reads)
                for target in stmt.targets:
                    names = target_names(target)
                    defined.update(names)
                    if not self.snippet_bindings.isdisjoint(reads):
                        self.snippet_bindings.update(names)
                    if depends:
                        results.update(names)
                    else:
                        results.difference_update(names)
            rewritten.append(stmt)
        body[:] = rewritten

    def _zero_starts(
        self, loop: ast.For, candidates: set[str], counters: set[str]
    ) -> dict[str, ast.stmt]:
        """Sever a dead edge from a while loop into a nonempty for loop.

        Triton 3.9's remove-layout-conversions pass can drop the *result* of
        the for loop along with its unused initial value. A select folds away
        before that pass. A zero of the same type has no such dependency.
        Keep the while itself, including its condition and any effects.
        """
        call = loop.iter
        if (
            not candidates
            or not isinstance(call, ast.Call)
            or ast.unparse(call.func) not in ("range", "tl.range")
        ):
            return {}
        args = call.args[:3]
        if (
            not args
            or not all(map(_pure_bound, args))
            or any(k.arg in (None, "arg1", "arg2", "step") for k in call.keywords)
        ):
            return {}
        bounds = ReadWrites.from_ast(call).reads.keys()
        guard = ""
        # The same statement runs for each unrolled counter value. Test
        # the trip count on *each* visit, including one that must leave
        # the incoming value unchanged. Helion also writes the counter
        # expression to a temporary and casts it to the loop index type.
        # Compare the actual bounds so an integer cast is respected.
        names = {n.id for arg in args for n in ast.walk(arg) if isinstance(n, ast.Name)}
        if counters and names and (names & counters or not self.passes_of(loop)):
            lo, hi = "0", ast.unparse(args[0])
            if len(args) > 1:
                lo, hi = map(ast.unparse, args[:2])
            if len(args) < 3:
                condition = f"({lo}) < ({hi})"
            else:
                step = ast.unparse(args[2])
                condition = (
                    f"((({step}) > 0) & (({lo}) < ({hi}))) | "
                    f"((({step}) < 0) & (({lo}) > ({hi})))"
                )
            guard = f"if {condition}:\n    "
        elif not self.passes_of(loop):
            return {}
        # Require an assignment on every path before even the first read.
        if any(
            isinstance(n, (ast.Break, ast.Continue, ast.Return)) for n in ast.walk(loop)
        ):
            return {}
        starts = {}
        for name in sorted(
            candidates - bounds - Liveness().ahead(loop.body, candidates)
        ):
            start = statement_from_string(f"{guard}{name} = tl.zeros_like({name})")
            if name in self.snippet_bindings:
                # The snippet can bind even the builtin name isinstance.
                # Triton resolves this test at compile time.
                start = statement_from_string(
                    f"if {name}.__class__ is tl.tensor:\n    {{start}}", start=start
                )
            starts[name] = start
        return starts

    def _changed(
        self, loop: ast.For | ast.While, values: _Values
    ) -> tuple[set[str], set[str]]:
        """The names that a pass of ``loop`` may give another value than they have
        ahead of it, and those of them that are wrong if Triton misses them.

        It misses a name whose value behind its one visit of the body is the one
        ahead of the loop.  Another pass, also one of a loop inside, gives another
        value only if the name takes that of another name, which the loop
        changes."""
        passes = self.passes_of(loop)
        if passes == range(0):
            return set(), set()
        behind = self._one_pass(loop)
        changed = {
            name
            for name, value in behind.items()
            if any(
                not isinstance(source, str)
                or source != name
                and not _held(source, values).is_surely(_held(name, values))
                for source in value.sources
            )
        }
        if passes is None or passes[1:]:
            while found := {
                name
                for name, value in behind.items()
                if name not in changed and not changed.isdisjoint(value.sources)
            }:
                changed |= found
        needed = {
            name
            for name in changed & values.keys()
            if not (behind[name].sources - {name}).isdisjoint({*changed, _ANY})
        }
        if needed:
            # A loop that no pass reaches has no entry.
            behind_it = self.needed.behind.get(loop, set())
            needed &= behind_it | self.needed.next_pass.get(loop, set())
        return changed, needed

    def _seen_to_change(self, loop: ast.For | ast.While, values: _Values) -> set[str]:
        """The names that Triton surely takes for changed: one visit of the body,
        with the values from ahead of the loop, gives them others."""
        behind = dict(values)
        self._start_pass(loop, behind)
        self._visit(loop.body, behind, triton=True)
        return {
            name
            for name, value in behind.items()
            if not value.may_be(_held(name, values))
        }

    def _one_pass(self, loop: ast.For | ast.While) -> _Values:
        """What a pass of ``loop`` leaves, in terms of what it finds."""
        key = (loop, *sorted(self.constants.items()))
        if key not in self.passes:
            behind: _Values = {}
            self._start_pass(loop, behind)
            self._visit(loop.body, behind, triton=False)
            self.passes[key] = behind
        return self.passes[key]

    def _start_pass(
        self, loop: ast.For | ast.While, values: _Values, count: int | None = None
    ) -> None:
        """The loop's own variable has a new value.  Triton reads that of a loop
        that it unrolls as a constant, ``count`` if it is known."""
        for name in _loop_target(loop):
            values[name] = _new()
            self.constants.pop(name, None)
            if _is_unrolled(loop):
                self.constants[name] = count

    def _visit(
        self, statements: list[ast.stmt], values: _Values, *, triton: bool
    ) -> None:
        """The values behind ``statements``: as ``triton`` sees them, or as the
        program computes them."""
        for statement in statements:
            if isinstance(statement, ast.Assign):
                for target in statement.targets:
                    _assign(target, statement.value, values, triton=triton)
                    # ``n: tl.constexpr`` ahead of ``n = 2`` makes a constant of it.
                    names = target_names(target) & self.constants.keys()
                    self.constants.update(dict.fromkeys(names))
            elif isinstance(statement, (ast.AugAssign, ast.AnnAssign)):
                names = target_names(statement.target)
                _renew(values, names)
                if isinstance(statement, ast.AnnAssign):
                    # ``n: tl.constexpr = v_1.shape[0]``.
                    self.constants.update(dict.fromkeys(names))
            elif isinstance(statement, _LOOPS):
                if _is_unrolled(statement):
                    passes = self._unrolled(statement)
                    if passes is None:
                        self._start_pass(statement, values)
                        values.update(dict.fromkeys(_assigned(statement), _ANYTHING))
                    for count in passes or ():
                        self._start_pass(statement, values, count)
                        self._visit(statement.body, values, triton=triton)
                elif triton:
                    self._visit_as_triton(statement, values)
                else:
                    self._run(statement, values)
            elif isinstance(statement, ast.If):
                arms = self.arms(statement)
                held = [dict(values) for _arm in arms]
                for arm, arm_values in zip(arms, held, strict=True):
                    self._visit(arm, arm_values, triton=triton)
                self._join(statement, held, values, triton=triton)

    def _visit_as_triton(self, loop: ast.For | ast.While, values: _Values) -> None:
        """A loop's results are new values for the names that it changes."""
        behind = dict(values)
        self._start_pass(loop, behind)
        self._visit(loop.body, behind, triton=True)
        for name, value in behind.items():
            before = _held(name, values)
            if value.is_surely(before):
                continue
            result = (
                _Value(frozenset({_WhileResult()}))
                if isinstance(loop, ast.While)
                else _new()
            )
            values[name] = before.or_other(result) if value.may_be(before) else result

    def _run(self, loop: ast.For | ast.While, values: _Values) -> None:
        """What the names may hold behind any number of passes of ``loop``."""
        one_pass = self._one_pass(loop)
        ends = {}
        for name in one_pass:
            sources: set[object] = set()
            found: set[object] = {name}
            while found:
                sources |= found
                found = {
                    source
                    for reached in found
                    if isinstance(reached, str)
                    for source in _held(reached, one_pass).sources
                } - sources
            ends[name] = _Value(frozenset()).or_other(
                *(
                    _held(source, values)
                    if isinstance(source, str)
                    else _Value(frozenset({source}))
                    for source in sources
                )
            )
        values.update(ends)

    def _join(
        self, branch: ast.If, held: list[_Values], values: _Values, *, triton: bool
    ) -> None:
        """The values behind the arms.  Triton's are new ones where the arms differ,
        and for a name that both assign, unless a constant decides the branch."""
        if len(held) == 1:
            values.update(held[0])
            return
        body, orelse = held
        at_runtime = triton and self._constant(branch.test) is _RUNTIME
        directly = self._assigned_directly(branch.body)
        directly &= self._assigned_directly(branch.orelse)
        both = _assigned(*branch.body) & _assigned(*branch.orelse)
        for name in body.keys() | orelse.keys():
            value, other = _held(name, body), _held(name, orelse)
            if at_runtime and (name in directly or not value.may_be(other)):
                values[name] = _new()
            elif triton and (name in both or not value.is_surely(other)):
                values[name] = value.or_other(other, _new())
            else:
                values[name] = value.or_other(other)

    def arms(self, branch: ast.If) -> list[list[ast.stmt]]:
        """The arms of ``branch`` that may run: one if a known constant decides."""
        taken = self._constant(branch.test)
        if taken is _RUNTIME or taken is _ANY:
            return [branch.body, branch.orelse]
        return [branch.body if taken else branch.orelse]

    def _assigned_directly(self, statements: list[ast.stmt]) -> set[str]:
        """The names that ``statements`` assign outside a loop and a branch, in
        the arm of a branch that a known constant decides, or in a loop that
        Triton unrolls."""
        names: set[str] = set()
        for statement in statements:
            if isinstance(statement, ast.If):
                arms = self.arms(statement)
                if len(arms) == 1:
                    names |= self._assigned_directly(arms[0])
            elif isinstance(statement, _LOOPS):
                if _is_unrolled(statement) and self.passes_of(statement):
                    names |= self._assigned_directly(statement.body)
            else:
                targets = binding_targets(statement)
                names |= {t.id for t in targets if isinstance(t, ast.Name)}
        return names

    def _unrolled(self, loop: ast.For | ast.While) -> range | None:
        """The passes of a loop that Triton unrolls, if they are known and few."""
        passes = self.passes_of(loop)
        if passes is None or passes[self.budget :]:
            return None
        self.budget -= len(passes)
        return passes

    def passes_of(self, loop: ast.For | ast.While) -> range | None:
        """The passes of ``loop``, if constants settle them."""
        call = loop.iter if isinstance(loop, ast.For) else None
        if not isinstance(call, ast.Call) or any(
            keyword.arg in (None, "arg1", "arg2", "step") for keyword in call.keywords
        ):
            return None
        # A fourth argument of ``tl.range`` is the number of its stages.
        args = call.args[:3]
        bounds = [
            bound for arg in args if isinstance(bound := self._constant(arg), int)
        ]
        if not bounds or len(bounds) < len(args) or 0 in bounds[2:]:
            return None
        return range(*bounds)

    def _constant(self, expression: ast.expr) -> object:
        """What Triton computes for ``expression`` while it compiles, ``_ANY`` if
        that is not known or it may not, or ``_RUNTIME`` if it does not."""
        nodes = [*ast.walk(expression)]
        names = {node.id for node in nodes if isinstance(node, ast.Name)}
        constants = {**self.known, **self.constants} if names else {}
        if any(isinstance(node, _MAY_BE_CONSTANT) for node in nodes):
            return _ANY
        if not names <= constants.keys():
            # ``use_add and v_1`` is False without ``v_1`` if ``use_add`` is.
            decided = any(isinstance(node, ast.BoolOp) for node in nodes)
            return _ANY if decided else _RUNTIME
        if any(constants[name] is None for name in names):
            return _ANY
        try:
            return eval(ast.unparse(expression), {"__builtins__": {}}, constants)
        except (ArithmeticError, TypeError, ValueError):
            # In an arm that Triton does not compile.
            return _ANY


class _Needed(Liveness):
    """The names whose value a store, a call or the condition of a ``while`` loop
    needs, itself or through other values.

    A start for another name would change what Triton does with a loop that it drops
    today: the name becomes a result of the loop, and a later loop may refer to it,
    as the value that its first pass replaces.  Behind a ``while`` loop with such
    results alone a pass of Triton's own loses what the later loop computes."""

    def __init__(self, code: _LoopStarts) -> None:
        super().__init__()
        self.code = code
        self.runs = lambda loop: bool(code.passes_of(loop))
        self.arms = code.arms
        self.needed: set[ast.AST] = set()

    def _ahead_of_loop(self, loop: ast.For | ast.While, live: set[str]) -> set[str]:
        if self.code.passes_of(loop) == range(0):
            self.next_pass.setdefault(loop, set())
            return live
        passes = self.code._unrolled(loop) if _is_unrolled(loop) else None
        if passes is None:
            return super()._ahead_of_loop(loop, live)
        # Each pass by itself, with the counter as a constant.
        next_pass = self.next_pass
        constants = self.code.constants
        rebound = _assigned(*loop.body)
        for count in reversed(passes):
            self.next_pass = {}
            self.code.constants = {
                **constants,
                **{n: None if n in rebound else count for n in _loop_target(loop)},
            }
            live = self.ahead(loop.body, live) - _loop_target(loop)
            for inner, names in self.next_pass.items():
                next_pass[inner] = next_pass.get(inner, set()) | names
        self.next_pass = next_pass
        self.code.constants = constants
        return live

    def reads(self, statement: ast.stmt, live: set[str]) -> set[str]:
        if isinstance(statement, (ast.For, ast.If)):
            decides = [statement.test] if isinstance(statement, ast.If) else []
            if isinstance(statement, ast.For) and isinstance(statement.iter, ast.Call):
                call = statement.iter
                decides = [*call.args, *(keyword.value for keyword in call.keywords)]
            if self.needed.isdisjoint(ast.walk(statement)) and not any(
                map(_has_effects, decides)
            ):
                return set()
        elif not isinstance(statement, ast.While):
            values = [
                value
                for names, value in _assignments(statement)
                if not names.isdisjoint(live) or _has_effects(value)
            ]
            if values:
                self.needed.add(statement)
            return set().union(*map(_values_read, values))
        self.needed.add(statement)
        is_for = isinstance(statement, ast.For)
        return _values_read(statement.iter if is_for else statement.test)


def _assignments(statement: ast.stmt) -> list[tuple[set[str], ast.AST]]:
    """The names that ``statement`` gives a value, and what each one takes."""
    if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
        pairs = _pairs(statement.targets[0], statement.value)
        if all(isinstance(target, (ast.Name, ast.Tuple)) for target, _value in pairs):
            return [(target_names(target), value) for target, value in pairs]
    if isinstance(statement, (ast.AnnAssign, ast.AugAssign)):
        return [(target_names(statement.target), statement)]
    return [(set(), statement)]


def _values_read(node: ast.AST) -> set[str]:
    """The names that ``node`` reads for more than their type."""
    return {*ReadWrites.from_ast(node).reads} & _by_value(node)


def _by_value(node: ast.AST) -> set[str]:
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, ast.Attribute) and node.attr in ("dtype", "shape"):
        return set()
    if isinstance(node, ast.Call) and ast.unparse(node.func) == "tl.zeros_like":
        return set()
    return set().union(*map(_by_value, ast.iter_child_nodes(node)))


def _has_effects(node: ast.AST) -> bool:
    """Whether ``node`` does more than to compute a value when the kernel runs."""
    return any(
        isinstance(child, (ast.Assert, ast.NamedExpr, ast.Return, ast.With))
        or isinstance(child, ast.Call)
        and not (
            isinstance(child.func, ast.Attribute)
            and (child.func.attr in _PURE or _is_math(child.func.value))
            and all(keyword.arg != "volatile" for keyword in child.keywords)
        )
        for child in ast.walk(node)
    )


def _is_math(module: ast.expr) -> bool:
    if isinstance(module, ast.Attribute):
        return module.attr == "math"
    return isinstance(module, ast.Name) and module.id in ("tl_math", "libdevice")


_PURE = (
    *("to", "cast", "where", "full", "integer_full", "scalar_integer_full"),
    *("zeros", "zeros_like", "arange"),
    *("load", "maximum", "minimum", "sum", "max", "min", "dot"),
    *("broadcast_to", "expand_dims", "reshape", "view", "permute"),
    *("abs", "exp", "exp2", "log", "log2", "sqrt", "sin", "cos", "fma"),
    *("static_assert", "static_print"),
)
_RUNTIME = object()
_ANYTHING = _Value(frozenset({_ANY}))
# ``v_1.shape[0]`` is a constant for Triton, and so is ``v_1 is None``.
_MAY_BE_CONSTANT = (
    *(ast.Attribute, ast.Call, ast.IfExp, ast.Subscript),
    *(ast.Is, ast.IsNot),
)


# The functions of ``triton.language`` that return an operand in some call:
# ``tl.reshape(v, [])`` of a scalar ``v``, ``tl.abs(v)`` of an unsigned one.
_MAY_RETURN_AN_OPERAND = (
    *("abs", "broadcast", "broadcast_to", "cast", "expect_zero", "full", "to"),
    *("max_constancy", "max_contiguous", "multiple_of", "reshape", "to_tensor"),
    "expand_dims",
)
_NEW_WITH_DIMS = ("expand_dims", "full", "reshape")


def _new() -> _Value:
    return _Value(frozenset({object()}))


def _held(name: str, values: _Values) -> _Value:
    return values.get(name) or _Value(frozenset({name}))


def _renew(values: _Values, names: set[str]) -> None:
    values.update((name, _new()) for name in names)


def _is_unrolled(loop: ast.For | ast.While) -> bool:
    """Whether Triton visits the passes of ``loop`` one by one."""
    call = loop.iter if isinstance(loop, ast.For) else None
    return (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "static_range"
    )


def _pure_bound(arg: ast.expr) -> bool:
    """Bounds that may be repeated in a trip-count test."""
    return is_arithmetic(arg) or (
        isinstance(arg, ast.Call)
        and ast.unparse(arg.func) == "tl.cast"
        and not arg.keywords
        and len(arg.args) == 2
        and is_arithmetic(arg.args[0])
        and ast.unparse(arg.args[1]) in ("tl.int32", "tl.int64")
    )


def _loop_target(loop: ast.For | ast.While) -> set[str]:
    return target_names(loop.target) if isinstance(loop, ast.For) else set()


def _assigned(*statements: ast.stmt) -> set[str]:
    return {*ReadWrites.from_list([*statements]).writes}.union(
        *(
            _loop_target(node)
            for statement in statements
            for node in ast.walk(statement)
            if isinstance(node, ast.For)
        )
    )


def _pairs(target: ast.expr, value: ast.expr) -> list[tuple[ast.expr, ast.expr]]:
    if isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple):
        return [*zip(target.elts, value.elts, strict=False)]
    return [(target, value)]


def _assign(
    target: ast.expr, value: ast.expr, values: _Values, *, triton: bool
) -> None:
    held = {
        name.id: _value(source, values, triton=triton)
        for name, source in _pairs(target, value)
        if isinstance(name, ast.Name)
    }
    _renew(values, target_names(target))
    values.update(held)


def _value(expression: ast.expr, values: _Values, *, triton: bool) -> _Value:
    """What ``expression`` gives: the value of a name, a new one, or one of these
    where only Triton knows which, as for a cast from a type that is not known.  A
    start is a new value for Triton."""
    if isinstance(expression, ast.Name):
        return _held(expression.id, values)
    operands: list[ast.expr] = []
    if isinstance(expression, ast.Call) and isinstance(expression.func, ast.Attribute):
        name, args = expression.func.attr, expression.args
        if name == "to":
            args = [expression.func.value, *args]
        if not triton and name == "where" and len(args) == 3:
            condition, value, other = map(ast.unparse, args)
            if condition == "True" and value == other:
                return _value(args[1], values, triton=triton)
        if name in ("to", "cast") and len(args) == 2:
            operand, to_type = args
            return _cast(operand, to_type, values, triton=triton)
        # Not ``tl.full([8], s, tl.float32)``, but ``tl.full([], s, tl.float32)``.
        is_new = name in _NEW_WITH_DIMS and any(map(_names_a_dim, args))
        if name in _MAY_RETURN_AN_OPERAND and not is_new:
            operands = args
    elif isinstance(expression, ast.Subscript):
        # ``reduce_tuple_0[0]``, but not ``indices_0[:, None]``.
        is_new = "None" in ast.unparse(expression.slice)
        operands = [] if is_new else [expression.value]
    elif isinstance(expression, ast.UnaryOp) and isinstance(expression.op, ast.UAdd):
        operands = [expression.operand]
    elif isinstance(expression, ast.BoolOp):
        operands = expression.values
    elif isinstance(expression, ast.IfExp):
        operands = [expression.body, expression.orelse]
    return _new().or_other(
        *(_value(operand, values, triton=triton) for operand in operands)
    )


def _names_a_dim(argument: ast.expr) -> bool:
    """Whether ``argument`` is an axis, or a shape that is not empty."""
    if isinstance(argument, ast.UnaryOp):
        argument = argument.operand
    is_shape = isinstance(argument, (ast.List, ast.Tuple))
    return isinstance(argument, ast.Constant) or is_shape and bool(argument.elts)


def _cast(
    operand: ast.expr, to_type: ast.expr, values: _Values, *, triton: bool
) -> _Value:
    """For a cast to the type that a value has Triton returns the value."""
    value = _value(operand, values, triton=triton)
    dtype: str | None = ast.unparse(to_type)
    if isinstance(to_type, ast.Attribute) and to_type.attr == "dtype":
        if _value(to_type.value, values, triton=triton).is_surely(value):
            return value
        dtype = None
    if dtype is not None and value.dtype == dtype:
        return value
    if dtype is None or value.dtype is None:
        return value.or_other(_new())._replace(dtype=dtype or value.dtype)
    return _new()._replace(dtype=dtype)
