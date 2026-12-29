"""The statements Helion's emitters write, as the lane passes may read them.

Some passes decide what to do with a lane loop by reading its statements
for the names they bind: which statements differ per lane, which statement
a value comes from, whether a name only ever holds registers.  Such a
reading is of bindings, and Python binds names in more ways than a reader
lists: a walrus, a ``match`` capture, an import's alias, ``with ... as``,
a comprehension's target, a lambda's parameter, an exception handler's
name, a ``def``, a ``del``.  A reader that follows the forms it knows
takes a name bound in another form for one that nothing binds, and moves
or repeats the statements around it.

So those passes read a closed language and nothing else.  ``EMITTED_NODES``
is every kind of AST node that the emitters write into a lane loop and
into the statements the lane passes read around one, taken from the
emitters and from a walk over the rendered ports, examples and test
kernels (``test/test_cute_lane_statements.py`` holds the walk's result).
In statements that hold only these kinds a name is bound by the target of
an assignment or of a ``for`` and in no other way: every other binding
form is a node kind of its own (or, for ``with ... as``, a field of one)
and is not in the list.  A reader takes a name for bound or read by its
context (``names_written``, ``names_read``, ``ReadWrites``) or by its
place, and a tree that a pass builds can carry a context that its place
does not have (a target with a Load context prints as the same text), so
the language holds the two together: a context is Store on the targets of
an assignment and of a ``for``, through tuple and list targets, and Load
everywhere else.  ``emitted_forms_only`` is the one place that says so.  A
pass asks it of the statements it reads before it reads them, and leaves
statements that hold anything else as they are:

- ``hoist_warp_reduce``: the V-loop of their own for the per-lane
  statements behind a loop's last reduce (``_trailing_vloop_members``, and
  with it ``_reduce_statement_is_plain`` and
  ``_trailing_vloop_keeps_the_body``);
- ``fold_lane_reductions``: the stores behind the last reduction of a
  folded lane loop;
- ``jam_grid_lanes``: the register cache that jammed lanes share;
- ``affine_vector_io``: the realigned packet loads and the unswitched lane
  loops of ``cute_realign_packet_loads``, which read the definitions ahead
  of a loop;
- ``lane_memory_order.register_names`` and ``MemoryFacts.of``: which
  names only ever hold registers, and which tensor an address points
  into, read off the whole kernel by what its statements spell.  That
  takes more than the bindings of the language: the statements also bind
  no tensor argument's, module's or called name and store to no attribute
  (``lane_memory_order._respelled``).  What a call does is not read: a
  list that changes what a name stands for through a call that no emitter
  writes (``setattr(x, "_iterator", ...)``) is outside what these passes
  are right for.

The list is of what is generated into a lane loop and the statements
around it, not of what would be harmless: a form that no emitter writes
there is declined, not modelled.  That is of places as well as of kinds:
the emitters write ``for`` and ``while`` loops and never a loop's ``else``
clause, which a pass that builds a loop again from its body would drop, so
a loop that has one is outside the language.  A device function may hold
more than its
lane loops do (a tensor-core kernel's ``assert cutlass.const_expr(...)``,
the nested ``def`` of an epilogue's activation, a comprehension of
register tensors, an augmented assignment, a starred argument): no lane
loop holds one of those, and a kernel that does has no register names and
no known stores, so none of the transformations that ask for them is made
in it; the passes' other work on such a kernel is as it was.

One lambda is written: the combine of a warp reduction,
``cute.arch.warp_reduction(x, lambda a, b: a | b)``, in the four forms
``_ast_pass_utils.scalar_warp_combiner`` knows.  It stands for an
operator: its parameters are its own and its body reads nothing else.  Any
other lambda is outside the language.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from ._ast_pass_utils import scalar_warp_combiner

if TYPE_CHECKING:
    from collections.abc import Iterable

# Statements.  ``With`` is ``with cute.arch.elect_one():`` and its like: a
# block that binds no name (``emitted_forms_only`` refuses an ``as``).
_STATEMENTS: tuple[type[ast.AST], ...] = (
    ast.Assign,
    ast.Expr,
    ast.For,
    ast.If,
    ast.Pass,
    ast.While,
    ast.With,
    ast.withitem,
)
_EXPRESSIONS: tuple[type[ast.AST], ...] = (
    ast.Attribute,
    ast.BinOp,
    ast.BoolOp,
    ast.Call,
    ast.Compare,
    ast.Constant,
    ast.Dict,
    ast.IfExp,
    ast.List,
    ast.Name,
    ast.Slice,
    ast.Subscript,
    ast.Tuple,
    ast.UnaryOp,
    ast.keyword,
)
# The operators of an expression, which hold no name and no node, and the
# contexts of a name that is read or bound (``Del`` is none of them).
_TOKENS: tuple[type[ast.AST], ...] = (
    ast.operator,
    ast.unaryop,
    ast.boolop,
    ast.cmpop,
    ast.Load,
    ast.Store,
)
EMITTED_NODES: tuple[type[ast.AST], ...] = (*_STATEMENTS, *_EXPRESSIONS, *_TOKENS)


def emitted_forms_only(statements: Iterable[ast.AST]) -> bool:
    """Whether every node of ``statements`` is of a kind the emitters write
    (``EMITTED_NODES``; a warp reduction's combine is taken whole), no
    ``with`` binds a name, no loop has an ``else`` clause and every context
    stands where the grammar puts it (``Store`` where an assignment or a
    ``for`` binds, ``Load`` at every other place, none missing): the
    statements then bind names as the targets of assignments and of ``for``
    loops alone, and a name's context says which it is."""
    # (a node, and whether it stands where a name is bound: by the field
    # of its parent that holds it, since one node object may sit at
    # several places of a tree, a target's among them)
    pending: list[tuple[ast.AST, bool]] = [(node, False) for node in statements]
    while pending:
        node, bound = pending.pop()
        if (
            not isinstance(node, EMITTED_NODES)
            or (isinstance(node, ast.withitem) and node.optional_vars is not None)
            or (isinstance(node, (ast.For, ast.While)) and node.orelse)
        ):
            return False
        if "ctx" in node._fields and not isinstance(
            getattr(node, "ctx", None), ast.Store if bound else ast.Load
        ):
            return False
        binding = ""
        if isinstance(node, ast.Assign):
            binding = "targets"
        elif isinstance(node, ast.For):
            binding = "target"
        elif bound and isinstance(node, (ast.Tuple, ast.List)):
            binding = "elts"
        combine = scalar_warp_combiner(node)
        for field, value in ast.iter_fields(node):
            pending.extend(
                (child, field == binding)
                for child in (value if isinstance(value, list) else [value])
                if isinstance(child, ast.AST) and child is not combine
            )
    return True
