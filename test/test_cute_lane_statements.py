"""The closed language of the lane passes (``lane_statements``): the AST
node kinds the emitters write, the one function that says whether
statements hold nothing else, and the passes that ask it before they read
the names the statements bind (the hoist's loop of its own, the lane fold's
stores behind the reductions, ``register_names``, the jam's shared cache,
the realigned packet loads; the last two have their declined forms in
``test_cute_jam_grid_lanes_ast.py`` and
``test_cute_realign_packet_loads.py``)."""

from __future__ import annotations

import _ast
import ast
import sys
import textwrap
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute import affine_vector_io
from helion._compiler.cute import fold_lane_reductions
from helion._compiler.cute import hoist_warp_reduce
from helion._compiler.cute import jam_grid_lanes
from helion._compiler.cute import lane_memory_order
from helion._compiler.cute.fold_lane_reductions import fold_lane_reductions as fold
from helion._compiler.cute.hoist_warp_reduce import hoist_warp_reduce_from_vloop
from helion._compiler.cute.lane_memory_order import MemoryFacts
from helion._compiler.cute.lane_memory_order import register_names
from helion._compiler.cute.lane_statements import EMITTED_NODES
from helion._compiler.cute.lane_statements import emitted_forms_only
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_lane_fold import copy_config
from helion._testing.cute_lane_fold import copy_inputs
from helion._testing.cute_lane_fold import fold_sites
from helion._testing.cute_lane_fold import lane_body
from helion._testing.cute_lane_fold import new_var_factory
from helion._testing.cute_lane_fold import online_softmax_rows_copy
from helion._testing.stored_row_kernels import doubled_rows_into
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.cpu_only

# The node classes of this Python's grammar that make nodes: the classes of
# the parser's own module that no other of them subclasses.  ``ast`` holds
# more, which are no part of the grammar: the classes of older grammars
# (``ast.Num`` and its like are subclasses of ``ast.Constant`` until Python
# 3.14, ``ast.Index``), and Helion's wrappers subclass node classes
# elsewhere.
_GRAMMAR = {
    cls
    for cls in vars(_ast).values()
    if isinstance(cls, type) and issubclass(cls, ast.AST)
}
_NODE_CLASSES = sorted(
    (
        cls
        for cls in _GRAMMAR
        if not any(sub in _GRAMMAR for sub in cls.__subclasses__())
    ),
    key=lambda cls: cls.__name__,
)
_OUTSIDE = [cls for cls in _NODE_CLASSES if not issubclass(cls, EMITTED_NODES)]


def test_the_list_is_what_the_emitters_write() -> None:
    """The statements and expressions of the list, by name: a kind is added
    with the emitter that writes it, and every kind that binds a name
    outside an assignment's or a ``for``'s target stays out.  The operators
    are in as families (they hold no name and no node), with the contexts
    of a name that is read or bound."""
    families = (ast.operator, ast.unaryop, ast.boolop, ast.cmpop)
    named = sorted(
        cls.__name__
        for cls in _NODE_CLASSES
        if issubclass(cls, EMITTED_NODES) and not issubclass(cls, families)
    )
    assert named == [
        "Assign",
        "Attribute",
        "BinOp",
        "BoolOp",
        "Call",
        "Compare",
        "Constant",
        "Dict",
        "Expr",
        "For",
        "If",
        "IfExp",
        "List",
        "Load",
        "Name",
        "Pass",
        "Slice",
        "Store",
        "Subscript",
        "Tuple",
        "UnaryOp",
        "While",
        "With",
        "keyword",
        "withitem",
    ]
    assert all(
        issubclass(cls, EMITTED_NODES)
        for cls in _NODE_CLASSES
        if issubclass(cls, families)
    )


# One case a node class of the grammar outside the list (about 60, by the
# Python that runs the test): the list is closed, so the function is held to
# every other kind there is, not to the ones a reader would think of.  A case
# parses three statements and compiles nothing.
@pytest.mark.parametrize("cls", _OUTSIDE, ids=lambda cls: cls.__name__)
def test_statements_that_hold_any_other_node_kind_are_not_the_emitters(
    cls: type[ast.AST],
) -> None:
    """Every node class of this Python's grammar that is not in the list:
    statements that hold one node of it, anywhere, are declined."""
    node = cls(**dict.fromkeys(cls._fields))
    body = ast.parse("a = cutlass.Float32(b)\nfor k in range(4):\n    c = (a, k)").body
    assert emitted_forms_only(body)
    loop = body[1]
    assert isinstance(loop, ast.For) and isinstance(loop.body[0], ast.Assign)
    held = loop.body[0].value
    assert isinstance(held, ast.Tuple)
    held.elts.append(node)  # type: ignore[arg-type]
    assert not emitted_forms_only(body)
    assert not emitted_forms_only([loop])
    assert emitted_forms_only(body[:1])


@pytest.mark.parametrize(
    "combine",
    [
        "a * b",
        "a | b",
        "cute.math.max(a, b, propagate_nan=True)",
        "cute.math.min(a, b, propagate_nan=True)",
    ],
)
def test_the_combine_of_a_warp_reduction_is_the_one_lambda(combine: str) -> None:
    """``cute.arch.warp_reduction(x, lambda a, b: a | b)``: the emitters
    write the combine of a reduction as a lambda, in four forms.  It is
    taken whole, as the operator it stands for.  The same lambda anywhere
    else, another lambda in that place and a combine with another body are
    outside the language."""
    emitted = (
        f"s = cute.arch.warp_reduction(v, lambda a, b: {combine}, threads_in_group=4)"
    )
    assert emitted_forms_only(ast.parse(emitted).body)
    for other in (
        f"f = lambda a, b: {combine}",
        f"s = helper(v, lambda a, b: {combine})",
        f"s = cute.arch.warp_reduction(v, lambda a, c: {combine.replace('b', 'c')})",
        "s = cute.arch.warp_reduction(v, lambda a, b: a[0] | b)",
        f"s = cute.arch.warp_reduction(v, lambda a, b: {combine}, lambda c: c[0])",
    ):
        assert not emitted_forms_only(ast.parse(other).body), other


def test_a_with_that_binds_a_name_is_not_the_emitters() -> None:
    """``with cute.arch.elect_one():`` is written; ``with ... as name:``
    binds a name where no assignment stands."""
    assert emitted_forms_only(ast.parse("with cute.arch.elect_one():\n    a = b").body)
    assert not emitted_forms_only(ast.parse("with scope() as a:\n    pass").body)


def test_a_with_target_without_a_store_context_is_not_the_emitters() -> None:
    """``with ... as name`` is outside the language whatever context the
    name carries: a tree that a pass builds may give it Load, which is the
    context of every place that binds nothing."""
    (statement,) = ast.parse("with scope() as a:\n    pass").body
    assert isinstance(statement, ast.With)
    target = statement.items[0].optional_vars
    assert isinstance(target, ast.Name)
    target.ctx = ast.Load()
    assert not emitted_forms_only([statement])


# A statement for each way Python binds or unbinds a name that is no
# assignment's and no ``for``'s target, and for the other kinds outside the
# list that source text can hold.  Every one names ``t``.
_OTHER_FORMS = {
    "walrus": "k = cutlass.Float32((t := p))",
    "match capture": "match p:\n    case t:\n        pass",
    "match star": "match (p, p):\n    case [*t]:\n        pass",
    "match mapping": "match p:\n    case {'a': 1, **t}:\n        pass",
    "match class": "match p:\n    case int(real=t) | float(real=t):\n        pass",
    "match singleton": "match p:\n    case None:\n        t",
    "import": "import math as t",
    "import from": "from math import pi as t",
    "with as": "with scope(p) as t:\n    pass",
    "async": "async def f():\n    async with a as t:\n        pass\n"
    "    async for t in a:\n        await t",
    "comprehension": "k = [t for t in (p,)]",
    "set comprehension": "k = {t for t in (p,)}",
    "dict comprehension": "k = {t: t for t in (p,)}",
    "generator": "k = sum(t for t in (p,))",
    "lambda": "k = lambda t: t",
    "handler": "try:\n    pass\nexcept Exception as t:\n    pass",
    "def": "def t():\n    global p\n    return p",
    "nonlocal": "def f():\n    nonlocal t\n    yield t\n    yield from t",
    "class": "class t:\n    pass",
    "del": "del t",
    "augmented": "t += p",
    "annotated": "t: float = p",
    "starred": "k = [*t]",
    "set": "k = {t}",
    "f-string": "k = f'{t}'",
    "assert": "assert t",
    "raise": "raise t",
    "break": "for k in t:\n    break",
    "continue": "for k in t:\n    continue",
}
# The forms of a newer grammar than the oldest Python Helion runs on, each
# with the version that parses it.
_OTHER_FORMS.update(
    {
        name: form
        for version, name, form in (
            (
                (3, 11),
                "handler group",
                "try:\n    pass\nexcept* Exception as t:\n    pass",
            ),
            ((3, 12), "type alias", "type t[A, *B, **C] = int"),
            ((3, 14), "t-string", "k = t'{t}'"),
        )
        if sys.version_info >= version
    }
)
# What no statement of a kernel can hold: the roots of a parse and a type
# comment's line.
_NO_STATEMENT_HOLDS = {
    "Expression",
    "FunctionType",
    "Interactive",
    "Module",
    "TypeIgnore",
}


def test_the_other_forms_cover_every_kind_outside_the_list() -> None:
    """``_OTHER_FORMS`` holds a node of every kind outside the list that a
    statement can hold, so the tests below decline each of them."""
    held = {
        type(node).__name__
        for text in _OTHER_FORMS.values()
        for node in ast.walk(ast.parse(text))
        if not isinstance(node, (*EMITTED_NODES, ast.Module))
    }
    assert held == {cls.__name__ for cls in _OUTSIDE} - _NO_STATEMENT_HOLDS
    for text in _OTHER_FORMS.values():
        assert not emitted_forms_only(ast.parse(text).body), text


_STORED_ROW = """
_v0 = cute.arch.load(x.iterator + lane_base_1, ir.VectorType.get([4], cutlass.Float32.mlir_type))
p = cutlass.Float32(0.5)
for vec_lane_1 in cutlass.range_constexpr(4):
    v = cutlass.Float32(_v0[vec_lane_1])
    s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
    for k in cutlass.range_constexpr(1):
{once}
    (out.iterator + lane_base_1 + vec_lane_1).store(v - s)
"""  # noqa: B950
_KEPT_LOOP = "reduction left in a vector lane loop"


def _hoist_stored_row(once: str, registers: frozenset[str] | None = None) -> str:
    """The hoisted form of a packet's V-loop that stores its lanes behind
    its reduce, with ``once`` among the statements for all lanes, in a
    kernel that stores through ``out``, proven apart from ``x``.  A loop
    that stays as it is is refused: its store reads the reduce's result.
    ``registers``: the kernel's register names where they are not read off
    these statements."""
    text = _STORED_ROW.format(once=textwrap.indent(once, " " * 8))
    body = ast.parse(text).body
    tensors = frozenset({"x", "out"})
    memory = MemoryFacts.of(body, tensors, [tensors], frozenset({"out"}))
    if registers is not None:
        memory = MemoryFacts(tensors, [tensors], registers, frozenset({"out"}))
    hoisted = hoist_warp_reduce_from_vloop(body, memory=memory)
    return ast.unparse(ast.Module(body=hoisted, type_ignores=[]))


# The three grids over ``_OTHER_FORMS`` below (about 30 cases each, by the
# Python that runs them) hold each reader of bindings, the hoist's loop of
# its own, ``register_names`` and the lane fold's stores, to every form
# outside the list: a reader that follows the forms it knows passes for the
# ones a shorter grid names.  A case rewrites one hand-written statement
# list; no kernel is compiled.
@pytest.mark.parametrize("form", _OTHER_FORMS.values(), ids=_OTHER_FORMS.keys())
def test_a_v_loop_that_holds_another_kind_gets_no_loop_of_its_own(form: str) -> None:
    """The hoist's loop of its own is formed on the names the V-loop's
    statements bind.  A loop that holds a node kind the emitters do not
    write keeps its reduces, whatever the node does: the list is not asked
    what would be harmless."""
    with pytest.raises(exc.BackendUnsupported, match=_KEPT_LOOP):
        _hoist_stored_row(form)


@pytest.mark.parametrize("form", ["match capture", "import from"])
def test_the_hoist_asks_of_its_own_loop(form: str) -> None:
    """The hoist does not rest on ``register_names`` having declined the
    kernel: handed facts in which the loaded packet is a register, it
    still leaves a V-loop that holds another kind as it is.  (Without its
    own question these two would get a loop of their own: the pass
    does not look at the kinds of the statements inside a ``for`` that
    runs for all lanes.)"""
    assert ".store(v - s)" in _hoist_stored_row("pass", frozenset({"_v0"}))
    with pytest.raises(exc.BackendUnsupported, match=_KEPT_LOOP):
        _hoist_stored_row(_OTHER_FORMS[form], frozenset({"_v0"}))


def test_a_v_loop_of_emitted_kinds_gets_its_loop() -> None:
    """The twin: the statement for all lanes is an assignment."""
    code = _hoist_stored_row("t = cutlass.Float32(p)")
    trailing = code[code.index("warp_reduction_sum") :]
    assert trailing.count("for vec_lane_1") == 1
    assert trailing.index("t = cutlass.Float32(p)") < trailing.index("for vec_lane_1")
    assert ".store(v - s)" in trailing[trailing.index("for vec_lane_1") :]


_CACHE = "c = cute.make_rmem_tensor(4, cutlass.Float32)\n"


@pytest.mark.parametrize("form", _OTHER_FORMS.values(), ids=_OTHER_FORMS.keys())
def test_a_kernel_that_holds_another_kind_has_no_register_names(form: str) -> None:
    """``register_names`` reads a kernel's bindings off its assignments and
    ``for`` targets.  In a kernel that holds any other kind no name is
    taken for a register, neither the one the other kind names (``t``) nor
    one it does not touch (``c``): a subscript of either may load memory.
    The kernel's memory facts name no stored tensor either."""
    caches = _CACHE + _CACHE.replace("c = ", "t = ")
    tensors = frozenset({"x", "out"})
    body = ast.parse(caches + "m = c[0] + t[0]").body
    assert register_names(body, tensors) == {"c", "t"}
    body = ast.parse(caches + form + "\nm = c[0] + t[0]").body
    assert register_names(body, tensors) == frozenset()
    facts = MemoryFacts.of(body, tensors, [tensors], frozenset({"out"}))
    assert facts.reads(body[-1]) == [None, None]
    # (nor is a tensor argument's name known to name its tensor there)
    assert facts.written is None and not facts.proven_apart()


def _target(statement: ast.stmt) -> ast.expr:
    """What an assignment (its first target) or a ``for`` binds."""
    if isinstance(statement, ast.For):
        return statement.target
    assert isinstance(statement, ast.Assign)
    return statement.targets[0]


def _bare(statement: ast.stmt) -> None:
    """The target of ``statement`` as a tree that a pass builds may carry
    it: its names, tuples and lists with a Load context."""
    for part in ast.walk(_target(statement)):
        if isinstance(part, (ast.Name, ast.Tuple, ast.List)):
            part.ctx = ast.Load()


_BARE_TARGETS = {
    "for": "for c in pointers:\n    pass",
    "assignment": "c = pointers",
    "tuple": "(c, d) = (x, y)",
    "nested tuple": "d, (c, e) = (x, (y, x))",
    "list": "[c, d] = (x, y)",
}


@pytest.mark.parametrize("form", _BARE_TARGETS.values(), ids=_BARE_TARGETS.keys())
def test_a_target_without_a_store_context_is_not_the_emitters(form: str) -> None:
    """A reader takes a name for bound by its context or by its place, and
    a tree that a pass builds can carry a target with a Load context (it
    prints as the same text).  The language holds the two together: such
    a statement is outside it, so a register cache that the statement
    rebinds is no register by either reading, and a subscript of it reads
    memory."""
    tensors = frozenset({"x", "out"})
    body = ast.parse(_CACHE + form + "\nm = c[0]").body
    assert emitted_forms_only(body)
    assert "c" not in register_names(body, tensors)
    _bare(body[1])
    printed = ast.unparse(ast.Module(body=body, type_ignores=[]))
    assert printed == ast.unparse(ast.parse(_CACHE + form + "\nm = c[0]"))
    assert not emitted_forms_only(body)
    assert register_names(body, tensors) == frozenset()
    facts = MemoryFacts.of(body, tensors, [tensors], frozenset({"out"}))
    assert facts.reads(body[-1]) == [None]
    assert facts.written is None
    body = ast.parse(_CACHE + "m = c[0]").body
    assert "c" in register_names(body, tensors)


def test_a_context_stands_where_the_grammar_puts_it() -> None:
    """Store on what an assignment or a ``for`` binds, element stores
    among them, and Load everywhere else, by the place of a node: one node
    object may sit at two places of a tree."""
    for text in ("c[0] = v", "c.field = v", "for c[0] in rows:\n    pass"):
        body = ast.parse(text).body
        assert emitted_forms_only(body)
        target = _target(body[0])
        assert isinstance(target, (ast.Subscript, ast.Attribute))
        target.ctx = ast.Load()
        assert not emitted_forms_only(body), text
    # a read that carries a Store context
    body = ast.parse("m = c[0] + d").body
    read = body[0].value.right  # type: ignore[attr-defined]
    assert isinstance(read, ast.Name)
    read.ctx = ast.Store()
    assert not emitted_forms_only(body)
    # the target's own node, read in the value
    body = ast.parse("c = (v, v)").body
    assign = body[0]
    assert isinstance(assign, ast.Assign) and isinstance(assign.value, ast.Tuple)
    assign.value.elts[0] = assign.targets[0]
    assert not emitted_forms_only(body)
    # the target's own node as the whole value
    body = ast.parse("c = v").body
    assign = body[0]
    assert isinstance(assign, ast.Assign)
    assign.value = assign.targets[0]
    assert not emitted_forms_only(body)
    # the target's own node of a later statement, read by an earlier one:
    # a context is held at every place a node stands, whichever the walk
    # meets first
    body = ast.parse("m = c + d\nc = v").body
    first, second = body
    assert isinstance(first, ast.Assign) and isinstance(second, ast.Assign)
    assert isinstance(first.value, ast.BinOp)
    first.value.left = second.targets[0]
    assert not emitted_forms_only(body)
    assert not emitted_forms_only(body[::-1])
    # a read without a context, which no reader of names would see
    body = ast.parse("t = cutlass.Float32(v * 2.0)").body
    assert emitted_forms_only(body)
    (read,) = (
        node
        for node in ast.walk(body[0])
        if isinstance(node, ast.Name) and node.id == "v"
    )
    read.ctx = None  # type: ignore[assignment]
    assert not emitted_forms_only(body)


@pytest.mark.parametrize(
    "rebinding",
    ["x = out", "for x in (out,):\n    pass", "x, n = (out, 0)", "if n:\n    out = x"],
)
def test_a_kernel_that_binds_a_tensor_arguments_name_has_no_known_stores(
    rebinding: str,
) -> None:
    """An address is held to point into the tensor argument whose name it
    spells.  A kernel that binds such a name again says nothing of the
    tensor behind it: its facts name no stored tensor, so nothing is
    proven apart, and it has no register names."""
    tensors = frozenset({"x", "out"})
    load = "v = (x.iterator + 1).load()"
    body = ast.parse(_CACHE + load).body
    facts = MemoryFacts.of(body, tensors, [tensors], frozenset({"out"}))
    assert facts.written == {"out"} and facts.proven_apart()
    assert facts.registers == {"c"}
    body = ast.parse(_CACHE + rebinding + "\n" + load).body
    assert emitted_forms_only(body)
    facts = MemoryFacts.of(body, tensors, [tensors], frozenset({"out"}))
    assert facts.written is None and not facts.proven_apart()
    assert facts.registers == frozenset()


def test_a_tensor_arguments_name_is_bound_under_the_spelling_the_rename_gives() -> None:
    """``next_x = out`` where the final rename folds ``next_x`` into ``x``:
    the emitted text binds ``x``.  Two arguments under one final name say
    nothing either."""
    tensors = frozenset({"x", "out"})
    body = ast.parse(_CACHE + "next_x = out\nv = (x.iterator + 1).load()").body
    known = MemoryFacts.of(body, tensors, [tensors], frozenset({"out"}))
    assert known.written == {"out"} and known.registers == {"c"}
    for renames in ({"next_x": "x"}, {"next_x": "x", "x": "x"}, {"out": "x"}):
        facts = MemoryFacts.of(body, tensors, [tensors], frozenset({"out"}), renames)
        assert facts.written is None and not facts.proven_apart(), renames
        assert not facts.registers
    other = {"next_x": "next_x", "n": "m"}
    facts = MemoryFacts.of(body, tensors, [tensors], frozenset({"out"}), other)
    assert facts.written == {"out"} and facts.proven_apart()


# Lane k loads, through ``x``, the element that lane k - 1 stores through
# ``out``: apart, the loop of its own is right; where ``x`` spells ``out``
# it loads that element again behind the store.
_SPELLED_ROW = """{top}
_v0 = cute.arch.load(x.iterator + lane_base_1, ir.VectorType.get([4], cutlass.Float32.mlir_type))
{ahead}
for vec_lane_1 in cutlass.range_constexpr(4):
    v = cutlass.Float32({load})
    s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
    (out.iterator + lane_base_1 + vec_lane_1).store(v - s)
"""
_THROUGH_X = "(x.iterator + lane_base_1 + (vec_lane_1 + 3) % 4).load()"
_THROUGH_C = "c[(vec_lane_1 + 3) % 4]"
# The statements ahead of the loop, the lane's load, and the kernel's first
# statement (a name bound anywhere is a local of the whole function).  One
# case for each place a statement can change a spelling from, since the rule
# reads each by a test of its own: a store to an attribute at each place a
# target stands (an assignment, a tuple, a ``for``), an element behind an
# attribute, the attribute of an object under another name (the tensor, its
# pointer, a module), the mapping behind the attributes under a name, and a
# binding of a module's and of a called name.
_RESPELLED = {
    # (``_iterator`` is the field behind the DSL's read-only ``iterator``)
    "the tensor's field": ("x._iterator = out.iterator", _THROUGH_X),
    "an attribute": ("x.iterator = out.iterator", _THROUGH_X),
    "an attribute in a tuple": ("(x.iterator, t) = (out.iterator, 0)", _THROUGH_X),
    "an attribute as a for target": (
        "for x.iterator in (out.iterator,):\n    pass",
        _THROUGH_X,
    ),
    "an element behind an attribute": (
        "x.__dict__['_iterator'] = out.iterator",
        _THROUGH_X,
    ),
    "the tensor under another name": ("y = x\ny._iterator = out.iterator", _THROUGH_X),
    "the mapping behind the attributes": (
        "d = x.__dict__\nd['_iterator'] = out.iterator",
        _THROUGH_X,
    ),
    "the pointer's field": ("p = x.iterator\np.value = out.iterator.value", _THROUGH_X),
    "a module's name": (_CACHE.strip(), _THROUGH_C, "cute = shadow"),
    "a module's attribute": (
        "cute.make_rmem_tensor = shadow\n" + _CACHE.strip(),
        _THROUGH_C,
    ),
    "a module under another name": (
        "m = cute\nm.make_rmem_tensor = shadow\n" + _CACHE.strip(),
        _THROUGH_C,
    ),
    "a called name": ("n = float(1.0)", _THROUGH_X, "float = shadow"),
}


def _spelled_row(form: str) -> list[ast.stmt]:
    ahead, load, *top = _RESPELLED[form]
    return ast.parse(_SPELLED_ROW.format(top="".join(top), ahead=ahead, load=load)).body


def _spelled_facts(body: list[ast.stmt]) -> MemoryFacts:
    tensors = frozenset({"x", "out"})
    return MemoryFacts.of(body, tensors, [tensors], frozenset({"out"}))


@pytest.mark.parametrize("form", _RESPELLED)
def test_a_kernel_that_may_change_what_a_spelling_stands_for_has_no_known_stores(
    form: str,
) -> None:
    """An address is held to point into the tensor argument whose name it
    spells, and a register to be what the call that makes it spells.  A
    statement that stores to an attribute (of the tensor, of a module, of
    either under another name), names the mapping behind the attributes,
    or binds a module's or a called name changes that without binding a
    tensor argument's name: such a kernel has no known stores and no
    register names, and its V-loop keeps its reduces."""
    body = _spelled_row(form)
    assert emitted_forms_only(body)
    facts = _spelled_facts(body)
    assert facts.written is None and not facts.proven_apart()
    assert facts.registers == frozenset()
    assert register_names(body) == frozenset()
    with pytest.raises(exc.BackendUnsupported, match=_KEPT_LOOP):
        hoist_warp_reduce_from_vloop(body, memory=facts)


def test_a_kernel_that_leaves_its_spellings_alone_keeps_its_facts() -> None:
    """The twin: the load is through another argument, proven apart, and
    the statements ahead of the loop store to an element of a name (a
    register cache, the stored tensor) and read attributes."""
    ahead = _CACHE + "c[0] = cutlass.Float32(0)\nout[0] = c[1]\nn = x.shape[0]"
    ahead += "\nrows[0][1] = n"
    body = ast.parse(_SPELLED_ROW.format(top="", ahead=ahead, load=_THROUGH_X)).body
    facts = _spelled_facts(body)
    assert facts.written == {"out"} and facts.proven_apart()
    hoisted = hoist_warp_reduce_from_vloop(body, memory=facts)
    code = ast.unparse(ast.Module(body=hoisted, type_ignores=[]))
    assert code.count("for vec_lane_1") == 2
    # An element behind an attribute is no element of a name, whatever the
    # attribute: no emitter stores one.
    body = ast.parse("x.iterator[0] = v").body
    assert emitted_forms_only(body) and _spelled_facts(body).written is None


def test_a_spelled_name_is_bound_under_the_spelling_the_rename_gives() -> None:
    """``next_cute = shadow`` where the final rename folds ``next_cute``
    into ``cute``: the emitted text binds the module's name.  So for a
    called name, whichever of the binding and the call the rename spells
    anew."""
    tensors = frozenset({"x", "out"})
    helper = "_cute_realigned_packet_load"
    for binding, called, renames in (
        ("next_cute = shadow", helper, {"next_cute": "cute"}),
        ("next_load = shadow", helper, {"next_load": helper}),
        ("load = shadow", "next_load", {"next_load": "load"}),
    ):
        text = f"{_CACHE}{binding}\nv = {called}(x.iterator, 4)"
        body = ast.parse(text).body
        known = MemoryFacts.of(body, tensors, [tensors], frozenset({"out"}))
        assert known.written == {"out"} and known.registers == {"c"}
        facts = MemoryFacts.of(body, tensors, [tensors], frozenset({"out"}), renames)
        assert facts.written is None and not facts.registers, binding
    # A module's own name under the rename: the emitted text binds ``alias``
    # and calls ``alias.make_rmem_tensor``.
    body = ast.parse(f"{_CACHE}alias = shadow\nv = {helper}(x.iterator, 4)").body
    known = MemoryFacts.of(body, tensors, [tensors], frozenset({"out"}))
    assert known.written == {"out"} and known.registers == {"c"}
    for statements in (body, _spelled_row("a module's name")):
        facts = MemoryFacts.of(
            statements, tensors, [tensors], frozenset({"out"}), {"cute": "alias"}
        )
        assert facts.written is None and not facts.registers


_READ_ROW = """
_v0 = cute.arch.load(x.iterator + lane_base_1, ir.VectorType.get([4], cutlass.Float32.mlir_type))
c = cute.make_rmem_tensor(4, cutlass.Float32)
{rebinding}
for vec_lane_1 in cutlass.range_constexpr(4):
    v = cutlass.Float32(_v0[vec_lane_1])
    s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
    (out.iterator + lane_base_1 + vec_lane_1).store(v - s)
    {reader}
    (out.iterator + lane_base_1 + vec_lane_1 + 4).store(m)
"""  # noqa: B950
_READ = "m = cutlass.Float32(c[0])"
_HIDDEN_READS = {
    "walrus": (
        "flag = cutlass.Float32((c := out.iterator + lane_base_1) is None)",
        _READ,
    ),
    "match": ("match out.iterator + lane_base_1:\n    case c:\n        pass", _READ),
    "with": ("with scope(out.iterator + lane_base_1) as c:\n    pass", _READ),
    "comprehension": (
        "pass",
        "(m,) = [cutlass.Float32(c[0]) for c in (out.iterator + lane_base_1,)]",
    ),
    "for target": ("for c in (out.iterator + lane_base_1,):\n    pass", _READ),
    "assignment": ("c = out.iterator + lane_base_1", _READ),
}


def _hoist_read_row(
    rebinding: str,
    reader: str,
    bare_target: bool = False,
    renames: dict[str, str] | None = None,
) -> str:
    body = ast.parse(_READ_ROW.format(rebinding=rebinding, reader=reader)).body
    if bare_target:
        loop = body[2]
        assert isinstance(loop, ast.For) and isinstance(loop.target, ast.Name)
        loop.target = ast.Name(id=loop.target.id, ctx=ast.Load())
    tensors = frozenset({"x", "out"})
    memory = MemoryFacts.of(body, tensors, [tensors], frozenset({"out"}), renames)
    hoisted = hoist_warp_reduce_from_vloop(body, memory=memory, rename_groups=renames)
    return ast.unparse(ast.Module(body=hoisted, type_ignores=[]))


@pytest.mark.parametrize(
    "rebinding, reader", _HIDDEN_READS.values(), ids=_HIDDEN_READS.keys()
)
def test_a_load_of_the_stored_tensor_through_a_rebound_cache_name_keeps_the_loop(
    rebinding: str, reader: str
) -> None:
    """One tensor in place: ``c`` is a pointer into ``out`` by the time
    ``m = c[0]`` runs, behind the lanes' stores through ``out``.  As a
    statement for all lanes that reads no memory it would run once, ahead
    of the loop of its own, and load the element before the lanes stored
    it.  The loop is kept, however the name is rebound: by a form outside
    the list, by a ``for`` target with or without a Store context, by an
    assignment."""
    with pytest.raises(exc.BackendUnsupported, match=_KEPT_LOOP):
        _hoist_read_row(rebinding, reader)
    if rebinding.startswith("for "):
        with pytest.raises(exc.BackendUnsupported, match=_KEPT_LOOP):
            _hoist_read_row(rebinding, reader, bare_target=True)


def test_a_cache_name_that_the_final_rename_folds_with_another_keeps_the_loop() -> None:
    """``next_c = out.iterator + lane_base_1`` where the final rename folds
    ``next_c`` into ``c``: the emitted text rebinds the cache's name to a
    pointer into the stored tensor, and the facts name no register.  With
    another rename the cache is a register and its reader runs once."""
    rebinding = "next_c = out.iterator + lane_base_1"
    with pytest.raises(exc.BackendUnsupported, match=_KEPT_LOOP):
        _hoist_read_row(rebinding, _READ, renames={"next_c": "c"})
    code = _hoist_read_row(rebinding, _READ, renames={"next_c": "next_c", "n": "m_0"})
    trailing = code[code.index("warp_reduction_sum") :]
    assert trailing.index(_READ) < trailing.index("for vec_lane_1")
    body = ast.parse(_CACHE + rebinding).body
    tensors = frozenset({"x", "out"})
    written = frozenset({"out"})
    assert MemoryFacts.of(body, tensors, [tensors], written).registers == {"c"}
    folded = MemoryFacts.of(body, tensors, [tensors], written, {"next_c": "c"})
    assert folded.registers == frozenset() and folded.written == written


def test_a_statement_for_all_lanes_that_reads_a_register_cache_runs_once() -> None:
    """The twin: ``c`` is the register cache."""
    code = _hoist_read_row("pass", _READ)
    trailing = code[code.index("warp_reduction_sum") :]
    assert trailing.index(_READ) < trailing.index("for vec_lane_1")


_FOLD_STORE = "(out.iterator + lane_base_1).store(amax)"


def _fold_body(body: list[ast.stmt]) -> list[ast.stmt]:
    """The lane fold on ``body``, a kernel whose tensor argument is
    ``out``."""
    memory = MemoryFacts(
        tensors=frozenset({"out"}),
        registers=register_names(body, frozenset({"out"})),
        written=frozenset(),
    )
    return fold(body, fold_sites(body), new_var_factory(), None, memory)


def _fold_stored(head: str, extra: str = _FOLD_STORE) -> list[ast.stmt]:
    """The lane fold on the module's lane loop with ``extra`` behind its
    reductions and ``head`` ahead of the loop."""
    return _fold_body([*ast.parse(head).body, *lane_body(extra)])


@pytest.mark.parametrize("form", _OTHER_FORMS.values(), ids=_OTHER_FORMS.keys())
def test_a_lane_body_that_holds_another_kind_takes_no_store(form: str) -> None:
    """The lane fold runs a store behind the last reduction in the trailing
    lane loop on the names the lane body binds.  In a body that holds a
    node kind the emitters do not write the store is the effect of a lane
    that it is without that loop, and the config is rejected."""
    assert len(_fold_stored("pass")) > 1
    nested = "for k in cutlass.range_constexpr(1):\n" + textwrap.indent(form, "    ")
    extra = _FOLD_STORE + "\n" + nested
    with pytest.raises(exc.BackendUnsupported, match="cross-lane reduction fold"):
        _fold_stored("pass", textwrap.indent(extra, " " * 8).lstrip())


_STORE_OF = "(out.iterator + lane_base_1).store({})"
# Each lane body is rejected as it is parsed, for the assignment named
# last: a lane name bound once for all lanes too; a name the store reads
# redefined behind it; a lane value rebound for all lanes behind the store;
# a lane value bound behind the store that reads it.
_REJECTED_BODIES = {
    "bound per lane and once for all": (
        "lane_base_1 = tile_offset_1",
        _STORE_OF.format("amax"),
        "lane_base_1 = tile_offset_1",
    ),
    "redefined behind the store": (
        "q = cutlass.Float32(m)\n        "
        + _STORE_OF.format("amax + q")
        + "\n        q = cutlass.Float32(2.0)",
        "m = v_2",
        "q = cutlass.Float32(2.0)",
    ),
    "rebound for all lanes": (
        "w = cutlass.Float32(lane_1)\n        "
        + _STORE_OF.format("amax + w")
        + "\n        w = cutlass.Float32(0.0)",
        "m = v_2",
        "w = cutlass.Float32(0.0)",
    ),
    "bound behind its reader": (
        _STORE_OF.format("amax + c") + "\n        c = cutlass.Float32(lane_1)",
        "m = v_2",
        "c = cutlass.Float32(lane_1)",
    ),
}


@pytest.mark.parametrize("name", _REJECTED_BODIES)
def test_a_lane_body_with_a_target_without_a_store_context_takes_no_store(
    name: str,
) -> None:
    """The stores behind the reductions are placed by the names the lane
    body binds, which the fold reads by their contexts.  A body that is
    rejected as its text is parsed is rejected when the assignment that
    decides it carries a target with a Load context: such a body is
    outside the language, and takes no store."""
    extra, consumer, decides = _REJECTED_BODIES[name]
    with pytest.raises(exc.BackendUnsupported, match="cross-lane reduction fold"):
        _fold_body(lane_body(extra, consumer))
    body = lane_body(extra, consumer)
    statements = [
        node
        for node in ast.walk(body[0])
        if isinstance(node, ast.Assign) and ast.unparse(node) == decides
    ]
    assert statements
    _bare(statements[-1])
    with pytest.raises(exc.BackendUnsupported, match="cross-lane reduction fold"):
        _fold_body(body)


@pytest.mark.parametrize(
    "head",
    [
        "flag = cutlass.Float32((c := out.iterator) is None)",
        "match out.iterator:\n    case c:\n        pass",
        "with scope(out.iterator) as c:\n    pass",
        "c = out.iterator",
    ],
    ids=["walrus", "match", "with", "assignment"],
)
def test_a_fold_reads_a_rebound_cache_name_behind_its_store_as_a_load(
    head: str,
) -> None:
    """``m2 = c[0]`` behind a lane's store runs ahead of the trailing lane
    loop where it reads no memory.  With ``c`` rebound to a pointer ahead
    of the loop, by any form, it is a load that follows the store."""
    reader = _FOLD_STORE + "\n        m2 = cutlass.Float32(c[0])"
    folded = _fold_stored(_CACHE, reader)
    top = [ast.unparse(stmt) for stmt in folded[-1].body]  # type: ignore[attr-defined]
    assert top.index("m2 = cutlass.Float32(c[0])") < next(
        index for index, text in enumerate(top) if ".store(amax)" in text
    )
    with pytest.raises(exc.BackendUnsupported, match="follows a store"):
        _fold_stored(_CACHE + head, reader)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_stats(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A row maximum and the sum of the elements above it, beside a store
    of the row."""
    rows, cols = x.shape
    stat = torch.empty([rows], dtype=torch.float32, device=x.device)
    out = torch.empty_like(x)
    for tile_r in hl.tile(rows):
        total = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32)
            top = torch.amax(v, dim=-1)
            total = total + torch.sum(v - top[:, None], dim=-1)
            out[tile_r, tile_c] = v.to(out.dtype)
        stat[tile_r] = total
    return stat, out


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, list[bool]]]:
    """The answers ``emitted_forms_only`` gives each pass that asks it."""
    answers: dict[str, list[bool]] = {}
    for module in (
        hoist_warp_reduce,
        fold_lane_reductions,
        jam_grid_lanes,
        affine_vector_io,
        lane_memory_order,
    ):
        name = module.__name__.rsplit(".", 1)[-1]

        def answer(statements: object, name: str = name) -> bool:
            result = emitted_forms_only(statements)  # type: ignore[arg-type]
            answers.setdefault(name, []).append(result)
            return result

        monkeypatch.setattr(module, "emitted_forms_only", answer)
    yield answers


def test_rendered_kernels_hold_nothing_else(asked: dict[str, list[bool]]) -> None:
    """Kernels whose renders take each of the forms: the hoist's loop of
    its own (a packet a thread), the lane fold's stores behind the
    reductions (eight packets a thread), realigned packet loads.  Every
    pass asks, and the generated statements are of the list every time."""
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(_stored_stats, (torch.empty(64, 4096, dtype=torch.bfloat16),))
        code = bound.to_code(
            bound.config_spec.normalized_config(
                helion.Config(
                    block_sizes=[1, 256],
                    num_threads=[0, 32],
                    cute_vector_widths=[1, 8],
                )
            )
        )
        assert code.count("for vec_lane_") >= 2
        kernel = helion.kernel(
            online_softmax_rows_copy,
            backend="cute",
            static_shapes=True,
            autotune_effort="full",
        )
        bound = cpu_bind(kernel, copy_inputs("cpu"))
        assert "_cute_store_u16_vec(" in bound.to_code(copy_config(2))
        x = torch.zeros(64, 1021, dtype=torch.bfloat16)
        out = torch.zeros(64, 1024, dtype=torch.bfloat16)[:, :1021]
        bound = cpu_bind(doubled_rows_into, (x, out))
        config = helion.Config(
            block_sizes=[4, 256],
            num_threads=[0, 32],
            cute_vector_widths=[1, 8],
            cute_realign_packet_loads=True,
        )
        code = bound.to_code(bound.config_spec.normalized_config(config))
        assert "_cute_realigned_packet_load(" in code
    assert set(asked) >= {
        "hoist_warp_reduce",
        "fold_lane_reductions",
        "affine_vector_io",
        "lane_memory_order",
    }
    assert all(all(answers) for answers in asked.values()), asked


@pytest.mark.parametrize(
    "loop",
    [
        "for k in cutlass.range_constexpr(2):\n    t = k\nelse:\n    t = 0",
        "while t < 2:\n    t = t + 1\nelse:\n    t = 0",
    ],
)
def test_a_loops_else_clause_is_not_the_emitters(loop: str) -> None:
    """``For`` and ``While`` are in the list; their ``else`` clauses are a
    place no emitter writes, and a pass that builds a loop again from its
    body would drop one: a kernel that holds one has no facts."""
    body = ast.parse(loop).body
    assert not emitted_forms_only(body)
    assert emitted_forms_only(ast.parse(loop.split("\nelse:")[0]).body)
    tensors = frozenset({"x", "out"})
    facts = MemoryFacts.of(body, tensors, [tensors], frozenset({"out"}))
    assert facts.written is None


_CACHE_ROW = """
c = cute.make_rmem_tensor(4, cutlass.Float32)
{binding}
v = (x.iterator + 1).load()
"""
# One case a module, since the list of them is written out, and one for each
# form a name is bound in beside a plain assignment (``names_written`` reads
# a ``for`` target and a tuple's element; the Name targets of assignments
# alone would not).
_BOUND_SPELLINGS = [
    "cute = shadow",
    "cutlass = shadow",
    "ir = shadow",
    "math = shadow",
    "operator = shadow",
    "for cute in (shadow,):\n    pass",
    "(cutlass, n) = (shadow, 0)",
]


@pytest.mark.parametrize("binding", _BOUND_SPELLINGS)
def test_a_kernel_that_binds_a_modules_name_in_any_form_has_no_known_stores(
    binding: str,
) -> None:
    tensors = frozenset({"x", "out"})
    known = MemoryFacts.of(
        ast.parse(_CACHE_ROW.format(binding="n = shadow")).body,
        tensors,
        [tensors],
        frozenset({"out"}),
    )
    assert known.written == {"out"} and known.registers == {"c"}
    body = ast.parse(_CACHE_ROW.format(binding=binding)).body
    assert emitted_forms_only(body)
    facts = MemoryFacts.of(body, tensors, [tensors], frozenset({"out"}))
    assert facts.written is None and facts.registers == frozenset()
