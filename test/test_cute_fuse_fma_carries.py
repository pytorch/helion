"""``fuse_fma`` decides on a product's variable, not on its name.

The pass contracts ``t = a * b; w = t + c`` into one ``cute.math.fma`` and
drops the product's statement.  It runs ahead of ``ast_rename``, where a
loop's carried variable has two names (the one bound ahead of the loop and
the one the body binds), so a name is not the variable:

- the name the addition reads may be the variable that the loop's next
  iteration or the code after the loop reads.  The statement stays where
  the product can reach such a read and goes, as it always did, where it
  cannot; the fma is the same either way;
- the name the addition reads may have been bound anew, under another
  name, between the product and the addition.  Such a product is not
  contracted: the addition reads the other binding;
- the product's operand may be a name of the product's own variable.  Such
  a product is not contracted either: its statement binds the operand.

``test_cute_pointwise_vec.py`` checks the kernels' results on a GPU.
"""

from __future__ import annotations

import ast
import random
from types import SimpleNamespace

import pytest

from helion._compiler.ast_read_writes import ast_rename
from helion._compiler.cute.fuse_fma import fuse_fma
from helion._testing import cpu_render_target
from helion._testing.carried_product_kernels import CARRIED_PRODUCTS
from helion._testing.carried_product_kernels import CarriedProduct
from helion._testing.carried_product_kernels import carried_product_input
from helion._testing.carried_product_kernels import rebound_by_a_loop
from helion._testing.cute_codegen import cpu_bind

pytestmark = pytest.mark.cpu_only

# A loop's statements as the pass sees them: ``v_1`` is the name the loop
# binds its carried variable ``last`` under, ``v_2`` the addition that reads
# the product.
_PRODUCT = """
    e = cutlass.Float32(i + 1)
    v_1 = e * 0.25
    v_2 = v_1 + 0.5
    store(v_2)
"""
_LAST = {"last": "last", "v_1": "last"}
_LAST_TWICE = {**_LAST, "v_3": "last"}

# (statements, the names ``ast_rename`` merges, whether the product is read
# again), one case per way control gets from the product to a read of the
# variable, or to another binding of it first.
_BODIES = {
    "after_the_loop": (
        f"""
last = cutlass.Float32(100.0)
for i in range(3):{_PRODUCT}
store(last)
""",
        _LAST,
        True,
    ),
    "next_iteration": (
        f"""
last = cutlass.Float32(100.0)
for i in range(3):
    last_copy = last
    store(last_copy){_PRODUCT}
""",
        _LAST,
        True,
    ),
    "while_loop": (
        f"""
last = cutlass.Float32(100.0)
i = cutlass.Int32(0)
while i < 3:{_PRODUCT}
    i_copy = i
    v_3 = i_copy + 1
store(last)
""",
        {**_LAST, "i": "i", "v_3": "i"},
        True,
    ),
    "nested_loops": (
        """
last = cutlass.Float32(100.0)
for j in range(2):
    for i in range(3):
        e = cutlass.Float32(i + 1)
        v_1 = e * 0.25
        v_2 = v_1 + 0.5
        store(v_2)
store(last)
""",
        _LAST,
        True,
    ),
    # The ``break`` leaves the loop ahead of the binding that follows it.
    "break_ahead_of_a_binding": (
        f"""
last = cutlass.Float32(100.0)
for i in range(4):{_PRODUCT}
    if i == 2:
        break
    v_3 = cutlass.Float32(7.0)
store(last)
""",
        _LAST_TWICE,
        True,
    ),
    "continue_ahead_of_a_binding": (
        f"""
last = cutlass.Float32(100.0)
for i in range(4):
    last_copy = last
    store(last_copy){_PRODUCT}
    if i % 2 == 0:
        continue
    v_3 = cutlass.Float32(7.0)
""",
        _LAST_TWICE,
        True,
    ),
    # A loop may run no iteration (``empty`` is 0): its binding hides nothing.
    "binding_in_a_later_loop": (
        f"""
last = cutlass.Float32(100.0)
for i in range(3):{_PRODUCT}
for j in range(empty):
    v_3 = cutlass.Float32(7.0)
store(last)
""",
        _LAST_TWICE,
        True,
    ),
    # A statement of another kind may end wherever a jump inside it leads.
    "break_inside_another_statement": (
        f"""
last = cutlass.Float32(100.0)
for i in range(4):{_PRODUCT}
    try:
        if i == 2:
            break
    finally:
        pass
    v_3 = cutlass.Float32(7.0)
store(last)
""",
        _LAST_TWICE,
        True,
    ),
    "read_by_the_loop_test": (
        f"""
last = cutlass.Float32(0.0)
i = cutlass.Int32(0)
while last < 0.9 and i < 6:{_PRODUCT}
    i_copy = i
    v_3 = i_copy + 1
""",
        {**_LAST, "i": "i", "v_3": "i"},
        True,
    ),
    "read_by_a_loop_header": (
        """
last = cutlass.Float32(0.25)
for j in range(2):
    for i in range(int(last * 8.0)):
        e = cutlass.Float32(i + 1)
        v_1 = e * 0.25
        v_2 = v_1 + 0.5
        store(v_2)
""",
        _LAST,
        True,
    ),
    "read_by_an_assignment": (
        f"""
last = cutlass.Float32(100.0)
for i in range(3):{_PRODUCT}
twice = last + last
store(twice)
""",
        _LAST,
        True,
    ),
    "read_by_the_loops_else": (
        f"""
last = cutlass.Float32(100.0)
for i in range(3):{_PRODUCT}
else:
    store(last)
""",
        _LAST,
        True,
    ),
    "read_by_a_branch_test": (
        f"""
last = cutlass.Float32(100.0)
for i in range(3):{_PRODUCT}
if last < 1.0:
    store(1.0)
""",
        _LAST,
        True,
    ),
    "read_in_one_arm": (
        f"""
last = cutlass.Float32(100.0)
for i in range(3):{_PRODUCT}
if empty:
    pass
else:
    store(last)
""",
        _LAST,
        True,
    ),
    # One arm binds the variable; the other lets the product through.
    "bound_in_one_arm": (
        f"""
last = cutlass.Float32(100.0)
for i in range(3):{_PRODUCT}
if empty:
    v_3 = cutlass.Float32(7.0)
store(last)
""",
        _LAST_TWICE,
        True,
    ),
    "bound_in_both_arms": (
        f"""
last = cutlass.Float32(100.0)
for i in range(3):{_PRODUCT}
if empty:
    v_3 = cutlass.Float32(7.0)
else:
    v_4 = cutlass.Float32(8.0)
store(last)
""",
        {**_LAST_TWICE, "v_4": "last"},
        False,
    ),
    "unread": (
        f"""
last = cutlass.Float32(100.0)
for i in range(3):{_PRODUCT}
""",
        _LAST,
        False,
    ),
    "read_ahead_of_the_loop": (
        f"""
last = cutlass.Float32(100.0)
store(last)
for i in range(3):{_PRODUCT}
""",
        _LAST,
        False,
    ),
    "bound_again_first": (
        f"""
last = cutlass.Float32(100.0)
for i in range(3):{_PRODUCT}
    v_3 = cutlass.Float32(7.0)
store(last)
""",
        _LAST_TWICE,
        False,
    ),
    "bound_again_first_by_a_tuple": (
        f"""
last = cutlass.Float32(100.0)
for i in range(3):{_PRODUCT}
    v_3, v_4 = (cutlass.Float32(7.0), cutlass.Float32(8.0))
store(last)
""",
        _LAST_TWICE,
        False,
    ),
}


def _text(source: str, renames: dict[str, str], *, fuse: bool) -> str:
    """The statements once renamed, with or without the pass."""
    body = ast.parse(source).body
    if fuse:
        body = fuse_fma(body, renames)
    return ast.unparse(ast_rename(ast.Module(body=body, type_ignores=[]), renames))


def _stores(text: str) -> list:
    """What renamed statements store."""
    stored: list[float] = []
    scope = {
        "cutlass": SimpleNamespace(Float32=float, Int32=int),
        # The product and the sum in the arithmetic of the unfused
        # statements, so that the two runs store the same values.
        "cute": SimpleNamespace(math=SimpleNamespace(fma=lambda a, b, c: a * b + c)),
        "store": stored.append,
        "empty": 0,
    }
    exec(compile(text, "<fuse_fma>", "exec"), scope)
    return stored


def _run(source: str, renames: dict[str, str], *, fuse: bool) -> tuple[list, str]:
    """What the statements store once renamed, with or without the pass,
    and their text."""
    text = _text(source, renames, fuse=fuse)
    return _stores(text), text


# One case per rule of the pass's liveness; each runs a dozen statements and
# compiles no kernel.
@pytest.mark.parametrize("name", _BODIES)
def test_the_fused_statements_store_what_the_unfused_ones_do(name: str) -> None:
    source, renames, read_again = _BODIES[name]
    expected, _ = _run(source, renames, fuse=False)
    stored, text = _run(source, renames, fuse=True)
    assert text.count("cute.math.fma(e, 0.25, 0.5)") == 1
    assert stored == expected
    # The statement goes wherever nothing reads the product any more.
    assert text.count("last = e * 0.25") == int(read_again)


def test_a_name_that_no_rename_merges_is_read_by_the_addition_alone() -> None:
    """Without a rename map ``v_1`` is no other variable's name: the
    statement goes, whatever reads ``last``."""
    source, _, _ = _BODIES["after_the_loop"]
    stored, text = _run(source, {}, fuse=True)
    assert "cute.math.fma(e, 0.25, 0.5)" in text
    assert "e * 0.25" not in text
    assert stored[-1] == 100.0


# The product's name is the one its variable has ahead of a statement that
# binds the variable anew (``v_3``); the addition comes behind it.
_REBOUND = {"v_1": "v_1", "v_3": "v_1"}
# (statements, whether the addition still reads the product)
_REBINDINGS = {
    "by_a_loop": (
        """
e = cutlass.Float32(3.0)
v_1 = e * 0.25
for i in range(3):
    v_3 = cutlass.Float32(i + 1)
v_2 = v_1 + 0.5
store(v_2)
""",
        False,
    ),
    "by_a_while_loop": (
        """
e = cutlass.Float32(3.0)
v_1 = e * 0.25
i = cutlass.Int32(0)
while i < 3:
    v_3 = cutlass.Float32(i + 1)
    i = i + 1
v_2 = v_1 + 0.5
store(v_2)
""",
        False,
    ),
    "in_a_branch": (
        """
e = cutlass.Float32(3.0)
v_1 = e * 0.25
if e > 1.0:
    v_3 = cutlass.Float32(7.0)
v_2 = v_1 + 0.5
store(v_2)
""",
        False,
    ),
    "by_the_next_statement": (
        """
e = cutlass.Float32(3.0)
v_1 = e * 0.25
v_3 = cutlass.Float32(7.0)
v_2 = v_1 + 0.5
store(v_2)
""",
        False,
    ),
    "by_a_tuple_assignment": (
        """
e = cutlass.Float32(3.0)
v_1 = e * 0.25
v_3, v_4 = (cutlass.Float32(7.0), cutlass.Float32(8.0))
v_2 = v_1 + 0.5
store(v_2)
""",
        False,
    ),
    "behind_the_addition": (
        """
e = cutlass.Float32(3.0)
v_1 = e * 0.25
v_2 = v_1 + 0.5
v_3 = cutlass.Float32(7.0)
store(v_2)
""",
        True,
    ),
}


@pytest.mark.parametrize("name", _REBINDINGS)
def test_an_addition_reads_the_binding_that_reaches_it(name: str) -> None:
    """A product is contracted into the addition that reads its name only
    if no other name of its variable is bound between the two."""
    source, fused = _REBINDINGS[name]
    expected, _ = _run(source, _REBOUND, fuse=False)
    stored, text = _run(source, _REBOUND, fuse=True)
    assert stored == expected
    assert text.count("cute.math.fma(e, 0.25, 0.5)") == int(fused)
    # Unfused, the product keeps its statement; fused, it has no reader left.
    assert text.count("v_1 = e * 0.25") == int(not fused)


# The fma reads the product's operands where the addition is.  (statements,
# the names ``ast_rename`` merges), one case per way an operand's variable
# is bound ahead of that: by the product's own statement, whose name is a
# name of the operand's variable (``last = last * 0.5`` once renamed), or
# under another name between the two statements.
_OWN = {"last": "last", "v_1": "last", "v_3": "last"}
_OPERANDS_BOUND = {
    "by_the_product": (
        """
last = cutlass.Float32(2.0)
v_1 = last * 0.5
v_2 = v_1 + 1.0
store(v_2)
""",
        _OWN,
    ),
    "by_the_product_in_a_loop": (
        """
last = cutlass.Float32(2.0)
for i in range(3):
    v_1 = last * 0.5
    v_2 = v_1 + 0.25
    store(v_2)
    for j in range(2):
        v_3 = cutlass.Float32(9.0)
""",
        _OWN,
    ),
    "by_the_product_and_read_after_the_loop": (
        """
last = cutlass.Float32(2.0)
for i in range(3):
    v_1 = last * 0.5
    v_2 = v_1 + 0.25
    store(v_2)
store(last)
""",
        _OWN,
    ),
    "between_the_two": (
        """
e = cutlass.Float32(3.0)
v_1 = e * 0.25
v_3 = cutlass.Float32(7.0)
v_2 = v_1 + 0.5
store(v_2)
""",
        {"e": "e", "v_3": "e"},
    ),
}


@pytest.mark.parametrize("name", _OPERANDS_BOUND)
def test_a_product_whose_operand_is_bound_anew_is_not_contracted(name: str) -> None:
    source, renames = _OPERANDS_BOUND[name]
    expected, unfused = _run(source, renames, fuse=False)
    stored, text = _run(source, renames, fuse=True)
    assert stored == expected
    assert text == unfused


def _kernel_function(code: str) -> ast.FunctionDef:
    return next(
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.FunctionDef)
        and any(ast.unparse(d) == "cute.kernel" for d in node.decorator_list)
    )


def _device_loops(function: ast.FunctionDef) -> list[ast.For | ast.While]:
    return [
        node for node in ast.walk(function) if isinstance(node, (ast.For, ast.While))
    ]


@pytest.mark.parametrize("case", CARRIED_PRODUCTS, ids=lambda case: case.kernel.name)
def test_a_carried_product_keeps_its_binding_beside_the_fma(
    case: CarriedProduct,
) -> None:
    with cpu_render_target():
        bound = cpu_bind(case.kernel, (carried_product_input(),))
        code = bound.to_code(bound.config_spec.default_config())
    statements = [
        stmt
        for loop in _device_loops(_kernel_function(code))
        for stmt in loop.body
        if isinstance(stmt, ast.Assign)
    ]
    fused = [
        [ast.unparse(arg) for arg in stmt.value.args[:2]]
        for stmt in statements
        if isinstance(stmt.value, ast.Call)
        and ast.unparse(stmt.value.func) == "cute.math.fma"
    ]
    # The product is contracted whether or not something else reads it...
    assert len(fused) == 1, code
    # ... and its statement stays, binding the loop's variable, exactly
    # where something does.
    bound = [
        ast.unparse(stmt.targets[0])
        for stmt in statements
        if isinstance(stmt.value, ast.BinOp)
        and isinstance(stmt.value.op, ast.Mult)
        and [ast.unparse(stmt.value.left), ast.unparse(stmt.value.right)] == fused[0]
    ]
    assert bound == ([case.variable] if case.read_again else []), code


def test_an_addition_behind_a_loop_reads_the_loops_binding() -> None:
    """``f = a * b``, a loop that binds ``f`` anew, ``f + 1.0``: the
    addition is not contracted with the product ahead of the loop."""
    with cpu_render_target():
        bound = cpu_bind(rebound_by_a_loop, (carried_product_input(),))
        code = bound.to_code(bound.config_spec.default_config())
    assert "cute.math.fma(" not in code
    function = _kernel_function(code)
    (loop,) = _device_loops(function)
    products = [
        ast.unparse(stmt.targets[0])
        for stmt in loop.body
        if isinstance(stmt, ast.Assign)
        and isinstance(stmt.value, ast.BinOp)
        and isinstance(stmt.value.op, ast.Mult)
    ]
    # The addition behind the loop reads the variable its product binds.
    assert [
        ast.unparse(stmt.value.left)
        for stmt in function.body[function.body.index(loop) + 1 :]
        if isinstance(stmt, ast.Assign)
        and isinstance(stmt.value, ast.BinOp)
        and isinstance(stmt.value.op, ast.Add)
    ] == products, code


class _RandomList:
    """A statement list in the form the pass sees, with a rename map: fp32
    temporaries bound once each (products, sums, differences, constants),
    stores, ``for`` and ``while`` loops (some with no iteration, with an
    ``else``, or with a header that reads a temporary), branches, ``break``
    and ``continue``, and a few names merged into variables at random."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.names: list[str] = []
        self.lines: list[str] = []

    def bind(self, indent: str, value: str) -> None:
        name = f"v_{len(self.names)}" if self.lines else "e0"
        self.lines.append(f"{indent}{name} = {value}")
        self.names.append(name)

    def operand(self) -> str:
        if self.rng.random() < 0.2:
            return repr(self.rng.choice([0.25, 0.5, 1.5, 2.0, -0.75]))
        return self.rng.choice(self.names)

    def statement(self, indent: str, depth: int, in_loop: bool) -> None:
        rng, pick = self.rng, self.rng.random()
        if pick < 0.34:
            a, b = rng.sample([rng.choice(self.names), self.operand()], 2)
            self.bind(indent, f"{a} * {b}")
        elif pick < 0.62:
            a, b = rng.sample([rng.choice(self.names), self.operand()], 2)
            self.bind(indent, f"{a} {rng.choice('+-')} {b}")
        elif pick < 0.70:
            self.bind(indent, f"cutlass.Float32({rng.choice([3.0, 7.0, -2.0])})")
        elif pick < 0.90 and depth < 2:
            trips = str(rng.randint(0, 3))
            if rng.random() < 0.2:
                trips += f" + cutlass.Int32({rng.choice(self.names)} > 1.0)"
            if rng.random() < 0.25:
                self.lines.append(f"{indent}k{depth} = 0")
                self.lines.append(f"{indent}while k{depth} < {trips}:")
                self.lines.append(f"{indent}    k{depth} = k{depth} + 1")
            else:
                self.lines.append(f"{indent}for i{depth} in range({trips}):")
            self.block(indent + "    ", depth + 1, True)
            if rng.random() < 0.25:
                self.lines.append(f"{indent}else:")
                self.block(indent + "    ", depth + 1, in_loop)
        elif pick < 0.97 and depth < 2:
            bound = rng.choice([0.0, 1.0, 4.0])
            self.lines.append(f"{indent}if {rng.choice(self.names)} > {bound}:")
            self.block(indent + "    ", depth + 1, in_loop)
            if rng.random() < 0.5:
                self.lines.append(f"{indent}else:")
                self.block(indent + "    ", depth + 1, in_loop)
        elif in_loop and pick >= 0.97:
            self.lines.append(f"{indent}{rng.choice(['break', 'continue'])}")
        else:
            self.lines.append(f"{indent}store({rng.choice(self.names)})")

    def block(self, indent: str, depth: int, in_loop: bool) -> None:
        for _ in range(self.rng.randint(1, 4)):
            self.statement(indent, depth, in_loop)

    def build(self) -> tuple[str, dict[str, str]]:
        self.bind("", f"cutlass.Float32({self.rng.choice([2.0, 3.0, 5.0, -1.5])})")
        self.block("", 0, False)
        self.block("", 0, False)
        self.lines.append(f"store({self.rng.choice(self.names)})")
        groups = {name: [name] for name in self.names}
        for _ in range(self.rng.randint(0, 3) if len(self.names) > 1 else 0):
            a, b = self.rng.sample(self.names, 2)
            if groups[a] is not groups[b]:
                merged = sorted({*groups[a], *groups[b]}, key=self.names.index)
                groups.update(dict.fromkeys(merged, merged))
        renames = {name: group[0] for name, group in groups.items() if len(group) > 1}
        return "\n".join(self.lines) + "\n", renames


def test_random_statement_lists_store_what_the_unfused_ones_do() -> None:
    """The lists above cover the structures someone thought of.  These are
    2000 seeded random ones; a list whose unfused statements do not run (a
    name read ahead of its binding) is no program and is skipped."""
    rng = random.Random(0)
    programs = contracted = 0
    for _ in range(2000):
        source, renames = _RandomList(rng).build()
        try:
            expected, unfused = _run(source, renames, fuse=False)
        except NameError:
            continue
        text = _text(source, renames, fuse=True)
        try:
            stored = _stores(text)
        except NameError as error:
            # The pass deleted a statement whose name is still read.
            raise AssertionError((source, renames, text)) from error
        # Products of products overflow now and then: a nan is itself here.
        assert [*map(repr, stored)] == [*map(repr, expected)], (source, renames, text)
        programs += 1
        contracted += text != unfused
    # The slice stays meaningful: most lists run, and the pass acts on many.
    assert programs > 1000
    assert contracted > 200
