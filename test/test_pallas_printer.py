from __future__ import annotations

import ast
import builtins
import inspect
import keyword
from typing import TYPE_CHECKING

import numpy as np
import pytest
import sympy
from torch.utils._sympy.functions import FloorDiv
from torch.utils._sympy.functions import PythonMod

from helion._compiler.pallas.printer import pallas_texpr
from helion._testing import TestCase

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only


class TestPallasPrinter(TestCase):
    def test_pallas_texpr_mod(self) -> None:
        """pallas_texpr must handle Mod/PythonMod/FloorDiv (used by bh % heads)."""
        x, y = sympy.symbols("x y")
        self.assertEqual(pallas_texpr(PythonMod(x, y)), "(x % y)")
        self.assertEqual(pallas_texpr(FloorDiv(x, y)), "(x // y)")
        self.assertEqual(
            pallas_texpr(FloorDiv(x, y) + PythonMod(x, y)),
            "((x // y)) + ((x % y))",
        )

    def test_pallas_texpr_and_or_not(self) -> None:
        """A symbolic ``and`` / ``or`` / ``not`` is a call of a helper that
        asks its operands when the code runs: each operand is printed once,
        and those after the first are lambdas."""
        x = sympy.Symbol("x", integer=True)
        y = sympy.Symbol("y", integer=True)
        z = sympy.Symbol("z", integer=True)
        self.assertEqual(
            pallas_texpr(sympy.Or(x > 1, y > 9)), "_helion_or(x > 1, lambda: y > 9)"
        )
        self.assertEqual(
            pallas_texpr(sympy.And(x > 1, y > 9)), "_helion_and(x > 1, lambda: y > 9)"
        )
        self.assertEqual(
            pallas_texpr(sympy.Or(x > 1, y > 9, z > 2)),
            "_helion_or(x > 1, lambda: y > 9, lambda: z > 2)",
        )
        self.assertEqual(
            pallas_texpr(sympy.Not(sympy.Or(x > 1, y > 9))),
            "_helion_not(_helion_or(x > 1, lambda: y > 9))",
        )
        self.assertEqual(
            pallas_texpr(sympy.And(sympy.Or(x > 1, y > 9), z > 2)),
            "_helion_and(z > 2, lambda: _helion_or(x > 1, lambda: y > 9))",
        )

    def test_printed_and_or_not_stays_flat_and_linear(self) -> None:
        """A long chain is one flat call, and nesting adds text, not factors:
        the printed code parses and runs where Python's own would."""
        jax = pytest.importorskip("jax")
        from helion._compiler.pallas import truth_ops

        names = {
            "_helion_and": truth_ops._helion_and,
            "_helion_or": truth_ops._helion_or,
            "_helion_not": truth_ops._helion_not,
        }
        symbols = [sympy.Symbol(f"x{i}", integer=True) for i in range(300)]
        values = {f"x{i}": 0 for i in range(300)}
        chain = pallas_texpr(sympy.Or(*(symbol > 0 for symbol in symbols)))
        self.assertEqual(chain.count("lambda: "), 299)
        ast.parse(chain)
        self.assertIs(eval(chain, {**names, **values}), False)
        self.assertIs(eval(chain, {**names, **values, "x299": 1}), True)
        # Twenty levels of ``not (x_i > 0 and <the level below>)``.
        nested: sympy.Basic = symbols[0] > 0
        for symbol in symbols[1:21]:
            nested = sympy.Not(sympy.And(symbol > 0, nested))
        text = pallas_texpr(nested)
        self.assertLess(len(text), 2000)
        self.assertEqual(text.count("_helion_not("), 20)
        # Every ``x_i > 0`` is false, so every level is ``not False``.
        self.assertIs(eval(text, {**names, **values}), True)
        # With every ``x_i > 0`` true, each level is the ``not`` of the one
        # below it.
        expected = True
        for _ in range(20):
            expected = not expected
        self.assertIs(eval(text, {**names, **dict.fromkeys(values, 1)}), expected)
        # A tracer among the operands of the chain.
        result = jax.jit(lambda x7: eval(chain, {**names, **values, "x7": x7}))(5)
        self.assertTrue(bool(result))

    def test_truth_helpers_are_pythons_for_what_python_decides(self) -> None:
        """For an operand whose truth Python can ask, the helpers are Python's
        operators: the same result object, and an operand after the first is
        evaluated exactly when Python evaluates it."""
        jax = pytest.importorskip("jax")
        from helion._compiler.pallas import truth_ops

        def never() -> object:
            raise ZeroDivisionError

        def always(value: object) -> Callable[[], object]:
            return lambda: value

        # The kinds a value that Python decides can have where the code runs:
        # a Python bool, a NumPy bool, a JAX scalar that is no tracer, an int.
        kinds = {
            "bool": (True, False),
            "numpy": (np.True_, np.False_),
            "jax": (jax.numpy.asarray(True), jax.numpy.asarray(False)),
            "int": (1, 0),
        }
        for kind, (true, false) in kinds.items():
            with self.subTest(kind=kind):
                # The operand decides: it is the result, the next is not touched.
                self.assertIs(truth_ops._helion_or(true, never), true)
                self.assertIs(truth_ops._helion_and(false, never), false)
                # It does not decide: the next operand is evaluated, and is
                # the result.
                with self.assertRaises(ZeroDivisionError):
                    truth_ops._helion_or(false, never)
                with self.assertRaises(ZeroDivisionError):
                    truth_ops._helion_and(true, never)
                self.assertIs(truth_ops._helion_or(false, always(false)), false)
                self.assertIs(truth_ops._helion_and(true, always(true)), true)
                # The second of three decides: the third is not touched.
                self.assertIs(truth_ops._helion_or(false, always(true), never), true)
                self.assertIs(truth_ops._helion_and(true, always(false), never), false)
                self.assertIs(truth_ops._helion_not(true), False)
                self.assertIs(truth_ops._helion_not(false), True)
        # The last operand is the result as it is: Python does not ask it.
        several = np.arange(3)
        self.assertIs(truth_ops._helion_or(False, always(several)), several)
        self.assertIs(truth_ops._helion_and(True, always(several)), several)
        # An operand that is no tracer and gives no truth raises as it does
        # for Python's operators.
        for helper in (truth_ops._helion_or, truth_ops._helion_and):
            with self.assertRaisesRegex(ValueError, "more than one element"):
                helper(several, never)
        with self.assertRaisesRegex(ValueError, "more than one element"):
            truth_ops._helion_not(several)

        # A tracer that gives its truth (the argument of ``jax.grad`` outside
        # ``jax.jit``) is treated as Python treats it, too.
        def differentiated(x: object) -> object:
            self.assertIsInstance(x, jax.core.Tracer)
            self.assertIs(truth_ops._helion_or(x, never), x)
            self.assertIs(truth_ops._helion_and(x, always(x)), x)
            self.assertIs(truth_ops._helion_not(x), False)
            return x

        jax.grad(differentiated)(1.0)

    def test_truth_helpers_carry_names_no_kernel_can_have(self) -> None:
        """Dependency-free code embeds the functions it calls, each alone,
        beside the kernel ``name`` and its device function ``_helion_name``,
        and refuses a kernel whose name another top-level symbol has.  So the
        module's functions are the three that generated code calls, which no
        device function can be named (``or``, ``and`` and ``not`` are
        keywords), and each of them uses no name of the module but ``jnp``,
        the module's only import.  A builtin is looked up in the generated
        module too, where the host function has the kernel's name: a function
        reads one, ``isinstance``, which that module's launcher calls on
        every launch, and the exception classes it catches are defaults."""
        pytest.importorskip("jax")
        from helion._compiler.pallas import truth_ops

        tree = ast.parse(inspect.getsource(truth_ops))
        self.assertEqual(
            [ast.unparse(node) for node in tree.body[1:]][:2],
            ["from __future__ import annotations", "import jax.numpy as jnp"],
        )
        functions = tree.body[3:]
        self.assertEqual(
            [node.name for node in functions if isinstance(node, ast.FunctionDef)],
            ["_helion_or", "_helion_and", "_helion_not"],
        )
        self.assertEqual(len(functions), 3)
        for name in ("or", "and", "not"):
            self.assertTrue(keyword.iskeyword(name))
            function = getattr(truth_ops, f"_helion_{name}")
            self.assertEqual(
                set(function.__code__.co_names) & set(vars(truth_ops)), {"jnp"}
            )
            self.assertEqual(
                set(function.__code__.co_names) & set(vars(builtins)),
                {"isinstance"},
            )
            self.assertEqual(
                function.__kwdefaults__, {"_no_truth": (TypeError, ValueError)}
            )

    def test_truth_helpers_take_the_bitwise_form_for_a_jax_array_only(self) -> None:
        """A value that gives no truth takes the bitwise form when it is a JAX
        array, which a tracer of every kind is.  Any other value raises as it
        does for Python's operators.  One row per kind."""
        jax = pytest.importorskip("jax")
        from helion._compiler.pallas import truth_ops

        def never() -> object:
            raise ZeroDivisionError

        kinds: list[str] = []

        def through_the_helpers(x: object) -> tuple[object, ...]:
            above = x > 0  # pyrefly: ignore [unsupported-operation]
            self.assertIsInstance(above, jax.numpy.ndarray)
            with self.assertRaises(jax.errors.TracerBoolConversionError):
                bool(above)
            kinds.append(type(above).__name__)
            return (
                # pyrefly: ignore [unsupported-operation]
                truth_ops._helion_or(above, lambda: x > 1),
                # pyrefly: ignore [unsupported-operation]
                truth_ops._helion_and(above, lambda: x > 1),
                truth_ops._helion_not(above),
            )

        values = np.array([0.0, 0.5, 2.0], dtype=np.float32)
        expected = (values > 0, values > 1, ~(values > 0))
        # The tracer of ``jax.jit``, one value at a time.
        for index, value in enumerate(values):
            for result, want in zip(
                jax.jit(through_the_helpers)(value), expected, strict=True
            ):
                self.assertEqual(bool(result), bool(want[index]))
        # The tracer of ``jax.vmap``.
        for result, want in zip(
            jax.vmap(through_the_helpers)(values), expected, strict=True
        ):
            np.testing.assert_array_equal(result, want)
        self.assertEqual(sorted(set(kinds)), ["BatchTracer", "DynamicJaxprTracer"])

        # No JAX array: a NumPy array of several elements and a Python object
        # whose ``__bool__`` raises.
        class NoTruth:
            def __bool__(self) -> bool:
                raise RuntimeError("no truth")

        for value, error in ((np.arange(3), ValueError), (NoTruth(), RuntimeError)):
            for helper in (truth_ops._helion_or, truth_ops._helion_and):
                with self.assertRaises(error):
                    helper(value, never)
            with self.assertRaises(error):
                truth_ops._helion_not(value)

    def test_truth_helpers_take_a_tracer(self) -> None:
        """For a tracer, of which ``bool()`` raises, the helpers are the
        bitwise forms, also when Python decides the operand before it."""
        jax = pytest.importorskip("jax")
        from helion._compiler.pallas import truth_ops

        @jax.jit
        def traced(left: object, right: object) -> tuple[object, ...]:
            with self.assertRaises(jax.errors.TracerBoolConversionError):
                bool(left)
            return (
                truth_ops._helion_or(left, lambda: right),
                truth_ops._helion_and(left, lambda: right),
                truth_ops._helion_not(left),
                # A Python bool that does not decide, ahead of a tracer.
                truth_ops._helion_or(False, lambda: right),
                truth_ops._helion_and(True, lambda: right),
                # Three operands with the tracer in the middle.
                truth_ops._helion_or(False, lambda: left, lambda: right),
                truth_ops._helion_and(True, lambda: left, lambda: right),
            )

        for a in (False, True):
            for b in (False, True):
                results = [bool(value) for value in traced(a, b)]
                self.assertEqual(
                    results, [a or b, a and b, not a, b, b, a or b, a and b]
                )

    def test_truth_helpers_stop_at_what_decides_behind_a_tracer(self) -> None:
        """An operand that Python can ask and that decides ends the chain also
        behind a tracer: no operand after it is called, and the result is the
        bitwise form of the operands so far."""
        jax = pytest.importorskip("jax")
        from helion._compiler.pallas import truth_ops

        def never() -> object:
            raise ZeroDivisionError

        @jax.jit
        def traced(left: object) -> tuple[object, ...]:
            return (
                truth_ops._helion_or(left, lambda: True, never),
                truth_ops._helion_and(left, lambda: False, never),
                # The same for a NumPy bool, behind an operand that does not
                # decide and a tracer.
                truth_ops._helion_or(False, lambda: left, lambda: np.True_, never),
                truth_ops._helion_and(True, lambda: left, lambda: np.False_, never),
                # An operand that does not decide is combined, and the chain
                # goes on to the one that does.
                truth_ops._helion_or(left, lambda: False, lambda: True, never),
                truth_ops._helion_and(left, lambda: True, lambda: False, never),
                # Nothing decides: the tracer's own value is the result.
                truth_ops._helion_or(left, lambda: False, lambda: False),
                truth_ops._helion_and(left, lambda: True, lambda: True),
            )

        for a in (False, True):
            results = traced(a)
            for value in results:
                self.assertIsInstance(value, jax.Array)
            self.assertEqual(
                [bool(value) for value in results],
                [True, False, True, False, True, False, a, a],
            )

        # Behind a tracer, an operand that does not decide lets the chain
        # reach the next one.
        @jax.jit
        def reaches_the_or(left: object) -> object:
            return truth_ops._helion_or(left, lambda: False, never)

        @jax.jit
        def reaches_the_and(left: object) -> object:
            return truth_ops._helion_and(left, lambda: True, never)

        for reaches in (reaches_the_or, reaches_the_and):
            with self.assertRaises(ZeroDivisionError):
                reaches(True)

    def test_truth_helpers_take_a_tracer_of_several_elements(self) -> None:
        """``bool()`` of a tracer with more than one element raises
        ValueError, where one element raises JAX's tracer error: the bitwise
        form all the same, as ``jnp.logical_not`` takes any shape."""
        jax = pytest.importorskip("jax")
        from helion._compiler.pallas import truth_ops

        @jax.jit
        def traced(left: object, right: object) -> tuple[object, ...]:
            with self.assertRaisesRegex(ValueError, "more than one element"):
                bool(left)
            return (
                truth_ops._helion_or(left, lambda: right),
                truth_ops._helion_and(left, lambda: right),
                truth_ops._helion_not(left),
            )

        left = np.array([False, False, True, True])
        right = np.array([False, True, False, True])
        either, both, negated = traced(left, right)
        np.testing.assert_array_equal(either, left | right)
        np.testing.assert_array_equal(both, left & right)
        np.testing.assert_array_equal(negated, ~left)
        # A JAX array of that shape that is no tracer gives no truth either,
        # and is treated as the tracer is.
        concrete = jax.numpy.asarray(left)
        np.testing.assert_array_equal(truth_ops._helion_not(concrete), ~left)
        np.testing.assert_array_equal(
            truth_ops._helion_or(concrete, lambda: right), left | right
        )
