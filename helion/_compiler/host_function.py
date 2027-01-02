from __future__ import annotations

import ast
from collections import Counter
import contextlib
import dataclasses
import functools
import itertools
import math
import struct
import sys
import threading
import types
import typing
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import Protocol
import weakref

import sympy
import torch
from torch._inductor.codegen.simd import constant_repr
from torch._inductor.codegen.wrapper import pexpr
from torch.utils._pytree import tree_leaves
from torch.utils._sympy.functions import CeilToInt
from torch.utils._sympy.functions import FloorToInt
from torch.utils._sympy.functions import RoundToInt
from torch.utils._sympy.functions import ToFloat
from torch.utils._sympy.functions import TruncToInt
from torch.utils._sympy.interp import sympy_interp
from torch.utils._sympy.reference import PythonReferenceAnalysis
from torch.utils._sympy.symbol import SymT
from torch.utils._sympy.symbol import symbol_is_type

from .. import exc
from . import ast_extension
from .ast_extension import ExtendedAST
from .ast_extension import expr_from_string
from .ast_extension import statement_from_string
from .ast_read_writes import Liveness
from .ast_read_writes import ReadWrites
from .compile_environment import CompileEnvironment
from .output_header import SOURCE_MODULE
from .output_header import library_import_value
from .tuple_constants import TupleConstants
from .type_printer import print_ast
from .variable_origin import AttributeOrigin
from .variable_origin import GlobalOrigin
from .variable_origin import NameOrigin
from .variable_origin import Origin
from .variable_origin import ScalarRoundingOrigin

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterator
    import inspect

    from torch.fx.experimental.sym_node import SymNode

    from ..runtime.config import Config
    from .device_ir import DeviceIR
    from .scratch_tensors import ScratchTensors
    from .source_location import SourceLocation
    from .type_info import TypeInfo

    class _TLS(Protocol):
        functions: list[HostFunction]


tls: _TLS = typing.cast("_TLS", threading.local())


class _ScalarReferenceAnalysis(PythonReferenceAnalysis):
    @staticmethod
    def int_truediv(a: int, b: int) -> float:
        # Older PyTorch versions inherit the symbolic implementation here.
        # Concrete config arithmetic must retain Python scalar result types.
        return a / b

    @staticmethod
    # The inherited symbolic return annotation does not describe concrete evaluation.
    # pyrefly: ignore [bad-override]
    def trunc_to_int(x: float, dtype: torch.dtype) -> int:
        # The inherited implementation returns a SymPy integer even for a
        # concrete selection, where code generation requires a Python scalar.
        # torch.sym_int gives that for a number, and keeps a SymFloat or an
        # FX proxy symbolic for the Dynamo capture's rebuilds.
        return torch.sym_int(x)

    @staticmethod
    def piecewise(*pairs: tuple[object, object]) -> object:
        # Piecewise((e1, c1), ..., (en, True)) is sym_ite(c1, e1, sym_ite(...)).
        # An int argument remaps to a Python scalar: a concrete condition
        # selects its arm, and either arm can be a Python scalar.
        result = pairs[-1][0]
        for expr, cond in reversed(pairs[:-1]):
            if isinstance(cond, bool):
                result = expr if cond else result
            else:
                result = _sym_ite(typing.cast("torch.SymBool", cond), expr, result)
        return result


# torch's reference analysis has no handler for these functions. torch._sym_cos
# and its like compute them for a number, a SymFloat or an FX proxy, as its
# handler for sqrt does: what a rebuild of an expression needs.
for _function in ("acos", "asin", "atan", "cos", "cosh", "sin", "sinh", "tan", "tanh"):
    setattr(
        _ScalarReferenceAnalysis,
        _function,
        staticmethod(getattr(torch, f"_sym_{_function}")),
    )


def _sym_ite(cond: torch.SymBool, then: object, other: object) -> object:
    """``torch.sym_ite`` with arms of which one may be a Python scalar and
    the other symbolic (a SymInt, SymFloat or SymBool, or an FX proxy)."""
    if isinstance(then, (int, float)) != isinstance(other, (int, float)):
        if type(then) is int or type(other) is int:
            # torch.sym_ite needs arms of one type, and so does torch when it
            # rebuilds a size from its expression (runtime asserts): select
            # with a 0 or 1 instead.
            then, other = typing.cast(
                "tuple[torch.SymInt, torch.SymInt]", (then, other)
            )
            return other + (then - other) * torch.sym_ite(cond, 1, 0)
        then, other = _symbolic_like(then, other), _symbolic_like(other, then)
    return torch.sym_ite(cond, then, other)


def _symbolic_like(value: object, other: object) -> object:
    """A float or bool ``value`` as a symbolic scalar of the kind of ``other``
    where ``other`` is symbolic."""
    if not isinstance(value, (int, float)):
        return value
    symbolic = typing.cast("torch.SymFloat", other)
    if isinstance(value, bool):
        same = symbolic == symbolic
        return same if value else torch.sym_not(same)
    return symbolic - symbolic + value


# The number of each module that generated code imports, by the module's ``id`` and
# name, and the numbers that are left for each name.
_module_numbers: dict[tuple[int, str], tuple[Callable[[], object], int]] = {}
_numbers_left: dict[str, Iterator[int]] = {}


def _module_number(name: str, module: object) -> int:
    """1 for the first module ``name`` that generated code imports, 2 for the next one:
    a program can load two files as ``rows``, or one file twice."""
    key = id(module), name
    known = _module_numbers.get(key)
    if known is None or known[0]() is not module:
        numbers = _numbers_left.setdefault(name, itertools.count(1))
        # Another object that a program puts into ``sys.modules`` is kept: a
        # ``SimpleNamespace`` allows no weak reference.
        held = (
            weakref.ref(module)
            if isinstance(module, types.ModuleType)
            else lambda: module
        )
        known = _module_numbers[key] = held, next(numbers)
    return known[1]


class GlobalImport(NamedTuple):
    value: object
    module: str
    alias: str
    member: str | None = None
    # (``_module_number``)
    number: int = 1

    def __repr__(self) -> str:
        return f"<GlobalImport '{self.codegen()}'>"

    def codegen(self) -> str:
        if self.member is not None:
            if self.alias is not None:
                return f"from {self.module} import {self.member} as {self.alias}"
            return f"from {self.module} import {self.member}"
        if self.alias is not None:
            line = f"import {self.module} as {self.alias}"
            if self.number > 1:
                # ``import rows as _source_module, rows as _source_module_2``: nothing
                # reads the second name.  It makes this code another one than that of
                # the same kernel in the first module ``rows``.  ``PyCodeCache`` loads a
                # source once, so the wrapper and the stages of a split kernel would
                # have the globals of the first module.
                line += f", {self.module} as {self.alias}_{self.number}"
            return line
        return f"import {self.module}"


def _torch_literal(value: object) -> str | None:
    if type(value) is torch.dtype:
        return str(value)
    if type(value) is torch.device:
        return f"torch.device({str(value)!r})"
    return None


class ReproValues:
    """Writes the arguments of a repro script as expressions of their values.

    A ``list``, a ``tuple`` and a ``dict`` are written item by item, a dtype
    and a device as expressions of ``torch`` (``repr`` of a device is no
    expression), and a ``float`` by its bits. ``repr`` spells an infinity and
    a NaN as the names ``inf`` and ``nan``, which a script does not define,
    and ``float("nan")`` has neither the sign nor the payload of the value:
    one that is not finite is ``struct.unpack`` of its eight bytes, under a
    name that the caller of the script imports (``import_line``, set once a
    value needs it) and that none of ``taken`` has, the names that the caller
    binds or calls.

    A value of any other type is the caller's to write (``leaf``). That
    includes the subclasses of these types, a named tuple and
    ``hl.constexpr(...)`` among them: written item by item, the value would
    reach the kernel as a plain tuple.

    A tensor is written as ``rand_strided`` of its layout, each one with a
    storage of its own: a script does not reproduce that two tensors of a
    call share storage."""

    def __init__(self, taken: Collection[str]) -> None:
        self.unpack = "_float_unpack"
        while self.unpack in taken:
            self.unpack += "_"
        self.import_line: str | None = None

    def render(self, value: object, leaf: Callable[[object], str]) -> str:
        """``value`` as an expression; ``leaf`` writes a value that is none
        of the above."""
        if type(value) is float:
            if math.isfinite(value):
                return repr(value)
            self.import_line = f"from struct import unpack as {self.unpack}"
            return f"{self.unpack}('!d', {struct.pack('!d', value)!r})[0]"
        if type(value) is list:
            return "[" + ", ".join(self.render(item, leaf) for item in value) + "]"
        if type(value) is tuple:
            items = ", ".join(self.render(item, leaf) for item in value)
            return f"({items}{',' if len(value) == 1 else ''})"
        if type(value) is dict:
            items = ", ".join(
                f"{self.render(key, leaf)}: {self.render(item, leaf)}"
                for key, item in value.items()
            )
            return "{" + items + "}"
        if (literal := _torch_literal(value)) is not None:
            return literal
        return leaf(value)


def repro_symbol_value(
    symbol: torch.SymInt | torch.SymFloat | torch.SymBool, env: CompileEnvironment
) -> object:
    """What a repro script passes for a symbol of the trace, which stands for
    an int, a float or a bool of the call: the value that the trace has for
    it. A float argument traces without its value and gets ``1.1``, a bool
    without one ``False``."""
    if isinstance(symbol, torch.SymInt):
        return env.size_hint(symbol)
    if isinstance(symbol, torch.SymFloat):
        if symbol_is_type(symbol.node.expr, SymT.UNBACKED_FLOAT):
            return 1.1
        return symbol.node._hint
    return bool(symbol.node._hint)


def _portable_default_expr(value: object, host: HostFunction) -> ast.expr | None:
    """Emit captured immutable values, never the user's default-expression AST."""
    if type(value) is float:
        return typing.cast(
            "ast.expr", expr_from_string(host._float_literal_expr(value))
        )
    if type(value) in (type(None), bool, int, str, bytes):
        return ast_extension.create(ast.Constant, value=value)
    if (literal := _torch_literal(value)) is not None:
        return typing.cast("ast.expr", expr_from_string(literal))
    if type(value) is complex:
        # repr(complex) can lose signed-zero components when parsed as arithmetic.
        # This built-in conversion uses the captured components, not a user call.
        return typing.cast(
            "ast.expr",
            expr_from_string(
                "complex({real}, {imag})",
                real=expr_from_string(host._float_literal_expr(value.real)),
                imag=expr_from_string(host._float_literal_expr(value.imag)),
            ),
        )
    if type(value) is tuple:
        parts = [_portable_default_expr(item, host) for item in value]
        if all(part is not None for part in parts):
            return ast_extension.create(
                ast.Tuple, elts=typing.cast("list[ast.expr]", parts), ctx=ast.Load()
            )
    return None


def _binding_counts(args: ast.arguments, body: list[ast.stmt]) -> Counter[str]:
    """How often the kernel's source binds each name: a parameter, a target
    of an assignment, an augmented assignment, a loop, a ``with``, a walrus
    or a comprehension, a nested function or class and its parameters, an
    import, ``except ... as``, a ``match`` capture.  Nested scopes count
    for the one name, and ``global`` or ``nonlocal`` as two."""
    counts: Counter[str] = Counter()
    for root in (args, *body):
        for node in ast.walk(root):
            if isinstance(node, ast.arg):
                counts[node.arg] += 1
            elif isinstance(node, ast.Name):
                counts[node.id] += isinstance(node.ctx, (ast.Store, ast.Del))
            elif isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                counts[node.name] += 1
            elif isinstance(node, ast.alias):
                counts[(node.asname or node.name).partition(".")[0]] += 1
            elif isinstance(node, (ast.Global, ast.Nonlocal)):
                counts.update(dict.fromkeys(node.names, 2))
            elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
                counts[node.name or ""] += 1
            elif isinstance(node, ast.MatchMapping):
                counts[node.rest or ""] += 1
    return counts


class FloatSymbol(sympy.Symbol):
    """A float scalar's symbol under the name of the variable that holds it.

    It has no assumptions, as the scalar's own symbol has none: a float may
    be a whole number, an infinity or a NaN.  The class says that the value
    is a float, to a printer that has a float form to choose (a remainder,
    a cast), where a symbol without assumptions may as well name an integer:
    code generation builds such symbols for indices and offsets.
    """

    __slots__ = ()


def named_symbol(symbol: sympy.Symbol, name: str) -> sympy.Symbol:
    """``symbol`` under ``name``, the variable that holds its value in
    generated code, for printing an expression of it.

    The name stands for the same value: an integer where ``symbol`` is one,
    and a ``FloatSymbol`` where it is a float scalar's.  A float argument's
    symbol named as an integer lets the expression rebuilt around it
    simplify with a false fact: ``math.floor(s)`` becomes ``s``, and ``s ==
    1.5`` becomes False."""
    if symbol.is_integer:  # pyrefly: ignore [missing-attribute]
        return sympy.Symbol(name, integer=True)
    if symbol_is_type(symbol, (SymT.FLOAT, SymT.UNBACKED_FLOAT)):
        return FloatSymbol(name)
    return sympy.Symbol(name)


# ``math.floor``, ``math.ceil``, ``math.trunc`` and ``round`` of a scalar, by
# the name ``Backend.float_rounding_expr`` takes for each.
FLOAT_ROUNDINGS: dict[type, str] = {
    FloorToInt: "floor",
    CeilToInt: "ceil",
    TruncToInt: "trunc",
    RoundToInt: "round",
}


def float_rounding(value: object) -> tuple[str | None, sympy.Expr] | None:
    """The rounding's name and its operand where ``value`` is one rounding
    of float scalars to an integer: ``math.floor(s)``, ``math.ceil(s)``,
    ``math.trunc(s)``, ``torch.sym_int(s)`` or ``round(s)`` of a float
    argument, or of an expression of float scalars alone; or the float of one
    (``torch.sym_float``, which PyTorch makes of ``masked_fill``'s number).
    Otherwise None.

    A rounding that a host statement computed (``n = math.ceil(s)`` above
    the loop) is the host's number, which the kernel takes as an argument:
    the host rounds the float64 argument, and the kernel has its float32.
    Such an integer is none of these (None), and for the float of one the
    name is None and the expression is the host's rounding.

    Where a float takes such an integer (an operand among float tensors, a
    value stored to a float tensor), it can take the float rounding, with
    no integer in between (``DeviceFunction.float_rounding_expr``): an int64
    does not hold a whole float from 2**63, for which a kernel was right
    while SymPy dropped the rounding and it computed with the scalar
    (``round(s)`` was never dropped, and was wrong there).  The
    float rounding of float32 scalars is a float32, so nothing is rounded
    twice; an operand with an integer in it may be a float64, and is left
    to the integer."""
    if not isinstance(value, (torch.SymInt, torch.SymFloat)):
        return None
    expr = value._sympy_()
    if isinstance(value, torch.SymFloat):
        if not isinstance(expr, ToFloat):
            return None
        (expr,) = expr.args
    if isinstance(value, torch.SymFloat) and isinstance(expr, sympy.Symbol):
        # masked_fill converts its operand through torch.sym_float. Keep
        # a lifted integer intact until the destination dtype is known.
        info = HostFunction.current().expr_to_origin.get(expr)
        if info is not None and isinstance(info.origin, ScalarRoundingOrigin):
            return None, expr
    rounding = FLOAT_ROUNDINGS.get(type(expr))
    if rounding is None:
        return None
    if expr in HostFunction.current().expr_to_origin:
        if isinstance(value, torch.SymInt):
            return None
        return None, typing.cast("sympy.Expr", expr)
    (operand,) = expr.args
    symbols = operand.free_symbols
    if not symbols or not all(
        isinstance(symbol, sympy.Symbol)
        and symbol_is_type(symbol, (SymT.FLOAT, SymT.UNBACKED_FLOAT))
        for symbol in symbols
    ):
        return None
    return rounding, typing.cast("sympy.Expr", operand)


class SymbolOrigin(NamedTuple):
    origin: Origin
    fake_value: torch.Tensor | None = None

    def depth(self) -> int:
        return self.origin.depth()


@dataclasses.dataclass
class KernelDefinition:
    """The kernel's structural definition.

    Holds the function, its AST, and parameter bindings. Populated by
    KernelCompiler.parse(). The AST body may be mutated by subsequent
    compilation passes (e.g. static loop unrolling).
    """

    fn: types.FunctionType
    constexpr_args: dict[str, object]
    name: str
    args: ast.arguments
    body: list[ast.stmt]
    params: inspect.BoundArguments
    function_locals: dict[tuple[str, int], frozenset[str]] = dataclasses.field(
        default_factory=dict
    )


@dataclasses.dataclass
class CompilerState:
    """Mutable state accumulated during compilation passes.

    Tracks symbol and tensor provenance, import requirements, and
    resource allocation. Populated progressively during compilation,
    consumed by code generation.
    """

    expr_to_origin: dict[sympy.Basic, SymbolOrigin] = dataclasses.field(
        default_factory=dict
    )
    tensor_to_origin: dict[torch.Tensor, Origin] = dataclasses.field(
        default_factory=dict
    )
    # The live host names of input tensors, independent of whether a
    # closure sharing one of the fakes is lifted before or after them.
    input_layout_origins: dict[torch.Tensor, Origin] = dataclasses.field(
        default_factory=dict
    )
    # Data operands in the active lifted function whose fake is shared
    # with another input path. Only the FX tracer needs a distinct object.
    capture_operand: Callable[[torch.Tensor], torch.Tensor] | None = None
    pending_capture_guards: dict[torch.Tensor, list[Origin]] = dataclasses.field(
        default_factory=dict
    )
    global_imports: dict[str, GlobalImport] = dataclasses.field(default_factory=dict)
    rank_check: str | None = None
    selected_results: set[str] = dataclasses.field(default_factory=set)
    nested_reads: set[str] = dataclasses.field(default_factory=set)
    rng_seed_slot_count: int = 0
    # SSA copies (_phi, _new_var) -> the tensors they copy.
    ssa_inputs: dict[torch.UntypedStorage, tuple[torch.Tensor, ...]] = (
        dataclasses.field(default_factory=dict)
    )
    # The tracer implements += with a fresh add. Its result has the
    # receiver's aliases, though it no longer holds the receiver's value.
    augmented_receivers: dict[torch.UntypedStorage, torch.Tensor] = dataclasses.field(
        default_factory=dict
    )
    # Copies of float scalars (_new_var) -> the scalars they copy.
    float_copies: dict[sympy.Basic, torch.SymFloat] = dataclasses.field(
        default_factory=dict
    )
    # Repeated type propagation and the device trace must agree on the
    # symbol of a quotient. Merging two fresh symbols loses their origin.
    scalar_quotients: dict[tuple[object, ...], torch.SymFloat] = dataclasses.field(
        default_factory=dict
    )
    # Preserve Python evaluation order when a static consumer needs
    # int(q + 1) or a similar expression. Ordinary uses stay dynamic.
    quotient_operations: dict[
        sympy.Basic, tuple[type[ast.operator | ast.unaryop], tuple[sympy.Basic, ...]]
    ] = dataclasses.field(default_factory=dict)
    # For each explicit int(q), the binding inputs that justify its hint.
    # None if the host inputs have no guardable value during tracing.
    explicit_integers: dict[sympy.Basic, frozenset[sympy.Symbol] | None] = (
        dataclasses.field(default_factory=dict)
    )
    # Only these copies are known to keep their value across iterations.
    invariant_floats: dict[sympy.Basic, sympy.Basic] = dataclasses.field(
        default_factory=dict
    )

    # Copies of a device tunable with a single binding. A nested graph can
    # capture a rounding by expression after the copy itself has gone dead.
    invariant_tunable_copies: set[sympy.Basic] = dataclasses.field(default_factory=set)
    # Values entering and leaving scalar joins with a device tunable.
    # Both paths must agree on the precision before entering the join.
    double_joins: set[sympy.Basic] = dataclasses.field(default_factory=set)
    float_joins: list[tuple[sympy.Basic, sympy.Basic, sympy.Basic]] = dataclasses.field(
        default_factory=list
    )
    # A nested graph captures a SymInt without the outer FX operators.
    # Keep their operands for configs which retype that integer as float.
    retypable_integers: dict[SymNode, tuple[str, SymNode, SymNode | None]] = (
        dataclasses.field(default_factory=dict)
    )
    # Numbers of a kernel's code that no expression of the config's values
    # gives (``HostFunction.config_number``): symbol -> the number under a
    # config.
    config_numbers: dict[sympy.Basic, Callable[[Config], float]] = dataclasses.field(
        default_factory=dict
    )
    # Inputs of ambiguous joins: a loop body reads a carried value through them.
    ambiguous_ssa_inputs: set[torch.UntypedStorage] = dataclasses.field(
        default_factory=set
    )
    # The copies of ``w = y`` whose name the kernel's source binds once, to a
    # name that it binds at most once: such a name holds what ``y`` holds.
    # And the copies that a loop's body or a branch's arm reads its inputs
    # through, for names with at most one binding. A join of two such
    # copies names the same object when both inputs do.
    named_copies: dict[torch.UntypedStorage, torch.Tensor] = dataclasses.field(
        default_factory=dict
    )
    # get_remote_tensors views -> (local storage, owner rank), None if unmapped.
    peer_views: dict[torch.UntypedStorage, tuple[torch.UntypedStorage, int] | None] = (
        dataclasses.field(default_factory=dict)
    )
    # get_remote_tensors views with a fixed layout: contiguous views of
    # local.size() whose trailing sizes are specialized.
    static_peer_layouts: set[torch.UntypedStorage] = dataclasses.field(
        default_factory=set
    )
    # Mapped local storage -> its guarded owner's storage offset: the symmetric
    # allocation base, where the peer views start.
    symmetric_bases: dict[torch.UntypedStorage, object] = dataclasses.field(
        default_factory=dict
    )
    # Every get_remote_tensors local storage, mapped or not: peers' kernels
    # write it unordered by this launch.
    symmetric_locals: set[torch.UntypedStorage] = dataclasses.field(default_factory=set)
    # Whether the device code updates a tensor in place: ``b += 1``, a function
    # or a method that does (``b.add_(1)``).  In eager mode a second name of the
    # tensor sees that.  Known once the device code is traced.
    updates_in_place: bool = False
    # Whether two names of the kernel can have one variable where a loop or a branch
    # changes only one of them: with an update in place, and with a ``while`` loop that
    # reads a tensor by two names (KNOWN_GAPS.md, loop-beside-an-update-in-place and
    # second-holder-reads-the-rebound-value).  Nothing may tell the old value of a loop
    # from the new one there: alone, a repair of one read breaks kernels in which two
    # such errors cancel.  Known once the device code is traced.
    names_share_variables: bool = False
    # Copies (``clone``) that the tracer makes, not the kernel
    # (``WalkDeviceAST._start_apart``).
    tracer_copies: set[torch.UntypedStorage] = dataclasses.field(default_factory=set)

    def is_kernels_clone(self, node: object) -> bool:
        """Whether ``node`` is a ``clone`` that the kernel asks for: a tensor of its
        own, which sees no update in place of the one that it copies."""
        return (
            isinstance(node, torch.fx.Node)
            and node.target is torch.ops.aten.clone.default
            and node.meta["val"].untyped_storage() not in self.tracer_copies
        )

    def ssa_source(self, tensor: torch.Tensor) -> torch.Tensor | None:
        """The tensor an SSA fake copies, or None if a join makes it ambiguous."""
        storage = tensor.untyped_storage()
        if storage in self.ambiguous_ssa_inputs:
            return None
        if storage not in self.ssa_inputs:
            return tensor
        # A conditional in-place update joins a tensor with a copy of it.
        # Each unrolled step can double the number of paths to its source.
        # Visit each copy once, but compare leaves by object identity since
        # two different views can have the same storage.
        pending = list(self.ssa_inputs[storage])
        seen = {storage}
        source = None
        while pending:
            value = pending.pop()
            storage = value.untyped_storage()
            if storage in self.ambiguous_ssa_inputs:
                return None
            if storage in self.ssa_inputs:
                if storage not in seen:
                    seen.add(storage)
                    pending.extend(self.ssa_inputs[storage])
            elif source is None:
                source = value
            elif source is not value:
                return None
        return source

    def guard_quotient_hints(self, observed: set[sympy.Basic]) -> None:
        """Key implicit integer reads made by Python or torch, e.g. a
        sequence repetition count or a reduction dimension. An ordinary
        tensor operand has no guard and stays dynamic.
        """
        if not self.explicit_integers:
            return
        env = CompileEnvironment.current()
        observed.update(env.shape_env.replacements)
        for guard in env.shape_env.guards:
            observed.update(guard.expr.free_symbols)
        for symbol in observed.intersection(self.explicit_integers):
            inputs = self.explicit_integers[symbol]
            if inputs is None:
                raise exc.ShapeSpecializingCall
            env.specialized_vars.update(inputs)

    def record_invariant_float(self, value: torch.SymFloat) -> None:
        expr = value._sympy_()
        if (source := self.float_copies.get(expr)) is not None:
            original = source._sympy_()
            self.invariant_floats[expr] = self.invariant_floats.get(original, original)

    def float_source(self, value: torch.SymFloat) -> torch.SymFloat:
        """The float scalar that ``value`` copies, through every copy, or
        ``value`` when it copies none.

        ``q = p`` in a device loop gives ``q`` a symbol of its own
        (``_new_var``), also where a nested loop or a branch reads it.  The
        copy has the scalar's value where it is made.  A name of the device
        loop can be assigned again, and a copy made inside a loop that does
        so is the value that the loop carries, another one in each
        iteration: the graphs say which copy that is, the symbols do not
        (``inductor_lowering_extra.reads_a_carried_value``), and the caller
        asks them first."""
        while (source := self.float_copies.get(value._sympy_())) is not None:
            value = source
        return value

    def float_source_expr(
        self, expr: sympy.Basic, *, stop_at_join: bool = False
    ) -> sympy.Basic:
        """``expr`` with every copy of a float scalar replaced by the scalar
        that it copies (``float_source``). For precision decisions, stop
        at a wide carry even if it was initialized from an fp32 input."""
        while copies := {
            symbol: self.float_copies[symbol]._sympy_()
            for symbol in expr.free_symbols
            if symbol in self.float_copies
            and not (stop_at_join and symbol in self.double_joins)
        }:
            expr = expr.xreplace(copies)
        return expr

    def ssa_storages(
        self, tensor: torch.Tensor, *, through_updates: bool = False
    ) -> set[torch.UntypedStorage]:
        """A fake's storage and those of the tensors it transitively copies.
        Only alias analysis can also follow the receiver of an update."""
        storages: set[torch.UntypedStorage] = set()
        pending = [tensor]
        while pending:
            if (storage := pending.pop().untyped_storage()) not in storages:
                storages.add(storage)
                pending.extend(self.ssa_inputs.get(storage, ()))
                if through_updates and storage in self.augmented_receivers:
                    pending.append(self.augmented_receivers[storage])
        return storages

    def record_ssa_copy(
        self, copy: torch.Tensor, inputs: tuple[torch.Tensor, ...]
    ) -> None:
        """Record the tensors a fresh SSA fake copies."""
        self.ssa_inputs[copy.untyped_storage()] = inputs
        # A method can update a tensor through a private iteration target.
        # A join of two names of that same tensor keeps its Python identity.
        if len(inputs) == 2 and self.named_tensor(inputs[0]) is self.named_tensor(
            inputs[1]
        ):
            self.named_copies[copy.untyped_storage()] = copy
        if self.ssa_source(copy) is None:
            self.ambiguous_ssa_inputs.update(t.untyped_storage() for t in inputs)

    def named_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        """The object that ``tensor`` is in the kernel's Python: what a
        copy in ``named_copies`` was made from, else ``tensor`` itself.

        Only those copies are followed.  The kernel's source binds their
        name once, so the name holds one object wherever it is in scope,
        and binds the name it was assigned from at most once, so no loop,
        branch or join gives either name another object.  The copy that a
        loop's body or a branch's arm gets of such a name is followed for
        the same reason: the body cannot bind the name again. A join
        follows its first input only when both inputs name the same object.
        A copy of a name with a second binding stays itself.

        The copies are followed object by object, where ``ssa_source``
        follows storages for the allocation that a read reaches: a view of a
        copy shares the copy's storage and is another object.
        """
        while self.named_copies.get(storage := tensor.untyped_storage()) is tensor:
            tensor = self.ssa_inputs[storage][0]
        return tensor


class _LiveInKernel(Liveness):
    def passed_on(self, loop: ast.For | ast.While, names: set[str]) -> set[str]:
        """Each pass of a loop on the device takes what the loop does not assign
        from outside.  The tracer unrolls a loop over a sequence."""
        from .type_info import IterType

        if isinstance(loop, ast.For) and not isinstance(
            getattr(loop.iter, "_type_info", None), IterType
        ):
            return names
        rw = ReadWrites.from_ast(loop)
        return names & (rw.writes.keys() | rw.method_writes.keys())


@dataclasses.dataclass
class CollapseCandidate:
    """A device tile loop that collapsed under a root ``hl.grid`` during
    type propagation.  The warning is decided after device IR lowering
    (``KernelCompiler.emit_collapse_warnings``), where ``root_id`` indexes
    the root graph's ``grid_block_ids``: a backend pass may have promoted
    this loop's ``block_ids`` into the launch grid, in which case the loop
    did not collapse and must not warn."""

    node: ast.For
    root_id: int
    block_ids: frozenset[int]


class HostFunction:
    """Mutable compilation state for a @helion.kernel function.

    Composed of structured sub-states:

      - definition: KernelDefinition — function, AST, and parameter bindings
      - compiler_state: CompilerState — provenance tracking and imports
      - device_ir: DeviceIR — FX graphs from lowering

    Created and driven through the pipeline by KernelCompiler.
    Accessed by compiler passes via HostFunction.current().
    """

    def __init__(
        self,
        definition: KernelDefinition,
        location: SourceLocation,
    ) -> None:
        super().__init__()
        self.definition = definition
        self.location = location
        self.compiler_state: CompilerState = CompilerState()
        self._device_ir: DeviceIR | None = None
        self.unresolved_storage_name: str | None = None
        self.device_host_bindings: dict[ast.Name, bool] = {}
        self.stable_alias_sources: set[str] = set()
        self.stable_alias_loop_blocks: set[int] = set()
        self.local_types: dict[str, TypeInfo] | None = None
        # Whether Backend.customize_ast rewrote the kernel body.
        self.backend_rewrote_ast = False
        # Whether this host function compiles one stage of a larger host
        # program, which a backend splits into several launches: the other
        # stages may read what it allocates (``kernel_local_scratch``), and
        # the tensors of its prelude are the whole program's to fill.
        self.partial_program = False
        # Its kernel-local scratch tensors (``find_kernel_local_scratch``).
        self.scratch_tensors: ScratchTensors | None = None
        # Tile loops collapsed under a root ``hl.grid`` (recorded during
        # type propagation; warned after device IR lowering).
        self.collapse_candidates: list[CollapseCandidate] = []

    # Backward-compatible accessors

    # TODO(hinriksnaer): migrate call sites to hf.definition.* and
    # hf.compiler_state.* directly, then remove these properties.

    @property
    def fn(self) -> types.FunctionType:
        return self.definition.fn  # pyrefly: ignore[bad-return]

    @property
    def constexpr_args(self) -> dict[str, object]:
        return self.definition.constexpr_args

    @property
    def name(self) -> str:
        return self.definition.name

    @property
    def args(self) -> ast.arguments:
        return self.definition.args

    @property
    def body(self) -> list[ast.stmt]:
        return self.definition.body

    @body.setter
    def body(self, value: list[ast.stmt]) -> None:
        self.definition.body = value
        for name in ("binding_counts", "live_behind"):
            self.__dict__.pop(name, None)

    @functools.cached_property
    def tuple_constants(self) -> TupleConstants:
        """The tuple constants of the kernel function's code, read once for
        every walk of its device code (``WalkDeviceAST``)."""
        return TupleConstants(self.fn.__code__)

    @functools.cached_property
    def binding_counts(self) -> Counter[str]:
        """How often the kernel's source binds each name, counted once for
        the body that the device code is lowered from."""
        return _binding_counts(self.args, self.body)

    @functools.cached_property
    def live_behind(self) -> dict[ast.stmt, set[str]]:
        """For each loop and each branch, the names whose value behind it is
        read, in a loop around it also by a later pass.  In a kernel that
        defines functions, these include all names that a function reads."""
        functions = [
            node
            for statement in self.body
            for node in ast.walk(statement)
            if isinstance(node, ast.FunctionDef)
        ]
        liveness = _LiveInKernel()
        for body in (self.body, *(function.body for function in functions)):
            liveness.ahead(body, set())
        read = {*ReadWrites.from_list([*functions]).reads}
        return {statement: names | read for statement, names in liveness.behind.items()}

    @property
    def params(self) -> inspect.BoundArguments:
        return self.definition.params

    @property
    def device_ir(self) -> DeviceIR:
        assert self._device_ir is not None
        return self._device_ir

    @device_ir.setter
    def device_ir(self, value: DeviceIR) -> None:
        self._device_ir = value

    @contextlib.contextmanager
    def lent_device_ir(self, device_ir: DeviceIR) -> Iterator[None]:
        """Read ``device_ir`` as this function's IR inside the block only, and
        restore the one it had, possibly none, however the block exits: a
        backend's trial on an IR ``lower_to_device_ir`` hasn't returned yet
        (``Backend.register_search_surface``)."""
        previous = self._device_ir
        self._device_ir = device_ir
        try:
            yield
        finally:
            self._device_ir = previous

    @property
    def expr_to_origin(self) -> dict[sympy.Basic, SymbolOrigin]:
        return self.compiler_state.expr_to_origin

    @property
    def tensor_to_origin(self) -> dict[torch.Tensor, Origin]:
        return self.compiler_state.tensor_to_origin

    def tensor_argument_origin(self, tensor: torch.Tensor) -> Origin:
        """Find the host expression that supplies a device tensor argument."""
        if tensor not in self.tensor_to_origin:
            storages = self.compiler_state.ssa_storages(tensor)
            if any(
                source.untyped_storage() in storages and origin.is_host()
                for source, origin in self.tensor_to_origin.items()
            ):
                if self.unresolved_storage_name is not None:
                    raise exc.TypeInferenceError(
                        f"A device-local tensor name may expose its copied layout: {self.unresolved_storage_name}"
                    )
                raise exc.TypeInferenceError(
                    "A device-local memory operand needs a proven host tensor reference. "
                    "Use the host tensor directly or index it explicitly."
                )
        return self.tensor_to_origin[tensor]

    @property
    def global_imports(self) -> dict[str, GlobalImport]:
        return self.compiler_state.global_imports

    @property
    def rng_seed_slot_count(self) -> int:
        return self.compiler_state.rng_seed_slot_count

    @rng_seed_slot_count.setter
    def rng_seed_slot_count(self, value: int) -> None:
        self.compiler_state.rng_seed_slot_count = value

    @staticmethod
    def _suppress_guards_if_profiler_enabled(
        env: CompileEnvironment,
    ) -> contextlib.AbstractContextManager[None]:
        if torch.autograd.profiler._is_profiler_enabled:
            return env.shape_env.suppress_guards()
        return contextlib.nullcontext()

    def global_scope_origin(self, name: str) -> AttributeOrigin:
        if SOURCE_MODULE not in self.global_imports:
            # pyrefly: ignore [missing-attribute]
            module_name = self.fn.__globals__["__name__"]
            module = sys.modules[module_name]
            # pyrefly: ignore [missing-attribute]
            assert module.__dict__ is self.fn.__globals__
            self.global_imports[SOURCE_MODULE] = GlobalImport(
                value=module,
                module=module_name,
                alias=SOURCE_MODULE,
                number=_module_number(module_name, module),
            )
        return AttributeOrigin(GlobalOrigin(SOURCE_MODULE), name)

    def import_from_module(
        self, module_scope: dict[str, object], name: str
    ) -> AttributeOrigin | GlobalOrigin:
        # A library module referenced from a traced callable (a score/mask mod)
        # resolves like a kernel-body global, not through the source module,
        # when it is the module the backend's generated code imports under
        # that name.
        imports = CompileEnvironment.current().backend.library_imports
        if (
            name in imports
            and isinstance(value := module_scope.get(name), types.ModuleType)
            and value is library_import_value(name, imports)
        ):
            return GlobalOrigin(name=name, function=self)
        # pyrefly: ignore [missing-attribute]
        if module_scope is self.fn.__globals__:
            return self.global_scope_origin(name)
        module_name = module_scope["__name__"]
        assert isinstance(module_name, str)
        if module_name not in self.global_imports:
            module = sys.modules[module_name]
            assert module.__dict__ is module_scope
            self.global_imports[module_name] = GlobalImport(
                value=module,
                module=module_name,
                alias=self._unused_import_alias(),
                number=_module_number(module_name, module),
            )
        return AttributeOrigin(
            GlobalOrigin(self.global_imports[module_name].alias), name
        )

    def _unused_import_alias(self) -> str:
        """The alias of the next module that the generated code imports: the
        first ``_global_source<n>``, from ``n = len(global_imports)`` on, that
        no earlier import has and that is not the kernel's name and no
        argument, local, cell or free variable of the kernel.  The generated
        module defines the host function under the kernel's name, and the
        host function binds the kernel's variables under their own names:
        one called like the alias would shadow the module.  A global of the
        kernel is read as an attribute of ``_source_module``, a library
        module and a builtin under their own names, so no global of the
        kernel can."""
        code = self.fn.__code__
        used = {
            self.name,
            *code.co_varnames,
            *code.co_cellvars,
            *code.co_freevars,
            *(item.alias for item in self.global_imports.values()),
        }
        index = len(self.global_imports)
        while f"_global_source{index}" in used:
            index += 1
        return f"_global_source{index}"

    def register_fake(
        self,
        obj: object,
        origin: Origin,
        *,
        captures: dict[torch.Tensor, list[Origin]] | None = None,
    ) -> object:
        value = CompileEnvironment.current().to_fake(obj, origin, captures=captures)
        # to_fake names lifted tensors at the leaf, so a tensor and
        # the same tensor inside a container follow the same rule.
        if isinstance(value, torch.Tensor) and not origin.needs_rename():
            self.tensor_to_origin[value] = origin
        elif isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            self.expr_to_origin[value._sympy_()] = SymbolOrigin(origin)
        return value

    def __repr__(self) -> str:
        return f"<HostFunction {self.name}>"

    def allocate_rng_seed_slot(self) -> int:
        seed_slot = self.rng_seed_slot_count
        self.rng_seed_slot_count += 1
        return seed_slot

    def set_local_types(self, local_types: dict[str, TypeInfo]) -> None:
        self.local_types = local_types
        for name, type_info in local_types.items():
            # Locals leaked from an earlier root's device code are not host
            # names; lifting their symbols would pass an undefined host arg.
            if type_info.origin.is_host():
                type_info.populate_symbol_origins(NameOrigin(name, self))

    def is_host_scalar_expr(self, expr: sympy.Basic) -> bool:
        return all(
            symbol in self.expr_to_origin
            and self.expr_to_origin[symbol].origin.is_host()
            for symbol in expr.free_symbols
        )

    def config_number(self, value: Callable[[Config], float]) -> sympy.Symbol:
        """A symbol for a number of the kernel's code that the config
        settles and that no expression of the config's values gives:
        ``value`` computes it for a config when that config's code is
        generated (``resolve_tunable_expr``)."""
        shape_env = CompileEnvironment.current().shape_env
        with shape_env.ignore_fresh_unbacked_symbols():
            symbol = shape_env.create_unbacked_symfloat()._sympy_()
        assert isinstance(symbol, sympy.Symbol)
        self.compiler_state.config_numbers[symbol] = value
        return symbol

    def resolve_tunable_expr(
        self, expr: sympy.Expr, config: Config
    ) -> sympy.Expr | int | float | bool:
        """Substitute config values whose declarations have no host origin,
        and the numbers that a kernel's code holds for a config
        (``config_number``)."""
        replacements: dict[sympy.Symbol, int | float | bool] = {}
        numbers = self.compiler_state.config_numbers
        if numbers:
            if expr in numbers:
                return numbers[expr](config)
            for symbol in expr.free_symbols:
                if symbol in numbers:
                    assert isinstance(symbol, sympy.Symbol)
                    replacements[symbol] = numbers[symbol](config)
        for (name, _), value in CompileEnvironment.current().tunable_values.items():
            symbol = value._sympy_()
            if symbol in self.expr_to_origin or expr.free_symbols.isdisjoint(
                symbol.free_symbols
            ):
                continue
            selected = config[name]
            assert isinstance(selected, (int, float, bool))
            if expr == symbol:
                # A direct read uses the selected scalar, even when the
                # default was Boolean and its symbol is encoded as Eq(u, 1).
                return selected
            if isinstance(value, torch.SymBool):
                # PyTorch represents a fresh symbolic bool as Eq(u, 1), with
                # u in {0, 1}. Substitute u so Ne(u, 1) and other Boolean
                # expressions use the same selected value as the declaration.
                (underlying,) = symbol.free_symbols
                assert symbol == sympy.Eq(underlying, 1)
                symbol = underlying
                selected = int(selected)
            if symbol not in self.expr_to_origin and expr.has(symbol):
                assert isinstance(symbol, sympy.Symbol)
                replacements[symbol] = selected
        if replacements and expr.free_symbols <= replacements.keys():
            # SymPy numbers cannot represent negative zero. Evaluate a fully
            # selected expression with Python scalars, including its arithmetic,
            # before any sympification can discard that sign bit.
            result = sympy_interp(_ScalarReferenceAnalysis, replacements, expr)
            assert isinstance(result, (int, float, bool))
            return result
        # pyrefly: ignore [bad-return]
        return (
            expr.xreplace(
                {
                    key: sympy.sympify(value)
                    for key, value in replacements.items()
                    # Keep floats symbolic until exact literal printing.
                    # SymPy can round nonzero values and erase arithmetic
                    # involving zero, including its observable sign bit.
                    if not isinstance(value, float)
                }
            )
            if replacements
            else expr
        )

    def refuse_unnamed_root_loop_number(
        self, expr: sympy.Basic, symbol: sympy.Symbol, config: Config | None
    ) -> None:
        """Raise the usage error when code generation, writing a root loop's
        call, finds no name for ``symbol`` of ``expr`` (the expression as the
        caller generates it for ``config``) and an argument of the call holds
        that number; return otherwise, to the caller's internal error.

        The launch passes a root loop's numbers by the host names that hold
        them (``set_local_types``).  A number that host code computes inside
        the call, as in ``hl.tile(b[0].item())``, has none unless code
        generation has another name or value for it by the time it writes
        the call: an origin that device IR records (a stride that the loop
        body reads too), an ``hl.specialize`` after the loop, a config value
        that removes the symbol.  So only the two places that find no name,
        ``sympy_expr`` and ``DeviceFunction.sympy_expr``, can tell, for the
        config being generated.  ``GenerateAST.visit_For`` processes the
        call, the root loop's ``iter``, while it generates the loop's setup.

        The argument named is the one whose value holds ``expr`` itself,
        once its numbers are generated the same way; when none does (an
        expression the setup derives from several arguments), the first one
        that holds the symbol in a number that has no name as a whole.  An
        argument that a host variable holds is named as a whole, as ``m`` in
        ``hl.grid(m, 32, m + 1)`` for ``m = b[0].item() + 1``, so the step is
        named, not ``m``.
        """
        nodes = ast_extension.ExtendedAST.current()
        call = next(
            (
                inner
                for outer, inner in itertools.pairwise(nodes)
                if isinstance(outer, ast.For)
                and outer._root_id is not None
                and outer.iter is inner
            ),
            None,
        )
        if not isinstance(call, ast.Call):
            return
        holders = []
        sharing = []
        for argument in [*call.args, *call.keywords]:
            value = (
                argument.value
                if isinstance(argument, (ast.Starred, ast.keyword))
                else argument
            )
            assert isinstance(value, ast_extension.ExtendedAST)
            assert value._type_info is not None
            forms = [
                self._generated_forms(leaf._sympy_(), config)
                for leaf in tree_leaves(value._type_info.proxy())
                if isinstance(leaf, (torch.SymInt, torch.SymFloat, torch.SymBool))
            ]
            # A number that code generation reads by the host name that holds
            # it as a whole, before or after the config's values are in place,
            # is not the one it found no name for, even where the config makes
            # its generated form equal to that one.
            unnamed = [
                after
                for before, after in forms
                if not self.reads_by_host_name(before)
                and not self.reads_by_host_name(after)
            ]
            if expr in unnamed:
                raise exc.InvalidAPIUsage(
                    self._unnamed_root_loop_number_message(call, argument, value)
                )
            if any(symbol in number.free_symbols for number in unnamed):
                holders.append((argument, value))
            elif any(symbol in after.free_symbols for _, after in forms):
                sharing.append(argument)
        if holders:
            raise exc.InvalidAPIUsage(
                self._unnamed_root_loop_number_message(call, *holders[0])
            )
        if sharing:
            # Host variables hold each argument as a whole, but the setup
            # derives a number from them (the extent ``32 - m`` of
            # ``hl.grid(m, 32, step)``) that only a name of the number they
            # are computed from could write.
            written = ", ".join(
                f"`{self._written_argument(argument)}`" for argument in sharing
            )
            raise exc.InvalidAPIUsage(
                f"{ast.unparse(call.func)} argument{'s' if len(sharing) > 1 else ''} "
                f"{written} {'are numbers' if len(sharing) > 1 else 'is a number'} "
                "that host code computes from a number that no host variable "
                "holds by itself, and the loop needs another number computed "
                f"from {'them' if len(sharing) > 1 else 'it'}, which only a name "
                "of that number can write. Assign that number to a new variable "
                "before the first top-level loop and compute the "
                f"argument{'s' if len(sharing) > 1 else ''} from the variable."
            )

    def _generated_forms(
        self, expr: sympy.Basic, config: Config | None
    ) -> tuple[sympy.Basic, sympy.Basic]:
        """``expr`` as ``sympy_expr`` (and ``DeviceFunction.sympy_expr``)
        generate it under ``config``: simplified and specialized, and then
        with the config's values in place (a number when they settle it)."""
        env = CompileEnvironment.current()
        with contextlib.suppress(Exception):
            expr = env.shape_env.simplify(expr)
        expr = env.specialize_expr(expr)
        if config is None:
            return expr, expr
        resolved = self.resolve_tunable_expr(expr, config)
        if isinstance(resolved, (int, float, bool)):
            return expr, sympy.sympify(resolved)
        return expr, env.config_constants(resolved, config)

    def reads_by_host_name(self, expr: sympy.Basic) -> bool:
        """Whether generated code reads ``expr`` (simplified and specialized,
        with or without the config's values in place) by the host name that
        holds it as a whole: the lookup of ``sympy_expr`` and of
        ``DeviceFunction.sympy_expr``, and of the refusal that names a root
        loop's argument (``refuse_unnamed_root_loop_number``).  It holds for
        every recorded origin, also those that the device printer writes as
        device variables rather than host names (a ``GridOrigin``, a
        ``BlockSizeOrigin``)."""
        return expr in self.expr_to_origin

    @staticmethod
    def _written_argument(argument: ast.AST, value: str | None = None) -> str:
        """An argument of a call as written, ``*`` and a keyword kept, with
        ``value`` in place of its value when given."""
        if isinstance(argument, ast.keyword):
            return f"{argument.arg}={value or ast.unparse(argument.value)}"
        if isinstance(argument, ast.Starred):
            return f"*{value or ast.unparse(argument.value)}"
        return value or ast.unparse(argument)

    def _unnamed_root_loop_number_message(
        self, call: ast.Call, argument: ast.AST, value: ast.AST
    ) -> str:
        """The usage error's text for ``argument`` of a root loop's ``call``:
        the argument as written, and the spelling that a host variable takes
        in its place (``*`` and a keyword kept)."""
        written = self._written_argument(argument)
        replacement = self._written_argument(argument, "<name>")
        assert isinstance(value, ast_extension.ExtendedAST)
        assert value._type_info is not None
        is_number = isinstance(
            value._type_info.proxy(), (torch.SymInt, torch.SymFloat, torch.SymBool)
        )
        message = (
            f"{ast.unparse(call.func)} argument `{written}` "
            f"{'is' if is_number else 'holds'} a number that host code computes "
            "inside the loop call and that no host variable holds. A bound, "
            "step or block size of a top-level loop that host code computes "
            f"must be held by a host variable: write `<name> = {ast.unparse(value)}` "
            f"before the first top-level loop and pass `{replacement}` in its "
            "place."
        )
        if len(self.device_ir.root_ids) > 1:
            message += (
                " Host code runs before the kernel's loops, so a number that "
                "one of them writes can be read only by a separate kernel."
            )
        return message

    def sympy_expr(self, expr: sympy.Expr, config: Config | None = None) -> str:
        """``expr`` as host code.  Under ``config`` a tunable without a host
        origin takes its selected value (``resolve_tunable_expr``), and a
        symbol no host variable names its value under the config
        (``CompileEnvironment.config_constants``).  One host function serves
        every config, so each caller passes its own."""
        env = CompileEnvironment.current()
        with contextlib.suppress(Exception):
            expr = env.shape_env.simplify(expr)
        expr = env.specialize_expr(expr)
        if config is not None:
            resolved = self.resolve_tunable_expr(expr, config)
            if isinstance(resolved, (int, float, bool)):
                return constant_repr(resolved)
            constants = env.config_constants(resolved, config)
            # A host variable that names the whole expression passes its
            # value in where the config's values leave another symbol, which
            # no variable names alone (``block = next_power_of_2(foo) *
            # next_power_of_2(n)``).
            if constants.free_symbols and self.reads_by_host_name(expr):
                return self.expr_to_origin[expr].origin.host_str()
            expr = constants
        if not expr.free_symbols:
            return pexpr(expr)
        if self.reads_by_host_name(expr):
            return self.expr_to_origin[expr].origin.host_str()
        replacements = {}
        for sym in sorted(expr.free_symbols, key=lambda x: x.name):
            assert isinstance(sym, sympy.Symbol)
            if config is not None and sym not in self.expr_to_origin:
                selected = self.resolve_tunable_expr(sym, config)
                if not isinstance(selected, (int, float, bool)):
                    self.refuse_unnamed_root_loop_number(expr, sym, config)
                assert isinstance(selected, (int, float, bool))
                replacements[sym] = named_symbol(sym, f"({constant_repr(selected)})")
                continue
            if sym not in self.expr_to_origin:
                self.refuse_unnamed_root_loop_number(expr, sym, config)
            origin = self.expr_to_origin[sym].origin
            replacements[sym] = named_symbol(sym, origin.host_str())
        # pyrefly: ignore [bad-argument-type]
        return pexpr(expr.xreplace(replacements))

    def literal_expr(self, expr: object, config: Config | None = None) -> str:
        if (literal := _torch_literal(expr)) is not None:
            return literal
        if isinstance(expr, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            # SymBool's `_sympy_()` is a boolean, not an Expr that sympy_expr wants.
            # pyrefly: ignore [bad-argument-type]
            return self.sympy_expr(expr._sympy_(), config)
        if isinstance(expr, sympy.Expr):
            return self.sympy_expr(expr, config)
        if isinstance(expr, list):
            return "[" + ", ".join(self.literal_expr(x, config) for x in expr) + "]"
        if isinstance(expr, tuple):
            if not expr:
                return "()"
            if len(expr) == 1:
                return f"({self.literal_expr(expr[0], config)},)"
            return "(" + ", ".join(self.literal_expr(x, config) for x in expr) + ")"
        return repr(expr)

    def _float_literal_expr(self, value: float) -> str:
        if not math.isfinite(value):
            # repr emits bare nan/inf names; float('nan') also loses its sign
            # and payload, which are part of the constexpr specialization key.
            # This is a compiler-owned standard-library import, not a captured
            # value from the user's module (which standalone export rejects).
            key = "<float-literal-unpack>"
            if key not in self.global_imports:
                code = self.definition.fn.__code__
                used = {
                    self.name,
                    *code.co_varnames,
                    *code.co_names,
                    *(item.alias for item in self.global_imports.values()),
                }
                alias = "_float_unpack"
                while alias in used:
                    alias += "_"
                self.global_imports[key] = GlobalImport(
                    struct.unpack, "struct", alias, "unpack"
                )
            unpack = self.global_imports[key].alias
            return f"{unpack}('!d', {struct.pack('!d', value)!r})[0]"
        return repr(value)

    def constexpr_literal_expr(self, value: object) -> str:
        """Render a captured host constant without changing custom repr semantics."""
        if type(value) is float:
            return self._float_literal_expr(value)
        if type(value) is tuple:
            items = ", ".join(self.constexpr_literal_expr(item) for item in value)
            return f"({items}{',' if len(value) == 1 else ''})"
        if type(value) is list:
            return "[" + ", ".join(map(self.constexpr_literal_expr, value)) + "]"
        if type(value) is dict:
            return (
                "{"
                + ", ".join(
                    f"{self.constexpr_literal_expr(key)}: {self.constexpr_literal_expr(item)}"
                    for key, item in value.items()
                )
                + "}"
            )
        if (literal := _torch_literal(value)) is not None:
            return literal
        return repr(value)

    def host_debug_str(self) -> str:
        return self._print(self.body, origins=True)

    def _print(self, body: list[ast.stmt], *, origins: bool) -> str:
        function = ast.FunctionDef(self.name, self.args, body, [], None)
        return print_ast(self.location.to_ast(function), origins=origins)

    def semantic_debug_str(self) -> str:
        """The program that the kernel is for any layout of its arguments. For one whose
        rows TMA cannot load, the CuTe backend puts a copy ahead of it:

            a = torch.constant_pad_nd(a, [0, 61])[:, :1155]

        That leaves the types behind it as they are, but not where ``a`` comes from. (The
        other statements that the compiler inserts compute the bounds of a loop, which
        has their types.)"""
        body = [
            statement
            for statement in self.body
            if not (isinstance(statement, ExtendedAST) and statement._compiler_inserted)
        ]
        result = [self._print(body, origins=False)]
        if self._device_ir is not None:
            result.append(self._device_ir.semantic_debug_str())
        return "\n\n".join(result)

    def debug_str(self) -> str:
        result = [self.host_debug_str()]
        if self._device_ir is not None:
            result.append(self._device_ir.debug_str())
        return "\n\n".join(result)

    def first_tensor_param(self) -> str | None:
        """The first tensor parameter, whose device code generation gives a
        host factory call that names none (``device=x.device``)."""
        return next(
            (
                name
                for name, value in self.params.arguments.items()
                if isinstance(value, torch.Tensor)
            ),
            None,
        )

    def first_tensor_origin(self, device: torch.device) -> Origin | None:
        """The first host tensor on ``device``, whose device host-side helpers
        read (``get_num_sm(x.device)`` for a persistent kernel)."""
        return next(
            (o for t, o in self.tensor_to_origin.items() if t.device == device),
            None,
        )

    def codegen_function_def(
        self,
        statements: list[ast.AST],
        extra_params: list[str] | None = None,
        removed_args: set[str] | None = None,
    ) -> ast.FunctionDef:
        positional = [
            arg
            for arg in (*self.args.posonlyargs, *self.args.args)
            if not removed_args or arg.arg not in removed_args
        ]
        # Source defaults have already run in the user's module. Replaying their
        # AST can call constructors again or refer to names absent from this
        # generated module. Immutable literal values are portable; compile_config
        # attaches the original evaluated defaults to its private entrypoint.
        # Python aligns defaults with the trailing positional parameters.
        new_defaults = []
        for arg in positional:
            default = self.params.signature.parameters[arg.arg].default
            if (expression := _portable_default_expr(default, self)) is not None:
                new_defaults.append(expression)
            else:
                new_defaults.clear()
        if extra_params:
            new_defaults.clear()

        # Create a new arguments structure with _launcher kwarg-only parameter
        new_args = ast_extension.create(
            ast.arguments,
            posonlyargs=[
                a
                for a in self.args.posonlyargs
                if not removed_args or a.arg not in removed_args
            ],
            args=[
                *(
                    a
                    for a in self.args.args
                    if not removed_args or a.arg not in removed_args
                ),
                *(
                    ast_extension.create(ast.arg, arg=n, annotation=None)
                    for n in (extra_params or [])
                ),
            ],
            vararg=self.args.vararg,
            kwonlyargs=[
                *self.args.kwonlyargs,
                ast_extension.create(
                    ast.arg,
                    arg="_launcher",
                    annotation=None,
                ),
            ],
            kw_defaults=[
                *(None for _ in self.args.kwonlyargs),
                expr_from_string(
                    CompileEnvironment.current().backend.get_launcher_name()
                ),
            ],
            kwarg=self.args.kwarg,
            defaults=new_defaults,
        )

        if self.compiler_state.nested_reads and any(
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id in self.compiler_state.nested_reads
            for statement in statements
            for node in ast.walk(statement)
        ):
            raise exc.TypeInferenceError(
                "A computed host value needed by the kernel cannot be "
                "captured in a nested function or comprehension. "
                "Assign the indexed value in the outer function first."
            )
        if (check := self.compiler_state.rank_check) is not None:
            # Keep the check in the wrapper. Standalone exports cannot
            # import host helpers from the compiler, and Inductor may
            # embed several wrappers in one module.
            helper = ast.parse(
                f"def {check}(tensor, rank, source='subscript'):\n"
                "    if source == 'selection' and not torch.is_tensor(tensor):\n"
                "        return tensor\n"
                "    actual = tensor.__len__() if source == 'grid shape' else tensor.ndim\n"
                "    if actual != rank:\n"
                "        from builtins import RuntimeError\n"
                "        raise RuntimeError(f'Host tensor {source} changed rank from {rank} to {actual}')\n"
                "    return tensor"
            ).body[0]
            statements = [helper, *statements]

        return ast_extension.create(
            ast.FunctionDef,
            name=self.name,
            args=new_args,
            body=statements,
            decorator_list=[],
            type_comment=None,
            returns=None,
            type_params=None,
        )

    def codegen_call_function(self) -> ast.FunctionDef:
        values = ReproValues({self.name, *self.params.arguments})
        env = CompileEnvironment.current()

        def leaf(arg: object) -> str:
            if isinstance(arg, torch.Tensor):
                size = values.render(tuple(arg.size()), leaf)
                stride = values.render(tuple(arg.stride()), leaf)
                return f"rand_strided(size={size}, stride={stride}, dtype={arg.dtype}, device='{arg.device}')"
            if arg is None or isinstance(arg, (int, bool, str)):
                return repr(arg)
            if isinstance(arg, (torch.SymInt, torch.SymFloat, torch.SymBool)):
                return values.render(repro_symbol_value(arg, env), leaf)
            # A subclass of float, list or tuple: this module cannot name
            # its type and passes its value as a float or a tuple, as before.
            if isinstance(arg, float):
                return values.render(float(arg), leaf)
            if isinstance(arg, (list, tuple)):
                return values.render(tuple(arg), leaf)
            # TODO(oulgen): Support more types here
            return '"UNSUPPORTED TYPE - REPLACE"'

        inits = [
            statement_from_string(f"{name} = {values.render(arg, leaf)}")
            for name, arg in self.params.arguments.items()
        ]
        if values.import_line is not None:
            inits.insert(0, statement_from_string(values.import_line))

        call_args = self.params.arguments.keys()
        statements = [
            statement_from_string("from torch._dynamo.testing import rand_strided"),
            *inits,
            statement_from_string(f"{self.name}({', '.join(call_args)})"),
        ]
        return ast_extension.create(
            ast.FunctionDef,
            name="call",
            args=ast_extension.create_arguments([]),
            body=statements,
            decorator_list=[],
            type_comment=None,
            returns=None,
            type_params=None,
        )

    def codegen_imports(self) -> list[ast.stmt]:
        return [
            statement_from_string(line.codegen())
            for line in self.global_imports.values()
        ]

    def __enter__(self) -> None:
        try:
            tls.functions.append(self)
        except AttributeError:
            tls.functions = [self]
        self.location.__enter__()

    def __exit__(self, *args: object) -> None:
        self.location.__exit__(*args)
        tls.functions.pop()

    @staticmethod
    def has_current() -> bool:
        """Whether a host function is being compiled on this thread."""
        return bool(getattr(tls, "functions", None))

    @staticmethod
    def current() -> HostFunction:
        try:
            return tls.functions[-1]
        except (AttributeError, IndexError):
            raise NoCurrentFunction from None


class NoCurrentFunction(RuntimeError):
    pass
