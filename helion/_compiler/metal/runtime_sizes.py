"""A captured Metal launch at any sizes of its kernel's arguments.

A kernel compiled with dynamic shapes (``static_shapes=False``) runs one
code at many sizes: its host code computes each launch's grid, sizes and
strides from the arguments' shapes, and passes them to the kernel.
:func:`~helion._compiler.metal.export.capture_metal_launches` records the
launches on the tensors it is given; for such a kernel it then runs the host
code again, on fake tensors of the same shapes with a symbol for each
dimension (:func:`launch_sizes`), so each value the host code computes from
sizes comes out as an expression of the arguments' sizes
(:class:`LaunchSizes`): the grid, each tensor's shape (a view's too) and
each integer it passes the kernel.  An export states them so, and its
source computes the integers at run time from the sizes of the launch's
inputs: ``MetalLaunch.to_mlx`` from MLX's ``<input>_shape`` arguments.

The same code runs at other sizes only within the kernel's specialization:
the facts about its arguments' sizes that the bound kernel's code depends on
and keys its cache on (``hl.specialize``, the size relations its code
generation relied on, the index width), what ``metal_jit`` keys a launch's
source on (which inputs are empty), what MLX binds differently (an input
under 8 elements, in ``constant`` memory), what MLX allocates
(row-contiguous buffers of 32-bit dimensions), the floor divisions PyTorch
folded (each divisor positive) and the branches the host code took.  Each
becomes a guard, a relation of the sizes that the arguments a launch runs
on must meet.  A tensor passed for two arguments is refused: its launch
binds one buffer.  PyTorch's symbolic shapes take each size to be
positive (its symbols are, to sympy), so a branch on an empty tensor folds
without a guard: every tensor argument is guarded nonempty, and one empty
at capture is refused.  With that, and MLX's shapes being 32-bit (``const
constant int* <input>_shape``), a guard that holds for every size from 1
to ``2**31 - 1`` is dropped.

:func:`size_expr` and :func:`size_guard` write expressions and guards in
the form an export hands a runtime (``export.SizeExpr``), and
:func:`msl_size` writes an expression in MSL.
"""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import math
from typing import TYPE_CHECKING
from typing import cast

import sympy
import torch
from torch._dynamo.source import LocalSource
from torch._dynamo.source import TensorProperty
from torch._dynamo.source import TensorPropertySource
from torch._subclasses.fake_tensor import DataDependentOutputException
from torch._subclasses.fake_tensor import DynamicOutputShapeException
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.fake_tensor import UnsupportedOperatorException
from torch.fx.experimental import _config as fx_config
from torch.fx.experimental.symbolic_shapes import DimDynamic
from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.fx.experimental.symbolic_shapes import StatelessSymbolicContext
from torch.utils._pytree import keystr
from torch.utils._pytree import tree_flatten
from torch.utils._pytree import tree_flatten_with_path
from torch.utils._pytree import tree_unflatten
from torch.utils._sympy.functions import CleanDiv
from torch.utils._sympy.functions import FloorDiv
from torch.utils._sympy.functions import Max
from torch.utils._sympy.functions import Min
from torch.utils._sympy.functions import Mod
from torch.utils._sympy.functions import ModularIndexing
from torch.utils._sympy.functions import PowByNatural
from torch.utils._sympy.functions import PythonMod
from torch.utils._sympy.value_ranges import ValueRanges
from torch.utils._sympy.value_ranges import bound_sympy

from ... import exc
from ..compile_environment import _replay_tensor_input_source
from .metal_launcher import DEFAULT_BLOCK_DIMS
from .metal_launcher import MAX_GRID_X
from .metal_launcher import check_launcher_kwargs

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ...runtime.kernel import BoundKernel
    from ...runtime.kernel import _GuardedInputFact
    from .export import MetalLaunch
    from .export import SizeExpr
    from .export import SizeGuard
    from .metal_jit import _MetalKernel

#: The sizes of a kernel's tensor arguments: nonempty (guarded so, in
#: :func:`launch_sizes`), in MLX's ``int`` shapes.
_SIZE_RANGE = ValueRanges(1, 2**31 - 1)

#: The bytes of MLX's widest element type, in which a caller may hold an
#: input of the same bytes.
_WIDEST_MLX_ITEMSIZE = 8

#: What host code that reads tensor data raises on fake tensors.
_DATA_DEPENDENT = (
    DataDependentOutputException,
    DynamicOutputShapeException,
    GuardOnDataDependentSymNode,
    UnsupportedOperatorException,
)


@dataclasses.dataclass(frozen=True)
class LaunchSizes:
    """One launch at any sizes of its kernel's arguments, as expressions of
    a symbol for each dimension of each tensor argument
    (:func:`launch_sizes`).

    ``refusal`` says why the launch cannot read its sizes at run time, and
    then the other fields are empty: an integer it takes depends on a size
    the shape of no input of the launch holds (that of an output the caller
    passes the kernel), is a float computed from sizes, or comes from tensor
    data; an argument or an input is empty at capture, or an argument holds
    tensors in a dataclass, which the symbolic run does not reach; an
    expression reads a symbol that is no size (a storage offset's); the
    kernel keys its code on a fact of its arguments that has no expression
    here; or the expressions, at the sizes captured, are not the launch
    captured."""

    #: The tensor argument dimension each symbol stands for: ``(name,
    #: dim)``, a tensor inside a container named with its path (``xs[0]``).
    sizes: Mapping[sympy.Symbol, tuple[str, int]] = dataclasses.field(
        default_factory=dict
    )
    #: Threadgroups along each axis.
    grid: tuple[sympy.Expr, ...] = ()
    #: Each tensor the launch takes, by its name in the launch: its shape.
    shapes: Mapping[str, tuple[sympy.Expr, ...]] = dataclasses.field(
        default_factory=dict
    )
    #: Relations of the symbols under which the launch is the one Helion
    #: makes.
    guards: tuple[sympy.Basic, ...] = ()
    #: Each integer the launch takes that depends on sizes, by its name in
    #: the launch, as an expression of the symbols in ``reads``.
    computed: Mapping[str, sympy.Expr] = dataclasses.field(default_factory=dict)
    #: The dimension of an input of the launch (a tensor it reads and does
    #: not write) that each symbol of ``computed`` reads at run time:
    #: ``(name in the launch, dim)``.  A dimension that is an expression of
    #: several sizes (a flattened view) has a symbol of its own here.
    reads: Mapping[sympy.Symbol, tuple[str, int]] = dataclasses.field(
        default_factory=dict
    )
    refusal: str | None = None


def launch_sizes(
    bound: BoundKernel,
    args: Sequence[object],
    launches: Sequence[MetalLaunch],
    run_host: Callable[[Sequence[object], Callable[..., None]], None],
) -> list[LaunchSizes]:
    """``launches``, which ``bound``'s host code made on ``args``, at any
    sizes: ``run_host(args, launcher)`` runs the host code again, under a
    fake tensor mode, on fake ``args`` with a symbol for each dimension,
    and the launches it records give each launch's values as expressions;
    the bound kernel's specialization and the host code's branches give
    the guards (module docstring).

    The host code runs with PyTorch's size-oblivious checks
    (``backed_size_oblivious``): PyTorch's own code, deciding a fake
    tensor's strides or a broadcast, takes the case of a size above 1,
    whose result holds at 0 and 1 too, rather than guard each size against
    1; a branch of the host code itself still guards."""
    names = list(bound.kernel.signature.parameters)
    if (refusal := _unreachable(names, args)) is not None:
        return [LaunchSizes(refusal=f"the launch's sizes: {refusal}")] * len(launches)
    shape_env = ShapeEnv(
        duck_shape=False, specialize_zero_one=False, assume_static_by_default=False
    )
    mode = FakeTensorMode(shape_env=shape_env, allow_non_fake_inputs=True)
    symbolic, raw, sizes, hints = _symbolic_args(mode, names, args)
    facts, refusal = _kernel_facts(bound, names, args, symbolic)
    recorded: list[tuple[str, tuple[object, ...], tuple[object, ...]]] = []

    def record(
        metal_kernel: _MetalKernel,
        grid: tuple[object, ...],
        *launch_args: object,
        _block_dims: tuple[int, int, int] = DEFAULT_BLOCK_DIMS,
        _by_value: tuple[int, ...] = (),
        _thread_layout: tuple[int, int, int] | None = None,
        **kwargs: object,
    ) -> None:
        check_launcher_kwargs(kwargs)
        recorded.append((metal_kernel._name, tuple(grid), launch_args))

    divided: list[sympy.Expr] = []
    if refusal is None:
        try:
            refusal = _width_guards(bound, args, symbolic)
            with (
                mode,
                # pyrefly: ignore [missing-attribute]
                fx_config.patch(backed_size_oblivious=True),
                _recording_divisors(divided),
            ):
                run_host(symbolic, record)
        except _DATA_DEPENDENT as error:
            refusal = f"its host code reads tensor data ({type(error).__name__})"
    if refusal is None and [name for name, _, _ in recorded] != [
        launch.name for launch in launches
    ]:
        refusal = "its host code launches other kernels at other sizes"
    if refusal is not None:
        return [LaunchSizes(refusal=f"the launch's sizes: {refusal}")] * len(launches)
    arguments: dict[str, list[sympy.Symbol]] = {}
    for symbol, (name, _) in sizes.items():
        arguments.setdefault(name, []).append(symbol)
    # Unevaluated: to sympy, a product of sizes is positive.
    nonempty = [
        sympy.Le(1, sympy.Mul(*dims), evaluate=False) for dims in arguments.values()
    ]
    asserts = itertools.chain(*shape_env.deferred_runtime_asserts.values())
    guards = _unique(
        g
        for g in (
            # First: what a runtime evaluates after them may divide by them.
            *(sympy.Le(1, d) for d in divided),
            *facts,
            *(guard.expr for guard in shape_env.guards),
            *(a.expr for a in asserts),
        )
        if not _always(g)
    )
    return [
        _one_launch(
            launch, grid, launch_args, raw, sizes, hints, nonempty, guards, shape_env
        )
        for launch, (_, grid, launch_args) in zip(launches, recorded, strict=True)
    ]


def _unreachable(names: Sequence[str], args: Sequence[object]) -> str | None:
    """Why the symbolic run cannot stand for ``args``, or None: an empty
    tensor (module docstring), or a dataclass, whose tensors Helion reads
    but PyTorch's pytree, which makes the symbolic arguments, does not; or
    a tensor passed twice, which the launch binds as one buffer, so its
    guards could not tell that other sizes, or other tensors, are two."""
    seen: dict[int, str] = {}
    for name, arg in zip(names, args, strict=True):
        for path, leaf in tree_flatten_with_path(arg)[0]:
            where = f"argument {name}{keystr(path)}"
            if isinstance(leaf, torch.Tensor) and leaf.numel() == 0:
                return f"{where} is empty"
            if isinstance(leaf, torch.Tensor):
                if (first := seen.setdefault(id(leaf), where)) != where:
                    return f"{where} is the tensor {first} is"
            if dataclasses.is_dataclass(leaf) and not isinstance(leaf, type):
                kind = type(leaf).__name__
                return f"{where} is a {kind}, which the capture does not walk"
    return None


def _one_launch(
    launch: MetalLaunch,
    grid: tuple[object, ...],
    launch_args: tuple[object, ...],
    raw: Mapping[int, tuple[sympy.Symbol, ...]],
    sizes: Mapping[sympy.Symbol, tuple[str, int]],
    hints: Mapping[sympy.Symbol, int],
    nonempty: Sequence[sympy.Basic],
    guards: Sequence[sympy.Basic],
    shape_env: ShapeEnv,
) -> LaunchSizes:
    """One launch's :class:`LaunchSizes`, from the arguments the symbolic
    run passed it: its grid, shapes and the integers it takes; the kernel's
    guards (``nonempty`` arguments, which the others assume) and those its
    own source adds (``_launch_guards``); and the input dimension each
    symbol of an integer reads, an input's own symbols first (another
    input's dimension may equal one, by a guard).  An input dimension that
    is an expression of symbols (a flattened view) is read as that
    expression wherever it occurs.  A symbol a guard pins to a number
    (``hl.specialize``) is that number, which the source then bakes as it
    would without run-time sizes, and the guards that hold by the numbers
    alone are dropped.  At the sizes captured (``hints``), the expressions
    must give the launch captured and the guards must hold."""
    if len(launch_args) != len(launch.arguments):
        return LaunchSizes(refusal="the launch's sizes: its arguments differ")
    pinned, pins = _pinned(guards)

    def pin(e: sympy.Basic) -> sympy.Expr:
        return cast("sympy.Expr", e.xreplace(pinned))

    shapes: dict[str, tuple[sympy.Expr, ...]] = {}
    integers: dict[str, sympy.Expr] = {}
    reads: dict[sympy.Symbol, tuple[str, int]] = {}
    compound: dict[sympy.Expr, sympy.Symbol] = {}
    inputs: list[tuple[str, int, sympy.Expr]] = []
    contiguous: list[sympy.Basic] = []
    for arg, value in zip(launch.arguments, launch_args, strict=True):
        if isinstance(value, torch.Tensor):
            shapes[arg.name] = tuple(pin(_expr(s)) for s in value.shape)
            contiguous += _contiguous(
                shapes[arg.name], [pin(_expr(s)) for s in value.stride()]
            )
            if not arg.written:
                owned = raw.get(id(value), ())
                for d, e in enumerate(shapes[arg.name]):
                    if owned:
                        reads.setdefault(owned[d], (arg.name, d))
                    inputs.append((arg.name, d, e))
        elif isinstance(value, (torch.SymFloat, torch.SymBool)):
            kind = type(value).__name__.removeprefix("Sym").lower()
            reason = f"argument {arg.name} is a {kind} computed from sizes"
            return LaunchSizes(refusal=f"the launch's sizes: {reason}")
        elif isinstance(value, torch.SymInt) and pin(_expr(value)).free_symbols:
            integers[arg.name] = pin(_expr(value))
    for name, d, e in inputs:
        if isinstance(e, sympy.Symbol):
            reads.setdefault(e, (name, d))
        elif e.free_symbols and e not in compound:
            # Not positive: sympy would decide expressions of it from that.
            compound[e] = sympy.Dummy(f"{name}_size{d}", integer=True)
            reads[compound[e]] = (name, d)
    computed: dict[str, sympy.Expr] = {}
    for name, e in integers.items():
        for whole in sorted(compound, key=sympy.count_ops, reverse=True):
            e = cast("sympy.Expr", e.subs(whole, compound[whole]))
        missing = e.free_symbols - reads.keys()
        if missing:
            symbol = min(missing, key=str)
            reason = (
                f"argument {name} reads {_describe(symbol, shape_env)}, which "
                "the shape of no input of the launch holds"
            )
            return LaunchSizes(refusal=f"the launch's sizes: {reason}")
        computed[name] = e
    own = _launch_guards(launch, shapes, integers)
    if isinstance(own, str):
        return LaunchSizes(refusal=f"the launch's sizes: {own}")
    # Each value the source's ``long`` arithmetic computes on the way to an
    # integer (``msl_size``), of the sizes rather than the inputs' shapes,
    # fits a ``long``, so the shader gets the value Python's integers do.
    shapes_of = {symbol: whole for whole, symbol in compound.items()}
    steps = [
        bound
        for e in computed.values()
        for step in _long_steps(e)
        for bound in (
            sympy.Le(_LONG_MIN, step.xreplace(shapes_of), evaluate=False),
            sympy.Le(step.xreplace(shapes_of), _LONG_MAX, evaluate=False),
        )
    ]
    grid_exprs = tuple(pin(_expr(g)) for g in (*grid, 1, 1)[:3])
    # MLX takes each axis of its grid, in threads, as an ``int``.
    threads = [
        sympy.Le(sympy.Mul(g, t), 2**31 - 1)
        for g, t in zip(grid_exprs, launch.threadgroup, strict=True)
    ]
    # MLX's shapes are 32-bit (``ShapeElem``), an output's too.
    dims = [sympy.Le(e, 2**31 - 1) for e in itertools.chain(*shapes.values())]
    own = [*own, *steps, *threads, *dims, *contiguous]
    # Each divisor of what the export states, guards included, inner ones
    # first, ahead of everything that could divide by it.
    stated_exprs = (
        *grid_exprs,
        *itertools.chain(*shapes.values()),
        *(e.xreplace(shapes_of) for e in computed.values()),
        *guards,
        *own,
    )
    divisors = [
        sympy.Le(1, divisor)
        for divisor in sorted(
            _unique(d for e in stated_exprs for d in _divisors(e)),
            key=sympy.count_ops,
        )
    ]
    guards = (*divisors, *guards)
    # metal_jit's launch limit (``metal_launcher.check_grid``).
    grid_limit = sympy.Le(grid_exprs[0], MAX_GRID_X)
    # Under the guards that pin symbols, the others hold with the numbers.
    all_guards = _unique(
        [
            *(g for g in nonempty if not g.free_symbols <= pinned.keys()),
            *(
                g if g in pins else pin(g)
                for g in (*guards, *own, grid_limit)
                if g in pins or not _always(pin(g))
            ),
        ]
    )
    # A symbol of no argument's size: a storage offset's, say.
    stated = (*grid_exprs, *itertools.chain(*shapes.values()), *all_guards)
    for e in stated:
        if missing := e.free_symbols - sizes.keys():
            symbol = min(missing, key=str)
            reason = f"{e} reads {_describe(symbol, shape_env)}, which is no size"
            return LaunchSizes(refusal=f"the launch's sizes: {reason}")
    differs = _differs(launch, hints, grid_exprs, shapes, computed, reads, all_guards)
    if differs is not None:
        return LaunchSizes(refusal=f"the launch's sizes: {differs}")
    return LaunchSizes(
        sizes=sizes,
        grid=grid_exprs,
        shapes=shapes,
        guards=all_guards,
        computed=computed,
        reads=reads,
    )


def _contiguous(
    shape: Sequence[sympy.Expr], strides: Sequence[sympy.Expr]
) -> list[sympy.Basic]:
    """That a buffer of ``shape`` and ``strides`` is row-contiguous, as MLX
    allocates and passes its arrays, at every size: each dimension's stride
    is the product of the later dimensions, unless the dimension is 1
    (``Tensor.is_contiguous``), written without a disjunction."""
    return [
        sympy.Eq(
            sympy.Mul(stride, sympy.Add(size, -1)),
            sympy.Mul(sympy.Mul(*shape[d + 1 :]), sympy.Add(size, -1)),
        )
        for d, (size, stride) in enumerate(zip(shape, strides, strict=True))
    ]


def _divisors(expr: sympy.Basic) -> list[sympy.Basic]:
    """The divisors of the floor divisions and moduli in ``expr``, which
    must be positive: a divisor of 0 (or ``LONG_MIN % -1``) is undefined in
    MSL, where Python raises or gives 0.  PyTorch may already have folded
    nested floor divisions on that assumption; :func:`_recording_divisors`
    sees their divisors before it does."""
    found: list[sympy.Basic] = []
    for node in sympy.preorder_traversal(expr):
        if isinstance(node, (FloorDiv, CleanDiv, Mod, PythonMod, sympy.Mod)):
            found.append(node.args[1])
        elif isinstance(node, ModularIndexing):
            found += node.args[1:]
    return found


@contextlib.contextmanager
def _recording_divisors(found: list[sympy.Expr]) -> Iterator[None]:
    """Record in ``found`` the divisor of each floor division and modulus
    the host code takes of a ``SymInt``, as it takes it: PyTorch folds
    ``(n // a) // b`` to ``n // (a * b)``, which holds only for positive
    divisors, so the export guards the divisors the host code wrote.  It
    patches ``torch.SymInt`` for the process, as the symbolic run already
    sets ``backed_size_oblivious`` for it: captures run one at a time."""
    saved = {
        name: getattr(torch.SymInt, name)
        for name in ("__floordiv__", "__mod__", "__rfloordiv__", "__rmod__")
    }

    def recording(name: str) -> Callable[[torch.SymInt, object], object]:
        method = saved[name]
        reflected = name.startswith("__r")

        def wrapper(self: torch.SymInt, other: object) -> object:
            divisor = self if reflected else other
            if isinstance(divisor, (int, torch.SymInt)) and not isinstance(
                divisor, bool
            ):
                found.append(_expr(divisor))
            return method(self, other)

        return wrapper

    try:
        for name in saved:
            setattr(torch.SymInt, name, recording(name))
        yield
    finally:
        for name, method in saved.items():
            setattr(torch.SymInt, name, method)


def _differs(
    launch: MetalLaunch,
    hints: Mapping[sympy.Symbol, int],
    grid: tuple[sympy.Expr, ...],
    shapes: Mapping[str, tuple[sympy.Expr, ...]],
    computed: Mapping[str, sympy.Expr],
    reads: Mapping[sympy.Symbol, tuple[str, int]],
    guards: Sequence[sympy.Basic],
) -> str | None:
    """How a launch's expressions, at the sizes captured (``hints``), differ
    from the launch captured, or a guard that does not hold there; None
    when they agree."""
    tensors = {
        a.name: a.value for a in launch.arguments if isinstance(a.value, torch.Tensor)
    }
    values = {a.name: a.value for a in launch.arguments}
    read = {s: tensors[name].shape[d] for s, (name, d) in reads.items()}
    there = tuple(int(g.xreplace(hints)) for g in grid)
    if there != launch.grid:
        return f"its grid is {there} at the sizes captured, not {launch.grid}"
    for name, shape in shapes.items():
        there = tuple(int(e.xreplace(hints)) for e in shape)
        if there != tuple(tensors[name].shape):
            return f"{name} is {there} at the sizes captured, not {tensors[name].shape}"
    for name, e in computed.items():
        if int(e.xreplace(read)) != values[name]:
            return f"argument {name} is {e} at the sizes captured, not {values[name]}"
    for guard in guards:
        if guard.xreplace(hints) is not sympy.true:
            return f"its guard {guard} does not hold at the sizes captured"
    return None


def _pinned(
    guards: Sequence[sympy.Basic],
) -> tuple[dict[sympy.Basic, sympy.Basic], set[sympy.Basic]]:
    """The symbols ``guards`` pin to a number, with it, and the guards that
    pin them."""
    pinned: dict[sympy.Basic, sympy.Basic] = {}
    pins: set[sympy.Basic] = set()
    for guard in guards:
        if isinstance(guard, sympy.Eq):
            a, b = guard.args
            if isinstance(b, sympy.Symbol):
                a, b = b, a
            if isinstance(a, sympy.Symbol) and isinstance(b, sympy.Integer):
                if a not in pinned:
                    pinned[a] = b
                    pins.add(guard)
    return pinned, pins


#: The range of MSL's ``long``, which ``msl_size`` computes in.
_LONG_MIN, _LONG_MAX = -(2**63), 2**63 - 1


def _long_steps(expr: sympy.Expr) -> list[sympy.Expr]:
    """The values ``msl_size`` computes on the way to ``expr`` as
    :func:`size_expr` lowers it, that can be larger than their operands:
    each partial sum and product, left to right, and each power of a
    ``Pow`` written as products.  A floor division, a modulus, a maximum
    and a minimum stay within their operands."""
    steps: list[sympy.Expr] = []
    for arg in expr.args:
        if isinstance(arg, sympy.Expr):
            steps += _long_steps(arg)
    if isinstance(expr, (sympy.Add, sympy.Mul)):
        kind = type(expr)
        steps += [
            kind(*expr.args[:i], evaluate=False) for i in range(2, len(expr.args) + 1)
        ]
    elif isinstance(expr, (sympy.Pow, PowByNatural)):
        base, exponent = expr.args
        if isinstance(exponent, sympy.Integer):
            steps += [
                sympy.Mul(*[base] * i, evaluate=False)
                for i in range(2, int(exponent) + 1)
            ]
    return steps


def _launch_guards(
    launch: MetalLaunch,
    shapes: Mapping[str, tuple[sympy.Expr, ...]],
    integers: Mapping[str, sympy.Expr],
) -> list[sympy.Basic] | str:
    """The guards a launch's own source and MLX's binding add, or why it
    has none: each input is nonempty (a view of a nonempty argument can be
    empty), as ``metal_jit`` keys the source on it, so an input empty at
    capture is refused; an input the kernel reads through a ``device``
    pointer holds bytes enough that MLX binds it in ``device`` memory
    (``export.MLX_MAX_CONSTANT_ARRAY_SIZE`` elements) as an array of any
    element type of the same bytes, so one with fewer at capture is
    refused; an input a straight-line run reads a vector of at element 0
    (``MSLKernel.vector_reads``) holds that many elements; an integer the
    source declares ``int`` fits one; and an integer the vector passes read
    (``MSLKernel.baked_reads``) keeps the value, or the residue, they read
    at capture.  Sympy would decide the size guards from its positive
    symbols, so they are built unevaluated."""
    # Imported here: export imports this module, and lane_vectors' imports
    # reach the modules that import export.
    from .export import MLX_MAX_CONSTANT_ARRAY_SIZE
    from .lane_vectors import VECTOR_LANES

    nonempty: list[sympy.Basic] = []
    guards: list[sympy.Basic] = []
    for arg in launch.arguments:
        if arg.name in shapes and not arg.written:
            assert isinstance(arg.value, torch.Tensor)
            if arg.value.numel() == 0:
                return f"input {arg.name} is empty"
            numel = sympy.Mul(*shapes[arg.name])
            if numel.free_symbols:
                nonempty.append(sympy.Le(1, numel, evaluate=False))
            if arg.name in launch.msl.vector_reads and numel.free_symbols:
                guards.append(sympy.Le(VECTOR_LANES, numel, evaluate=False))
            if arg.name in launch.msl.device_views:
                least = MLX_MAX_CONSTANT_ARRAY_SIZE * _WIDEST_MLX_ITEMSIZE
                itemsize = arg.value.element_size()
                if arg.value.numel() * itemsize < least:
                    return (
                        f"input {arg.name}, which the kernel reads through a "
                        f"device pointer, holds fewer than {least} bytes"
                    )
                nbytes = sympy.Mul(itemsize, numel)
                guards.append(sympy.Le(least, nbytes, evaluate=False))
        elif arg.name in integers and arg.binding == "baked":
            value = integers[arg.name]
            guards += [sympy.Le(-(2**31), value), sympy.Le(value, 2**31 - 1)]
    captured = {arg.name: arg.value for arg in launch.arguments}
    for name, modulus in launch.msl.baked_reads:
        if name in integers:
            value = captured[name]
            assert isinstance(value, int), (name, value)
            if modulus:
                read = sympy.Eq(
                    Mod(integers[name], modulus), value % modulus, evaluate=False
                )
            else:
                read = sympy.Eq(integers[name], value, evaluate=False)
            guards.append(read)
    return [*nonempty, *guards]


def _symbolic_args(
    mode: FakeTensorMode, names: Sequence[str], args: Sequence[object]
) -> tuple[
    list[object],
    dict[int, tuple[sympy.Symbol, ...]],
    dict[sympy.Symbol, tuple[str, int]],
    dict[sympy.Symbol, int],
]:
    """``args`` with each tensor a fake tensor of ``mode`` with a symbol of
    the same hint for each dimension, and its strides and storage offset
    expressions of the symbols where they follow from the sizes; the
    symbols of each fake tensor's dimensions, by its ``id``; the argument
    dimension each symbol stands for (``LaunchSizes.sizes``); and each
    symbol's value in ``args``."""
    raw: dict[int, tuple[sympy.Symbol, ...]] = {}
    sizes: dict[sympy.Symbol, tuple[str, int]] = {}
    hints: dict[sympy.Symbol, int] = {}
    symbolic: list[object] = []
    for name, arg in zip(names, args, strict=True):
        leaves, spec = tree_flatten_with_path(arg)
        fakes = []
        for path, leaf in leaves:
            if isinstance(leaf, torch.Tensor):
                n = leaf.ndim
                context = StatelessSymbolicContext(
                    dynamic_sizes=[DimDynamic.DYNAMIC] * n,
                    dynamic_strides=[DimDynamic.INFER_STRIDE] * n,
                    constraint_sizes=[None] * n,
                    constraint_strides=[None] * n,
                )
                path_name = f"{name}{keystr(path)}"
                fake = mode.from_tensor(
                    leaf, source=LocalSource(path_name), symbolic_context=context
                )
                dims = tuple(_expr(s) for s in fake.shape)
                assert all(isinstance(d, sympy.Symbol) for d in dims), dims
                raw[id(fake)] = cast("tuple[sympy.Symbol, ...]", dims)
                for d, symbol in enumerate(raw[id(fake)]):
                    sizes.setdefault(symbol, (path_name, d))
                    hints.setdefault(symbol, leaf.size(d))
                leaf = fake
            fakes.append(leaf)
        symbolic.append(tree_unflatten(fakes, spec))
    return symbolic, raw, sizes, hints


def _kernel_facts(
    bound: BoundKernel,
    names: Sequence[str],
    args: Sequence[object],
    symbolic: Sequence[object],
) -> tuple[list[sympy.Basic], str | None]:
    """The facts about its arguments' sizes that ``bound``'s code depends
    on, as relations of the symbols of ``symbolic``, or why some cannot be.

    They are the extractors its cache key adds to the arguments' own keys
    (``Kernel._specialize_extra``), each holding the value it has on
    ``args``: a guarded relation of input sizes (``_GuardedInputFact``); an
    ``hl.specialize``'d size or stride; a canonical layout's classes
    (``_CanonicalLayoutClassifier``: the input's strides are its sizes'
    products, as an MLX input's are, and each extent it derives is 0, 1 or
    more); the storage overlap of the input tensors, which code that
    allows for overlap keeps right for MLX's separate arrays.  A dimension
    the bound kernel took as static holds its value too."""
    # Imported here: helion.runtime imports this module.
    from ...runtime.kernel import PreparedMetadataSpecializationExtractor
    from ...runtime.kernel import _GuardedInputFact
    from ...runtime.kernel import _RuntimeInputSpecializationExtractor
    from ...runtime.kernel import tensor_property_value
    from ..runtime_tensor_guards import _CanonicalLayoutClassifier
    from ..runtime_tensor_guards import _tensor_storage_disjoint_matrix_signature

    env = bound.env
    if (
        env.tensor_descriptor_layout_guards
        or env.tensor_descriptor_alignment_guards
        or env.torch_mode_sensitive
    ):
        return [], "the kernel keys its code on facts of its inputs beside sizes"
    kernel = bound.kernel
    signature = bound._base_spec_key
    if kernel._compiler_seed_specialize_extra.get(signature):
        return [], "the kernel keys its code on its compiler seeds"
    real = dict(zip(names, args, strict=True))
    fake = dict(zip(names, symbolic, strict=True))
    facts: list[sympy.Basic] = []
    others = 0
    for extractor in kernel._specialize_extra.get(signature, ()):
        if isinstance(extractor, _RuntimeInputSpecializationExtractor):
            classifier = extractor.classifier
            if classifier is _tensor_storage_disjoint_matrix_signature:
                continue
            if not isinstance(classifier, _CanonicalLayoutClassifier):
                return (
                    [],
                    "the kernel keys its code on facts of its inputs beside sizes",
                )
            captured = cast("tuple[bool, tuple[int, ...]] | None", extractor(args))
            if captured is None:
                return [], "the kernel keys its code on a layout it cannot classify"
            if not captured[0]:
                # The code reads the input's strides: right for any layout.
                continue
            offset = int(classifier.require_canonical_input)
            extents = classifier._evaluate(*extractor.source_values(symbolic)[offset:])
            for extent, kind in zip(extents, captured[1], strict=True):
                # Unevaluated: sympy would take a class-0 extent of positive
                # symbols for false.
                e = _expr(extent)
                facts.append(
                    sympy.Le(2, e, evaluate=False)
                    if kind == 2
                    else sympy.Eq(e, kind, evaluate=False)
                )
            continue
        fact = (
            extractor.extractor
            if isinstance(extractor, PreparedMetadataSpecializationExtractor)
            else None
        )
        if not isinstance(fact, _GuardedInputFact):
            others += 1
            continue
        # Another binding's fact holds or not here; the code is this one's.
        holds = fact(args)
        relations = None if holds is None else _fact_relations(fact, fake, holds)
        if relations is None:
            return [], f"the kernel keys its code on {fact.lhs} vs {fact.rhs}"
        facts.extend(relations)
    sources = [
        env.shape_env.var_to_sources[symbol][0]
        for symbol in sorted(env.specialized_vars, key=str)
    ]
    sources += [
        s for s in sorted(env.specialized_strides, key=repr) if s not in sources
    ]
    if others != len(sources):
        return [], "the kernel keys its code on facts the capture does not know"
    for source in sources:
        # A specialized scalar argument is baked, as every scalar is.
        if isinstance(source, TensorPropertySource):
            value = tensor_property_value(source, real)
            expr = _property(source, fake)
            if value is None or expr is None:
                return [], f"the kernel specializes {_source_text(source)}"
            facts.append(sympy.Eq(expr, value))
    for name, arg, kernel_arg in zip(names, args, bound.fake_args, strict=False):
        real_leaves, spec = tree_flatten(arg)
        kernel_leaves, kernel_spec = tree_flatten(kernel_arg)
        fake_leaves, _ = tree_flatten(fake[name])
        if spec != kernel_spec:
            continue
        for r, k, f in zip(real_leaves, kernel_leaves, fake_leaves, strict=True):
            if not isinstance(r, torch.Tensor) or not isinstance(k, torch.Tensor):
                continue
            assert isinstance(f, torch.Tensor)
            for d in range(r.ndim):
                size = k.size(d)
                if not isinstance(size, torch.SymInt) or not _expr(size).free_symbols:
                    facts.append(sympy.Eq(_expr(f.size(d)), r.size(d)))
    return facts, None


def _fact_relations(
    fact: _GuardedInputFact, fake: Mapping[str, object], holds: object
) -> list[sympy.Basic] | None:
    """A guarded input fact (``lhs == rhs``, or ``!=``, of input sizes and
    strides; with ``block``, of ``next_power_of_2(lhs)``), which ``holds``
    or not for the arguments captured, as relations of the symbols of
    ``fake`` that keep it so, or None when it has none: a block's other
    side is two ranges."""
    subs: dict[sympy.Basic, sympy.Basic] = {}
    for symbol, source in fact.sources:
        value = _property(source, fake)
        if value is None:
            return None
        subs[symbol] = value
    lhs = fact.lhs.xreplace(subs)
    rhs = fact.rhs.xreplace(subs)
    same = holds == fact.equal
    if not fact.block:
        return [sympy.Eq(lhs, rhs) if same else sympy.Ne(lhs, rhs)]
    if not same or not isinstance(rhs, sympy.Integer):
        return None
    # next_power_of_2(n) is 1 for n <= 1, else the power of 2 in [n, 2n).
    block = int(rhs)
    if block == 1:
        return [sympy.Le(lhs, 1)]
    return [sympy.Lt(block // 2, lhs), sympy.Le(lhs, block)]


def _property(
    source: TensorPropertySource, root: Mapping[str, object]
) -> sympy.Expr | None:
    """The size, stride or storage offset ``source`` names, of the tensors
    in ``root`` (arguments by name), as an expression."""
    tensor = _replay_tensor_input_source(source.base, root)
    if not isinstance(tensor, torch.Tensor):
        return None
    if source.prop == TensorProperty.STORAGE_OFFSET:
        return _expr(tensor.storage_offset())
    assert source.idx is not None
    if source.prop == TensorProperty.SIZE:
        return _expr(tensor.size(source.idx))
    return _expr(tensor.stride(source.idx))


def _width_guards(
    bound: BoundKernel, args: Sequence[object], symbolic: Sequence[object]
) -> str | None:
    """Guard the index width the bound kernel's code took: each tensor's
    width class in its key (``kernel._dynamic_tensor_width_key``), computed
    on the symbolic tensor, which guards each comparison it makes; or why
    a class differs there."""
    # Imported here: helion.runtime imports this module.
    from ...runtime.kernel import _dynamic_tensor_width_key

    dtype = bound.settings.index_dtype
    if dtype is torch.int64:
        return None
    limit = None if dtype is None else torch.iinfo(dtype).max
    real, _ = tree_flatten(list(args))
    fake, _ = tree_flatten(list(symbolic))
    for r, f in zip(real, fake, strict=True):
        if isinstance(r, torch.Tensor):
            assert isinstance(f, torch.Tensor)
            if _dynamic_tensor_width_key(f, limit) != _dynamic_tensor_width_key(
                r, limit
            ):
                return "the kernel's index width differs at symbolic sizes"
    return None


def _expr(value: object) -> sympy.Expr:
    """``value``, an int or SymInt, as an expression of the capture's
    symbols, with the replacements its guards made."""
    if isinstance(value, torch.SymInt):
        return sympy.sympify(value.node.expr)
    assert isinstance(value, int), value
    return sympy.Integer(value)


def _describe(symbol: sympy.Basic, shape_env: ShapeEnv) -> str:
    """Which argument dimension a symbol stands for, as the capture named
    it."""
    sources = shape_env.var_to_sources.get(cast("sympy.Symbol", symbol))
    return _source_text(sources[0]) if sources else str(symbol)


def _source_text(source: object) -> str:
    """``source``, an argument or its size, stride or storage offset, as
    Python spells it."""
    if isinstance(source, LocalSource):
        return source.local_name
    if isinstance(source, TensorPropertySource):
        base = _source_text(source.base)
        if source.prop == TensorProperty.SIZE:
            return f"{base}.size({source.idx})"
        if source.prop == TensorProperty.STRIDE:
            return f"{base}.stride({source.idx})"
        return f"{base}.storage_offset()"
    return str(source)


def _unique(items: Iterable[sympy.Basic]) -> tuple[sympy.Basic, ...]:
    """``items`` without repeats, in order."""
    return tuple(dict.fromkeys(items))


def _always(relation: sympy.Basic) -> bool:
    """Whether ``relation`` holds for every value of its symbols from 1 to
    ``2**31 - 1`` (:data:`_SIZE_RANGE`)."""
    if relation is sympy.true:
        return True
    if not isinstance(relation, sympy.core.relational.Relational):
        return False
    ranges = dict.fromkeys(
        cast("set[sympy.Symbol]", relation.free_symbols), _SIZE_RANGE
    )
    lhs, rhs = relation.args
    diff = bound_sympy(sympy.Add(lhs, sympy.Mul(-1, rhs)), ranges)
    if isinstance(relation, sympy.Le):
        return bool(diff.upper <= 0)
    if isinstance(relation, sympy.Lt):
        return bool(diff.upper < 0)
    if isinstance(relation, sympy.Ge):
        return bool(diff.lower >= 0)
    if isinstance(relation, sympy.Gt):
        return bool(diff.lower > 0)
    if isinstance(relation, sympy.Ne):
        return bool(diff.lower > 0 or diff.upper < 0)
    return bool(diff.lower == diff.upper == 0)


def size_expr(expr: sympy.Basic, leaf: Callable[[sympy.Symbol], SizeExpr]) -> SizeExpr:
    """``expr`` in an export's form (``export.SizeExpr``), each symbol as
    ``leaf`` gives it."""
    if isinstance(expr, sympy.Integer):
        return int(expr)
    if isinstance(expr, sympy.Symbol):
        return leaf(expr)
    if isinstance(expr, (sympy.Pow, PowByNatural)):
        base, exponent = expr.args
        if isinstance(exponent, sympy.Integer) and 1 <= int(exponent) <= 8:
            return ("mul", *[size_expr(base, leaf)] * int(exponent))
    elif isinstance(expr, ModularIndexing):
        base, divisor, modulus = (size_expr(a, leaf) for a in expr.args)
        return ("mod", ("floordiv", base, divisor), modulus)
    else:
        for kinds, op in _OPS:
            if isinstance(expr, kinds):
                return (op, *(size_expr(a, leaf) for a in expr.args))
    raise exc.BackendUnsupported(
        "metal",
        f"a launch's size {expr} uses {type(expr).__name__}, which an export "
        "has no integer operation for",
    )


#: Each sympy operation an export writes, with its name there.
_OPS: tuple[tuple[type | tuple[type, ...], str], ...] = (
    (sympy.Add, "add"),
    (sympy.Mul, "mul"),
    ((FloorDiv, CleanDiv), "floordiv"),
    ((Mod, PythonMod, sympy.Mod), "mod"),
    ((Max, sympy.Max), "max"),
    ((Min, sympy.Min), "min"),
)

#: Each relation of a guard, with its name in an export and whether its
#: sides swap there: ``a > b`` is ``b < a``.
_RELATIONS: tuple[tuple[type, str, bool], ...] = (
    (sympy.Eq, "eq", False),
    (sympy.Ne, "ne", False),
    (sympy.Lt, "lt", False),
    (sympy.Le, "le", False),
    (sympy.Gt, "lt", True),
    (sympy.Ge, "le", True),
)


def size_guard(
    relation: sympy.Basic, leaf: Callable[[sympy.Symbol], SizeExpr]
) -> list[SizeGuard]:
    """``relation`` in an export's form (``export.SizeGuard``): one guard,
    or one per term of a conjunction."""
    if isinstance(relation, sympy.And):
        return [g for term in relation.args for g in size_guard(term, leaf)]
    for kind, name, swap in _RELATIONS:
        if isinstance(relation, kind):
            lhs, rhs = relation.args
            a, b = size_expr(lhs, leaf), size_expr(rhs, leaf)
            return [(name, b, a) if swap else (name, a, b)]
    raise exc.BackendUnsupported(
        "metal", f"a launch's guard {relation} has no form in an export"
    )


#: MSL for each operation of :data:`_OPS` that is a call, over ``long``.
SIZE_HELPERS = {
    "floordiv": (
        "inline long _helion_size_floordiv(long a, long b) {\n"
        "  return a / b - (a % b != 0 && (a < 0) != (b < 0));\n"
        "}"
    ),
    "mod": (
        "inline long _helion_size_mod(long a, long b) {\n"
        "  long r = a % b;\n"
        "  return r + (r != 0 && (r < 0) != (b < 0)) * b;\n"
        "}"
    ),
    "max": "inline long _helion_size_max(long a, long b) { return a > b ? a : b; }",
    "min": "inline long _helion_size_min(long a, long b) { return a < b ? a : b; }",
}


def msl_size(expr: SizeExpr, leaf: Callable[[str, int], str], used: set[str]) -> str:
    """An export's expression ``expr`` in MSL, in ``long`` arithmetic as
    Python's integers compute it for sizes: ``leaf(name, d)`` is the MSL of
    an input dimension, a ``long``; each helper of :data:`SIZE_HELPERS` it
    calls goes into ``used``."""
    if isinstance(expr, int):
        return str(expr) if expr >= 0 else f"({expr})"
    op, *operands = cast("tuple[str, ...]", expr)
    if op == "size":
        name, d = operands
        return leaf(name, int(d))
    parts = [msl_size(cast("SizeExpr", o), leaf, used) for o in operands]
    if op in ("add", "mul"):
        return "(" + (" + " if op == "add" else " * ").join(parts) + ")"
    used.add(op)
    text = parts[0]
    for part in parts[1:]:
        text = f"_helion_size_{op}({text}, {part})"
    return text


def evaluate(expr: SizeExpr, shapes: Mapping[str, Sequence[int]]) -> int:
    """The value of an export's expression ``expr`` at ``shapes``, by the
    names its sizes read, as a runtime computes it."""
    if isinstance(expr, int):
        return expr
    op, *operands = cast("tuple[str, ...]", expr)
    if op == "size":
        name, d = operands
        return int(shapes[name][int(d)])
    values = [evaluate(cast("SizeExpr", o), shapes) for o in operands]
    if op == "add":
        return sum(values)
    if op == "mul":
        return math.prod(values)
    if op == "floordiv":
        return values[0] // values[1]
    if op == "mod":
        return values[0] % values[1]
    if op == "max":
        return max(values)
    assert op == "min", op
    return min(values)
