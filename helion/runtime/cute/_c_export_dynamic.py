"""Ahead-of-time C export of a CuTe kernel whose one runtime size is M.

:func:`~helion.experimental.cute_export.export_cute_kernel_to_c` exports a kernel
of fixed shapes as one launch.  Given symbolic arguments, it exports here
(``_export_kernel_by_ranges``) a kernel defined with ``static_shapes=False``
whose only size that varies from call to call is one tensor dimension M (the
rows of a prefill's activations, for example), every other size fixed and
every stride fixed or an expression of M (a dense layout over a dimension that
holds M, such as a contiguous ``[H, M, D]``'s): one compiled launch per config,
each config serving a range of M (the configs a kernel's best tile depends on M
for), behind a dispatch that picks the range by M.

1. The kernel is bound once, to real tensors at an M of the program, and each
   config's host code is generated for every M at once
   (``CompileEnvironment.without_dispatch_guards``: the code relies on no
   size of the binding's examples) and for the pointer alignment the calls
   guarantee (``CompileEnvironment.limit_input_alignment``).  A binding whose
   code rests on a fact of M that changes within the M served is refused.
2. Each config's host code runs on the program's fake tensors, whose M is a
   symbol, so its launch's grid and integer arguments come out as expressions
   of M; and on real tensors at an M of the config's first range, whose values
   must be those expressions' there.
3. That real launch is compiled and exported (``_c_export._export_c``), with
   the layouts of the tensors that hold M taken at run time; ranges that name
   one config share its launch.

The :class:`~helion.experimental.cute_export.CuteKernelExport` it returns
holds each launch with the C of its grid and integer arguments as expressions
of ``int64_t m`` (:data:`C_EXPRESSION_HELPERS` defines the functions they
call), the tensors' layouts with M marked, and the ranges;
:meth:`~helion.experimental.cute_export.CuteKernelExport.launch` dispatches
and launches from Python as a C program would.

This is the implementation of :mod:`helion.experimental.cute_export`, the
experimental API that exposes it; its names are not part of Helion's API.
"""

from __future__ import annotations

import dataclasses
import itertools
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import cast

import sympy
import torch
from torch._dynamo.source import ConstantSource
from torch._dynamo.source import TensorProperty
from torch._dynamo.source import TensorPropertySource
from torch._guards import detect_fake_mode
from torch._prims_common import is_non_overlapping_and_dense_or_false
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._pytree import tree_leaves
from torch.utils._sympy.functions import FloorDiv
from torch.utils._sympy.functions import Max
from torch.utils._sympy.functions import Min
from torch.utils._sympy.numbers import int_oo
from torch.utils._sympy.printers import CppPrinter
from torch.utils._sympy.value_ranges import ValueRanges
from torch.utils._sympy.value_ranges import bound_sympy

from ... import exc
from ..config import Config
from ._c_export import CuteKernelExport
from ._c_export import CuteKernelLaunch
from ._c_export import CuteKernelRange
from ._c_export import CuteKernelTensor
from ._c_export import CuteLaunch
from ._c_export import _apart_sources
from ._c_export import _assume_disjoint
from ._c_export import _export_c
from ._c_export import _input_alignments
from ._c_export import _leaf_alignment
from ._c_export import _record_launches
from ._c_export import _source_value
from ._c_export import _strided_example
from ._c_export import _with_apart
from .arg_signature import pointer_alignment

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence
    from pathlib import Path

    from torch._guards import Source

    from ..._compiler.compile_environment import RuntimeInputSpecialization
    from ..kernel import BoundKernel
    from ..kernel import Kernel

#: The smallest M a dynamic export serves: Helion specializes sizes 0 and 1.
MIN_DYNAMIC_SIZE = 2

#: The C++ the expressions of :attr:`CuteKernelLaunch.grid` and
#: :attr:`CuteKernelLaunch.integer_arguments` call besides
#: integer arithmetic: Python's floor division, which C++'s ``/`` is not for
#: a negative quotient, and the larger and the smaller of two values.  An
#: include guard of its own lets one translation unit hold it more than once.
C_EXPRESSION_HELPERS = """\
#ifndef HELION_CUTE_C_EXPRESSION_HELPERS
#define HELION_CUTE_C_EXPRESSION_HELPERS
static inline int64_t helion_cute_floor_div(int64_t a, int64_t b) {
  const int64_t q = a / b;
  return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q;
}
static inline int64_t helion_cute_max(int64_t a, int64_t b) { return a > b ? a : b; }
static inline int64_t helion_cute_min(int64_t a, int64_t b) { return a < b ? a : b; }
#endif  // HELION_CUTE_C_EXPRESSION_HELPERS
"""

# The largest grid each axis of a CUDA launch takes.
_GRID_LIMITS = (2**31 - 1, 65535, 65535)


def _expr(value: object) -> sympy.Expr:
    """The integer ``value`` (an int or a SymInt) as a sympy expression."""
    if isinstance(value, torch.SymInt):
        return cast("sympy.Expr", value.node.expr)
    if type(value) is int:
        return sympy.Integer(value)
    raise NotImplementedError(
        f"The dynamic C export takes integer launch values, got {value!r}"
    )


def _evaluate(expr: sympy.Expr, symbol: sympy.Symbol, m: int) -> int:
    return int(expr.xreplace({symbol: sympy.Integer(m)}))


class _LaunchValuePrinter(CppPrinter):
    """PyTorch's C++ printer of sympy expressions with the spellings of the
    launcher, which has no c10 or ATen headers: the runtime size is ``m``, an
    integer is ``INT64_C(n)`` (the base picks a suffix by the export host's
    platform), floor division is ``helion_cute_floor_div`` (the base's
    ``c10::div_floor_integer``), and the larger and the smaller of values are
    ``helion_cute_max`` and ``helion_cute_min`` (the base's ``std::max`` and
    ``std::min`` of casts), the functions of :data:`C_EXPRESSION_HELPERS`."""

    def _print_Symbol(self, expr: sympy.Expr) -> str:
        return "m"

    def _print_Integer(self, expr: sympy.Expr) -> str:
        return f"INT64_C({int(expr)})"

    def _print_FloorDiv(self, expr: sympy.Expr) -> str:
        a, b = expr.args
        return f"helion_cute_floor_div({self.doprint(a)}, {self.doprint(b)})"

    def _print_Pow(self, expr: sympy.Expr) -> str:
        # A positive integer power (a dense layout over two dimensions that
        # hold M has M * M), as a product of the base, parenthesized unless
        # it is M or an integer: (m + 1)**2 is (m + 1) * (m + 1).
        base, exponent = expr.args
        factor = self.doprint(base)
        if not (base.is_Symbol or base.is_Integer):
            factor = f"({factor})"
        return "(" + " * ".join([factor] * int(cast("int", exponent))) + ")"

    def _print_min_max(self, expr: sympy.Expr, name: Literal["min", "max"]) -> str:
        values = [self.doprint(arg) for arg in expr.args]
        text = values[0]
        for value in values[1:]:
            text = f"helion_cute_{name}({text}, {value})"
        return text


# What ``c_expression`` prints besides the runtime size: integer sums,
# products, floor divisions, maxima and minima (and positive integer powers,
# ``check``).
_C_EXPRESSION_TYPES = (
    sympy.Integer,
    sympy.Add,
    sympy.Mul,
    FloorDiv,
    Max,
    Min,
    sympy.Max,
    sympy.Min,
)


def c_expression(expr: sympy.Expr, symbol: sympy.Symbol) -> str:
    """``expr``, an integer expression of the runtime size ``symbol``, as C++
    on ``int64_t m``: sums, products, positive integer powers, ``//`` (floor
    division, which ceiling division is written in), ``max`` and ``min``,
    printed by PyTorch's C++ printer
    (``torch.utils._sympy.printers.CppPrinter``) with the launcher's
    spellings (``_LaunchValuePrinter``).  NotImplementedError for anything
    else: what the base would print with a c10 or ATen function, another
    power, or a non-integer."""

    def check(e: sympy.Basic) -> None:
        if e == symbol:
            return
        power = (
            isinstance(e, sympy.Pow)
            and isinstance(e.args[1], sympy.Integer)
            and int(e.args[1]) > 0
        )
        if not power and not isinstance(e, _C_EXPRESSION_TYPES):
            raise NotImplementedError(
                f"The dynamic C export cannot compute the launch value {expr} in C"
            )
        for arg in e.args:
            check(arg)

    check(expr)
    return _LaunchValuePrinter().doprint(expr)


def symbolic_arguments(
    args: Sequence[object], dynamic_shapes: Sequence[object]
) -> tuple[object, ...]:
    """Fake tensors of ``args``' dtypes, layouts and devices whose dynamic
    dimensions are one runtime size M, with the examples' size as its hint:
    the arguments
    :func:`~helion.experimental.cute_export.export_cute_kernel_to_c` exports by
    ranges of M, for a program that has no fake tensors of its own.  An
    example that is non-overlapping and dense and has a dimension that holds
    M keeps its dense layout over M: its strides are those of its symbolic
    shape in the example's stride order, so a contiguous ``[H, M, D]`` gets
    ``(M * D, D, 1)``.  Every other example keeps its strides.

    ``dynamic_shapes`` is in the format ``torch.export.export`` takes, one
    entry per argument: None (a static tensor, or not a tensor), or for a
    tensor a dict from dimension to a ``torch.export.Dim`` (or None), or a
    tuple of a ``Dim`` or None per dimension.  M is one ``Dim``,
    ``Dim("M", min=..., max=...)``, reused wherever M appears; its range is
    the M the program has.  Its min must be given and be 2 or more: Helion
    specializes sizes 0 and 1, which ``Dim``'s default min, 0, takes in.  Its
    max may be left unset (unbounded), as for ``torch.export``.  Refused with
    ValueError: more than one ``Dim``, a derived one (``2 * M``), the hints
    ``Dim.AUTO``, ``Dim.STATIC`` and ``Dim.DYNAMIC``, and examples whose M
    dimensions differ in size or lie outside M's range."""
    from torch.export import Dim
    from torch.export.dynamic_shapes import _DerivedDim
    from torch.export.dynamic_shapes import _DimHint
    from torch.fx.experimental.symbolic_shapes import DimDynamic
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    if len(dynamic_shapes) != len(args):
        raise ValueError(
            f"symbolic_arguments takes one dynamic_shapes entry per argument: "
            f"{len(dynamic_shapes)} for {len(args)} arguments"
        )
    dims: dict[int, set[int]] = {}
    found: list[Dim] = []
    for index, (arg, spec) in enumerate(zip(args, dynamic_shapes, strict=True)):
        if spec is None:
            continue
        if not isinstance(arg, torch.Tensor):
            raise ValueError(
                f"Argument {index} is not a tensor: its dynamic_shapes entry "
                "must be None"
            )
        if isinstance(spec, dict):
            items = list(spec.items())
        elif isinstance(spec, (tuple, list)):
            if len(spec) != arg.dim():
                raise ValueError(
                    f"Argument {index}'s dynamic_shapes entry names {len(spec)} "
                    f"dimensions of a tensor of {arg.dim()}"
                )
            items = list(enumerate(spec))
        else:
            raise ValueError(
                f"Argument {index}'s dynamic_shapes entry is None, a dict or a "
                f"tuple, got {spec!r}"
            )
        for dim, value in items:
            if value is None:
                continue
            if not isinstance(dim, int) or not -arg.dim() <= dim < arg.dim():
                raise ValueError(f"Argument {index} has no dimension {dim!r}")
            if isinstance(value, _DimHint):
                raise ValueError(
                    f"symbolic_arguments takes M as a named Dim, not the hint {value}"
                )
            if isinstance(value, _DerivedDim):
                raise ValueError(
                    f"symbolic_arguments takes M itself, not the derived dimension "
                    f"{value}: the export needs every dimension to be M or static"
                )
            if not isinstance(value, Dim):
                raise ValueError(
                    f"Argument {index}'s dimension {dim} takes a Dim or None, got "
                    f"{value!r}"
                )
            dims.setdefault(index, set()).add(dim % arg.dim())
            found.append(value)
    if not found:
        raise ValueError("symbolic_arguments needs M, a Dim, in dynamic_shapes")
    if len({(d.__name__, d.min, d.max) for d in found}) != 1:
        raise ValueError(
            "symbolic_arguments takes one Dim, M; dynamic_shapes has "
            f"{sorted({str(d) for d in found})}"
        )
    m_dim = found[0]
    low, high = int(m_dim.min), _finite(m_dim.max)
    if low < MIN_DYNAMIC_SIZE:
        raise ValueError(
            f"{m_dim.__name__}'s min is {low}: give min={MIN_DYNAMIC_SIZE} or more, "
            "since Helion specializes sizes 0 and 1 (Dim's default min, 0, takes "
            "them in)"
        )
    sizes = {
        int(cast("torch.Tensor", args[index]).shape[dim])
        for index, held in dims.items()
        for dim in held
    }
    if len(sizes) != 1:
        raise ValueError(
            f"The dimensions that hold {m_dim.__name__} differ in size: {sorted(sizes)}"
        )
    hint = sizes.pop()
    if not low <= hint <= (high if high is not None else hint):
        raise ValueError(
            f"The examples' size of {m_dim.__name__}, {hint}, lies outside its "
            f"range [{low}, {'unbounded' if high is None else high}]"
        )
    shape_env = ShapeEnv()
    symbol = shape_env.create_symbol(
        hint, ConstantSource(m_dim.__name__), dynamic_dim=DimDynamic.DYNAMIC
    )
    shape_env.constrain_symbol_range(
        symbol, compiler_min=low, compiler_max=int_oo if high is None else high
    )
    fake_mode = FakeTensorMode(shape_env=shape_env)
    m = shape_env.create_symintnode(symbol, hint=hint)
    result: list[object] = []
    with fake_mode:
        for index, arg in enumerate(args):
            if not isinstance(arg, torch.Tensor):
                result.append(arg)
                continue
            shape = [
                m if d in dims.get(index, ()) else int(size)
                for d, size in enumerate(arg.shape)
            ]
            stride: list[int | torch.SymInt] = [int(st) for st in arg.stride()]
            if index in dims and is_non_overlapping_and_dense_or_false(arg):
                # The example's stride order, innermost last (ties, which only
                # a dimension of at most one element shares with the one
                # outside it, by position).
                order = sorted(range(arg.dim()), key=lambda d: (-arg.stride(d), d))
                running: int | torch.SymInt = 1
                for d in reversed(order):
                    stride[d] = running
                    size = shape[d]
                    running = running * (
                        max(size, 1) if isinstance(size, int) else size
                    )
            result.append(
                torch.empty_strided(shape, stride, dtype=arg.dtype, device=arg.device)
            )
    return tuple(result)


def _dense_over_m(
    sizes: Sequence[sympy.Expr], strides: Sequence[sympy.Expr], symbol: sympy.Symbol
) -> bool:
    """Whether ``strides``, as polynomials in the runtime size ``symbol``, are
    the dense layout of ``sizes`` in some order of the dimensions (the order
    of their values at a large M; of equal ones, which only a dimension of at
    most one element shares with the one outside it, that dimension inside,
    then by position): each the product of the sizes inside it, an empty size
    counted as one, as PyTorch's dense strides are.  A dimension of one
    element may have any static stride; a stride of M there must be the dense
    one too, so that a binding infers it from the sizes and keys no stride of
    its own (``_dense_over_m``'s strides have no division)."""
    if not all(stride.is_polynomial(symbol) for stride in strides):
        return False
    large = {symbol: sympy.Integer(2**20)}

    def degenerate(d: int) -> bool:
        return bool(sizes[d].is_Integer) and int(sizes[d]) <= 1

    order = sorted(
        range(len(sizes)),
        key=lambda d: (-int(strides[d].xreplace(large)), degenerate(d), d),
    )
    expected: sympy.Expr = sympy.Integer(1)
    for d in reversed(order):
        size = sizes[d]
        difference = sympy.Add(strides[d], sympy.Mul(sympy.Integer(-1), expected))
        checked = size != 1 or bool(strides[d].free_symbols)
        if checked and sympy.expand(difference) != 0:
            return False
        extent = sympy.Integer(max(int(size), 1)) if size.is_Integer else size
        expected = sympy.Mul(expected, extent)
    return True


def _check_strides_of_m(
    tensor: torch.Tensor, symbol: sympy.Symbol, what: str
) -> tuple[sympy.Expr, ...]:
    """``tensor``'s strides as expressions of the runtime size ``symbol``;
    NotImplementedError unless each is static or of ``symbol`` alone, and,
    where any is of ``symbol``, unless they are a dense layout over it
    (``_dense_over_m``): dense strides are products of sizes, with no
    division, which hold at every M as the export checks them."""
    strides = tuple(_expr(stride) for stride in tensor.stride())
    for stride in strides:
        if not stride.free_symbols <= {symbol}:
            raise NotImplementedError(
                f"The dynamic C export needs every stride of {what} to be static "
                f"or an expression of the runtime size, got {stride}"
            )
    if any(stride.free_symbols for stride in strides) and not _dense_over_m(
        tuple(_expr(size) for size in tensor.shape), strides, symbol
    ):
        raise NotImplementedError(
            f"The dynamic C export takes strides of the runtime size in a dense "
            f"layout over it (a contiguous [H, M, D]'s (M * D, D, 1), say); "
            f"{what} has strides {strides}"
        )
    return strides


def _single_symbol(args: Sequence[object]) -> tuple[sympy.Symbol, torch.SymInt]:
    """The one symbol of the fake tensors' sizes and strides, a tensor
    dimension, and a size that is it.  A stride may be an expression of it
    (a dense layout over the dimension); a size is it or static."""
    symbols: set[sympy.Basic] = set()
    found: torch.SymInt | None = None
    for arg in args:
        if not isinstance(arg, torch.Tensor):
            continue
        for stride in arg.stride():
            if isinstance(stride, torch.SymInt):
                symbols |= stride.node.expr.free_symbols
        for size in arg.shape:
            if isinstance(size, torch.SymInt):
                expr = size.node.expr
                if not expr.free_symbols:
                    continue  # a size a guard fixed: static
                symbols |= expr.free_symbols
                if not isinstance(expr, sympy.Symbol):
                    raise NotImplementedError(
                        "The dynamic C export needs every argument dimension to "
                        f"be the runtime size or static, got {expr}"
                    )
                if found is None:
                    found = size
    if len(symbols) != 1 or found is None:
        raise NotImplementedError(
            "The dynamic C export needs one runtime size, a tensor dimension, "
            f"in the arguments' sizes and strides; found {sorted(map(str, symbols))}"
        )
    symbol = cast("sympy.Symbol", next(iter(symbols)))
    for position, arg in enumerate(args):
        if isinstance(arg, torch.Tensor):
            _check_strides_of_m(arg, symbol, f"argument {position}")
    return symbol, found


def _check_ranges(
    ranges: Sequence[tuple[int, int | None]], low: int, high: int | None
) -> None:
    """Require the ranges of M to ascend without gaps from at least
    ``MIN_DYNAMIC_SIZE``, to cover the program's ``[low, high]`` (high None:
    unbounded), so that no M the program has falls outside every range, and
    each to meet it, so that no launch is compiled for sizes the program
    never has."""
    if not ranges:
        raise ValueError("The dynamic C export needs at least one range of M")
    if ranges[0][0] < MIN_DYNAMIC_SIZE:
        raise NotImplementedError(
            f"The dynamic C export serves M >= {MIN_DYNAMIC_SIZE} (Helion "
            f"specializes sizes 0 and 1); the ranges start at {ranges[0][0]}"
        )
    for (_, last), (following, _) in itertools.pairwise(ranges):
        if last is None or following != last + 1:
            raise ValueError(
                f"The ranges of M {list(ranges)} do not ascend without gaps"
            )
    for first, last in ranges:
        if last is not None and first > last:
            raise ValueError(f"The range of M ({first}, {last}) is empty")
        if (last is not None and last < low) or (high is not None and first > high):
            raise ValueError(
                f"The range of M ({first}, {last}) lies outside the program's "
                f"M range [{low}, {'unbounded' if high is None else high}]"
            )
    if low < ranges[0][0]:
        raise ValueError(
            f"The ranges of M {list(ranges)} leave out M = {low}, which the program has"
        )
    last = ranges[-1][1]
    if last is not None and (high is None or high > last):
        raise ValueError(
            f"The ranges of M {list(ranges)} end before the program's largest "
            f"M ({'unbounded' if high is None else high})"
        )


def _check_sizes_stay_dynamic(args: Sequence[object], bound: BoundKernel[Any]) -> None:
    """Refuse a binding that made a runtime size a constant (``hl.specialize``
    of it, or a guard of its code generation): every M would run code for that
    one.  A size its shape env replaced by a constant reads as the constant
    (``SymNode.expr`` applies the replacements), with no symbol left."""
    for arg, bound_arg in zip(args, bound.fake_args, strict=False):
        if not isinstance(arg, torch.Tensor) or not isinstance(bound_arg, torch.Tensor):
            continue
        for size, bound_size in zip(arg.shape, bound_arg.shape, strict=False):
            if type(size) is int:
                continue
            if (
                not isinstance(bound_size, torch.SymInt)
                or not bound_size.node.expr.free_symbols
            ):
                raise NotImplementedError(
                    f"The dynamic C export needs the kernel to keep the runtime "
                    f"size {size} a runtime size; its binding made it a constant"
                )


def _same_over(
    relation: sympy.Basic, symbol: sympy.Symbol, served: tuple[int, int], at: int
) -> bool:
    """Whether the relation, of ``symbol`` alone, has for every value of it
    in ``served`` the truth it has at ``at`` (as far as value-range analysis
    can tell).  A relation of other symbols too is not: the export cannot
    know their values."""
    if relation.free_symbols - {symbol}:
        return False
    try:
        verdict = bound_sympy(
            cast("sympy.Expr", relation), {symbol: ValueRanges(served[0], served[1])}
        )
    except (KeyError, AttributeError, NotImplementedError, TypeError):
        return False
    return verdict.is_singleton() and bool(verdict.lower) == bool(
        relation.xreplace({symbol: sympy.Integer(at)})
    )


def _check_binding_facts(
    bound: BoundKernel[Any],
    m_dims: set[tuple[str, int]],
    served: tuple[int, int],
    hint: int,
    stride_of_m: Callable[[TensorPropertySource, sympy.Symbol], sympy.Expr | None]
    | None = None,
) -> None:
    """Refuse a binding whose code rests on a fact of M whose truth changes
    within the M served (``served``): code generated at the example's M,
    ``hint``, would run for others.  The facts are those a call to the
    binding is keyed on (``BoundKernel._guarded_input_facts``):
    ``hl.specialize`` of an expression of M (``specialized_vars``), M
    replaced by another size or equated to one (``replacements``,
    ``keyed_size_equalities``, whose truth is the key: a masked load's
    ``M == 0``, false over the range, is kept), and the guards on input
    sizes the binding recorded.  The dimensions that hold M, separate
    symbols in the binding, are one; a binding symbol for an input's stride
    (host code that reads ``q.stride(0)`` makes one) is, where that stride
    varies, its expression of M (``stride_of_m``, given M's symbol); the
    other sizes and strides are the example's, which the export checks."""
    from ..._compiler.compile_environment import shape_env_var_hints

    env = bound.env
    shape_env = env.shape_env
    m_symbols: set[sympy.Symbol] = set()
    for symbol, sources in shape_env.var_to_sources.items():
        for source in sources:
            if (
                isinstance(source, TensorPropertySource)
                and source.prop == TensorProperty.SIZE
                and (getattr(source.base, "local_name", None), source.idx) in m_dims
            ):
                m_symbols.add(symbol)
    if not m_symbols:
        raise NotImplementedError(
            "The dynamic C export cannot find the runtime size in the binding"
        )
    if m_symbols & env.specialized_vars:
        raise NotImplementedError(
            "The dynamic C export needs the kernel to keep the runtime size a "
            "runtime size; it specializes an expression of it (hl.specialize)"
        )
    m = sympy.Symbol("helion_cute_m", integer=True, positive=True)
    strides: dict[sympy.Symbol, sympy.Expr] = {}
    for symbol, sources in shape_env.var_to_sources.items():
        for source in sources:
            if (
                stride_of_m is not None
                and symbol not in m_symbols
                and isinstance(source, TensorPropertySource)
                and source.prop == TensorProperty.STRIDE
                and (expr := stride_of_m(source, m)) is not None
            ):
                strides[symbol] = expr
                break
    if set(strides) & env.specialized_vars:
        raise NotImplementedError(
            "The dynamic C export cannot bake a stride that varies with M; the "
            "binding specializes one (hl.specialize)"
        )
    values: dict[sympy.Symbol, sympy.Expr] = {
        symbol: sympy.Integer(int(value))
        for symbol, value in shape_env_var_hints(shape_env).items()
        if symbol not in m_symbols and symbol not in strides
    }
    values.update(dict.fromkeys(m_symbols, m))
    values.update(strides)
    varying = m_symbols | set(strides)
    relations: list[sympy.Basic] = [
        sympy.Eq(symbol, expr, evaluate=False)
        for symbol, expr in shape_env.replacements.items()
        if expr != symbol
    ]
    relations.extend(
        sympy.Eq(symbol, expr, evaluate=False)
        for symbol, expr in env.keyed_size_equalities
    )
    relations.extend(guard.expr for guard in shape_env.guards)
    for relation in relations:
        if not relation.free_symbols & varying:
            continue
        if not _same_over(relation.xreplace(values), m, served, hint):
            raise NotImplementedError(
                f"The dynamic C export needs the kernel's code to hold for every "
                f"M it serves, {served[0]} to {served[1]}; the binding rests on "
                f"{relation}"
            )


def _layout(
    tensor: torch.Tensor, symbol: sympy.Symbol
) -> tuple[tuple[int | None, ...], tuple[sympy.Expr, ...], torch.dtype]:
    """A launch tensor's sizes (None for M), its strides as expressions of M
    (integers for static ones) and its dtype."""
    shape: list[int | None] = []
    for size in tensor.shape:
        expr = _expr(size)
        if expr == symbol:
            shape.append(None)
        elif expr.is_Integer:
            shape.append(int(expr))
        else:
            raise NotImplementedError(
                "The dynamic C export needs every dimension of a launch tensor to "
                f"be the runtime size or static, got {expr}"
            )
    strides = _check_strides_of_m(tensor, symbol, "a launch tensor")
    return tuple(shape), strides, tensor.dtype


def _largest_served(low: int, high: int, fits: Callable[[int], bool]) -> int | None:
    """The largest ``top`` in ``[low, high]`` for which ``fits(top)`` holds,
    ``fits`` being false past any ``top`` where it is false (it checks every
    M up to ``top``, ``_launch_fits``); None where it fails at ``low``."""
    if not fits(low):
        return None
    while low < high:
        middle = (low + high + 1) // 2
        if fits(middle):
            low = middle
        else:
            high = middle - 1
    return low


def _launch_fits(
    grid: Sequence[sympy.Expr],
    integers: Sequence[sympy.Expr],
    layouts: Sequence[
        tuple[tuple[int | None, ...], tuple[sympy.Expr | int, ...], torch.dtype]
    ],
    symbol: sympy.Symbol,
    start: int,
    top: int,
    index_limit: int | None,
) -> bool:
    """Whether a launch fits for every M from ``start`` to ``top``: each grid
    value above 0 and within CUDA's limit; every value the C computes (the
    grid, the integer arguments, the strides that are expressions of M, each
    of their subexpressions, and each partial result of a sum or a product
    in any order, as C evaluates them in int64, bounded by the sum of the
    terms' magnitudes or the product of the factors', each at least 1)
    within int64, with no floor division's divisor 0; and each tensor's
    element count and
    span within ``index_limit`` (the binding's index type; None: int64), at
    its strides at M (the span of a stride of M is a product of nonnegative
    factors, which the analysis bounds above by the product of their upper
    bounds).  The values' bounds over the interval come from value-range
    analysis (``bound_sympy``), so a value that does not grow with M is
    bounded too, and a wider interval only widens them.  The bounds are
    conservative (each term is bounded on its own, so ``m - m // 2`` comes
    out looser than it is): they can stop a range short of where its launches
    fit, never past it.  NotImplementedError for a value it cannot bound."""
    ranges = {symbol: ValueRanges(start, top)}

    def bounds(expr: sympy.Expr) -> tuple[int, int]:
        try:
            verdict = bound_sympy(expr, ranges)
            lower, upper = _finite(verdict.lower), _finite(verdict.upper)
        except (TypeError, ValueError):
            lower = upper = None
        if lower is None or upper is None:
            raise NotImplementedError(
                f"The dynamic C export cannot bound the launch value {expr} over "
                f"M from {start} to {top}"
            )
        return lower, upper

    for shape, stride, _ in layouts:
        sizes = [symbol if size is None else sympy.Integer(size) for size in shape]
        numel = sympy.Mul(*sizes)
        span = sympy.Add(
            *(
                sympy.Mul(
                    sympy.Add(size, sympy.Integer(-1)),
                    st if isinstance(st, sympy.Expr) else sympy.Integer(st),
                )
                for size, st in zip(sizes, stride, strict=True)
            )
        )
        if index_limit is not None and (
            bounds(numel)[1] > index_limit or bounds(span)[1] > index_limit
        ):
            return False
    # Every value the C computes, innermost first: a floor division whose
    # divisor may be 0 in the interval does not fit (the C would divide by
    # zero there, though the analysis may bound the quotient: an outer min
    # can), nor does a value past int64 (the C would overflow).
    strides_of_m = (
        st
        for _, stride, _ in layouts
        for st in stride
        if isinstance(st, sympy.Expr) and st.free_symbols
    )

    def magnitude(expr: sympy.Expr) -> int:
        lower, upper = bounds(expr)
        return max(abs(lower), abs(upper))

    for value in (*grid, *integers, *strides_of_m):
        for node in sympy.postorder_traversal(value):
            if not isinstance(node, sympy.Expr):
                continue
            if isinstance(node, FloorDiv):
                lower, upper = bounds(cast("sympy.Expr", node.args[1]))
                if lower <= 0 <= upper:
                    return False
            # A sum or a product the C computes term by term, in an order of
            # its printer's: every partial result is within the sum of the
            # terms' magnitudes, or the product of the factors' (each counted
            # as at least 1, since a later factor of 0 does not undo an
            # earlier overflow).
            if isinstance(node, sympy.Add):
                reach = sum(magnitude(cast("sympy.Expr", a)) for a in node.args)
            elif isinstance(node, sympy.Mul):
                reach = 1
                for a in node.args:
                    reach *= max(magnitude(cast("sympy.Expr", a)), 1)
            else:
                reach = magnitude(node)
            if reach >= 2**63:
                return False
    for value, limit in zip(grid, _GRID_LIMITS, strict=True):
        lower, upper = bounds(value)
        if lower <= 0 or upper > limit:
            return False
    return True


def _export_kernel_by_ranges(
    kernel: Kernel[object],
    args: Sequence[object],
    configs: Config | Sequence[tuple[int, int | None, Config]] | None,
    directory: Path,
    prefix: str,
    input_alignment: int | Sequence[int | None],
    assumed: tuple[int, ...] = (),
) -> CuteKernelExport:
    """``export_cute_kernel_to_c`` of symbolic arguments: ``kernel``, defined with
    ``static_shapes=False``, as one compiled launch per config, each serving
    M from ``first`` to ``last`` (None: on without end) of ``configs``,
    ``(first, last, config)`` ascending without gaps, or one config (None:
    the one ``to_code`` picks) for every M.

    ``args`` are the arguments of the program's calls with M a symbol: fake
    tensors of one shape environment whose sizes hold one free symbol, which
    ranges over the M the program has, every other size static and every
    stride static or an expression of M (a dense layout over a dimension
    that holds M; ``symbolic_arguments`` makes them from examples and
    ``dynamic_shapes``).  The ranges
    must cover that range of M and each meet it.  The export serves M from
    the program's smallest, each range up to the largest M for which, over
    every M of the range up to it, its launch addresses its tensors with the
    binding's index type, launches its grid within CUDA's limits and passes
    its integer arguments as int64 (bounds over the interval,
    ``_launch_fits``), the ranges stopping at the first that falls short of
    its end (:attr:`CuteKernelExport.bounds`).
    The launch of the ``i``-th distinct config is ``<prefix>_r<i>``.  The
    tensors in the memory of the arguments at the positions ``assumed``
    (``assume_disjoint``) are in no pair that must not overlap.

    The launches take tensors and integers alone: a float or bool launch
    argument is refused, and every integer is an expression of M (a size of
    the example other than M enters it as a constant), so a call passes
    tensors only.  The binding's facts of its arguments become checks, and
    bindings with others are refused, as for fixed shapes; so is a binding
    whose code rests on a fact of M that does not hold for every M served (a
    comparison of M decided at the example's), and a launch tensor at an
    offset into an argument or an allocation.  The kernel is bound for the
    export alone (``Kernel._bind_isolated``): its cached bindings are neither
    read nor changed.
    """
    if kernel.settings.backend != "cute":
        raise exc.BackendUnsupported(
            kernel.settings.backend, "export_cute_kernel_to_c takes a CuTe kernel"
        )
    if kernel.settings.static_shapes:
        raise NotImplementedError(
            "export_cute_kernel_to_c exports by ranges of M a kernel defined with "
            "static_shapes=False"
        )
    if configs is None or isinstance(configs, Config):
        ranges: list[tuple[int, int | None, Config | None]] = [
            (MIN_DYNAMIC_SIZE, None, configs)
        ]
    else:
        ranges = list(configs)
    args = tuple(kernel.normalize_args(*args))
    for position, arg in enumerate(args):
        if not isinstance(arg, torch.Tensor) and any(
            isinstance(leaf, torch.Tensor) for leaf in tree_leaves(arg)
        ):
            raise NotImplementedError(
                f"export_cute_kernel_to_c exports by ranges of M a kernel whose "
                f"tensors are passed directly; argument {position} holds tensors "
                "in a container"
            )
    if detect_fake_mode(args) is None:
        raise ValueError(
            "export_cute_kernel_to_c exports by ranges of M fake tensors whose sizes "
            "hold M (symbolic_arguments makes them)"
        )
    with unset_fake_temporarily():
        return _export_by_ranges(
            kernel,
            args,
            cast("Sequence[tuple[int, int | None, Config]]", ranges),
            directory,
            prefix,
            input_alignment,
            assumed,
        )


def _export_by_ranges(
    kernel: Kernel[object],
    args: tuple[object, ...],
    ranges: Sequence[tuple[int, int | None, Config]],
    directory: Path,
    prefix: str,
    input_alignment: int | Sequence[int | None],
    assumed: tuple[int, ...] = (),
) -> CuteKernelExport:
    from torch._inductor.codecache import PyCodeCache

    symbol, symbolic_size = _single_symbol(args)
    shape_env = symbolic_size.node.shape_env
    assert shape_env is not None
    bounds = shape_env.bound_sympy(symbol)
    low = int(bounds.lower)
    high = _finite(bounds.upper)
    spans = [(first, last) for first, last, _ in ranges]
    _check_ranges(spans, low, high)
    stated = _input_alignments(args, input_alignment)
    alignments = [
        _leaf_alignment(
            arg,
            max(cast("int", alignment), arg.dtype.itemsize)
            if isinstance(input_alignment, int)
            else alignment,
        )
        if isinstance(arg, torch.Tensor)
        else None
        for arg, alignment in zip(args, stated, strict=True)
    ]
    hint = symbolic_size.node.hint
    hint = low if hint is None else int(hint)

    def examples_at(m: int) -> tuple[object, ...]:
        return tuple(
            _strided_example(
                arg.dtype,
                tuple(_evaluate(_expr(s), symbol, m) for s in arg.shape),
                tuple(_evaluate(_expr(s), symbol, m) for s in arg.stride()),
                arg.device,
                cast("int", alignment),
            )
            if isinstance(arg, torch.Tensor)
            else arg
            for arg, alignment in zip(args, alignments, strict=True)
        )

    # One binding, at the program's M, serves every config.
    examples = examples_at(hint)
    # A binding of its own: its hints are the examples', and what its code
    # generation records stays out of the kernel's cached bindings.
    bound = kernel._bind_isolated(examples)
    _check_sizes_stay_dynamic(args, bound)
    names = list(bound.kernel.signature.parameters)
    m_dims = {
        (names[i], d)
        for i, arg in enumerate(args)
        if isinstance(arg, torch.Tensor)
        for d, size in enumerate(arg.shape)
        if isinstance(size, torch.SymInt) and _expr(size) == symbol
    }
    limit = min(
        (
            pointer_alignment(arg.data_ptr())
            for arg in examples
            if isinstance(arg, torch.Tensor)
        ),
        default=16,
    )
    entrypoints: dict[str, Callable[..., object]] = {}
    for _, _, config in ranges:
        key = repr(config)
        if key in entrypoints:
            continue
        with (
            bound.env.limit_input_alignment(limit),
            bound.env.without_dispatch_guards(),
        ):
            source = bound.to_code(config)
        entrypoints[key] = getattr(PyCodeCache.load(source), kernel.name)
    _check_sizes_stay_dynamic(args, bound)
    fake_by_name = dict(zip(bound.kernel.signature.parameters, args, strict=True))

    def varies(source: Source) -> bool:
        # A size or a stride of a tensor argument that is M, or computed from
        # it, in the program's fake tensors.
        if not isinstance(source, TensorPropertySource):
            return False
        value = _source_value(source, fake_by_name)
        return isinstance(value, torch.SymInt) and bool(value.node.expr.free_symbols)

    def canonical_holds(
        specialization: RuntimeInputSpecialization, recorded: object
    ) -> bool:
        # A canonical-layout fact holds at every M served if its classifier,
        # given the program's fake metadata (sizes and strides of M, over the
        # range of M its shape env holds), proves the binding's result: it
        # proves its result without guards (statically_known_true), the
        # canonical layout of the input from its strides of M and each
        # derived extent's class (0, 1 or more) from M's range, for the input
        # and for a view of it alike.  A binding that found the layout not
        # canonical takes run-time strides, which serve every layout.
        if recorded is None:
            return False
        if isinstance(recorded, tuple) and recorded[:1] == (False,):
            return True
        values = tuple(
            _source_value(source, fake_by_name) for source in specialization.sources
        )
        return specialization.classifier(values) == recorded

    apart = _apart_sources(bound, examples, canonical_holds)
    # A stride the binding bakes (hl.specialize, a plan that keys one) must
    # not vary with M: the launch would take it at the example's M alone.
    baked = sorted(
        repr(source) for source in bound.env.specialized_strides if varies(source)
    )
    if baked:
        raise NotImplementedError(
            "The dynamic C export cannot bake a stride that varies with M; the "
            f"binding specializes {baked}"
        )

    # The launch of each config on the program's fake tensors, its values as
    # expressions of M.  A comparison of M the host code makes there is
    # decided at the hint, by a guard it adds or one the program's shape env
    # holds, which must hold for every M served.
    # The arguments' fake mode (the caller checked there is one), whatever its
    # class: torch's detect_fake_mode may return more than FakeTensorMode.
    fake_mode = detect_fake_mode(args)
    assert fake_mode is not None
    symbolic: dict[str, CuteLaunch] = {}
    for key, entrypoint in entrypoints.items():
        with fake_mode:
            launches = _record_launches(entrypoint, args)
        if len(launches) != 1:
            raise NotImplementedError(
                f"The dynamic C export needs one launch per config, got {len(launches)}"
            )
        symbolic[key] = launches[0]
    first_launch = next(iter(symbolic.values()))
    positions = tuple(
        i for i, a in enumerate(first_launch.args) if isinstance(a, torch.Tensor)
    )
    layouts = [
        _layout(cast("torch.Tensor", first_launch.args[p]), symbol) for p in positions
    ]
    for launch in symbolic.values():
        others = tuple(
            i for i, a in enumerate(launch.args) if isinstance(a, torch.Tensor)
        )
        if (
            len(launch.args) != len(first_launch.args)
            or others != positions
            or [
                _layout(cast("torch.Tensor", launch.args[p]), symbol) for p in positions
            ]
            != layouts
        ):
            raise NotImplementedError(
                "The dynamic C export needs every config's launch to take the "
                "same tensors"
            )
        for p in positions:
            offset = cast("torch.Tensor", launch.args[p]).storage_offset()
            if _expr(offset).free_symbols:
                raise NotImplementedError(
                    f"The dynamic C export cannot export a launch whose argument "
                    f"{p} lies at an offset of {offset}, a function of M"
                )
        for value in (
            *launch.grid,
            *(launch.args[i] for i in range(len(launch.args)) if i not in positions),
        ):
            if not isinstance(value, (int, torch.SymInt)) or isinstance(value, bool):
                raise NotImplementedError(
                    "The dynamic C export takes launches whose scalar arguments "
                    f"are integers, functions of M; got {value!r}"
                )
            if not _expr(value).free_symbols <= {symbol}:
                raise NotImplementedError(
                    f"The dynamic C export found a launch value {value} of other "
                    "sizes than M"
                )
    m_position = next(
        (
            (k, d)
            for k, (shape, _, _) in enumerate(layouts)
            for d, size in enumerate(shape)
            if size is None
        ),
        None,
    )
    if m_position is None:
        raise NotImplementedError(
            "The dynamic C export needs M to be a dimension of a launch tensor; "
            "no launch tensor holds it (host code that fixed M at the example's "
            "size, as allocating like an argument whose strides are not dense "
            "over M does, leaves every launch static)"
        )
    # The tensors whose layout varies with M: their sizes or strides hold it.
    holding_m = frozenset(
        positions[k]
        for k, (shape, stride, _) in enumerate(layouts)
        if None in shape or any(st.free_symbols for st in stride)
    )

    # The largest M the launches serve: the program's, within what the index
    # type addresses and the grid takes.
    index_limit = (
        torch.iinfo(bound.env.index_dtype).max
        if bound.env.index_dtype != torch.int64
        else None
    )

    def fits(start: int, top: int, launch: CuteLaunch) -> bool:
        return _launch_fits(
            tuple(_expr(g) for g in launch.grid),
            tuple(
                _expr(launch.args[i])
                for i in range(len(launch.args))
                if i not in positions
            ),
            layouts,
            symbol,
            start,
            top,
            index_limit,
        )

    # Each range serves its M from the program's smallest on, up to the
    # largest M for which its config's launch fits over every M of the range
    # up to it; the ranges stop where one falls short of its end.
    program_top = high if high is not None else 2**62
    served_spans: list[tuple[int, int, Config]] = []
    for first, last, config in ranges:
        start = max(first, low)
        end = program_top if last is None else min(last, program_top)
        if start > end:
            continue
        launch = symbolic[repr(config)]
        top = _largest_served(
            start, end, lambda t, start=start, launch=launch: fits(start, t, launch)
        )
        if top is None:
            if not served_spans:
                raise NotImplementedError(
                    f"The dynamic C export cannot launch the kernel at M = "
                    f"{start}: a tensor lies past its index type's reach, the "
                    "grid past CUDA's, an integer argument past int64, or a "
                    "launch value divides by zero"
                )
            break
        served_spans.append((start, top, config))
        if top < end:
            break
    served = (served_spans[0][0], served_spans[-1][1])

    def stride_of_m(
        source: TensorPropertySource, m_symbol: sympy.Symbol
    ) -> sympy.Expr | None:
        # An argument's stride in the program's fake tensors, as an
        # expression of ``m_symbol`` for M; None where it does not vary.
        if getattr(source.base, "local_name", None) not in fake_by_name:
            return None
        value = _source_value(source, fake_by_name)
        if not isinstance(value, torch.SymInt):
            return None
        expr = _expr(value)
        return expr.xreplace({symbol: m_symbol}) if expr.free_symbols else None

    _check_binding_facts(bound, m_dims, served, hint, stride_of_m)
    # The guards and the deferred runtime asserts (a torch._check, or a branch
    # decided while exporting): a comparison of M is decided from any of them,
    # so each must be true over the served range.  Read directly: the cached
    # ShapeEnv.get_axioms() misses a guard added after an earlier call.
    axioms = [guard.expr for guard in shape_env.guards]
    axioms.extend(
        runtime_assert.expr
        for runtime_asserts in shape_env.deferred_runtime_asserts.values()
        for runtime_assert in runtime_asserts
    )
    for axiom in axioms:
        if symbol in axiom.free_symbols and not (
            _same_over(axiom, symbol, served, hint)
            and bool(axiom.xreplace({symbol: sympy.Integer(hint)}))
        ):
            raise NotImplementedError(
                f"The dynamic C export needs the host code to compute the "
                f"launch for every M it serves, {served[0]} to {served[1]}; its "
                f"shape environment decides {axiom} at the example's M"
            )

    # Each config's launch on real tensors at an M of its first range, checked
    # against the expressions and compiled.
    served_ranges: list[CuteKernelRange] = []
    launch_of: dict[str, int] = {}
    exported: list[CuteKernelLaunch] = []
    # the positions every launch leaves out of its pairs (each config's host
    # code may take another argument at a position)
    assumed_tensors: set[int] | None = None
    for first, top, config in served_spans:
        key = repr(config)
        if key not in launch_of:
            m = max(first, min(hint, top))
            real_args = examples_at(m)
            (real,) = _record_launches(entrypoints[key], real_args)
            real = _assume_disjoint(
                _with_apart(real, bound, apart, real_args), real_args, assumed
            )
            assumed_tensors = (
                set(real.assumed_disjoint)
                if assumed_tensors is None
                else assumed_tensors & set(real.assumed_disjoint)
            )
            _check_no_offsets(real, real_args)
            launch = symbolic[key]
            grid = tuple(_expr(g) for g in launch.grid)
            scalars = tuple(
                (i, _expr(launch.args[i]))
                for i in range(len(launch.args))
                if i not in positions
            )
            if tuple(real.grid) != tuple(_evaluate(g, symbol, m) for g in grid) or any(
                real.args[i] != _evaluate(e, symbol, m) for i, e in scalars
            ):
                raise NotImplementedError(
                    "The dynamic C export found a launch value that is not the "
                    "function of M its symbolic launch computes"
                )
            export = _export_c(
                real,
                directory,
                f"{prefix}_r{len(exported)}",
                runtime_layouts=holding_m,
            )
            varying = {i for i, e in scalars if e.free_symbols}
            if any(s.constant and s.index in varying for s in export.scalars):
                raise NotImplementedError(
                    "The dynamic C export cannot compile in a kernel argument "
                    "that is a function of M (a cutlass.Constexpr of the kernel)"
                )
            launch_of[key] = len(exported)
            exported.append(
                dataclasses.replace(
                    export,
                    grid=cast(
                        "tuple[str, str, str]",
                        tuple(c_expression(g, symbol) for g in grid),
                    ),
                    integer_arguments=tuple(
                        (i, c_expression(e, symbol)) for i, e in scalars
                    ),
                    _grid=cast("tuple[sympy.Expr, sympy.Expr, sympy.Expr]", grid),
                    _integer_arguments=scalars,
                    _symbol=symbol,
                )
            )
        served_ranges.append(CuteKernelRange(first, top, launch_of[key]))
    tensors = tuple(
        CuteKernelTensor(
            index=p,
            dtype=dtype,
            shape=shape,
            stride=tuple(int(st) if st.is_Integer else None for st in stride),
            assumed_disjoint=p in (assumed_tensors or ()),
            _stride=stride if any(st.free_symbols for st in stride) else None,
            _symbol=symbol,
            _stride_c=tuple(c_expression(st, symbol) for st in stride)
            if any(st.free_symbols for st in stride)
            else None,
        )
        for p, (shape, stride, dtype) in zip(positions, layouts, strict=True)
    )
    return CuteKernelExport(
        prefix=prefix,
        tensors=tensors,
        scalars=(),
        m=m_position,
        bounds=(served_ranges[0].first, served_ranges[-1].last),
        ranges=tuple(served_ranges),
        launches=tuple(exported),
        num_args=len(first_launch.args),
        assume_disjoint=assumed,
    )


def _finite(bound: object) -> int | None:
    """A sympy bound as an int; None for an unbounded one."""
    if bound in (int_oo, -int_oo, sympy.oo, -sympy.oo):
        return None
    return int(cast("Any", bound))


def _check_no_offsets(launch: CuteLaunch, args: Sequence[object]) -> None:
    """Refuse a launch tensor at an offset into an argument or into an
    allocation of the host code: the offset may be a function of M, and with
    it the pointer's alignment, and the export gives a program no expression
    of it."""
    bases: dict[StorageWeakRef, set[int]] = {}
    for arg in args:
        if isinstance(arg, torch.Tensor):
            bases.setdefault(StorageWeakRef(arg.untyped_storage()), set()).add(
                arg.data_ptr()
            )
    for index, tensor in enumerate(launch.args):
        if not isinstance(tensor, torch.Tensor):
            continue
        storage = tensor.untyped_storage()
        allowed = bases.get(StorageWeakRef(storage), {storage.data_ptr()})
        if tensor.data_ptr() not in allowed:
            raise NotImplementedError(
                f"The dynamic C export cannot export a launch whose argument "
                f"{index} lies at an offset into an argument or an allocation"
            )
