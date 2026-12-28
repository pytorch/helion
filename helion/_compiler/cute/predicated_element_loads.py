"""Masked element loads as single predicated loads that leave their select's
fill (``cute_predicated_element_loads``).

Role: general-purpose kernel-definition pass, placed after ``guard_lanes``.

The load lowering emits one element under a mask as ``NAME = (PTR).load()
if M else T(0)``: a load inside a conditional expression, which NVVM
compiles to a branch around the load.  A window over a padded image masks
each of its taps and then selects the padding value, ``torch.where(m,
hl.load(x, [...], extra_mask=m), -inf)``, so every tap is a branch, a load,
a widening and a select; ptxas merges some of the branches into predicated
loads and leaves the others, which splits a thread's loads over several
basic blocks (the loads of a block issue together, the blocks one after the
other) and keeps the selects between the loads and the arithmetic, where
ptxas would otherwise narrow a maximum of widened bf16 values to its
half-precision form.

``predicate_element_loads`` rewrites such a statement to
``_cute_element_fill_load_if(PTR, M, T, fill)``
(``element_policy_loads.element_fill_load_if``): ``mov fill; @p ld.global``,
the form Triton's ``tl.load(ptr, mask, other=...)`` lowers to.  The element
is not read where ``M`` is false, as before, and the statement stays where
it was.  ``fill`` is zero, the masked-off value of the conditional, unless
the load's value has one reader, a select under the same mask whose other
operand is a constant: ``W = casts(NAME) if M else C``, directly or through
single-use casts.  The load then leaves the bits of ``C`` and the select
becomes ``W = casts(NAME)``.

What the pass proves, statement by statement; a load it cannot prove keeps
its conditional, and a select it cannot prove keeps its place behind a
zero-filled predicated load:

* The load is the whole right-hand side of ``NAME = ...``, a plain
  ``(PTR).load()`` whose masked-off value is ``T(0)`` of a 2-, 4- or 8-byte
  float or signed integer type, and ``PTR`` is ``X.iterator`` plus offsets
  for a global tensor parameter ``X`` of dtype ``T`` that the body never
  rebinds, so the helper reads the bytes of one element (the lowering
  writes ``T(0)`` in the tensor's dtype; the pass checks it against the
  parameter's).  The predicated form evaluates the address where the mask
  is false too, so the address is plain arithmetic
  (``scalar_policy_loads._is_plain_address``).  A test the DSL decides
  while tracing (an expression over literals, constexpr parameters or constexpr loop
  indices, including values derived from them, or a ``cutlass.const_expr``) is no mask: such a statement is a plain load, or
  none, in the traced kernel and stays as it is.
* For the fill: ``NAME`` and every cast of it on the way are bound once in
  the kernel and read once, by the next link, all of them statements of the
  load's own statement list, so nothing else sees the masked-off value.  The
  select's test is the load's mask, expression for expression, built from
  names, constants, comparisons and integer arithmetic only, and no
  statement between the two binds a name it reads: both evaluate it to the
  same value.  Every cast on the way represents each value of its operand's
  type exactly (bf16 or fp16 to fp32 or fp64, fp32 to fp64, a signed
  integer to a wider one), and the select's constant, as the select's own
  casts round it, is a value of the element type: the element type's bits
  of it, cast the way the loaded element is cast, are the constant, zero
  signs and infinities included.  The constant is a bare literal (a float
  one only beside a float value) or a cast to the type of the select's
  value operand, so the select's result has that operand's type with and
  without the select.  A NaN constant keeps the select, and so does one
  that a cast to bf16 or fp16 could round to two values: the DSL rounds a
  Python float to the type once, a conversion of an fp32 value (and eager
  PyTorch) rounds the nearest fp32, and the two differ for a constant
  within an fp32 rounding of a tie of the half type (``_rounded``).

The pass changes no value.  It runs after ``guard_lanes``, which leaves a
tap's mask without the terms its store's guard implies: a load that still
carries tile masks or bounds beside the select's test keeps the select.  It
runs before ``hint_element_loads`` and passes on the cache policy that pass
would give the tensor's element loads (``element_load_hints``), so a hinted
masked element that takes a fill keeps its hint in the same instruction.
A hinted one whose fill stays zero is left as it is: ``hint_element_loads``
makes it the same predicated load with that policy
(``_cute_element_policy_load_if``) with or without this knob.  The two
configs are one source only where the knob drops no bound from that load's
mask either: where the ``extra_mask`` states the gather's bound and neither
``cute_guarded_lanes`` nor ``cute_vloop_sink`` has left the ``index < size``
term out already (``gathered_bounds.proven_gather_positions``), the lowering
leaves it out under the knob (``gathered_bounds.mask_bounded_gather_positions``),
so the knob's source is a second one and a search times both.
"""

from __future__ import annotations

import ast
from collections import Counter
from fractions import Fraction
from itertools import starmap
import math
import operator
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

import sympy
import torch
from torch._subclasses.fake_tensor import unset_fake_temporarily

from ...language import _tracing_ops
from ...language import tile_ops
from ...language.memory_ops import load
from ..ast_read_writes import binding_names
from ..ast_read_writes import binding_targets
from ..indexing_strategy import subscript_index_chain
from ..utils import dim_subscripts
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import same_expr
from ._ast_pass_utils import statement_lists
from .analysis.match_common import node_tensor
from .dtypes import CUTLASS_INTEGER_TYPE_NAMES
from .emitters.lane_packets import _CUTE_VECTOR_UNROLL_DTYPES
from .flat_gather_lane import match_flat_gather_lane
from .gathered_bounds import _is_broadcast_view
from .scalar_policy_loads import _is_zero_of
from .scalar_policy_loads import _MaskedAddressFacts
from .scalar_policy_loads import _pointer_tensor
from .scalar_policy_loads import integer_tensor_names

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR

PREDICATED_ELEMENT_LOAD = "_cute_element_fill_load_if"


def has_masked_gather_sites(env: CompileEnvironment, device_ir: DeviceIR) -> bool:
    """Whether the kernel has an ``hl.load`` under an ``extra_mask`` that
    gathers single elements along its tensor's last dim at every config: its
    last subscript is a tensor that is neither a tile's index shifted by a
    constant (``indexing_strategy.subscript_index_scale``) nor, for a dtype
    a vector lane loads in packets, a row offset plus a tile's index
    (``flat_gather_lane.match_flat_gather_lane``).  That leaves a scaled
    coordinate, ``2 * tile.index - 1``, and a value that is no function of
    one tile with unit coefficient, such as an index loaded from a tensor:
    such a load takes no packets, so its lanes are single elements under
    that mask, the loads ``predicate_element_loads`` rewrites.  Structure
    only, so ``cute_predicated_element_loads`` is offered at every shape of
    such a kernel: a multiplier written into the kernel makes a scaled
    coordinate whatever its value, 1 included
    (``indexing_strategy.subscript_index_chain``).
    Only a row offset and a tile index of the subscript's rank take the
    offer away (``broadcast_terms=False``): a 1-D tile index
    added to a row of higher rank (helion.inductor's flat subscripts) keeps
    it, and with it the search space such kernels had, although
    ``cute_vloop_sink`` loads that gather in packets as well; the offer
    costs the search configs to time there, never a value.  A masked load
    along a tile or a shifted tile (``tile.index - 24``: a padded packet) is
    left to ``cute_guarded_lanes``, and one that is contiguous along a tile
    of a flattened gather (an unfold, ``x_flat[tile_n.index[:, None] + C *
    tile_k.index[None, :]]``) to the vector loop that loads it in predicated
    packets (``cute_vloop_sink``): the single-element form only reaches the
    configs of such a kernel that take no packets, which lose to the ones
    that do (ConvBert's unfold, better-benchmark's pointwise_732ce9dc68ae:
    19.6 us at its packet tiles against 23.1 us for the best of the configs
    with predicated elements)."""
    for info in device_ir.graphs:
        for node in info.graph.find_nodes(op="call_function", target=load):
            if len(node.args) <= 2 or node.args[2] is None:
                continue
            index = node.args[1]
            if not isinstance(index, (list, tuple)) or not index:
                continue
            # The subscript of the tensor's last dim: a new axis behind it
            # (``hl.load(x, [tile, col, None], ...)``) indexes none
            # (``dim_subscripts``).  A stack tensor's load has no traced
            # tensor to count dims on and is read by its last entry.
            tensor = node_tensor(node.args[0])
            indexed = [] if tensor is None else dim_subscripts(tensor.ndim, index)
            last = indexed[-1][1] if indexed else index[-1]
            if not (
                isinstance(last, torch.fx.Node)
                and isinstance(last.meta.get("val"), torch.Tensor)
            ):
                continue
            # A written multiplier is a scale whatever its value: static
            # shapes trace a host value such as ``x.size(0) // 128`` as one.
            tile, scale, multiplied = subscript_index_chain(env, last)
            if tile is not None and scale == 1 and not multiplied:
                continue
            if (
                tensor is not None
                and tensor.dtype in _CUTE_VECTOR_UNROLL_DTYPES
                and match_flat_gather_lane(last, env, broadcast_terms=False) is not None
            ):
                continue
            return True
    return False


# Index arithmetic ``_IndexForms`` follows through: shape-only views, and
# integer adds, subtractions, products, remainders and floor divisions.
_INDEX_VIEWS = (
    _tracing_ops._new_var,
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.expand.default,
    torch.ops.prims.convert_element_type.default,
)
_INDEX_ADDS = (operator.add, torch.ops.aten.add.Tensor, torch.ops.aten.add.Scalar)
_INDEX_SUBS = (operator.sub, torch.ops.aten.sub.Tensor, torch.ops.aten.sub.Scalar)
_INDEX_MULS = (operator.mul, torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar)
_INDEX_MODS = (
    operator.mod,
    torch.ops.aten.remainder.Scalar,
    torch.ops.aten.remainder.Tensor,
)


class _IndexForms:
    """The subscripts of a device graph's loads as sympy expressions over
    tile indices, ``hl.arange`` ranges and one symbol for each other value
    (a loaded index, a computed coordinate), compared by their structure
    rather than by the values of their integers, as static shapes compute
    host values into integers (``r + (x.size(1) - 128)`` adds 0 at 128
    columns and 8 at 136):

    - an integer that an index add or subtract applies, or that is a
      subscript as a whole, is an offset of its own (``offsets``), apart
      from every other one, equal or not;
    - every other integer (a multiplier, a divisor, a range's start, step
      or length) is one symbol, ``generic``, so it matches the integer in
      the same place of another subscript whatever their values, and a
      multiplier of 1 still differs from none.

    So two subscripts are a constant apart when they differ by offsets,
    with ``generic`` at most as their factor, the same at every shape:
    helion.inductor's taps rebuild one base and add different integers.  Two
    tile indices of one block are one symbol, and ranges of one shape are
    one, up to their integers.  A view that only adds unit dims (``v[:,
    None]``, an unsqueeze) is its operand.  This offers the knob where
    integers in other places differ (``x[2 * r]`` beside ``x[3 * r + 1]``)
    and where a subscript that adds an integer of its own is read twice;
    the price of comparing integers by place is two declines: taps that
    differ only in a range's start (``hl.arange(1, 50)`` beside
    ``hl.arange(0, 49)``), and taps that a multiplier of 1 sets apart from
    no multiplier (``x[1 * r + 1]`` beside ``x[r]``)."""

    def __init__(self, env: CompileEnvironment) -> None:
        self.env = env
        self.forms: dict[torch.fx.Node, sympy.Expr] = {}
        self.leaves: dict[object, sympy.Symbol] = {}
        self.offsets: set[sympy.Symbol] = set()
        self.generic = sympy.Symbol("_n", integer=True)

    def _offset(self, value: sympy.Expr) -> sympy.Expr:
        """``value`` as an offset of its own where it is an integer, else
        itself."""
        if not value.is_Integer:
            return value
        symbol = sympy.Symbol(f"_k{len(self.offsets)}", integer=True)
        self.offsets.add(symbol)
        return symbol

    def _general(self, value: sympy.Expr) -> sympy.Expr:
        """``value`` as ``generic`` where it is an integer, else itself."""
        return self.generic if value.is_Integer else value

    def subscript(self, value: object) -> sympy.Expr:
        """A subscript as an expression (``of``), where an integer as a whole
        (``x[t, 0]``) is an offset of its own, as an added one is: static
        shapes may compute it from sizes (``x[t, x.size(1) - 1]`` beside
        ``x[t, 0]``)."""
        return self._offset(self.of(value))

    def apart(self, mine: sympy.Expr, theirs: sympy.Expr) -> bool | None:
        """Whether two subscripts are a constant apart (True), the same
        (False), or neither (None): their difference, expanded, is 0, or
        holds offsets and nothing but offsets and ``generic`` (``2 * (r +
        1)`` beside ``2 * r``)."""
        # pyrefly: ignore[unsupported-operation]
        gap = sympy.expand(mine - theirs)
        if gap == 0:
            return False
        symbols = gap.free_symbols
        if symbols <= self.offsets | {self.generic} and (
            symbols & self.offsets or not symbols
        ):
            return True
        return None

    def _leaf(self, key: object) -> sympy.Symbol:
        if key not in self.leaves:
            self.leaves[key] = sympy.Symbol(f"_v{len(self.leaves)}", integer=True)
        return self.leaves[key]

    def _constant(self, value: object) -> sympy.Integer | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return sympy.Integer(value)
        if isinstance(value, torch.SymInt):
            resolved = self.env.specialize_expr(cast("sympy.Expr", value._sympy_()))
            if isinstance(resolved, sympy.Integer):
                return resolved
        return None

    def of(self, value: object) -> sympy.Expr:
        """``value`` (a subscript, or an operand of one) as an expression."""
        constant = self._constant(value)
        if constant is not None:
            return constant
        if not isinstance(value, torch.fx.Node):
            return self._leaf(("value", repr(value)))
        if value not in self.forms:
            self.forms[value] = self._form(value)
        return self.forms[value]

    def _form(self, node: torch.fx.Node) -> sympy.Expr:
        constant = self._constant(node.meta.get("val"))
        if constant is not None:
            return constant
        target, args = node.target, node.args
        if node.op != "call_function" or not args:
            return self._leaf(node)
        if target in _INDEX_VIEWS or _is_broadcast_view(node):
            return self.of(args[0])
        if target is tile_ops.tile_index:
            size = args[0]
            symbol = size.meta.get("val") if isinstance(size, torch.fx.Node) else size
            return self._leaf(("tile", str(symbol)))
        if target is _tracing_ops._get_symnode:
            # A tile used as a subscript (``x[tile]``) is its index.
            return self._leaf(("tile", str(node.meta.get("val"))))
        if target is torch.ops.prims.iota.default:
            start = self.of(node.kwargs.get("start", 0))
            step = self.of(node.kwargs.get("step", 1))
            if not (start.is_Integer and step.is_Integer):
                return self._leaf(node)
            # A range is named by its rank and its sizes that are no integers
            # (a block's size symbol): its integers are ``generic``.
            value = node.meta.get("val")
            shape = tuple(value.shape) if isinstance(value, torch.Tensor) else ()
            span = self._leaf(
                ("arange", tuple(None if isinstance(d, int) else str(d) for d in shape))
            )
            # pyrefly: ignore[unsupported-operation]
            return self._general(start) + self._general(step) * span
        if len(args) == 2:
            left, right = self.of(args[0]), self.of(args[1])
            # (The sympy stubs type no arithmetic on ``Expr``.)
            if target in _INDEX_ADDS:
                # pyrefly: ignore[unsupported-operation]
                return self._offset(left) + self._offset(right)
            if target in _INDEX_SUBS:
                # pyrefly: ignore[unsupported-operation]
                return self._offset(left) - self._offset(right)
            if target in _INDEX_MULS and (left.is_Integer or right.is_Integer):
                # pyrefly: ignore[unsupported-operation]
                return self._general(left) * self._general(right)
            if right.is_Integer:
                if target in _INDEX_MODS:
                    return cast("sympy.Expr", sympy.Mod(left, self.generic))
                floor = target is operator.floordiv or (
                    target is torch.ops.aten.div.Tensor_mode
                    and node.kwargs.get("rounding_mode") == "floor"
                )
                if floor:
                    # pyrefly: ignore[unsupported-operation]
                    return cast("sympy.Expr", sympy.floor(left / self.generic))
        return self._leaf(node)


def has_window_taps(env: CompileEnvironment, device_ir: DeviceIR) -> bool:
    """Whether the kernel loads one tensor at two subscripts that differ by a
    constant: the taps of a window (an average or a max pool's 2 x 2 taps
    ``x[2 * h + i, 2 * w + j]``, or helion.inductor's flat
    ``in0[2 * (r % 7) + 28 * (r // 7) + 196 * c + k]`` for k in 0, 1, 14,
    15).  A run of such taps is a thread's several masked element loads of
    one tensor wherever their tile pads, which the predicated form issues
    together (``cute_predicated_element_loads`` is offered for it at every
    shape of the kernel: structure only, ``_IndexForms``).  A load at the
    same subscript again (a second pass over a row) is no tap, unless each
    subscript adds an integer of its own or is one as a whole: those count
    as apart even where they repeat."""
    for info in device_ir.graphs:
        forms = _IndexForms(env)
        seen: dict[torch.fx.Node, list[tuple[sympy.Expr, ...]]] = {}
        loads = info.graph.find_nodes(op="call_function", target=load)
        # A lone load cannot form a window. Its subscript may still be
        # expensive for SymPy to normalize (e.g. nested symbolic remainders).
        counts = Counter(
            node.args[0] for node in loads if isinstance(node.args[0], torch.fx.Node)
        )
        for node in loads:
            tensor, index = node.args[0], node.args[1]
            if (
                not isinstance(tensor, torch.fx.Node)
                or counts[tensor] < 2
                or not isinstance(index, (list, tuple))
            ):
                continue
            form = tuple(forms.subscript(subscript) for subscript in index)
            for other in seen.setdefault(tensor, []):
                if len(other) != len(form):
                    continue
                gaps = list(starmap(forms.apart, zip(form, other, strict=True)))
                if None not in gaps and any(gaps):
                    return True
            seen[tensor].append(form)
    return False


# The element types ``element_fill_load_if`` loads that a constant can be
# rounded to at codegen time, and the integer carrier of each one's bits.
_ELEMENT_DTYPES: dict[str, tuple[torch.dtype, torch.dtype]] = {
    "cutlass.BFloat16": (torch.bfloat16, torch.int16),
    "cutlass.Float16": (torch.float16, torch.int16),
    "cutlass.Float32": (torch.float32, torch.int32),
    "cutlass.Float64": (torch.float64, torch.int64),
    "cutlass.Int16": (torch.int16, torch.int16),
    "cutlass.Int32": (torch.int32, torch.int32),
    "cutlass.Int64": (torch.int64, torch.int64),
}
# Float type -> (significand bits, exponent bits): a cast is exact when its
# target has at least as many of both.
_FLOAT_FORMATS: dict[torch.dtype, tuple[int, int]] = {
    torch.bfloat16: (8, 8),
    torch.float16: (11, 5),
    torch.float32: (24, 8),
    torch.float64: (53, 11),
}


def _cast_is_exact(source: torch.dtype, target: torch.dtype) -> bool:
    """Whether ``target`` represents every value of ``source`` (so a cast
    between them changes no value): a float to one with at least its
    significand and exponent bits, a signed integer to one at least as
    wide."""
    if source in _FLOAT_FORMATS and target in _FLOAT_FORMATS:
        return all(
            ours <= theirs
            for ours, theirs in zip(
                _FLOAT_FORMATS[source], _FLOAT_FORMATS[target], strict=True
            )
        )
    if source.is_floating_point or target.is_floating_point:
        return False
    return target.itemsize >= source.itemsize


def _nearest(value: float, dtype: torch.dtype) -> float:
    """``value`` rounded once to the float type ``dtype``, to nearest even,
    in exact arithmetic: an infinity past the type's range, a zero of
    ``value``'s sign below its smallest subnormal."""
    if value == 0.0 or not math.isfinite(value):
        return value
    significand, exponent_bits = _FLOAT_FORMATS[dtype]
    # The type's largest exponent plus one, and its smallest normal one.
    past = 1 << (exponent_bits - 1)
    smallest = 2 - past
    # ``abs(value)`` is in ``[2**(exponent - 1), 2**exponent)``: the unit of
    # its last place in the type, or the subnormals' below the normal range.
    exponent = math.frexp(value)[1]
    unit = max(exponent - significand, smallest - (significand - 1))
    # ``round`` of a fraction is to nearest, ties to even.
    steps = round(Fraction(value) / Fraction(2) ** unit)
    if steps == 0:
        return math.copysign(0.0, value)
    if abs(steps) * Fraction(2) ** unit >= Fraction(2) ** past:
        return math.copysign(math.inf, value)
    return float(steps * Fraction(2) ** unit)


def _rounded(value: float, dtype: torch.dtype) -> float | None:
    """``value`` as a cast to ``dtype`` holds it; None where that is not one
    known value: an integer type that does not hold it, and a half-precision
    type for which rounding ``value`` once and rounding it through fp32
    differ.  The DSL rounds a Python float once (``cutlass.BFloat16(1 +
    2**-8 + 2**-40)`` is ``1 + 2**-7``); a conversion of an fp32 value, and
    eager PyTorch's of a Python float, round the fp32 nearest it (``1.0``
    there, the tie going to even).  A constant on which the two agree is the
    same value whichever the cast does."""
    if not dtype.is_floating_point:
        info = torch.iinfo(dtype)
        if (
            not math.isfinite(value)
            or value != int(value)
            or not info.min <= value <= info.max
        ):
            return None
        return value
    once = _nearest(value, dtype)
    if _FLOAT_FORMATS[dtype][0] < _FLOAT_FORMATS[torch.float32][0] and once != _nearest(
        _nearest(value, torch.float32), dtype
    ):
        return None
    return once


def _bits(value: float, dtype: torch.dtype, carrier: torch.dtype) -> int:
    """The bits of ``value`` as ``dtype`` holds it, as an unsigned integer."""
    if not dtype.is_floating_point:
        value = int(value)
    with unset_fake_temporarily():
        signed = int(
            torch.tensor(value, dtype=dtype, device="cpu").view(carrier).item()
        )
    return signed & ((1 << (8 * dtype.itemsize)) - 1)


def _is_pure_test(node: ast.expr) -> bool:
    """Whether ``node`` is built from names, constants, comparisons, Boolean
    and integer arithmetic and integer casts only, so two evaluations
    between which none of its names is bound agree: no call that could read
    memory, no subscript, no attribute."""
    if isinstance(node, (ast.Name, ast.Constant)):
        return True
    if isinstance(node, ast.BoolOp):
        return all(_is_pure_test(value) for value in node.values)
    if isinstance(node, ast.UnaryOp):
        return _is_pure_test(node.operand)
    if isinstance(node, ast.BinOp):
        return _is_pure_test(node.left) and _is_pure_test(node.right)
    if isinstance(node, ast.Compare):
        return _is_pure_test(node.left) and all(
            _is_pure_test(comparator) for comparator in node.comparators
        )
    if isinstance(node, ast.Call):
        return (
            call_path_str(node.func) in CUTLASS_INTEGER_TYPE_NAMES
            and not node.keywords
            and all(_is_pure_test(argument) for argument in node.args)
        )
    return False


class _MaskedLoad(NamedTuple):
    """``NAME = (PTR).load() if M else T(0)``."""

    name: str
    pointer: ast.expr
    mask: ast.expr
    dtype: str


class _Casts(NamedTuple):
    """``T_n(...T_1(NAME))``: the name and the types from the inside out."""

    name: str
    dtypes: tuple[torch.dtype, ...]


def _casts(node: ast.expr) -> _Casts | None:
    """``node`` as casts of one name to element types (none: the name)."""
    dtypes: list[torch.dtype] = []
    while isinstance(node, ast.Call):
        entry = _ELEMENT_DTYPES.get(call_path_str(node.func) or "")
        if entry is None or len(node.args) != 1 or node.keywords:
            return None
        dtypes.append(entry[0])
        node = node.args[0]
    if not isinstance(node, ast.Name):
        return None
    return _Casts(node.id, tuple(reversed(dtypes)))


class _Constant(NamedTuple):
    """A constant operand: its value, and the element type a cast gives it
    or the Python type (``int`` / ``float``) of a bare literal."""

    value: float
    kind: torch.dtype | type


def _read_counts(root: ast.AST) -> Counter[str]:
    """Count reads by occurrence, including shared generated Name nodes."""
    read: Counter[str] = Counter()
    for node in ast.walk(root):
        if isinstance(node, ast.Name):
            read[node.id] += 1
        for target in binding_targets(node):
            if isinstance(target, ast.Name):
                read[target.id] -= 1
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            read[node.target.id] += 1
    return +read


# Statements that hold no statement list: what one reads and binds changes
# only when the statement itself is rewritten.
_SIMPLE_STATEMENTS = (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Expr)


class _Kernel:
    """What the proofs read of the whole kernel: how often each name is
    bound and read, and the constants bound to names."""

    def __init__(self, definition: ast.FunctionDef, facts: _MaskedAddressFacts) -> None:
        self.parameters = {argument.arg for argument in definition.args.args}
        counts, self.values, _, self.rebound_by_closure = facts._bindings
        self.bound = counts.copy()
        self.bound.update(self.rebound_by_closure)
        # A nested function may keep a captured outer assignment live.
        self.read = _read_counts(ast.Module(body=definition.body, type_ignores=[]))
        # The reads and bindings of each simple statement ``_folded_fill``
        # has scanned, by id (each entry holds its statement, so the id stays
        # its own): every load scans the statements after it, which in a
        # kernel of hundreds of masked loads cost two walks of each statement
        # per load.  The pass rewrites only the load and select statements it
        # folds, and drops their entries (``rewritten``).
        self._scanned_reads: dict[int, tuple[ast.stmt, Counter[str]]] = {}
        self._scanned_bindings: dict[int, tuple[ast.stmt, set[str]]] = {}

    def statement_reads(self, stmt: ast.stmt) -> Counter[str]:
        """``_read_counts(stmt)``."""
        if not isinstance(stmt, _SIMPLE_STATEMENTS):
            return _read_counts(stmt)
        entry = self._scanned_reads.get(id(stmt))
        if entry is None:
            entry = self._scanned_reads[id(stmt)] = (stmt, _read_counts(stmt))
        return entry[1]

    def statement_bindings(self, stmt: ast.stmt) -> set[str]:
        """``binding_names(stmt)``."""
        if not isinstance(stmt, _SIMPLE_STATEMENTS):
            return binding_names(stmt)
        entry = self._scanned_bindings.get(id(stmt))
        if entry is None:
            entry = self._scanned_bindings[id(stmt)] = (stmt, binding_names(stmt))
        return entry[1]

    def rewritten(self, stmt: ast.stmt) -> None:
        """Forget what ``stmt`` read and bound before the pass changed it."""
        self._scanned_reads.pop(id(stmt), None)
        self._scanned_bindings.pop(id(stmt), None)

    def single_use(self, name: str) -> bool:
        """Bound once in the kernel's body and read once.  (For the target
        of an assignment whose one reader follows it in its statement list,
        which is what ``_folded_fill`` asks about: that reader then sees
        this assignment's value and nothing else does.)"""
        return self.bound[name] == 1 and self.read[name] == 1

    def constant(self, node: ast.expr, depth: int = 0) -> _Constant | None:
        """The number ``node`` evaluates to wherever it is evaluated, and
        its type: a literal, its negation, ``float('inf')`` /
        ``float('-inf')`` (a Python ``int`` or ``float``), a cast of one to
        an element type (rounded as the cast rounds; that type), or a name
        bound once to one.  None for anything else, a cast whose rounding
        is not one known value (``_rounded``) among them.  A NaN literal is
        returned as it is: it equals no value, so no fill is taken from it
        (``_folded_fill``)."""
        if depth > 8:
            return None
        if isinstance(node, ast.Constant):
            literal = node.value
            if isinstance(literal, bool) or not isinstance(literal, (int, float)):
                return None
            return _Constant(literal, type(literal))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            found = self.constant(node.operand, depth + 1)
            return None if found is None else _Constant(-found.value, found.kind)
        if isinstance(node, ast.Name):
            if self.bound[node.id] != 1 or node.id in self.parameters:
                return None
            value_node = self.values.get(node.id)
            if value_node is None:
                return None
            return self.constant(value_node, depth + 1)
        if not isinstance(node, ast.Call) or len(node.args) != 1 or node.keywords:
            return None
        path = call_path_str(node.func)
        argument = node.args[0]
        if path == "float":
            if isinstance(argument, ast.Constant) and argument.value in ("inf", "-inf"):
                return _Constant(float(argument.value), float)
            return None
        entry = _ELEMENT_DTYPES.get(path or "")
        if entry is None:
            return None
        found = self.constant(argument, depth + 1)
        if found is None:
            return None
        value = _rounded(found.value, entry[0])
        return None if value is None else _Constant(value, entry[0])


def _masked_load(
    stmt: ast.stmt,
    kernel: _Kernel,
    tensors: Mapping[str, torch.dtype],
    facts: _MaskedAddressFacts,
) -> _MaskedLoad | None:
    """``stmt`` as a masked element load the predicated form may replace
    (module docstring, first item)."""
    if not (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and isinstance(stmt.value, ast.IfExp)
    ):
        return None
    load = stmt.value.body
    if not (
        isinstance(load, ast.Call)
        and isinstance(load.func, ast.Attribute)
        and load.func.attr == "load"
        and not load.args
        and not load.keywords
    ):
        return None
    pointer = load.func.value
    tensor = _pointer_tensor(pointer)
    if tensor is None or kernel.bound[tensor]:
        return None
    orelse = stmt.value.orelse
    if not isinstance(orelse, ast.Call) or facts.trace_time(stmt.value.test):
        return None
    dtype = call_path_str(orelse.func)
    if (
        dtype not in _ELEMENT_DTYPES
        or not facts.may_expose(pointer)
        or not _is_zero_of(orelse, dtype)
        # The helper reads as many bytes as ``T`` has: the tensor's own.
        # ``tensors`` names the global tensor parameters and nothing else.
        or tensors.get(tensor) != _ELEMENT_DTYPES[dtype][0]
    ):
        return None
    return _MaskedLoad(stmt.targets[0].id, pointer, stmt.value.test, dtype)


def _folded_fill(
    statements: list[ast.stmt], index: int, load: _MaskedLoad, kernel: _Kernel
) -> tuple[int, ast.stmt] | None:
    """The fill a select behind the load at ``statements[index]`` gives it:
    ``(bits, select)``, the select statement to become ``W = casts(NAME)``;
    None where the load's masked-off value stays zero (module docstring,
    second item)."""
    if not _is_pure_test(load.mask):
        return None
    mask_names = _read_counts(load.mask).keys()
    if mask_names & kernel.rebound_by_closure:
        return None
    element, carrier = _ELEMENT_DTYPES[load.dtype]
    name = load.name
    dtype = element
    position = index
    while True:
        if not kernel.single_use(name):
            return None
        reader = None
        for later in range(position + 1, len(statements)):
            stmt = statements[later]
            if kernel.statement_reads(stmt)[name]:
                reader = later
                break
            if kernel.statement_bindings(stmt) & mask_names:
                return None
        if reader is None:
            return None
        stmt = statements[reader]
        if not (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            return None
        select = stmt.value if isinstance(stmt.value, ast.IfExp) else None
        casts = _casts(stmt.value if select is None else select.body)
        # (The checks of the select's test and constant leave no other name
        # to cast in a statement that reads ``name``; this states it.)
        if casts is None or casts.name != name:
            return None
        for target in casts.dtypes:
            if not _cast_is_exact(dtype, target):
                return None
            dtype = target
        if select is None:
            # A cast on the way: its value is the next link.
            name = stmt.targets[0].id
            position = reader
            continue
        if not same_expr(select.test, load.mask):
            return None
        found = kernel.constant(select.orelse)
        if found is None:
            return None
        # The select has the type of its value operand, so the value alone
        # keeps it: a constant cast to another type, or a float literal
        # beside an integer, could widen the select's result.
        if isinstance(found.kind, torch.dtype):
            if found.kind != dtype:
                return None
        elif found.kind is float and not dtype.is_floating_point:
            return None
        # The constant is a value of the element type, so the exact casts
        # behind the load give it back.  (Rounding keeps the sign, of a zero
        # too, so equal values are one value; a NaN equals nothing.)
        held = _rounded(found.value, element)
        if held is None or held != found.value:
            return None
        return _bits(held, element, carrier), stmt


def predicate_element_loads(
    definition: ast.FunctionDef,
    tensors: Mapping[str, torch.dtype],
    hints: Mapping[str, tuple[str, str] | None],
    *,
    integer_parameters: frozenset[str] = frozenset(),
    nonboolean_parameters: frozenset[str] = frozenset(),
    tensor_ranks: Mapping[str, int] | None = None,
    constexpr_names: frozenset[str] = frozenset(),
    constexpr_values: Mapping[str, int] | None = None,
) -> list[ast.stmt]:
    """The body of the kernel ``definition`` with its masked element loads
    as predicated loads (module docstring).

    ``tensors`` maps the kernel's global tensor parameters to their dtypes:
    a load is taken only where its masked-off ``T(0)`` is of its tensor's
    dtype.  ``hints`` is the device state's ``element_load_hints``: a tensor
    with a policy recorded for its elements of the load's type passes it on
    to its predicated loads that take a fill, and keeps its zero-filled
    masked loads for ``hint_element_loads``.
    """
    facts = _MaskedAddressFacts.from_definition(
        definition,
        integer_parameters,
        integer_tensor_names(tensors),
        constexpr_names,
        constexpr_values,
        nonboolean_parameters=nonboolean_parameters,
        flat_tensors=tensors.keys(),
        tensor_ranks=tensor_ranks,
        nonboolean_tensors={
            name for name, dtype in tensors.items() if dtype != torch.bool
        },
    )
    kernel = _Kernel(definition, facts)
    for statements in statement_lists(definition.body):
        for index, stmt in enumerate(statements):
            if stmt not in facts.scope_nodes:
                continue
            load = _masked_load(stmt, kernel, tensors, facts)
            if load is None:
                continue
            assert isinstance(stmt, ast.Assign)
            hint = hints.get(_pointer_tensor(load.pointer) or "")
            policy = hint[1] if hint is not None and hint[0] == load.dtype else None
            fill = 0
            folded = _folded_fill(statements, index, load, kernel)
            if folded is not None:
                fill, select = folded
                assert isinstance(select, ast.Assign)
                assert isinstance(select.value, ast.IfExp)
                select.value = select.value.body
                kernel.rewritten(select)
            elif policy is not None:
                # Zero bits under a cache policy: the hinted predicated load
                # that ``hint_element_loads`` writes for this statement.
                continue
            arguments: list[ast.expr] = [
                load.pointer,
                load.mask,
                ast.parse(load.dtype, mode="eval").body,
                ast.Constant(value=fill),
            ]
            if policy is not None:
                arguments.append(ast.Constant(value=policy))
            stmt.value = ast.copy_location(
                ast.Call(
                    func=ast.Name(id=PREDICATED_ELEMENT_LOAD, ctx=ast.Load()),
                    args=arguments,
                    keywords=[],
                ),
                stmt.value,
            )
            kernel.rewritten(stmt)
            ast.fix_missing_locations(stmt)
    return definition.body
