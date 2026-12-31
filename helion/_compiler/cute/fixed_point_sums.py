"""Take the fp64 sums of narrower floats' deviations, and of their squares,
in integers (``cute_fixed_point_sums``).

A statistics kernel that wants more than fp32 widens its bf16, fp16 or fp32
elements to fp64 and sums their deviations from a pivot and the squares of
those deviations::

    acc1 = cutlass.Float64(0)
    acc2 = cutlass.Float64(0)
    for ...:
        x = cutlass.Float64(load)
        d = x - pivot                # pivot = cutlass.Float64(pivot_load)
        acc1 = acc1 + cutlass.Float64(d)
        q = d * d
        acc2 = acc2 + cutlass.Float64(q)

Four fp64 instructions an element.  On a GPU whose fp64 unit runs one warp
instruction where the fp32 units run dozens (a GB300: 73), the kernel takes
what the fp64 unit takes, whatever its layout.

The elements are short: a bf16 value is an 8-bit integer times a power of
two, an fp16 value an 11-bit one.  Scaled by one power of two, ``2**k``,
the values a thread meets are integers ``X`` of at most 27 bits, as long as
they lie within a window of ``27 - 8`` (bf16) binades.  Their sum is exact
in 64 bits and so is the sum of their squares (``mul.wide``, for up to 255
elements), which no fp64 accumulator promises: a sum of squares that needs
more than 53 bits rounds there at every add.  So each thread keeps ``sum(X)``
and ``sum(X * X)`` in integers and converts once, after its loop: with ``P``
the pivot on the same grid, ``sum(x - pivot) = (sum(X) - n * P) * 2**-k`` and
``sum((x - pivot)**2) = (sum(X * X) - 2 * P * sum(X) + n * P * P) * 2**-2k``,
exact integers again, rounded once where the kernel's own accumulation
rounds at each element.  Where a thread's values share a window, its pivot
lies on their grid and the thread converts its sums once (it holds at most
255 elements between conversions), a sum the kernel's statements take
exactly is taken exactly here, bit for bit.

What does not fit the window stays with the kernel's statements:

- ``fx_group`` (``fixed_point_sums_runtime``) adds a group of lanes (the
  lanes the trace unrolls together, so their loads stay in flight together)
  to the integer sums, behind the group's loads: one conversion, one 32-bit
  add and one ``mul.wide`` a lane, and two tests a group.  The largest
  scaled magnitude says whether an element is at or past the window's top,
  and the smallest nonzero one whether one is off the grid: ``x * 2**k`` is
  an integer when it is zero or at least ``2**p``, ``p`` the fraction bits
  of the type.  (A second conversion, rounding the other way, would say the
  same; on a GB300 a conversion takes an SM about as long as ten integer
  instructions.)
- What a group seldom needs is out of line.  A thread whose sums are empty
  places its window over the group's largest element first (the window
  starts at the pivot).  Behind the lanes one branch takes the rest: sums
  without room for the group drain into the fp64 accumulators, and the
  group's own sums stand; the elements off the grid leave the integer sums
  again and run the kernel's fp64 statements, a loop trip each.
- A group with an element at or past the window's top (or an infinity or a
  NaN) is summed again by ``fx_slow``, from the sums it started with: the
  window rises over the largest element, the integer sums following it
  exactly when they are multiples of the coarser quantum and draining into
  the fp64 accumulators otherwise, and each element still outside runs the
  kernel's fp64 statements, in a loop of its own so that no fp64
  instruction sits in the fast path, predicated or not.
- ``fx_finish`` adds the integer moments to what the fp64 accumulators
  hold.  A pivot off the grid (far below the window's top) splits into its
  part on the grid and a remainder that enters in fp64.
- A masked lane enters a group as the pivot where the pivot has the
  element's 16-bit type (``_Site.filled``), and as a zero that is not
  counted otherwise.  An element equal to the pivot adds nothing to either
  sum, so every lane of such a group counts and the group's count is a
  constant; a counted validity costs each lane a compare, a select and
  adds (on a GB300 the row partials of a split BatchNorm, whose blocks of
  680 or 888 rows are no multiple of a trip: 60.4 us to 51.4 over [401408,
  144] bf16 and 121.5 to 113.4 over [524288, 256], the same bits; level
  where a kernel's lanes are seldom masked).  The counts are still handed
  over, and read out of line alone: behind a pivot that is an infinity or
  a NaN (``forced``) the masked lanes stay out (``fx_slow``), since such a
  pivot's deviation from itself is a NaN.

An fp32 element (or a 16-bit one beside an fp32 pivot) has a 24-bit
significand, and its square needs more than 64 bits.  Such a site keeps the
same sums in limbs (``fxw_group``): on a thread's grid an element is an
integer ``X`` below ``2**55`` (a window of 32 binades), split into two
limbs of 28 and 27 bits on the fp32 unit (one multiply by a power of two
and two conversions, all exact), and the thread holds ``sum(X)`` and
``sum(X * X)`` as five 64-bit sums: the limbs' own, by 32-bit adds, and
their three products', one ``mul.wide`` each.  (The limbs by integer
instructions on the element's bits and five ``mul.wide`` leave the fp32
unit idle and bind a kernel whose elements are in L2 by its integer
instructions: 29.5 us for 22.4 on a GB300 for the row partials of a
BatchNorm over [512, 196, 192] fp32.)  The pivot enters when the thread converts,
in 128 bits: ``sum((X - P)**2) = sum(X * X) - P * sum(X) - P * sum(X - P)``,
rounded once (a sum of such squares can hold more bits than fp64 keeps).
The window, the group's one test and the paths out of line are those of
the 16-bit elements; a zero is in every window, a subnormal in none.

So every result is the kernel's sum with part of it taken exactly and the
adds of the rest in another order; an infinity or a NaN among the elements
or as the pivot goes through the kernel's statements alone.  Another order
is all it promises there: a drain rounds the integer sums into the fp64
accumulators, and what a thread adds in fp64 meets them in the order it
came, so a sum the kernel's statements take exactly can come out another
(``1``, 254 zeros, ``-1`` and ``2**-60`` on one thread sum to ``2**-60``
in the kernel's order and to zero when the drained ``1`` takes the
``2**-60`` before the ``-1``).

The pass is structural.  It takes the fp64 accumulators that

- start as ``cutlass.Float64(0)`` and are otherwise only written by
  ``acc = acc + cutlass.Float64(term)`` in one statement list (the lane
  block), and read only after the statement that holds that block;
- add ``term = d`` or ``d * d`` (each possibly under ``... if mask else
  cutlass.Float64(0)``) with ``d = cutlass.Float64(load) - pivot`` or
  ``cutlass.Float64(load)``, the two accumulators of a block sharing
  ``load``, ``pivot`` and ``mask``;
- whose ``load`` is a bf16, fp16 or fp32 element (a scalar load of such a
  tensor, a lane of its packets, either under a mask or out of a loads-first
  list; for fp32 also a value the lanes compute: a conversion to fp32 (of
  such an element, of a mask, of a number), or a sum, a difference, a
  product or a fused multiply-add of fp32 values and Python numbers that
  the CuTe DSL converts to the fp32 type they meet: floats, and integers
  of 32 bits), and whose
  ``pivot`` is ``cutlass.Float64`` of such an element, bound once ahead of
  the loop, the element keeping its value until the loop is over;
- whose ``load`` and ``mask`` keep their values between where each term
  reads them and the block's first accumulation, where the lane's entry
  stands and the rewrite reads them again, once for both sums; and whose
  names in between are bound once, by the lane block itself (a statement
  it holds that stores one again, or through one, ends the match), and
  none of which reads an accumulator of the block.

Accumulators held in register fragments (several per thread) are left as
they are.
"""

from __future__ import annotations

import ast
import dataclasses
from typing import TYPE_CHECKING

import torch

from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import deep_clone
from ._ast_pass_utils import is_constexpr_range

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ..device_ir import DeviceIR

_FP64 = "cutlass.Float64"
_NARROW = frozenset({"cutlass.BFloat16", "cutlass.Float16"})
_WIDE = "cutlass.Float32"
_ELEMENTS = _NARROW | {_WIDE}
_FMA = "cute.math.fma"
# The element loads that carry a cache hint (``cache_policy_loads``).
_HINTED_LOADS = frozenset({"_cute_scalar_policy_load", "_cute_element_policy_load"})
# What ``_Typer`` makes of a Python number (a literal, or a name bound to
# one): no element, and an operand of fp32 arithmetic.  Only a number the
# CuTe DSL converts to fp32 where it meets an fp32 value is one: a float,
# or an integer of 32 bits (``Numeric._from_python_value``: a wider one is
# an ``Int64``, and the fp32 value it meets is widened to fp64 with it).
_NUMBER = "number"
_INT32 = range(-(1 << 31), 1 << 31)
_ELEMENT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

BEGIN_HELPER = "_cute_fx_begin"
GROUP_HELPER = "_cute_fx_group"
FINISH_HELPER = "_cute_fx_finish"
WIDE_BEGIN_HELPER = "_cute_fxw_begin"
WIDE_GROUP_HELPER = "_cute_fxw_group"
WIDE_FINISH_HELPER = "_cute_fxw_finish"
_RUNTIME = "helion._compiler.cute.fixed_point_sums_runtime"
HELPER_IMPORTS = {
    BEGIN_HELPER: f"from {_RUNTIME} import fx_begin as {BEGIN_HELPER}",
    GROUP_HELPER: f"from {_RUNTIME} import fx_group as {GROUP_HELPER}",
    FINISH_HELPER: f"from {_RUNTIME} import fx_finish as {FINISH_HELPER}",
    WIDE_BEGIN_HELPER: f"from {_RUNTIME} import fxw_begin as {WIDE_BEGIN_HELPER}",
    WIDE_GROUP_HELPER: f"from {_RUNTIME} import fxw_group as {WIDE_GROUP_HELPER}",
    WIDE_FINISH_HELPER: f"from {_RUNTIME} import fxw_finish as {WIDE_FINISH_HELPER}",
}

_SUMS = frozenset({torch.ops.aten.sum.dim_IntList, torch.ops.aten.sum.default})


def has_fixed_point_sum_sites(
    device_ir: DeviceIR, dtypes: tuple[torch.dtype, ...] = _ELEMENT_DTYPES
) -> bool:
    """Whether the kernel traces an fp64 sum and holds a bf16, fp16 or fp32
    tensor value (one of ``dtypes``): what offers ``cute_fixed_point_sums``
    to the autotuner.  Structure only; the pass proves each sum on the
    generated code, and a kernel with none renders the same either way."""
    fp64_sum = False
    narrow = False
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            value = node.meta.get("val")
            if not isinstance(value, torch.Tensor):
                continue
            if value.dtype in dtypes:
                narrow = True
            elif (
                value.dtype is torch.float64
                and node.op == "call_function"
                and node.target in _SUMS
            ):
                fp64_sum = True
    return fp64_sum and narrow


def fixed_point_sums_follow_a_store(device_ir: DeviceIR) -> bool:
    """Whether a sweep of a reduction that stores a tensor and takes no fp64
    sum runs ahead of a sweep that takes one (a residual add that is stored
    ahead of a normalization's moments).  The first sweep then loads and
    keeps the elements, and the sums run on the kept ones, scalar lanes
    whatever packets the first sweep loads.  Structure only, as
    ``has_fixed_point_sum_sites``: the sweeps are the kernel's reduction
    loop graphs in the order they were traced."""
    from ...language.memory_ops import store
    from ..device_ir import ReductionLoopGraphInfo

    stored = False
    for info in device_ir.graphs:
        if not isinstance(info, ReductionLoopGraphInfo):
            continue
        calls = [node for node in info.graph.nodes if node.op == "call_function"]
        if any(
            node.target in _SUMS
            and isinstance(value := node.meta.get("val"), torch.Tensor)
            and value.dtype is torch.float64
            for node in calls
        ):
            if stored:
                return True
        elif any(node.target is store for node in calls):
            stored = True
    return False


def has_fixed_point_fold_sites(device_ir: DeviceIR) -> bool:
    """Whether the kernel traces an fp64 sum and holds an fp32 tensor value:
    what offers ``cute_fixed_point_fold`` to the autotuner, which folds the
    limb sums of fp32 values (``fixed_point_fold``).  Structure only, as
    ``has_fixed_point_sum_sites``."""
    return has_fixed_point_sum_sites(device_ir, (torch.float32,))


@dataclasses.dataclass(eq=False)
class _Place:
    """Where a statement sits: ``block[index]``, ``block`` a statement list of
    ``owner`` (None for the kernel body)."""

    block: list[ast.stmt]
    index: int
    owner: ast.stmt | None


class _Kernel:
    def __init__(self, body: list[ast.stmt]) -> None:
        self.body = body
        self.places: dict[int, _Place] = {}
        self.stores: dict[str, list[ast.stmt]] = {}
        self.reads: dict[str, list[ast.stmt]] = {}
        # The statements that store through a name: ``name[i] = ...``,
        # ``name.field = ...``.
        self.mutations: dict[str, list[ast.stmt]] = {}
        self.names: set[str] = set()
        self._index(body, None)

    def _index(self, block: list[ast.stmt], owner: ast.stmt | None) -> None:
        for index, statement in enumerate(block):
            self.places[id(statement)] = _Place(block, index, owner)
            nested = [
                value
                for field in ("body", "orelse", "finalbody")
                if isinstance(value := getattr(statement, field, None), list)
            ]
            for child in nested:
                self._index(child, statement)
            # The names of the statement's own expressions (its nested
            # statements record theirs).
            inner = {
                id(node) for child in nested for s in child for node in ast.walk(s)
            }
            for node in ast.walk(statement):
                if id(node) in inner:
                    continue
                if isinstance(node, ast.Name):
                    self.names.add(node.id)
                    table = (
                        self.reads if isinstance(node.ctx, ast.Load) else self.stores
                    )
                    table.setdefault(node.id, []).append(statement)
                elif isinstance(node, (ast.Subscript, ast.Attribute)) and not (
                    isinstance(node.ctx, ast.Load)
                ):
                    base: ast.expr = node
                    while isinstance(base, (ast.Subscript, ast.Attribute)):
                        base = base.value
                    if isinstance(base, ast.Name):
                        self.mutations.setdefault(base.id, []).append(statement)

    def place(self, statement: ast.stmt) -> _Place:
        return self.places[id(statement)]

    def chain(self, statement: ast.stmt) -> list[ast.stmt]:
        """``statement`` and the statements that hold it, innermost first."""
        chain = [statement]
        while (owner := self.place(chain[-1]).owner) is not None:
            chain.append(owner)
        return chain

    def binding(self, name: str) -> ast.expr | None:
        """The value of ``name``'s one binding, a plain assignment."""
        stores = self.stores.get(name, [])
        if len(stores) != 1:
            return None
        statement = stores[0]
        if (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
        ):
            return statement.value
        return None


def _is_call(node: ast.AST, path: str, args: int = 1) -> bool:
    return (
        isinstance(node, ast.Call)
        and call_path_str(node.func) == path
        and len(node.args) == args
        and not node.keywords
    )


def _is_zero(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and type(node.value) in (int, float)
        and node.value == 0
    )


def _fp64_zero(
    node: ast.AST, kernel: _Kernel, seen: frozenset[str] = frozenset()
) -> bool:
    """``cutlass.Float64(0)``, possibly through names every binding of which
    is one."""
    if isinstance(node, ast.Name):
        if node.id in seen:
            return False
        values = [
            statement.value
            for statement in kernel.stores.get(node.id, [])
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1
        ]
        return (
            bool(values)
            and len(values) == len(kernel.stores[node.id])
            and all(_fp64_zero(value, kernel, seen | {node.id}) for value in values)
        )
    if _is_call(node, _FP64):
        inner = node.args[0]  # type: ignore[attr-defined]
        return _is_zero(inner) or _fp64_zero(inner, kernel, seen)
    return False


# What a name that is being typed stands for inside its own definition (a
# lane read back from the loads-first list it was appended to): no type of
# its own, and no contradiction of the others.
_SELF = "self"


class _Typer:
    """The float type of an element expression (bf16, fp16 or fp32), None
    when unknown."""

    def __init__(self, kernel: _Kernel, tensor_dtypes: Mapping[str, str]) -> None:
        self.kernel = kernel
        self.tensor_dtypes = tensor_dtypes
        self.active: set[str] = set()

    def name(self, name: str) -> str | None:
        kind = self._name(name)
        return kind if kind in _ELEMENTS else None

    def _name(self, name: str) -> str | None:
        if name in self.active:
            return _SELF
        statements = self.kernel.stores.get(name, [])
        if not statements:
            return None
        self.active.add(name)
        try:
            kinds = set()
            for statement in statements:
                if not (
                    isinstance(statement, ast.Assign)
                    and len(statement.targets) == 1
                    and isinstance(statement.targets[0], ast.Name)
                ):
                    return None
                kinds.add(self._expr(statement.value))
            return _one(kinds)
        finally:
            self.active.discard(name)

    def _expr(self, node: ast.expr) -> str | None:
        number = self._number(node)
        if number is not None:
            # A Python number, by its value at trace time: the CuTe DSL
            # sees ``-2147483648`` and ``65536 * 65536`` as Python has
            # evaluated them.
            if isinstance(number, float) or number in _INT32:
                return _NUMBER
            return None
        if isinstance(node, ast.Name):
            return self._name(node.id)
        if isinstance(node, ast.IfExp):
            return _one({self._expr(node.body), self._expr(node.orelse)})
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            return self._list_item(node.value.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return _fp32_value({self._expr(node.operand)})
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult)
        ):
            return _fp32_value({self._expr(node.left), self._expr(node.right)})
        if not isinstance(node, ast.Call) or node.keywords:
            return None
        path = call_path_str(node.func)
        if path in _NARROW and len(node.args) == 1:
            inner = node.args[0]
            return path if _is_zero(inner) or self._expr(inner) == path else None
        if path == _WIDE and len(node.args) == 1:
            # An fp32 value, whatever the conversion takes: a 16-bit float
            # widened, an fp32 value again, a Boolean (a mask as 0.0 or
            # 1.0), a number.
            return _WIDE
        if path == _FMA and len(node.args) == 3:
            return _fp32_value({self._expr(arg) for arg in node.args})
        if path in _HINTED_LOADS and len(node.args) == 3:
            # ``helper(tensor.iterator + ..., cutlass.T, policy)``: an element
            # load with a cache hint.
            kind = self._pointer(node.args[0])
            return kind if kind == call_path_str(node.args[1]) else None
        if isinstance(node.func, ast.Attribute):
            if node.func.attr == "bitcast" and len(node.args) == 1:
                kind = call_path_str(node.args[0])
                return kind if kind in _ELEMENTS else None
            if node.func.attr == "load" and not node.args:
                return self._pointer(node.func.value)
        return None

    def _number(self, node: ast.expr) -> int | float | None:
        """The Python number ``node`` is at trace time: a literal, a name
        bound once to one, and negations, sums, differences and products of
        such; None for anything else."""
        if isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            return value
        if isinstance(node, ast.Name):
            if node.id in self.active:
                return None
            value = self.kernel.binding(node.id)
            if value is None:
                return None
            self.active.add(node.id)
            try:
                return self._number(value)
            finally:
                self.active.discard(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            operand = self._number(node.operand)
            return None if operand is None else -operand
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult)
        ):
            left, right = self._number(node.left), self._number(node.right)
            if left is None or right is None:
                return None
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            return left * right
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
            return kind if kind in _ELEMENTS else None
        return None

    def _list_item(self, name: str) -> str | None:
        """The type of the items of a trace-time list: bound to ``[]`` and
        filled by ``name.append(item)`` alone."""
        stores = self.kernel.stores.get(name, [])
        if not stores or not all(
            isinstance(statement, ast.Assign)
            and isinstance(statement.value, ast.List)
            and not statement.value.elts
            for statement in stores
        ):
            return None
        kinds = set()
        for statement in self.kernel.reads.get(name, []):
            for node in ast.walk(statement):
                if not (isinstance(node, ast.Name) and node.id == name):
                    continue
                if isinstance(statement, ast.Expr) and _is_append(
                    statement.value, name
                ):
                    kinds.add(self._expr(statement.value.args[0]))  # type: ignore[attr-defined]
                elif not _reads_item(statement, node):
                    return None
        return _one(kinds) if kinds else None


def _fp32_value(kinds: set[str | None]) -> str | None:
    """The type of a negation, a sum, a difference, a product or a fused
    multiply-add of operands of ``kinds``: an fp32 value where one of them
    is an fp32 value and the others are fp32 values and Python numbers
    (``_NUMBER``: those the CuTe DSL converts to fp32 where they meet an
    fp32 value).  (Arithmetic of numbers alone is a number, which
    ``_Typer._expr`` reads by its value.)"""
    return _WIDE if _WIDE in kinds and kinds <= {_WIDE, _NUMBER} else None


def _one(kinds: set[str | None]) -> str | None:
    """The one type of ``kinds``, self references aside."""
    if None in kinds:
        return None
    known = kinds - {_SELF}
    if not known:
        return _SELF if kinds else None
    return known.pop() if len(known) == 1 else None


def _is_append(node: ast.AST, name: str) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "append"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == name
        and len(node.args) == 1
        and not node.keywords
    )


def _reads_item(statement: ast.stmt, name: ast.Name) -> bool:
    """``target = name[index]``: the only other read a loads-first list takes."""
    return (
        isinstance(statement, ast.Assign)
        and isinstance(statement.value, ast.Subscript)
        and statement.value.value is name
    )


@dataclasses.dataclass(eq=False)
class _Term:
    """``acc = acc + cutlass.Float64(term)`` with ``term`` the deviation of
    ``load`` from ``pivot`` (``square`` its square) under ``mask``."""

    statement: ast.Assign
    acc: str
    square: bool
    load: str
    pivot: str | None
    mask: ast.expr | None
    # The element and each mask test, with the position in the lane block of
    # the statement that read it.
    reads: list[tuple[ast.expr, int]]

    def key(self) -> tuple[str, str | None, str | None]:
        return self.load, self.pivot, None if self.mask is None else ast.dump(self.mask)


def _accumulate(statement: ast.stmt) -> tuple[str, ast.expr] | None:
    """``(acc, value)`` of ``acc = acc + cutlass.Float64(value)``."""
    if not (
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(target := statement.targets[0], ast.Name)
        and isinstance(value := statement.value, ast.BinOp)
        and isinstance(value.op, ast.Add)
        and isinstance(value.left, ast.Name)
        and value.left.id == target.id
        and _is_call(value.right, _FP64)
    ):
        return None
    return target.id, value.right.args[0]  # type: ignore[attr-defined]


@dataclasses.dataclass(eq=False)
class _Parsed:
    square: bool
    load: str
    pivot: str | None
    mask: ast.expr | None
    reads: list[tuple[ast.expr, int]]


class _Block:
    """The straight-line bindings of one statement list, by position.

    A term is read back from its accumulation: each name is resolved where
    the expression that reads it stands, by its last binding ahead of that
    statement, which nothing in between may store again.  The element and
    the mask tests are returned with the positions they were read at
    (``_Parsed.reads``): the rewrite reads them again where the lane's
    entry stands, and ``_site`` holds them to their values there (``kept``).
    """

    def __init__(self, block: list[ast.stmt], kernel: _Kernel, typer: _Typer) -> None:
        self.block = block
        self.kernel = kernel
        self.typer = typer

    def _stored(self, name: str, lo: int, hi: int) -> bool:
        """Whether a statement of ``block[lo:hi]``, or one it holds, stores
        ``name`` or through it (an element, a field)."""
        for store in (
            *self.kernel.stores.get(name, ()),
            *self.kernel.mutations.get(name, ()),
        ):
            for statement in self.kernel.chain(store):
                place = self.kernel.place(statement)
                if place.block is self.block and lo <= place.index < hi:
                    return True
        return False

    def kept(self, node: ast.AST, lo: int, hi: int) -> bool:
        """Whether every name ``node`` reads holds one value from ``block[lo]``
        to ``block[hi]``: no statement of ``block[lo:hi]`` stores it."""
        return not any(
            isinstance(name, ast.Name) and self._stored(name.id, lo, hi)
            for name in ast.walk(node)
        )

    def bound(self, name: str, at: int) -> tuple[int, ast.expr] | None:
        """Where the list binds ``name`` ahead of ``block[at]``, as a direct
        member, and the value it holds there: its last such binding, when no
        statement between the two stores the name again (in a branch, say)."""
        for index in range(at - 1, -1, -1):
            statement = self.block[index]
            if (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
                and statement.targets[0].id == name
            ):
                if self._stored(name, index + 1, at):
                    return None
                return index, statement.value
        return None

    def _element(self, node: ast.expr, at: int) -> tuple[str, int] | None:
        """The bf16, fp16 or fp32 name ``node`` widens, and where it is
        read: ``cutlass.Float64(load)``, directly or through the names the
        block binds to it."""
        for _ in range(4):
            if isinstance(node, ast.Name):
                bound = self.bound(node.id, at)
                if bound is None:
                    return None
                at, node = bound
            elif _is_call(node, _FP64):
                inner = node.args[0]  # type: ignore[attr-defined]
                if not isinstance(inner, ast.Name):
                    return None
                if self.typer.name(inner.id) is not None:
                    return inner.id, at
                node = inner
            else:
                return None
        return None

    def term(self, node: ast.expr, before: int) -> _Parsed | None:
        """``node`` as the deviation of an element from a pivot, or its
        square, under the masks that select it against zero."""
        mask: ast.expr | None = None
        square = False
        at = before
        reads: list[tuple[ast.expr, int]] = []

        def parsed(found: tuple[str, int], pivot: str | None) -> _Parsed:
            load, load_at = found
            reads.append((ast.Name(id=load, ctx=ast.Load()), load_at))
            return _Parsed(square, load, pivot, mask, reads)

        # Each step drops a name, a cast, a select or the square.
        for _ in range(16):
            found = self._element(node, at)
            if found is not None:
                return parsed(found, None)
            if isinstance(node, ast.Name):
                bound = self.bound(node.id, at)
                if bound is None:
                    return None
                at, node = bound
            elif _is_call(node, _FP64):
                node = node.args[0]  # type: ignore[attr-defined]
            elif isinstance(node, ast.IfExp) and _fp64_zero(node.orelse, self.kernel):
                reads.append((node.test, at))
                if mask is None or ast.dump(mask) == ast.dump(node.test):
                    mask = node.test
                else:
                    # Two selects against zero: the element counts under both.
                    mask = ast.BinOp(
                        left=deep_clone(mask),
                        op=ast.BitAnd(),
                        right=deep_clone(node.test),
                    )
                node = node.body
            elif (
                isinstance(node, ast.BinOp)
                and isinstance(node.op, ast.Mult)
                and isinstance(node.left, ast.Name)
                and isinstance(node.right, ast.Name)
                and node.left.id == node.right.id
                and not square
            ):
                square = True
                node = node.left
            elif (
                isinstance(node, ast.BinOp)
                and isinstance(node.op, ast.Sub)
                and isinstance(node.right, ast.Name)
                and self.bound(node.right.id, before) is None
            ):
                found = self._element(node.left, at)
                if found is None:
                    return None
                return parsed(found, node.right.id)
            else:
                return None
        return None


@dataclasses.dataclass(eq=False)
class _Site:
    """The accumulators of one lane block (``first`` the sum of deviations,
    ``second`` of their squares; one may be missing)."""

    block: list[ast.stmt]
    terms: list[_Term]
    load: str
    # The element type of ``load`` (``cutlass.BFloat16``, ``cutlass.Float16``
    # or ``cutlass.Float32``).
    kind: str
    # Whether the element or the pivot is fp32: the sums are kept in limbs
    # (``fxw_group``), which hold a 24-bit significand.
    wide: bool
    pivot: str | None
    pivot_load: str | None
    mask: ast.expr | None
    # Whether a masked lane enters as the pivot: the site has a mask and a
    # pivot of the element's 16-bit type.
    filled: bool
    # The statement list that initializes the accumulators, and its
    # statement that holds the lane block (behind every initialization).
    home: list[ast.stmt]
    holder: ast.stmt


def _sites(body: list[ast.stmt], tensor_dtypes: Mapping[str, str]) -> list[_Site]:
    kernel = _Kernel(body)
    typer = _Typer(kernel, tensor_dtypes)
    by_block: dict[int, tuple[list[ast.stmt], list[_Term]]] = {}
    for place in list(kernel.places.values()):
        statement = place.block[place.index]
        found = _accumulate(statement)
        if found is None:
            continue
        acc, value = found
        parsed = _Block(place.block, kernel, typer).term(value, place.index)
        if parsed is None:
            continue
        assert isinstance(statement, ast.Assign)
        by_block.setdefault(id(place.block), (place.block, []))[1].append(
            _Term(
                statement,
                acc,
                parsed.square,
                parsed.load,
                parsed.pivot,
                parsed.mask,
                parsed.reads,
            )
        )
    sites = []
    for block, terms in by_block.values():
        site = _site(kernel, typer, block, terms)
        if site is not None:
            sites.append(site)
    # One site per accumulator.
    taken: set[str] = set()
    result = []
    for site in sites:
        accs = {term.acc for term in site.terms}
        if accs & taken:
            continue
        taken |= accs
        result.append(site)
    return result


def _site(
    kernel: _Kernel, typer: _Typer, block: list[ast.stmt], terms: list[_Term]
) -> _Site | None:
    if len({term.key() for term in terms}) != 1 or len(terms) > 2:
        return None
    if len(terms) == 2 and terms[0].square == terms[1].square:
        return None
    if len({term.acc for term in terms}) != len(terms):
        return None
    # The lane's entry in the group's lists stands at the block's first
    # accumulation and reads the element and its mask there, once for both
    # sums: each must hold there the value its term read.
    lanes = _Block(block, kernel, typer)
    entry = min(kernel.place(term.statement).index for term in terms)
    accs = {term.acc for term in terms}
    for term in terms:
        for node, at in term.reads:
            if not lanes.kept(node, min(at, entry), max(at, entry)):
                return None
            # (the sums are in integers while the group runs: an element or
            # a mask that reads an accumulator would read another value)
            if any(
                isinstance(name, ast.Name) and name.id in accs
                for name in ast.walk(node)
            ):
                return None
    first = terms[0]
    kind = typer.name(first.load)
    if kind is None:
        return None
    pivot_load = None
    pivot_kind = None
    wide = kind == _WIDE
    if first.pivot is not None:
        value = kernel.binding(first.pivot)
        if not (
            value is not None
            and _is_call(value, _FP64)
            and isinstance(inner := value.args[0], ast.Name)  # type: ignore[attr-defined]
            and (pivot_kind := typer.name(inner.id)) is not None
        ):
            return None
        pivot_load = inner.id
        wide = wide or pivot_kind == _WIDE
    holder_chain = kernel.chain(block[0])
    home: list[ast.stmt] | None = None
    init = -1
    holder = -1
    for term in terms:
        stores = kernel.stores[term.acc]
        inits = [statement for statement in stores if statement is not term.statement]
        if len(inits) != 1:
            return None
        start = inits[0]
        if not (
            isinstance(start, ast.Assign)
            and len(start.targets) == 1
            and _is_call(start.value, _FP64)
            and _is_zero(start.value.args[0])  # type: ignore[attr-defined]
        ):
            return None
        place = kernel.place(start)
        held = [
            statement
            for statement in holder_chain
            if kernel.place(statement).block is place.block
        ]
        if len(held) != 1:
            return None
        index = kernel.place(held[0]).index
        if index <= place.index or (home is not None and home is not place.block):
            return None
        home = place.block
        init = max(init, place.index)
        holder = index
        # Every other read comes after the statement that holds the block.
        for reader in kernel.reads.get(term.acc, []):
            if reader is term.statement:
                continue
            outer = [
                statement
                for statement in kernel.chain(reader)
                if kernel.place(statement).block is home
            ]
            if len(outer) != 1 or kernel.place(outer[0]).index <= holder:
                return None
    assert home is not None
    if init >= holder:
        return None
    # The pivot is bound once, ahead of the holder, by the holder's statement
    # list or one around it, and its element keeps its value from there to
    # the end of the holder (the helpers read it again).
    if first.pivot is not None:
        assert pivot_load is not None
        bound = kernel.stores[first.pivot][0]
        place = kernel.place(bound)
        around = [
            statement
            for statement in kernel.chain(home[holder])
            if kernel.place(statement).block is place.block
        ]
        if len(around) != 1 or kernel.place(around[0]).index <= place.index:
            return None
        last = kernel.place(around[0]).index
        for store in kernel.stores[pivot_load]:
            inside = [
                statement
                for statement in kernel.chain(store)
                if kernel.place(statement).block is place.block
            ]
            if inside and place.index < kernel.place(inside[0]).index <= last:
                return None
    return _Site(
        block=block,
        terms=terms,
        load=first.load,
        kind=kind,
        wide=wide,
        pivot=first.pivot,
        pivot_load=pivot_load,
        mask=first.mask,
        filled=first.mask is not None and not wide and pivot_kind == kind,
        home=home,
        holder=home[holder],
    )


# The lanes one group may hold when the pass unrolls a counted loop of
# lanes into it: their loads are all in flight together, in registers.
_GROUP_LANES = 64


def _literal_trips(loop: ast.For) -> int | None:
    """``N`` of a loop over ``range(N)`` or ``cutlass.range_constexpr(N)``
    with a literal ``N``."""
    call = loop.iter
    if (
        isinstance(call, ast.Call)
        and len(call.args) == 1
        and not call.keywords
        and isinstance(extent := call.args[0], ast.Constant)
        and type(extent.value) is int
        and extent.value >= 1
    ):
        return extent.value
    return None


def _is_counted_lane_loop(loop: ast.stmt) -> bool:
    """``for lane in range(N):`` with a literal ``N`` and a body that runs
    whole: the loop the generated code counts a thread's lanes with."""
    return (
        isinstance(loop, ast.For)
        and isinstance(loop.iter, ast.Call)
        and isinstance(loop.iter.func, ast.Name)
        and loop.iter.func.id == "range"
        and _literal_trips(loop) is not None
        and not loop.orelse
        and not any(
            isinstance(node, (ast.Break, ast.Continue))
            for statement in loop.body
            for node in ast.walk(statement)
        )
    )


def _group(kernel: _Kernel, site: _Site) -> tuple[list[ast.stmt], int, int, int | None]:
    """``(block, start, stop, lanes)``: the statements ``block[start:stop]``
    are one group of ``lanes`` lanes (None where a trip count is no
    literal), the outermost trace-time loop around the lane block
    that is inside the sums' statement list (``site.home``) or, without
    one, the lane block's statements from its first to its last
    accumulation.  A trace-time loop around that list walks the thread's
    cells, each with sums of its own, which the list starts and reads: the
    group ends inside it, ahead of the conversion.

    A counted loop of lanes directly around the group (``for lane in
    range(4):``) joins it, unrolled at trace time, while the group stays
    within ``_GROUP_LANES``: one branch then covers all of its lanes, and
    their loads issue ahead of it together instead of a trip at a time."""
    statements = [term.statement for term in site.terms]
    indices = sorted(kernel.place(statement).index for statement in statements)
    block, start, stop = site.block, 0, indices[-1] + 1
    owner = kernel.place(statements[0]).owner
    lanes: int | None = 1
    while isinstance(owner, ast.For) and owner.body is block and block is not site.home:
        trips = _literal_trips(owner)
        if not is_constexpr_range(owner):
            if not (
                _is_counted_lane_loop(owner)
                and lanes is not None
                and trips is not None
                and lanes * trips <= _GROUP_LANES
            ):
                break
            owner.iter = expr_from_string(f"cutlass.range_constexpr({trips})")  # type: ignore[assignment]
        lanes = None if lanes is None or trips is None else lanes * trips
        place = kernel.place(owner)
        block, start, stop = place.block, place.index, place.index + 1
        owner = place.owner
    return block, start, stop, lanes


# The lanes that one group of fp32 elements holds.  A lane's element stays
# in its register until the group's one test, for the path that hands it to
# the fp64 statements, beside the five 64-bit sums: a GB300 kernel whose
# thread keeps its 64 elements in one group spills registers (26.8 us; 24.6
# us in groups of 16, 25.0 in groups of 32, and 28.0 in groups of 8, which
# pay the test and its branch too often).
_WIDE_GROUP_LANES = 16


def _split(
    site: _Site, group_block: list[ast.stmt], start: int, lanes: int | None
) -> tuple[ast.For, int, int] | None:
    """``(loop, every, trips)`` when the group of an fp32 site is the
    trace-time loop ``loop`` of ``trips`` trips and holds more than
    ``_WIDE_GROUP_LANES`` lanes: its lanes are summed ``every`` trips at a
    time instead."""
    if not site.wide or group_block is site.block or lanes is None:
        return None
    loop = group_block[start]
    if not (
        isinstance(loop, ast.For)
        and isinstance(loop.target, ast.Name)
        and is_constexpr_range(loop)
        and (trips := _literal_trips(loop)) is not None
    ):
        return None
    every = _WIDE_GROUP_LANES // (lanes // trips)
    return (loop, every, trips) if 1 <= every < trips else None


def fixed_point_sums(
    body: list[ast.stmt], *, tensor_dtypes: Mapping[str, str]
) -> list[ast.stmt]:
    """Rewrite the fp64 deviation sums of ``body`` (module docstring);
    ``tensor_dtypes`` maps tensor arguments to their element types."""
    sites = _sites(body, tensor_dtypes)
    if not sites:
        return body
    occupied = _Kernel(body).names
    for number, site in enumerate(sites):
        prefix = f"_fxs{number}_"
        if any(name.startswith(prefix) for name in occupied):
            continue
        _rewrite(body, site, prefix)
    return body


def _rewrite(body: list[ast.stmt], site: _Site, prefix: str) -> None:
    kernel = _Kernel(body)
    accs: dict[bool, str] = {term.square: term.acc for term in site.terms}
    spares = [
        prefix + f"spare{1 + square}" for square in (False, True) if square not in accs
    ]
    names = {
        "p": prefix,
        "acc1": accs.get(False, prefix + "spare1"),
        "acc2": accs.get(True, prefix + "spare2"),
        "pivot": "None" if site.pivot_load is None else site.pivot_load,
        "load": site.load,
        "fill": f"{site.kind}(0)",
    }
    if site.filled:
        assert site.pivot_load is not None
        names["fill"] = site.pivot_load
    # The integer sums a thread keeps, and its window, as the helpers take
    # and return them: two sums of 16-bit elements, five limb sums of fp32.
    if site.wide:
        integers = {
            "xh": "cutlass.Int64",
            "xl": "cutlass.Int64",
            "hh": "cutlass.Uint64",
            "hl": "cutlass.Uint64",
            "ll": "cutlass.Uint64",
        }
        window = "base"
        begin_helper, group_helper, finish_helper = (
            WIDE_BEGIN_HELPER,
            WIDE_GROUP_HELPER,
            WIDE_FINISH_HELPER,
        )
    else:
        integers = {"sx": "cutlass.Int64", "sxx": "cutlass.Int64"}
        window = "k"
        begin_helper, group_helper, finish_helper = (
            BEGIN_HELPER,
            GROUP_HELPER,
            FINISH_HELPER,
        )
    state = ", ".join(f"{prefix}{name}" for name in (*integers, "n", window))
    mask = expr_from_string("None") if site.mask is None else site.mask

    def render(template: str) -> list[ast.stmt]:
        text = template.strip("\n")
        for key, value in names.items():
            text = text.replace("<" + key + ">", value)
        statements = []
        for chunk in text.split("\n\n"):
            placeholders = {"MASK": deep_clone(mask)} if "{MASK}" in chunk else {}
            statements.append(statement_from_string(chunk, **placeholders))
        return statements

    group_block, start, stop, group_lanes = _group(kernel, site)
    split = _split(site, group_block, start, group_lanes)
    group_first = group_block[start]
    group_last = group_block[stop - 1]
    # The lane: the first accumulation becomes the element's entry in the
    # group's trace-time lists and the other one goes, with the fp64 values
    # only they read.  A masked lane enters as a zero that is not counted
    # (as the pivot where the site is ``filled``: ``fx_group`` then counts
    # every lane and reads the counts out of line alone), selected here,
    # where its mask is at hand: the group's sums come behind the group's
    # last load, and a mask kept until then costs a register and its test
    # again.
    ordered = sorted(site.terms, key=lambda term: kernel.place(term.statement).index)
    lane = render(
        """
<p>lanes.append(<load>)

<p>valids.append(None)
"""
        if site.mask is None
        else """
<p>lanes.append(<load> if {MASK} else <fill>)

<p>valids.append(cutlass.Int32(1) if {MASK} else cutlass.Int32(0))
"""
    )
    index = site.block.index(ordered[0].statement)
    site.block[index : index + 1] = lane
    for term in ordered[1:]:
        site.block.remove(term.statement)
    _drop_dead(body, site.block, set(kernel.reads))
    # The group: its lists ahead of it, its sums behind its last lane (and
    # so behind every load of the group).
    begin = render(
        """
<p>lanes = []

<p>valids = []
"""
    )
    # (the limb sums take no filled lanes)
    filled = "" if site.wide else f", {site.filled}"
    group_call = f"<acc1>, <acc2>, <p>used, {state} = {group_helper}(<acc1>, <acc2>, <p>used, {state}, <p>forced, <pivot>, <p>lanes, <p>valids{filled})"
    end = render(group_call)
    # The sums: zero ahead of the statement that holds the lane block, the
    # conversion behind it.  First, so that a group that is that statement
    # itself keeps its own statements next to it.
    holder = site.home.index(site.holder)
    site.home[holder + 1 : holder + 1] = render(
        f"<acc1>, <acc2> = {finish_helper}(<acc1>, <acc2>, <p>used, {state}, <pivot>)"
    )
    sums = render(
        "\n\n".join(f"<p>{name} = {kind}(0)" for name, kind in integers.items())
        + """

<p>n = cutlass.Int32(0)

<p>used = cutlass.Boolean(False)
"""
    )
    for spare in spares:
        sums.append(statement_from_string(f"{spare} = cutlass.Float64(0)"))
    site.home[holder:holder] = sums
    # The window: placed once, where the pivot is bound (ahead of every
    # loop that starts the sums again, which then keeps the window its
    # earlier trips found) or, without a pivot, ahead of the kernel's
    # statement that holds the sums.
    placed = render(f"<p>{window}, <p>forced = {begin_helper}(<pivot>)")
    if site.pivot is None:
        outermost = kernel.chain(site.holder)[-1]
        index = body.index(outermost)
        body[index:index] = placed
    else:
        bound = kernel.stores[site.pivot][0]
        block = kernel.place(bound).block
        index = block.index(bound) + 1
        block[index:index] = placed
    if group_block is site.block:
        # No trace-time loop: the group is the lane block's own statements.
        stop_index = site.block.index(lane[-1]) + 1
        site.block[stop_index:stop_index] = end
        site.block[0:0] = begin
    elif split is not None:
        # The loop's lanes a few trips at a time: the sums behind every
        # ``every``-th trip, which starts the lists again, and behind the
        # loop for the trips that are left.
        loop, every, trips = split
        assert isinstance(loop.target, ast.Name)
        flush = statement_from_string(
            f"if cutlass.const_expr({loop.target.id} % {every} == {every - 1}):\n    pass"
        )
        assert isinstance(flush, ast.If)
        flush.body = [*end, *render("<p>lanes = []\n\n<p>valids = []")]
        loop.body.append(flush)
        stop_index = group_block.index(group_last) + 1
        if trips % every:
            group_block[stop_index:stop_index] = render(group_call)
        start_index = group_block.index(group_first)
        group_block[start_index:start_index] = begin
    else:
        stop_index = group_block.index(group_last) + 1
        group_block[stop_index:stop_index] = end
        start_index = group_block.index(group_first)
        group_block[start_index:start_index] = begin


_PURE_CALLS = frozenset({_FP64})


def _pure(node: ast.expr) -> bool:
    if isinstance(node, (ast.Name, ast.Constant)):
        return True
    if isinstance(node, ast.BinOp):
        return _pure(node.left) and _pure(node.right)
    if isinstance(node, ast.IfExp):
        return _pure(node.test) and _pure(node.body) and _pure(node.orelse)
    if isinstance(node, ast.Call):
        return (
            call_path_str(node.func) in _PURE_CALLS
            and not node.keywords
            and all(_pure(arg) for arg in node.args)
        )
    return False


def _drop_dead(body: list[ast.stmt], block: list[ast.stmt], read: set[str]) -> None:
    """Drop the bindings of ``block`` that had a reader (``read``) and have
    none any more: the fp64 values only the rewritten sums read."""
    while True:
        kernel = _Kernel(body)
        dead = [
            statement
            for statement in block
            if isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(target := statement.targets[0], ast.Name)
            and target.id in read
            and not kernel.reads.get(target.id)
            and _pure(statement.value)
        ]
        if not dead:
            return
        for statement in dead:
            block.remove(statement)
