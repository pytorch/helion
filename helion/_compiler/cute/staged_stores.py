"""Stage a CTA's scalar stores in shared memory and flush them as packets.

Role: kernel-definition pass (``cute_staged_store``), last.

A pointwise kernel whose loads are contiguous along one tile and whose
stores are contiguous along another (an unfold: ``out[n, k] = x_flat[n + C *
(k - pad)]``) has no thread layout that makes both sides packets.  With the
loads in 16-byte packets (thread = V consecutive ``n`` x every ``k``) a
thread's stores are V scalars ``stride`` elements apart per ``k``, and each
warp-level store instruction touches 32 x V sectors with two bytes each: every
32-byte sector of the output goes to L2 once per element.  Yet the CTA as a
whole writes one contiguous span of the output.  With the knob on, the
threads write their elements into a shared-memory image of that span, meet at
one barrier, and flush the image with 16-byte shared-memory loads and 16-byte
global stores, thread ``t`` taking packets ``t``, ``t + T``, ...: the 32
threads of a warp then write 32 consecutive packets, 512 contiguous bytes, per
store instruction, and each sector goes to L2 once.  (The flush order is the
gain: the same image flushed by each thread's own packets is no faster than
direct stores.)

Several outputs get an image each and share the barrier, here two::

    (_cta_stage + ...).store(value)
    (_cta_stage_1 + ...).store(other)
    cute.arch.sync_threads()
    ...  # the packets of ``_cta_stage``, then those of ``_cta_stage_1``

Soundness.  The pass replaces the kernel's stores only when it proves, for the
generated body and each tensor ``T`` that it stores into:

* Effects.  Every write of the kernel is a scalar ``(T.iterator +
  ...).store(value)`` statement into a tensor argument ``T``, bare or
  alone under an ``if``, and every other call is one the relocation proofs
  call pure or a load (``_is_proven_relocatable_call``), a packed call of
  paired lanes where its name is the generated module's and it reads no
  memory (``effect_free_call``), appends to a trace-time list or is a
  dependent-launch marker: no atomic, barrier, shared memory, packet store
  or early ``return``.  ``T`` is named nowhere
  but in those store addresses, and every other tensor argument the body
  names is proven to share no element with ``T``: no load can observe that
  the stores now land at the end of the CTA.
* Footprint.  The body is run symbolically over the thread block
  (``_Interpreter``): thread indices are arrays over the launch's threads,
  loops with literal trip counts run trip by trip, and a value the threads of
  a CTA share but the CTAs do not (a top-level definition over the block
  index, the tile origins built from it) is an opaque symbol with an integer
  coefficient.  Every store's element offset must be the same combination of
  those symbols plus a per-thread number, and every store mask a conjunction
  of comparisons of such values.  Every integer of the run must stay within
  signed 32 bits, for every thread of every CTA: there neither the kernel's
  32- or 64-bit arithmetic nor a cast between them wraps, so the proof's
  exact integers are the kernel's values.  An unsigned cast is followed
  only as an operand of the division the lowering emits for non-negative
  integers (``Int32(Uint32(a) % Uint32(b))``); any other unsigned value is
  unknown.  The same range holds for what the staged code computes: the
  span's base, the staging test and the flush addresses.  The stores whose
  masks hold in the launch's
  first CTA must write each element of one span ``[lo, lo + L)`` exactly
  once, ``L`` elements a multiple of the 16-byte packet, and all images
  together are within the planners' static shared-memory budget.
* CTAs.  The symbols are evaluated for every CTA of the launch grid, which
  must be static (``PassContext.exact_grid``): a CTA stages when each of its
  masks has the truth it has in the first CTA (a comparison per symbol
  combination), so the same stores fill the same image, and every staging
  CTA's span must start on a 16-byte boundary of ``T``, whose base pointer is
  proven aligned (``cute_tensor_base_is_aligned``).  When every CTA stages,
  the stores that never run are dropped and the kernel has no direct stores
  left; otherwise each store keeps its direct form in the ``else`` of the
  CTA-uniform test (a partial last tile).  Tensors with the same test share it.

The premises on the tensors' layout (the span of a CTA's stores, its start
at every CTA, the range of the indexes) are one function, ``span_layout``,
and the grid's is ``grid_admitted``.  The proof calls them with what it
read off the body; a seed that plants the knob calls them with what the
strides give for the block it plans (``CuteTransposedStoreSeedsHeuristic``),
so that a seed's layout does not pass where the proof declines.

Anything else declines: dynamic shapes (no static grid or strides), an
empty tensor (a grid without a CTA), an output view at an unaligned offset,
an output that may alias an input or another output, a rolled loop the proof
cannot count, an index or a mask operand past 32 bits (an output of 2**31
elements).  The body is then left as it was, so the knob
is inert where the proof fails.

The staged kernel computes the same values and writes the same elements;
only the instruction that writes them changes.  The flush's packets are
plain ``cute.arch.store`` calls emitted after ``lower_packet_store_policy``
has run, so ``cute_store_policy`` does not reach them: they keep the default
cache policy.

Banks.  Shared memory serves a warp instruction one 4-byte word per bank
(32 banks) and cycle, and the image is laid out as the output is: threads
whose elements lie a multiple of 128 bytes apart store into one bank.  A
layout change whose rows are 112 bytes long puts every eighth row there, so
the packet threads that sit side by side to read whole cache lines (their
packets 8 or 16 rows apart) each wait for all the others, with every
store.  ``_bank_spread`` then lays the image out with a gap: ``pad``
elements, a whole number of packets, after every ``period`` elements, the
distance of the stores that collide, also a whole number of packets.  A
packet of the span is still one aligned packet of the image, at ``p + (pad
// width) * (p // (period // width))`` for packet ``p``, which is what the
flush loads; and a store adds ``pad * ((offset - lo) // period)`` to its
image index, spelled without a division as an integer combination of the
thread index and the counted loops' variables that the proof fits per store
statement and checks for every thread and every execution of the
statement.  It fails closed: the image keeps the output's layout when no
gap of one, two or four packets lowers the conflicts, when one of those
terms has no such spelling, when the padded image passes the shared-memory
budget or when the stores are too many to simulate.
"""

from __future__ import annotations

import ast
import dataclasses
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import TypeAlias
from typing import cast

import numpy as np

from ..ast_extension import statement_from_string
from ._ast_pass_utils import _is_proven_relocatable_call
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import deep_clone
from ._ast_pass_utils import names_stored_or_deleted
from ._ast_pass_utils import statement_lists
from .emitters.lane_packets import _CUTE_VECTOR_UNROLL_CARRIER
from .half_extremum_folds import HELPER as HALF_FOLD_HELPER
from .half_extremum_folds import loaded_packets
from .literal_offset_loads import _stride_reference
from .packet_access import is_store_call
from .packet_access import match_packet_access
from .packet_access import vector_type_source
from .pair_lane_math import PACKED_LANE_CALLS
from .pair_lane_math import _kernel_forms
from .scalar_integer import _INTEGER_CASTS

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Mapping
    from collections.abc import Sequence

    import torch

# The flush moves 16-byte packets: the widest store every target takes in one
# instruction, and half a 32-byte sector.
PACKET_BYTES = 16
# Statements the proof runs (each over arrays of the launch's threads) and
# CTAs it evaluates the CTA-uniform symbols for, before it gives up.
_MAX_STEPS = 1 << 16
_MAX_BLOCKS = 1 << 22
_LOOP_CALLS = frozenset({"range", "cutlass.range", "cutlass.range_constexpr"})
# The programmatic-dependent-launch markers (``cute_pdl``): they order this
# grid against the grids before and after it, whose own waits return only
# once this grid has completed, flush included.
_PDL_CALLS = frozenset(
    {"cute.arch.griddepcontrol_wait", "cute.arch.griddepcontrol_launch_dependents"}
)
_COMPARISONS: dict[type[ast.cmpop], str] = {
    ast.Lt: "lt",
    ast.LtE: "le",
    ast.Gt: "gt",
    ast.GtE: "ge",
}
_OPERATOR_COMPARISONS = {f"operator.{name}": name for name in _COMPARISONS.values()}
# The casts the proof follows: the signed ones.  Arithmetic on an unsigned
# value wraps where the proof's integers go negative (``Uint32(0) - 1``), so
# an unsigned cast is an unknown value, but for the operands of the division
# the lowering emits for non-negative integers (``_exact_quotient``).
_SIGNED_CASTS = frozenset({"cutlass.Int32", "cutlass.Int64"})
assert _SIGNED_CASTS < _INTEGER_CASTS
# The proof computes exact integers; the kernel computes in 32 or 64 bits.
# Inside this range neither width's arithmetic nor a cast between them wraps,
# so every value the proof computes must stay in it (and no tensor of
# ``INDEX_LIMIT`` elements can be staged or gathered from).
INDEX_LIMIT = 1 << 31
_INDEX_RANGE = (-INDEX_LIMIT, INDEX_LIMIT)

# Shared memory: 32 banks of 4-byte words, a warp of 32 threads.
_SMEM_BANKS = 32
_SMEM_WORD_BYTES = 4
_WARP_THREADS = 32
# The gaps ``_bank_spread`` tries, in packets (4, 8 and 16 banks: room for
# 8, 4 and 2 groups of stores that many words wide), the candidate periods
# it keeps (the shortest distances of colliding stores) and the store
# executions x threads it simulates before it gives up.
_SPREAD_PAD_PACKETS = (1, 2, 4)
_SPREAD_PERIODS = 4
_MAX_SPREAD_CELLS = 1 << 22

_Number = np.ndarray | int


class _Decline(Exception):
    """The proof failed: the kernel keeps its direct stores."""


@dataclasses.dataclass(frozen=True)
class _Affine:
    """``const + sum(coefficient * symbol)``: ``const`` an integer per thread
    of the launch (an ``int`` when every thread holds the same) and the
    symbols the CTA-uniform values (``_Interpreter.symbols``) by name, with
    nonzero integer coefficients, sorted."""

    const: _Number
    symbols: tuple[tuple[str, int], ...] = ()

    def scaled(self, factor: int) -> _Affine:
        return _Affine(
            self.const * factor,
            tuple((name, value * factor) for name, value in self.symbols if factor),
        )

    def plus(self, other: _Affine, sign: int = 1) -> _Affine:
        symbols = dict(self.symbols)
        for name, value in other.symbols:
            symbols[name] = symbols.get(name, 0) + sign * value
        return _Affine(
            self.const + sign * other.const,
            tuple(sorted((name, value) for name, value in symbols.items() if value)),
        )


@dataclasses.dataclass(frozen=True)
class _Bound:
    """One comparison, ``value < 0`` (``less``) or ``value >= 0``, whose
    ``value`` holds a CTA-uniform symbol."""

    value: _Affine
    less: bool


# A mask: the conjunction of its items, each a ``_Bound`` or a truth value
# per thread (a ``bool`` when the threads agree).
_Mask = tuple[object, ...]
_Value = _Affine | _Mask | None


@dataclasses.dataclass(frozen=True)
class _Symbol:
    """A top-level definition ``name = definition`` the threads of a CTA
    share: pure integer arithmetic over the block index, static constants and
    earlier such values (``inputs``: what each name it reads held)."""

    name: str
    definition: ast.expr
    inputs: Mapping[str, _Affine]
    position: int


@dataclasses.dataclass(frozen=True)
class _Instance:
    """One execution of a store statement by every thread: the element offset
    from the tensor's base, the mask it ran under, and the variables of the
    counted loops around it that still hold their trip's value, with that
    value."""

    site: ast.Expr
    offset: _Affine
    mask: _Mask
    loops: tuple[tuple[str, int], ...] = ()


def _index_axis(node: ast.AST, call: str) -> int | None:
    """``k`` of ``call()[k]``, ``call`` one of ``cute.arch.block_idx`` and
    ``cute.arch.thread_idx``."""
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Call)
        and call_path_str(node.value.func) == call
        and not node.value.args
        and not node.value.keywords
        and isinstance(node.slice, ast.Constant)
        and type(node.slice.value) is int
        and 0 <= node.slice.value < 3
    ):
        return node.slice.value
    return None


def _axis_indices(dims: tuple[int, int, int]) -> list[np.ndarray]:
    """The index along each axis of an ``(x, y, z)`` launch shape, as arrays
    that broadcast to ``[z, y, x]``: flattened, the linear index."""
    x, y, z = dims
    return [
        np.arange(x, dtype=np.int64).reshape(1, 1, x),
        np.arange(y, dtype=np.int64).reshape(1, y, 1),
        np.arange(z, dtype=np.int64).reshape(z, 1, 1),
    ]


def _cast_operand(node: ast.AST, casts: Collection[str]) -> ast.expr | None:
    """The argument of ``cutlass.T(argument)`` for a ``T`` of ``casts``."""
    if (
        isinstance(node, ast.Call)
        and call_path_str(node.func) in casts
        and len(node.args) == 1
        and not node.keywords
    ):
        return node.args[0]
    return None


def _cast_argument(node: ast.AST) -> ast.expr | None:
    """What a signed integer cast ``cutlass.Int32(argument)`` converts: its
    argument, an unsigned division in it as the exact one
    (``_exact_quotient``)."""
    argument = _cast_operand(node, _SIGNED_CASTS)
    return None if argument is None else _exact_quotient(argument)


def _exact_quotient(node: ast.expr) -> ast.expr:
    """``a // b`` for ``cutlass.Uint32(a) // cutlass.Uint32(b)`` (and ``%``)
    under a signed cast, any other ``node`` as it is: the unsigned division
    the lowering emits for non-negative integers, which is the exact one for
    the operands the proof divides (non-negative by positive, within
    ``_INDEX_RANGE``).  An unsigned value used any other way stays unknown."""
    if not (
        isinstance(node, ast.BinOp) and isinstance(node.op, (ast.FloorDiv, ast.Mod))
    ):
        return node
    unsigned = _INTEGER_CASTS - _SIGNED_CASTS
    left = _cast_operand(node.left, unsigned)
    right = _cast_operand(node.right, unsigned)
    return ast.BinOp(
        left=node.left if left is None else left,
        op=node.op,
        right=node.right if right is None else right,
    )


def _in_range(value: _Number, bounds: tuple[int, int]) -> bool:
    low, high = bounds
    return bool(np.all(np.asarray(value) >= low) and np.all(np.asarray(value) < high))


def _floor_divide(left: _Number, right: _Number, op: ast.operator) -> _Number | None:
    """``left // right`` or ``left % right`` of non-negative integers by
    positive ones, where the floored and the truncated forms agree."""
    if not (np.all(np.asarray(right) > 0) and np.all(np.asarray(left) >= 0)):
        return None
    return left // right if isinstance(op, ast.FloorDiv) else left % right


def _pointer_terms(pointer: ast.expr, tensor: str) -> list[ast.expr] | None:
    """The addends of a scalar address ``tensor.iterator + a + b ...`` (none
    for a rank-0 tensor's bare ``tensor.iterator``)."""
    terms: list[ast.expr] = []
    node = pointer
    while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        terms.append(node.right)
        node = node.left
    if call_path_str(node) != f"{tensor}.iterator":
        return None
    return terms[::-1]


class _Interpreter:
    """Run a kernel body for every thread of one CTA at once (the module
    docstring's footprint proof), collecting each execution of a store
    statement of ``sites``."""

    def __init__(
        self,
        *,
        tensor: str,
        sites: Collection[int],
        strides: Mapping[tuple[str, int], int],
        constexpr_values: Mapping[str, int],
        thread_block_dims: tuple[int, int, int],
    ) -> None:
        self.tensor = tensor
        self.sites = sites
        self.strides = strides
        self.constexpr_values = constexpr_values
        # Thread arrays are ``[z, y, x]``: flattened, the linear thread id.
        self.shape = thread_block_dims[::-1]
        self.thread_index = _axis_indices(thread_block_dims)
        self.env: dict[str, _Value] = {}
        self.symbols: dict[str, _Symbol] = {}
        # Symbols whose name a later statement assigned again: the name no
        # longer holds the symbol's value.
        self.rebound: set[str] = set()
        self.instances: list[_Instance] = []
        # Per combination of symbols, the least and the largest per-thread
        # part of the values computed over it: with the symbols' values at
        # every CTA, the range those values span (``_prove`` checks it).
        self.spans: dict[tuple[tuple[str, int], ...], list[int]] = {}
        self.steps = 0
        self.depth = 0
        self.position = 0
        # The counted loops being run, outermost first: variable and trip.
        self.loops: list[tuple[str, int]] = []

    # ---------------------------------------------------------------- values

    def eval(self, node: ast.AST) -> _Value:
        """The value of ``node``, an integer only while it cannot wrap: one
        that leaves ``_INDEX_RANGE`` is unknown, and one over CTA-uniform
        symbols is held to the range at every CTA (``self.spans``)."""
        value = self.evaluate(node)
        return self.held(value) if isinstance(value, _Affine) else value

    def held(self, value: _Affine) -> _Affine | None:
        """``value`` while it stays in ``_INDEX_RANGE``: checked here without
        symbols, recorded in ``self.spans`` for ``_prove`` with them."""
        low, high = int(np.min(value.const)), int(np.max(value.const))
        if not value.symbols:
            return value if _INDEX_RANGE[0] <= low and high < _INDEX_RANGE[1] else None
        span = self.spans.setdefault(value.symbols, [low, high])
        span[0] = min(span[0], low)
        span[1] = max(span[1], high)
        return value

    def evaluate(self, node: ast.AST) -> _Value:
        if isinstance(node, ast.Constant):
            if type(node.value) is bool:
                return (node.value,)
            return _Affine(node.value) if type(node.value) is int else None
        if isinstance(node, ast.Name):
            if node.id in self.env:
                return self.env[node.id]
            value = self.constexpr_values.get(node.id)
            return None if value is None else _Affine(value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            operand = self.eval(node.operand)
            return operand.scaled(-1) if isinstance(operand, _Affine) else None
        if isinstance(node, ast.BinOp):
            return self.binary(node)
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            return self.conjunction([self.eval(value) for value in node.values])
        if isinstance(node, ast.Compare):
            name = next(
                (
                    name
                    for kind, name in _COMPARISONS.items()
                    if len(node.ops) == 1 and isinstance(node.ops[0], kind)
                ),
                None,
            )
            if name is None:
                return None
            return self.compare(name, node.left, node.comparators[0])
        if isinstance(node, ast.Subscript):
            axis = _index_axis(node, "cute.arch.thread_idx")
            if axis is not None:
                return _Affine(self.thread_index[axis])
            stride = _stride_reference(node)
            if stride is not None and stride in self.strides:
                return _Affine(self.strides[stride])
            return None
        if isinstance(node, ast.Call):
            converted = _cast_argument(node)
            if converted is not None:
                # A signed conversion keeps a value of ``_INDEX_RANGE``,
                # which ``eval`` holds every value to.
                value = self.eval(converted)
                return value if isinstance(value, _Affine) else None
            name = call_path_str(node.func)
            if name in _OPERATOR_COMPARISONS and len(node.args) == 2:
                return self.compare(_OPERATOR_COMPARISONS[name], *node.args)
            if name == "_cute_python_mod" and len(node.args) == 2:
                return self.binary(
                    ast.BinOp(left=node.args[0], op=ast.Mod(), right=node.args[1]),
                    floored_mod=True,
                )
        return None

    def binary(self, node: ast.BinOp, *, floored_mod: bool = False) -> _Value:
        left = self.eval(node.left)
        right = self.eval(node.right)
        if isinstance(node.op, ast.BitAnd) and not (
            isinstance(left, _Affine) and isinstance(right, _Affine)
        ):
            return self.conjunction([left, right])
        if not isinstance(left, _Affine) or not isinstance(right, _Affine):
            return None
        if isinstance(node.op, ast.Add):
            return left.plus(right)
        if isinstance(node.op, ast.Sub):
            return left.plus(right, -1)
        if isinstance(node.op, ast.Mult):
            if right.symbols:
                left, right = right, left
            if right.symbols or (left.symbols and not isinstance(right.const, int)):
                return None
            if left.symbols:
                return left.scaled(cast("int", right.const))
            return _Affine(left.const * right.const)
        if isinstance(node.op, (ast.FloorDiv, ast.Mod)):
            if right.symbols:
                return None
            if left.symbols:
                # Floored ``//`` (``floordivsi``) and ``_cute_python_mod``
                # allow pulling exact multiples of ``d > 0`` out for any
                # integer symbol values, whereas raw ``%`` lowers to truncating
                # ``arith.remsi`` and must not apply when symbols can be < 0.
                if (
                    (isinstance(node.op, ast.FloorDiv) or floored_mod)
                    and isinstance(right.const, int)
                    and right.const > 0
                    and all(c % right.const == 0 for _, c in left.symbols)
                ):
                    value = _floor_divide(left.const, right.const, node.op)
                    if value is None:
                        return None
                    if isinstance(node.op, ast.Mod):
                        return _Affine(value)
                    return _Affine(
                        value,
                        tuple((name, c // right.const) for name, c in left.symbols),
                    )
                return None
            value = _floor_divide(left.const, right.const, node.op)
            return None if value is None else _Affine(value)
        return None

    def conjunction(self, values: Sequence[_Value]) -> _Value:
        items: list[object] = []
        for value in values:
            if not isinstance(value, tuple):
                return None
            items.extend(value)
        return tuple(items)

    def compare(self, name: str, left: ast.AST, right: ast.AST) -> _Value:
        lhs = self.eval(left)
        rhs = self.eval(right)
        if not isinstance(lhs, _Affine) or not isinstance(rhs, _Affine):
            return None
        # ``a < b`` and ``a >= b`` are tests of ``a - b``; ``a > b`` and
        # ``a <= b`` of ``b - a``.
        difference = lhs.plus(rhs, -1) if name in ("lt", "ge") else rhs.plus(lhs, -1)
        less = name in ("lt", "gt")
        if difference.symbols:
            return (_Bound(difference, less),)
        truth = difference.const < 0 if less else difference.const >= 0
        return (bool(truth) if isinstance(truth, (bool, np.bool_)) else truth,)

    def uniform(self, node: ast.AST) -> bool:
        """Whether ``node`` is integer arithmetic every thread of a CTA
        evaluates alike: over the block index, static constants and names
        holding such values."""
        if isinstance(node, ast.Constant):
            return type(node.value) is int
        if isinstance(node, ast.Name):
            if node.id in self.env:
                value = self.env[node.id]
                return isinstance(value, _Affine) and isinstance(value.const, int)
            return node.id in self.constexpr_values
        if isinstance(node, ast.BinOp):
            return (
                isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod))
                and self.uniform(node.left)
                and self.uniform(node.right)
            )
        converted = _cast_argument(node)
        if converted is not None:
            return self.uniform(converted)
        if (
            isinstance(node, ast.Call)
            and call_path_str(node.func) == "_cute_python_mod"
            and len(node.args) == 2
            and not node.keywords
        ):
            return self.uniform(node.args[0]) and self.uniform(node.args[1])
        return _index_axis(node, "cute.arch.block_idx") is not None

    # ------------------------------------------------------------ statements

    def run(self, body: Sequence[ast.stmt]) -> None:
        for position, statement in enumerate(body):
            self.position = position
            self.execute(statement)

    def bind(self, name: str, value: _Value) -> None:
        if name in self.symbols:
            self.rebound.add(name)
        self.env[name] = value

    def forget(self, statement: ast.AST) -> None:
        for name in names_stored_or_deleted(statement):
            self.bind(name, None)

    def holds_site(self, statement: ast.AST) -> bool:
        return any(id(node) in self.sites for node in ast.walk(statement))

    def step(self) -> None:
        self.steps += 1
        if self.steps > _MAX_STEPS:
            raise _Decline

    def execute(self, statement: ast.stmt) -> None:
        self.step()
        if isinstance(statement, ast.Pass):
            return
        if isinstance(statement, ast.Expr):
            if id(statement) in self.sites:
                self.record(statement, ())
            return
        if isinstance(statement, ast.Assign):
            target = statement.targets[0] if len(statement.targets) == 1 else None
            if not isinstance(target, ast.Name):
                self.forget(statement)
                return
            value = self.eval(statement.value)
            if (
                value is None
                and self.depth == 0
                and target.id not in self.symbols
                and self.uniform(statement.value)
            ):
                # Shared by the CTA's threads, different between CTAs: a
                # symbol by its name (a name defined twice stays unknown).
                inputs = {
                    node.id: cast("_Affine", self.env[node.id])
                    for node in ast.walk(statement.value)
                    if isinstance(node, ast.Name) and node.id in self.env
                }
                self.env[target.id] = _Affine(0, ((target.id, 1),))
                self.symbols[target.id] = _Symbol(
                    target.id, statement.value, inputs, self.position
                )
                return
            self.bind(target.id, value)
            return
        if isinstance(statement, ast.For):
            self.loop(statement)
            return
        if isinstance(statement, ast.If):
            self.branch(statement)
            return
        if isinstance(statement, ast.AugAssign):
            self.forget(statement)
            return
        raise _Decline

    def trips(self, loop: ast.For) -> range | None:
        """The values ``loop`` counts through when its bounds are static."""
        call = loop.iter
        if (
            loop.orelse
            or not isinstance(loop.target, ast.Name)
            or not isinstance(call, ast.Call)
            or call_path_str(call.func) not in _LOOP_CALLS
            or call.keywords
            or not 1 <= len(call.args) <= 3
        ):
            return None
        bounds: list[int] = []
        for argument in call.args:
            value = self.eval(argument)
            if not (
                isinstance(value, _Affine)
                and not value.symbols
                and isinstance(value.const, int)
            ):
                return None
            bounds.append(value.const)
        if len(bounds) == 3 and bounds[2] == 0:
            return None
        return range(*bounds)

    def loop(self, loop: ast.For) -> None:
        trips = self.trips(loop)
        if trips is None:
            if self.holds_site(loop):
                raise _Decline
            self.forget(loop)
            return
        assert isinstance(loop.target, ast.Name)
        self.depth += 1
        self.loops.append((loop.target.id, 0))
        for value in trips:
            self.bind(loop.target.id, _Affine(value))
            self.loops[-1] = (loop.target.id, value)
            for statement in loop.body:
                self.execute(statement)
        self.loops.pop()
        self.depth -= 1

    def branch(self, branch: ast.If) -> None:
        mask = self.eval(branch.test)
        taken = self.decided(mask)
        if taken is not None:
            self.depth += 1
            for statement in branch.body if taken else branch.orelse:
                self.execute(statement)
            self.depth -= 1
            return
        stores = [stmt for stmt in branch.body if not isinstance(stmt, ast.Pass)]
        if (
            isinstance(mask, tuple)
            and stores
            and all(id(stmt) in self.sites for stmt in stores)
            and all(isinstance(stmt, ast.Pass) for stmt in branch.orelse)
        ):
            for store in stores:
                self.record(cast("ast.Expr", store), mask)
            return
        if self.holds_site(branch):
            raise _Decline
        self.forget(branch)

    def decided(self, mask: _Value) -> bool | None:
        """The truth of ``mask`` when every thread of every CTA agrees on it."""
        if not isinstance(mask, tuple):
            return None
        truths = [item for item in mask if not isinstance(item, _Bound)]
        if any(not np.any(item) for item in truths):
            return False
        if len(truths) == len(mask) and all(np.all(item) for item in truths):
            return True
        return None

    def record(self, site: ast.Expr, mask: _Mask) -> None:
        call = cast("ast.Call", site.value)
        terms = _pointer_terms(cast("ast.Attribute", call.func).value, self.tensor)
        if terms is None:
            raise _Decline
        offset = _Affine(0)
        for term in terms:
            value = self.eval(term)
            if not isinstance(value, _Affine):
                raise _Decline
            offset = offset.plus(value)
        # A loop variable the body assigned again (to another integer, a
        # symbol or a value per thread), or an inner loop of the same name,
        # no longer holds the trip the list says.
        holding: dict[str, int] = {}
        for name, value in self.loops:
            holding.pop(name, None)
            held = self.env.get(name)
            if (
                isinstance(held, _Affine)
                and not held.symbols
                and isinstance(held.const, int)
                and held.const == value
            ):
                holding[name] = value
        self.instances.append(_Instance(site, offset, mask, tuple(holding.items())))


class _Grid:
    """The values of the CTA-uniform symbols at every CTA of a static grid."""

    def __init__(
        self,
        symbols: Mapping[str, _Symbol],
        constexpr_values: Mapping[str, int],
        block_grid_dims: tuple[int, int, int],
    ) -> None:
        self.symbols = symbols
        self.constexpr_values = constexpr_values
        self.shape = block_grid_dims[::-1]
        self.block_index = _axis_indices(block_grid_dims)
        self.values: dict[str, np.ndarray] = {}
        self.combinations: dict[tuple[tuple[str, int], ...], np.ndarray] = {}

    def symbol(self, name: str) -> np.ndarray:
        if name not in self.values:
            symbol = self.symbols[name]
            value = self.eval(symbol.definition, symbol)
            if value is None:
                raise _Decline
            self.values[name] = np.broadcast_to(
                np.asarray(value, dtype=np.int64), self.shape
            )
        return self.values[name]

    def combination(self, symbols: tuple[tuple[str, int], ...]) -> np.ndarray:
        """``sum(coefficient * symbol)`` at every CTA (computed once)."""
        if symbols not in self.combinations:
            total = np.zeros(self.shape, dtype=np.int64)
            for name, coefficient in symbols:
                total = total + coefficient * self.symbol(name)
            self.combinations[symbols] = total
        return self.combinations[symbols]

    def eval(self, node: ast.AST, symbol: _Symbol) -> _Number | None:
        """``node`` of ``symbol``'s definition at every CTA, None where a
        value leaves ``_INDEX_RANGE`` (as ``_Interpreter.eval``)."""
        value = self.evaluate(node, symbol)
        return value if value is not None and _in_range(value, _INDEX_RANGE) else None

    def evaluate(self, node: ast.AST, symbol: _Symbol) -> _Number | None:
        if isinstance(node, ast.Constant):
            # ``_Interpreter.uniform`` admitted integer constants only.
            return cast("int", node.value)
        if isinstance(node, ast.Name):
            if node.id in symbol.inputs:
                held = symbol.inputs[node.id]
                return held.const + self.combination(held.symbols)
            return self.constexpr_values[node.id]
        axis = _index_axis(node, "cute.arch.block_idx")
        if axis is not None:
            return self.block_index[axis]
        converted = _cast_argument(node)
        if converted is not None:
            return self.eval(converted, symbol)
        if (
            isinstance(node, ast.Call)
            and call_path_str(node.func) == "_cute_python_mod"
            and len(node.args) == 2
            and not node.keywords
        ):
            left = self.eval(node.args[0], symbol)
            right = self.eval(node.args[1], symbol)
            if left is None or right is None:
                return None
            return _floor_divide(left, right, ast.Mod())
        assert isinstance(node, ast.BinOp)
        left = self.eval(node.left, symbol)
        right = self.eval(node.right, symbol)
        if left is None or right is None:
            return None
        if isinstance(node.op, (ast.FloorDiv, ast.Mod)):
            return _floor_divide(left, right, node.op)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        return left * right


@dataclasses.dataclass(frozen=True)
class _Spread:
    """A gap of ``pad`` elements after every ``period`` elements of the image
    (``_bank_spread``), and per staged store statement (by ``id``) the source
    of ``(offset - lo) // period`` at that statement."""

    period: int
    pad: int
    groups: Mapping[int, str]


# A combination of CTA-uniform symbols and the range that it has to lie in.
_Range: TypeAlias = "tuple[tuple[tuple[str, int], ...], int | None, int | None]"


@dataclasses.dataclass(frozen=True)
class _Plan:
    """What the proof found: the store statements to stage, the span they
    fill (``lo``: its first element less the CTA-uniform part ``symbols`` of
    every offset; ``length`` elements), the position in the body of the
    first statement that holds a staged store (``first_site``), the
    CTA-uniform test of a CTA that stages (``guard``; none when every CTA
    does), and the image's gaps (``spread``; none when it keeps the span's
    layout)."""

    staged: tuple[ast.Expr, ...]
    skipped: tuple[ast.Expr, ...]
    first_site: int
    symbols: tuple[tuple[str, int], ...]
    lo: int
    length: int
    guard: tuple[_Range, ...]
    spread: _Spread | None

    @property
    def image(self) -> int:
        """The elements of the image, gaps included."""
        if self.spread is None:
            return self.length
        return self.length + self.spread.pad * ((self.length - 1) // self.spread.period)


class _Image(NamedTuple):
    """The names in the staged code: the image of a tensor, the tensor's element that
    the image begins with, and the test of a CTA that stages it (None if all do)."""

    stage: str
    base: str
    full: str | None


def lane_pair_packets(
    body: Sequence[ast.stmt], parameters: Collection[str]
) -> frozenset[str] | None:
    """What ``effect_free_call`` needs of the kernel ``body`` before it takes
    a packed call of paired lanes, which it knows by name alone: None where
    such a name need not be the generated module's, otherwise the names of
    the body's loaded packets.

    The names are the module's in a body the pairing takes
    (``pair_lane_math._kernel_forms``): one that binds names by plain
    assignments, loops and lambdas only, and in which neither a statement
    nor one of the kernel's ``parameters`` binds a name that pass reads or
    writes as the module's (``binds_module_name``: ``cute``, the pairs'
    helpers, the packet loads).  The pairing makes that check ahead of its
    own rewrite.  The two staging passes run apart from it, on the body the
    passes between left, and the half fold makes no such check, so they
    make it themselves: where ``_cute_exp_f32x2_parts`` is a local name for
    ``cute.arch.lane_idx``, a call of it is no register arithmetic.  (The
    pipeline's other condition on the pairing, a host function that has no
    such name, needs no check here: for a kernel that fails it the pipeline
    runs neither of the two passes, so no body holds a call of their
    helpers.)  The packets are those of
    ``half_extremum_folds.loaded_packets``, and none where one of them is a
    parameter: a parameter holds the caller's value until the body binds
    it, and so does every name bound from it meanwhile.  A lambda's
    parameter is no packet either: it is whatever the lambda is called
    with."""
    statements = list(body)
    known = frozenset(parameters)
    if not _kernel_forms(statements, known):
        return None
    loaded = loaded_packets(statements)
    if loaded & known:
        return frozenset()
    return loaded - {
        node.arg
        for statement in statements
        for node in ast.walk(statement)
        if isinstance(node, ast.arg)
    }


def effect_free_call(call: ast.Call, packets: frozenset[str] | None) -> bool:
    """Whether the effects proofs of this pass and of ``stage_cta_loads``
    take ``call`` for a load or a value of its operands: a call the
    relocation proofs call pure or a load, or a packed call that the lane
    pairs of ``cute_pair_lane_math`` put in place of such code
    (``pair_lane_math.PACKED_LANE_CALLS``).  The pairs run ahead of the two
    passes and are on unless a config says otherwise, so a kernel whose
    scalar lanes stage has to stage with paired ones.

    ``packets`` is ``lane_pair_packets`` of the body that holds ``call``,
    and no packed call is taken where it is None.  The half fold's helper is
    taken only for a first argument among ``packets``, which is what the
    fold gives it: the helper reads that argument lane by lane, and for a
    tensor that is a load the proofs do not count among the kernel's reads
    (they count the load that binds a packet)."""
    name = call_path_str(call.func)
    if packets is not None and name in PACKED_LANE_CALLS:
        if name != HALF_FOLD_HELPER:
            return True
        if (
            call.args
            and isinstance(call.args[0], ast.Name)
            and call.args[0].id in packets
        ):
            return True
    return _is_proven_relocatable_call(call, allow_load=True)


def _store_sites(
    body: Sequence[ast.stmt], tensors: Collection[str], parameters: Collection[str]
) -> dict[str, list[ast.Expr]]:
    """The tensors the kernel writes, each with its store statements (the
    effects proof of the module docstring), else ``_Decline``."""
    sites: dict[str, list[ast.Expr]] = {}
    pointers: dict[str, set[int]] = {}
    loop_calls: set[int] = set()
    for statement in ast.walk(ast.Module(body=list(body), type_ignores=[])):
        if isinstance(
            statement,
            (ast.Return, ast.While, ast.With, ast.Try, ast.Break, ast.Continue),
        ):
            raise _Decline
        if isinstance(statement, ast.For) and isinstance(statement.iter, ast.Call):
            if call_path_str(statement.iter.func) in _LOOP_CALLS:
                loop_calls.add(id(statement.iter))
        if not isinstance(statement, ast.Expr):
            continue
        access = match_packet_access(statement.value)
        if access is None or access.kind != "store":
            continue
        root = access.pointer
        while isinstance(root, ast.BinOp) and isinstance(root.op, ast.Add):
            root = root.left
        name = call_path_str(root)
        if name is None or not name.endswith(".iterator"):
            raise _Decline
        name = name.removesuffix(".iterator")
        if name not in tensors:
            raise _Decline
        sites.setdefault(name, []).append(statement)
        pointers.setdefault(name, set()).update(
            id(node) for node in ast.walk(access.pointer)
        )
    if not sites:
        raise _Decline
    stores = {id(site.value) for stored in sites.values() for site in stored}
    # Trace-time lists (the loads a lane unroll issues first): appending a
    # value to one touches no memory.
    trace_lists = {
        node.targets[0].id
        for statement in body
        for node in ast.walk(statement)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.List)
        and not node.value.elts
    } - set(tensors)
    exempt = stores | loop_calls
    packets = lane_pair_packets(body, parameters)
    for statement in body:
        for node in ast.walk(statement):
            if isinstance(node, ast.Call) and id(node) not in exempt:
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "append"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in trace_lists
                    and len(node.args) == 1
                    and not node.keywords
                ):
                    continue
                if call_path_str(node.func) in _PDL_CALLS:
                    continue
                if is_store_call(node) or not effect_free_call(node, packets):
                    raise _Decline
            elif isinstance(node, ast.Name) and node.id in sites:
                if id(node) not in pointers[node.id]:
                    raise _Decline
            elif isinstance(node, ast.Attribute) and node.attr == "iterator":
                if not (isinstance(node.value, ast.Name) and node.value.id in tensors):
                    raise _Decline
            elif isinstance(node, ast.Subscript) and not isinstance(node.ctx, ast.Load):
                if isinstance(node.value, ast.Name) and node.value.id in tensors:
                    raise _Decline
    return sites


def grid_admitted(blocks: int) -> bool:
    """Whether the staged store takes a launch grid of ``blocks`` CTAs: it
    has a first CTA, whose stores are the image, and no more CTAs than the
    proof evaluates the symbols for."""
    return 0 < blocks <= _MAX_BLOCKS


def span_layout(
    elements: np.ndarray,
    origins: Sequence[np.ndarray],
    indexes: Sequence[int],
    *,
    itemsize: int,
    smem_budget: int,
) -> tuple[int, int] | None:
    """The staged store's premises on the layout of the stored tensor and on
    the range of the kernel's indexes: the span ``(lo, length)`` that the
    stores of one CTA fill, or None where a premise fails.

    One function for the two that ask.  The proof (``_prove``) reads the
    arguments off a generated body; a seed that plants ``cute_staged_store``
    (``CuteTransposedStoreSeedsHeuristic``) forms them from the tensors'
    strides and the block it plans, before any body exists.  A layout the
    proof declines is then one the seed declines: neither keeps a copy of
    the other's conditions.

    - ``elements``, the element offsets that the stores of one CTA write:
      every element of one span exactly once, a whole number of 16-byte
      packets, within ``smem_budget``;
    - ``origins``, what a CTA adds to those offsets, as arrays of which a
      CTA takes one entry each (the proof passes one array over its staging
      CTAs, a seed one array per tile): every CTA's span starts on a
      16-byte boundary of the tensor, whose base the caller proves aligned;
    - ``indexes``, extremes of the integers the kernel forms: they and the
      bounds of the first and the last span stay within signed 32 bits.
    """
    lo = int(elements.min())
    length = int(elements.size)
    if (
        int(elements.max()) - lo + 1 != length
        or np.unique(elements).size != length
        or (length * itemsize) % PACKET_BYTES
        or length * itemsize > smem_budget
    ):
        return None
    start = lo * itemsize
    first = last = lo
    for origin in origins:
        residues = np.unique((origin * itemsize) % PACKET_BYTES)
        if residues.size != 1:
            return None
        start += int(residues[0])
        first += int(origin.min())
        last += int(origin.max())
    if start % PACKET_BYTES:
        return None
    if not _in_range(np.asarray([*indexes, first, last + length]), _INDEX_RANGE):
        return None
    return lo, length


def _prove(
    body: Sequence[ast.stmt],
    *,
    tensor: str,
    sites: Sequence[ast.Expr],
    itemsize: int,
    strides: Mapping[tuple[str, int], int],
    constexpr_values: Mapping[str, int],
    thread_block_dims: tuple[int, int, int],
    block_grid_dims: tuple[int, int, int],
    smem_budget: int,
) -> tuple[_Plan, list[tuple[_Instance, np.ndarray]]]:
    """The plan of ``tensor``'s stores, without gaps in its image (``_with_gaps``), and
    the store executions of the CTA that it is read from."""
    interpreter = _Interpreter(
        tensor=tensor,
        sites={id(site) for site in sites},
        strides=strides,
        constexpr_values=constexpr_values,
        thread_block_dims=thread_block_dims,
    )
    interpreter.run(body)
    instances = interpreter.instances
    if not instances:
        raise _Decline
    symbols = instances[0].offset.symbols
    if any(instance.offset.symbols != symbols for instance in instances):
        raise _Decline
    grid = _Grid(interpreter.symbols, constexpr_values, block_grid_dims)
    # The extremes of the integers of the run, over the grid's CTAs.
    indexes: list[int] = []
    for combination, (low, high) in interpreter.spans.items():
        values = grid.combination(combination)
        indexes += [int(values.min()) + low, int(values.max()) + high]
    shape = interpreter.shape

    def at_first_cta(bound: _Bound) -> np.ndarray:
        value = bound.value.const + int(grid.combination(bound.value.symbols).flat[0])
        return np.broadcast_to(value < 0 if bound.less else value >= 0, shape)

    # The stores of the launch's first CTA: the image every staging CTA fills.
    offsets: list[np.ndarray] = []
    executions: list[tuple[_Instance, np.ndarray]] = []
    staged: dict[int, ast.Expr] = {}
    # Per combination of symbols ``s``, the range ``low <= s < high`` in which
    # every mask has its truth of the first CTA.
    ranges: dict[tuple[tuple[str, int], ...], list[int | None]] = {}
    for instance in instances:
        # Threads a symbol-free item masks off store in no CTA.
        live = np.ones(shape, dtype=bool)
        for item in instance.mask:
            if not isinstance(item, _Bound):
                live = live & np.broadcast_to(np.asarray(item, dtype=bool), shape)
        stores = live
        for item in instance.mask:
            if not isinstance(item, _Bound):
                continue
            truth = at_first_cta(item)
            stores = stores & truth
            # ``value = const + s``: ``const + s < 0`` iff ``s < -const``.
            threshold = np.broadcast_to(-np.asarray(item.value.const), shape)
            low, high = ranges.setdefault(item.value.symbols, [None, None])
            for holds in (True, False):
                selected = threshold[live & (truth == holds)]
                if not selected.size:
                    continue
                if item.less == holds:
                    # ``s < threshold`` for each of these threads.
                    bound = int(selected.min())
                    high = bound if high is None else min(high, bound)
                else:
                    bound = int(selected.max())
                    low = bound if low is None else max(low, bound)
            ranges[item.value.symbols] = [low, high]
        if stores.any():
            staged[id(instance.site)] = instance.site
            offsets.append(
                np.broadcast_to(np.asarray(instance.offset.const), shape)[stores]
            )
            executions.append((instance, stores))
    if not offsets:
        raise _Decline
    # The CTAs that stage.
    stages = np.ones(grid.shape, dtype=bool)
    for combination, (low, high) in ranges.items():
        value = grid.combination(combination)
        if low is not None:
            stages = stages & (value >= low)
        if high is not None:
            stages = stages & (value < high)
    if not stages.flat[0]:
        raise _Decline
    # The layout: one span per CTA, on a packet at every staging CTA, and
    # every index within range.
    span = span_layout(
        np.concatenate(offsets),
        [grid.combination(symbols)[stages]],
        indexes,
        itemsize=itemsize,
        smem_budget=smem_budget,
    )
    if span is None:
        raise _Decline
    lo, length = span
    # The staged code computes the span's base and the staging test from the
    # symbols in the kernel's index type, product by product and sum by sum:
    # none may wrap at any CTA, nor may a threshold or an address of the
    # span (a flush address; a store's terms, which the image's store sums
    # in the index type where the address added them to a pointer).  Each
    # value is checked as it is computed: they are arrays over the grid.

    def generated(value: _Number) -> None:
        if not _in_range(value, _INDEX_RANGE):
            raise _Decline

    generated(length)
    for combination in {symbols, *ranges}:
        total: _Number = 0
        for name, coefficient in combination:
            product = coefficient * grid.symbol(name)
            total = total + product
            generated(product)
            generated(total)
    base = lo + grid.combination(symbols)
    generated(base)
    generated(base + length)
    for bounds in ranges.values():
        for bound in bounds:
            if bound is not None:
                generated(bound)
    # The names the staged code reads must still hold the symbols' values
    # where it reads them: ahead of the first store.
    first_site = min(
        position
        for position, statement in enumerate(body)
        if any(id(node) in staged for node in ast.walk(statement))
    )
    used = {name for name, _ in symbols}
    used.update(name for combination in ranges for name, _ in combination)
    if any(
        name in interpreter.rebound or interpreter.symbols[name].position >= first_site
        for name in used
    ):
        raise _Decline
    plan = _Plan(
        spread=None,
        staged=tuple(staged.values()),
        skipped=tuple(site for site in sites if id(site) not in staged),
        first_site=first_site,
        symbols=symbols,
        lo=lo,
        length=length,
        guard=()
        if stages.all()
        else tuple(
            (combination, low, high)
            for combination, (low, high) in ranges.items()
            if low is not None or high is not None
        ),
    )
    return plan, executions


def _with_gaps(
    plan: _Plan,
    executions: Sequence[tuple[_Instance, np.ndarray]],
    itemsize: int,
    smem_budget: int,
) -> _Plan:
    """``plan`` with the gaps in its image that lower the bank conflicts of its stores
    ``executions`` (``_bank_spread``), if the image then fits in ``smem_budget``."""
    shape = executions[0][1].shape
    spread = _bank_spread(
        executions, shape, plan.lo, plan.length, itemsize, smem_budget
    )
    gapped = dataclasses.replace(plan, spread=spread)
    return gapped if _in_range(gapped.image, _INDEX_RANGE) else plan


def _warp_words(positions: np.ndarray, live: np.ndarray, itemsize: int) -> np.ndarray:
    """The shared-memory words the stores of each warp instruction go to,
    sorted, as rows of ``_WARP_THREADS`` with -1 for a thread that does not
    store: ``positions`` and ``live`` are ``[executions, threads]``, the
    threads in linear order, and a row is one execution's one warp."""
    executions, threads = positions.shape
    warps = -(-threads // _WARP_THREADS)
    words = np.full((executions, warps * _WARP_THREADS), -1, dtype=np.int64)
    words[:, :threads] = np.where(live, positions * itemsize // _SMEM_WORD_BYTES, -1)
    return np.sort(words.reshape(executions * warps, _WARP_THREADS), axis=1)


def _bank_conflicts(words: np.ndarray) -> int:
    """Over the rows of ``_warp_words``, the sum of the most distinct words
    one bank is sent: the cycles shared memory takes to serve them."""
    distinct = words >= 0
    distinct[:, 1:] &= words[:, 1:] != words[:, :-1]
    rows = np.broadcast_to(np.arange(words.shape[0])[:, None], words.shape)
    counts = np.zeros((words.shape[0], _SMEM_BANKS), dtype=np.int64)
    np.add.at(counts, (rows[distinct], words[distinct] % _SMEM_BANKS), 1)
    return int(counts.max(axis=1).sum())


def _colliding_distances(words: np.ndarray, itemsize: int) -> list[int]:
    """The distances, in elements and ascending, between two different words
    that a row of ``_warp_words`` sends to one bank next to each other:
    multiples of the 128 bytes of the banks, whole packets."""
    banks = np.where(words >= 0, words % _SMEM_BANKS, -1)
    order = np.lexsort((words, banks), axis=1)
    by_bank = np.take_along_axis(banks, order, axis=1)
    sorted_words = np.take_along_axis(words, order, axis=1)
    steps = sorted_words[:, 1:] - sorted_words[:, :-1]
    same = (by_bank[:, 1:] == by_bank[:, :-1]) & (by_bank[:, 1:] >= 0) & (steps > 0)
    return [int(step) * _SMEM_WORD_BYTES // itemsize for step in np.unique(steps[same])]


def _group_source(
    executions: Sequence[tuple[_Instance, np.ndarray, np.ndarray]],
    shape: tuple[int, ...],
) -> str | None:
    """``group`` at one store statement as source: an integer combination
    of the thread index, the loop variables in scope and one, equal to it
    for every thread that stores in every execution (each ``(instance,
    group, live)`` with arrays over the threads), or None when there is none
    of that form."""
    # The loop variables every execution still holds.
    names = [
        name
        for name, _ in executions[0][0].loops
        if all(name in dict(instance.loops) for instance, _, _ in executions)
    ]
    axes = [
        np.broadcast_to(index, shape).reshape(-1)
        for index in _axis_indices(cast("tuple[int, int, int]", shape[::-1]))
    ]
    columns: list[np.ndarray] = []
    wanted: list[np.ndarray] = []
    for instance, group, live in executions:
        count = int(live.sum())
        columns.append(
            np.stack(
                [
                    np.ones(count, dtype=np.int64),
                    *(axis[live] for axis in axes),
                    *(
                        np.full(count, dict(instance.loops)[name], dtype=np.int64)
                        for name in names
                    ),
                ],
                axis=1,
            )
        )
        wanted.append(group[live])
    matrix = np.concatenate(columns)
    target = np.concatenate(wanted)
    # Least squares, of minimum norm where the columns leave a choice (an
    # axis of one thread is a column of zeros and gets none of it).
    solution, *_ = np.linalg.lstsq(
        matrix.astype(np.float64), target.astype(np.float64), rcond=None
    )
    coefficients = np.rint(solution).astype(np.int64)
    # The fit only proposes: the integers must give the group exactly.
    if not np.array_equal(matrix @ coefficients, target):
        return None
    labels = [
        "",
        *(f"cutlass.Int32(cute.arch.thread_idx()[{axis}])" for axis in range(3)),
        *(f"cutlass.Int32({name})" for name in names),
    ]
    terms = [
        f"{int(value)} * {label}" if label else str(int(value))
        for label, value in zip(labels, coefficients, strict=True)
        if value
    ]
    return " + ".join(terms) or "0"


def _bank_spread(
    executions: Sequence[tuple[_Instance, np.ndarray]],
    shape: tuple[int, ...],
    lo: int,
    length: int,
    itemsize: int,
    smem_budget: int,
) -> _Spread | None:
    """The gaps that lower the bank conflicts of the staged stores (the
    module docstring's Banks), or None: ``executions`` are the store
    executions of the proof's CTA with the threads that store in each
    (arrays of ``shape``), ``lo`` and ``length`` the span."""
    threads = int(np.prod(shape))
    if len(executions) * threads > _MAX_SPREAD_CELLS:
        return None
    width = PACKET_BYTES // itemsize
    live = np.stack([stores.reshape(-1) for _, stores in executions])
    positions = np.stack(
        [
            np.broadcast_to(np.asarray(instance.offset.const), shape).reshape(-1) - lo
            for instance, _ in executions
        ]
    )
    # A thread that does not store may hold any offset.
    positions = np.where(live, positions, 0)
    words = _warp_words(positions, live, itemsize)
    conflicts = _bank_conflicts(words)
    if conflicts == int((words >= 0).any(axis=1).sum()):
        # One word per bank and warp instruction already.
        return None
    best: tuple[int, int, int, int] | None = None
    for period in _colliding_distances(words, itemsize)[:_SPREAD_PERIODS]:
        for packets in _SPREAD_PAD_PACKETS:
            pad = packets * width
            growth = pad * ((length - 1) // period)
            if (length + growth) * itemsize > smem_budget:
                continue
            padded = positions + pad * (positions // period)
            cost = _bank_conflicts(_warp_words(padded, live, itemsize))
            candidate = (cost, growth, period, pad)
            if cost < conflicts and (best is None or candidate < best):
                best = candidate
    if best is None:
        return None
    _, _, period, pad = best
    by_site: dict[int, list[tuple[_Instance, np.ndarray, np.ndarray]]] = {}
    for index, (instance, _) in enumerate(executions):
        by_site.setdefault(id(instance.site), []).append(
            (instance, positions[index] // period, live[index])
        )
    groups: dict[int, str] = {}
    for site, entries in by_site.items():
        source = _group_source(entries, shape)
        if source is None:
            return None
        groups[site] = source
    return _Spread(period, pad, groups)


def _combination_source(
    symbols: Sequence[tuple[str, int]], index_type: str, constant: int = 0
) -> str:
    terms = [f"{index_type}({name}) * {value}" for name, value in symbols]
    if constant or not terms:
        terms.append(str(constant))
    return " + ".join(terms)


def stage_cta_stores(
    body: list[ast.stmt],
    *,
    tensors: Mapping[str, torch.Tensor],
    parameters: Collection[str],
    base_aligned: Callable[[torch.Tensor], bool],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]],
    proven_tensor_stride_values: Mapping[tuple[str, int], int],
    constexpr_values: Mapping[str, int],
    thread_block_dims: tuple[int, int, int] | None,
    block_grid_dims: tuple[int, int, int] | None,
    index_type: str,
    dtype_str: Callable[[torch.dtype], str],
    smem_budget: int,
    new_var: Callable[[str], str],
    apart_in_every_call: Callable[[Collection[torch.Tensor]], bool],
) -> bool:
    """Stage the stores of the kernel ``body`` (in place) when the proofs of
    the module docstring hold for every tensor that it stores into; False, with
    ``body`` as it was, when one does not.

    ``tensors`` are the kernel's tensor arguments by name, ``parameters``
    the names of all its parameters (``lane_pair_packets``), ``base_aligned``
    whether one's base pointer is proven a multiple of ``PACKET_BYTES``,
    ``thread_block_dims`` the proven launch shape and ``block_grid_dims`` the
    proven static block grid (each None when unproven), ``index_type`` and
    ``dtype_str`` the backend's spellings of its index type and of a
    tensor's element type, and ``apart_in_every_call`` whether the stores into
    several tensors may change their order in every call of the code
    (``lane_memory_order.stores_keep_apart_in_every_call``).
    """
    if thread_block_dims is None or block_grid_dims is None:
        return False
    # A grid without a CTA (an empty tensor) has no first CTA to take the
    # image from, and nothing to stage.
    if not grid_admitted(int(np.prod(block_grid_dims))):
        return False
    proven: dict[str, tuple[_Plan, list[tuple[_Instance, np.ndarray]]]] = {}
    try:
        stores = _store_sites(body, tensors, parameters)
        if not apart_in_every_call([tensors[tensor] for tensor in stores]):
            return False
        named = {
            node.id
            for statement in body
            for node in ast.walk(statement)
            if isinstance(node, ast.Name) and node.id in tensors
        }
        for tensor, sites in stores.items():
            dtype = tensors[tensor].dtype
            if dtype not in _CUTE_VECTOR_UNROLL_CARRIER or not base_aligned(
                tensors[tensor]
            ):
                return False
            if any(
                frozenset((tensor, other)) not in proven_disjoint_tensor_pairs
                for other in named - {tensor}
            ):
                return False
            proven[tensor] = _prove(
                body,
                tensor=tensor,
                sites=sites,
                itemsize=dtype.itemsize,
                strides=proven_tensor_stride_values,
                constexpr_values=constexpr_values,
                thread_block_dims=thread_block_dims,
                block_grid_dims=block_grid_dims,
                # (What the images so far leave of it.)
                smem_budget=smem_budget,
            )
            smem_budget -= proven[tensor][0].image * dtype.itemsize
    except _Decline:
        return False

    # The gaps take what the images of all tensors leave.
    plans: dict[str, _Plan] = {}
    for tensor, (plan, executions) in proven.items():
        itemsize = tensors[tensor].dtype.itemsize
        plans[tensor] = _with_gaps(
            plan, executions, itemsize, smem_budget + plan.image * itemsize
        )
        smem_budget -= (plans[tensor].image - plan.image) * itemsize

    # Each image is set up ahead of the first store into it, where its proof has the
    # symbols that it reads.  Tensors with one test share it: the first of them asks.
    images: dict[str, _Image] = {}
    tests: dict[object, str] = {}
    setups: list[tuple[int, list[str]]] = []
    replacements: dict[int, ast.stmt] = {}
    plans = dict(sorted(plans.items(), key=lambda item: item[1].first_site))
    for tensor, plan in plans.items():
        stage, base = new_var("_cta_stage"), new_var("_cta_stage_base")
        allocation = (
            f"cute.arch.alloc_smem({dtype_str(tensors[tensor].dtype)}, {plan.image}, "
            f"alignment={PACKET_BYTES})"
        )
        setup = [
            f"{stage} = {allocation}",
            f"{base} = {_combination_source(plan.symbols, index_type, plan.lo)}",
        ]
        if plan.guard and plan.guard not in tests:
            tests[plan.guard] = new_var("_cta_stage_full")
            setup.append(
                f"{tests[plan.guard]} = {_guard_source(plan.guard, index_type)}"
            )
        setups.append((plan.first_site, setup))
        images[tensor] = _Image(stage, base, tests.get(plan.guard))
        replacements |= _staged_statements(
            tensor, plan, images[tensor], proven_tensor_stride_values, index_type
        )
    for statements in statement_lists(body):
        statements[:] = [replacements.get(id(stmt), stmt) for stmt in statements]
    # (From the last one on, so that the positions of the others stay.)
    for position, setup in reversed(setups):
        body[position:position] = [statement_from_string(line) for line in setup]

    x, y, _ = thread_block_dims
    tid = new_var("_cta_stage_thread")
    linear = " + ".join(
        f"cutlass.Int32(cute.arch.thread_idx()[{axis}]) * {scale}"
        for axis, scale in enumerate((1, x, x * y))
        if thread_block_dims[axis] > 1
    )
    flush: list[ast.stmt] = [
        statement_from_string("cute.arch.sync_threads()"),
        statement_from_string(f"{tid} = {linear or 'cutlass.Int32(0)'}"),
    ]
    # A test that all tensors share holds for the barrier as well.
    used = {image.full for image in images.values()}
    shared = used.pop() if len(used) == 1 else None
    for tensor, plan in plans.items():
        moves = _flush(
            tensor,
            plan,
            images[tensor],
            tensors[tensor].dtype,
            tid,
            int(np.prod(thread_block_dims)),
            index_type,
            new_var,
        )
        full = images[tensor].full
        if full is not None and shared is None:
            moves = [_if(full, moves, [])]
        flush.extend(moves)
    body.extend(flush if shared is None else [_if(shared, flush, [])])
    return True


def _guard_source(guard: Collection[_Range], index_type: str) -> str:
    """The test of ``_Plan.guard`` as source."""
    tests = []
    for combination, low, high in guard:
        value = _combination_source(combination, index_type)
        if low is not None:
            tests.append(f"({value} >= {low})")
        if high is not None:
            tests.append(f"({value} < {high})")
    return " & ".join(tests)


def _staged_statements(
    tensor: str,
    plan: _Plan,
    image: _Image,
    strides: Mapping[tuple[str, int], int],
    index_type: str,
) -> dict[int, ast.stmt]:
    """What replaces the store statements into ``tensor``, by the ``id`` of each: a store
    into the image at the element's offset in the span, and (a CTA that does not stage)
    through the address as before."""
    stage, base, full = image
    replacements: dict[int, ast.stmt] = {}
    for site in plan.staged:
        call = cast("ast.Call", site.value)
        terms = _pointer_terms(cast("ast.Attribute", call.func).value, tensor)
        assert terms is not None
        offset = " + ".join(
            ast.unparse(_with_static_strides(term, strides)) for term in terms
        )
        gap = (
            ""
            if plan.spread is None
            else f" + {index_type}({plan.spread.groups[id(site)]}) * {plan.spread.pad}"
        )
        staged = statement_from_string(
            f"({stage} + (({offset or 0}) - {base}){gap}).store({{value}})",
            value=deep_clone(call.args[0]),
        )
        replacements[id(site)] = (
            staged if full is None else _if(full, [staged], [deep_clone(site)])
        )
    for site in plan.skipped if full is None else ():
        # No CTA runs this store: its mask never holds.
        replacements[id(site)] = ast.Pass()
    return replacements


def _flush(
    tensor: str,
    plan: _Plan,
    image: _Image,
    dtype: torch.dtype,
    tid: str,
    threads: int,
    index_type: str,
    new_var: Callable[[str], str],
) -> list[ast.stmt]:
    """The packets of ``tensor``'s image: thread ``t`` of ``threads`` moves packets
    ``t``, ``t + T``, ..., so a warp writes 32 consecutive packets per store
    instruction."""
    width = PACKET_BYTES // dtype.itemsize
    vector = vector_type_source(width, _CUTE_VECTOR_UNROLL_CARRIER[dtype])
    packets = plan.length // width
    flush: list[ast.stmt] = []
    for first in range(0, packets, threads):
        packet = new_var("_cta_stage_packet")
        source = f"({tid} + {first})"
        if plan.spread is not None:
            # Packet ``p`` of the span sits behind the gaps of the periods
            # before it; its index is at most the span's packets.
            source = (
                f"({tid} + {first} + cutlass.Int32(cutlass.Uint32({tid} + {first})"
                f" // cutlass.Uint32({plan.spread.period // width}))"
                f" * {plan.spread.pad // width})"
            )
        moves = [
            statement_from_string(
                f"{packet} = cute.arch.load({image.stage} + {source} * {width}, "
                f"{vector})"
            ),
            statement_from_string(
                f"cute.arch.store({tensor}.iterator + ({image.base} + "
                f"{index_type}(({tid} + {first}) * {width})), {packet})"
            ),
        ]
        if first + threads > packets:
            # The last round has packets for the first threads only.
            flush.append(_if(f"{tid} < {packets - first}", moves, []))
        else:
            flush.extend(moves)
    return flush


def _with_static_strides(
    term: ast.expr, strides: Mapping[tuple[str, int], int]
) -> ast.expr:
    """``term`` with each ``T.layout.stride[d]`` as its proven value, which
    lets the compiler see neighbouring elements of the image as neighbours."""

    class Strides(ast.NodeTransformer):
        def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
            stride = _stride_reference(node)
            if stride is not None and stride in strides:
                return ast.Constant(value=strides[stride])
            return self.generic_visit(node)

    result = Strides().visit(deep_clone(term))
    assert isinstance(result, ast.expr)
    return result


def _if(test: str, body: list[ast.stmt], orelse: list[ast.stmt]) -> ast.If:
    branch = statement_from_string(f"if {test}:\n    pass")
    assert isinstance(branch, ast.If)
    branch.body = body
    branch.orelse = orelse
    return branch
