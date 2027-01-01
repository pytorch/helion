"""Cooperative MPP lowering of a K-loop matmul accumulator.

A matmul that updates its K loop's own carry, a ``torch.addmm``, a
``torch.baddbmm`` or an ``hl.dot``, keeps that carry in MPP's layout, as one
``cooperative_tensor``, across the loop.  A matmul over a ``:`` K, with an
acc or without one (``torch.mm``, ``torch.bmm``, ``hl.dot``), is one op over
the whole K, its result a cooperative value too; so is a per-K-tile product,
a matmul without an acc argument at the top level of the loop over its tiled
K, one op per K tile.  An ``hl.dot`` over a K held as per-thread parts
(``factored_dims``) is always planned; the kernel's other ``hl.dot`` calls
reach the planner only when it can lower every one of them
(:func:`_dot_admissible`), and keep the scalar contraction (``matmul_ops``)
otherwise, as a per-K-tile product elsewhere in its K loop does.  Under
``metal_matmul="scalar"`` nothing is planned and every matmul lowers on the
scalar contraction.  A batched matmul is one rank-2 op on the matrices of
its batch tile's one index:

- :func:`plan_mpp_matmuls` (``MetalBackend.pre_codegen``) admits each such
  matmul and raises ``BackendUnsupported`` for every form it can't lower.
  An operand is a device view when it is a load, or its transpose, of a
  tensor the kernel doesn't write, with a unit-stride dim, whose two dims
  are tiles, offset tiles, ``hl.arange`` indices or ``:`` and whose other
  dims take uniform indices (:func:`_view`); it is staged otherwise: the
  threads that hold it write it into a threadgroup tile.  Each use of the
  cooperative value that an element loop can evaluate at any element stays
  cooperative; every other use reads it through a materialization
  (``_mpp_mat``), and a seed that is not a constant fill reaches the K loop
  through ``_mpp_coop``;
- the seed's ``full`` or ``_mpp_coop`` emits ``_helion_mpp_acc(...)`` and the
  matmul emits ``_helion_mpp_run(acc, ...)``, one ``matmul2d.run`` per K tile (or
  over the whole ``:`` K) on views rebased at the tile in 64 bits or on
  staged tiles;
- :func:`elementize` (MSL assembly) moves each store of the cooperative
  value into a loop over the tensor's own elements, which re-runs the
  Scalar epilogue, index and mask statements with the thread that owns the
  element in the Scalar layout bound in place of ``tid``;
- a lane loop around a cooperative op is split at the op when only
  register and staging work sits beside it, and otherwise jammed across
  its lanes (``lane_fold.LaneJam``): Scalar work runs once per lane in body
  order, each cooperative statement once; a lane loop of staging work that
  only one thread of a row would run deals its lanes out over that row's
  threads (:class:`_Replicas`);
- an element-wise update of the K loop's carry before the op
  (``acc * alpha``) runs in place on the cooperative tensor in an element
  loop (``_mpp_upd``); so does a carry that each K tile's product updates
  element-wise (``acc = acc + d * scale``, ``d`` a per-K-tile product), held
  as a second destination tensor of the product's op and type (a float32
  carry of an int8 product as its bits), whose loop reads the product at
  the same index (:func:`_plan_fold`); an operand of
  it that no element can recompute, or such a row or column vector read by
  a stored epilogue (``acc / l_i``), is staged into a threadgroup tile
  (``_mpp_vec``);
- a staged operand its outermost loop doesn't change is staged once, before
  that loop (``_mpp_hoist``), unless that tile leaves too little
  threadgroup memory, or the loop runs at most one trip
  (:func:`_once_views`): then a load before the loop is read as its device
  view at the op (:func:`_invariant_view`); a bfloat operand staged inside
  a loop from values the loop doesn't reload goes into a float32 tile, each
  float -> bfloat conversion on its way rounded in integer arithmetic
  (``_mpp_round``).

MPP chooses which thread holds each element, so the element loop's threads
diverge and differ from the Scalar layout's.  Three rules keep it exact:
every name the kernel reassigns is read through a copy taken where the
Scalar statement read it (:class:`_Copies`); a statement that exchanges
data between threads is never re-run, and its target is read by name
(:func:`_cross_thread`), which the planner makes sound by admitting such a
value only when it is 0-d; and every node the element loop re-runs meets
its operands' dims by block (``positional_rebind``).
"""

from __future__ import annotations

import ast
from bisect import bisect_left
import collections
import contextvars
import copy
import dataclasses
import functools
import itertools
import math
import operator
import re
from typing import TYPE_CHECKING
from typing import TypeGuard
from typing import TypeVar
from typing import cast

import torch
from torch._inductor.runtime.runtime_utils import next_power_of_2
from torch.fx.node import Node
from torch.multiprocessing.reductions import StorageWeakRef

from ... import exc
from ...language import _decorators
from ...language import _tracing_ops
from ...language import atomic_ops
from ...language import view_ops
from ...language.creation_ops import full
from ...language.matmul_ops import dot
from ...language.memory_ops import load
from ...language.memory_ops import store
from ...language.tile_ops import tile_begin
from ...language.tile_ops import tile_index
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..aten_lowering import addmm_lowering
from ..aten_lowering import baddbmm_lowering
from ..aten_lowering import bmm_lowering
from ..aten_lowering import is_full_slice
from ..aten_lowering import mm_lowering
from ..compile_environment import CompileEnvironment
from ..compile_environment import FixedBlockSizeSource
from ..host_function import HostFunction
from ..indexing_strategy import scalar_index_may_be_negative
from ..inductor_lowering import APIFuncLowering
from ..inductor_lowering import CodegenState
from ..variable_origin import BlockSizeOrigin
from ..variable_origin import GridOrigin
from ..variable_origin import TileBeginOrigin
from ..variable_origin import TileIdOrigin
from . import positional_rebind
from ._constants import DTYPE_TO_METAL
from ._constants import NIBBLE_PAD
from ._constants import SIMD_WIDTH
from .factored_dims import FactoredValue
from .factored_dims import factored_size
from .factored_dims import widened_iota
from .free_arange import free_arange_blocks
from .free_arange import live_graphs
from .lane_fold import BF16_CAST
from .lane_fold import LANE_FOLD
from .lane_fold import LANE_PUT
from .lane_fold import MAX_LANE_COPIES
from .lane_fold import LaneArrayBudget
from .lane_fold import LaneJam
from .lane_fold import const_extent
from .lane_fold import folded_lanes
from .lane_fold import is_lane_loop
from .lane_fold import is_store
from .lane_fold import load_mask_other
from .lane_fold import pointer_base
from .lane_fold import tl_load
from .lane_fold import tl_store
from .mask_elision import MppCarryUnavailable
from .mask_elision import MppLinesUnavailable
from .matmul_ops import scalar_contraction
from .msl_expr import DEVICE_BARRIER
from .msl_expr import PURE_CALLS
from .msl_expr import float_selects
from .msl_reduction import REDUCTION_NAMESPACE
from .random_ops import _philox_uniform
from .reduction import alloc_threadgroup_buffer
from .search_surface import STEP_COLUMNS
from .search_surface import STEP_HALF
from .search_surface import STEP_K
from .search_surface import STEP_ROWS
from .search_surface import op_dim
from .search_surface import step_grid

_T = TypeVar("_T")

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from torch.fx.graph import Graph

    from ..aten_lowering import LoweringContext
    from ..device_ir import ForLoopGraphInfo
    from ..device_ir import GraphInfo
    from ..device_ir import IfGraphInfo
    from ..generate_ast import GenerateAST
    from .backend import MetalBackend
    from .coop_layout import DestinationOp
    from .fragment_lines import MppLines
    from .fragment_mma import FragmentLowering
    from .mpp_registers import RegisterLowering
    from .mpp_registers import RegisterRun

#: The prefix every marker's name starts with.
MARKER_PREFIX = "_helion_mpp_"
ACC = f"{MARKER_PREFIX}acc"
#: Position of ``_helion_mpp_acc``'s seed argument: the name of its staged seed tile,
#: as a string, or None (``_acc_expr``).
ACC_SEED = 13
#: Position of its constant fill.
ACC_FILL = 7
RUN = f"{MARKER_PREFIX}run"
#: ``_helion_mpp_run``'s arguments per operand (:func:`run_operand`), after
#: ``acc, gid``: a view's tensor and ``origin, extent, size, stride`` per dim,
#: or a staged tile's.  Four tile-dim flags and four block sizes follow both.
RUN_OPERAND_ARGS = 9
ELEMENTS = f"{MARKER_PREFIX}elements"
#: A fragment group's op over one K tile (``fragment_mma``): a loop over the
#: tile's 8-deep MMA steps holding its two operand loops, ``FRAG_A`` over the
#: elements each lane holds of the MMA's A fragments, ``FRAG_B`` of its B
#: fragments.  Each of the three, like an element loop, binds and defines
#: names private to it.
FRAG_RUN = f"{MARKER_PREFIX}fragments"
FRAG_A = f"{MARKER_PREFIX}frag_a"
FRAG_B = f"{MARKER_PREFIX}frag_b"
#: An MPP op whose computed operands are cooperative tensors each lane fills
#: in registers (``mpp_registers``): the loop over its K tile's steps, and
#: in it the loops over the elements each lane holds of its left and right
#: inputs, and, under an affine split, of the destination.
REG_RUN = f"{MARKER_PREFIX}registers"
REG_A = f"{MARKER_PREFIX}reg_a"
REG_B = f"{MARKER_PREFIX}reg_b"
REG_EPILOGUE = f"{MARKER_PREFIX}reg_epilogue"
#: The runs whose element statements fold per element (``operand_elements``).
ELEMENT_RUNS = (FRAG_RUN, REG_RUN)
#: A fragment plan's row values (``fragment_lines``): a line's seed and a
#: row reduction's markers, a loop over a lane's row slots that computes
#: or stores lines (``LINES``), a line reduction's loop over a lane's
#: elements of each row (``LINE_RED``), and its fold of an element's value
#: (``LINE_ACC``).
LINE_FILL = f"{MARKER_PREFIX}line_fill"
LINE_REDUCE = f"{MARKER_PREFIX}line_reduce"
LINES = f"{MARKER_PREFIX}lines"
LINE_RED = f"{MARKER_PREFIX}line_red"
LINE_ACC = f"{MARKER_PREFIX}line_acc"
#: A fragment group's element value read by two element-level consumers,
#: computed once into registers (``fragment_lines``): its marker, and the
#: element loop that writes each element a lane holds (``HOLD_LOOP``).
HOLD = f"{MARKER_PREFIX}hold"
HOLD_LOOP = f"{MARKER_PREFIX}hold_loop"
#: The prefix of the module globals that record each register array's
#: Metal element type (a line's, a held value's), from its FX node's dtype:
#: ``_METAL_SLOT_TYPE_<name> = 'bool'`` (``fragment_lines.codegen_slot``).
SLOT_TYPE_GLOBAL_PREFIX = "_METAL_SLOT_TYPE_"

#: The generated module global naming the tensors whose loads before their
#: loops MPP ops read as device views under the over-budget retry
#: (``MppPlan.invariant_views``), for ``metal_jit``'s refusal of a call
#: where one shares its storage with a tensor the kernel writes.  A view of
#: a once-run loop needs none: its kernel writes only fresh allocations
#: (:func:`_once_views`).
INVARIANT_VIEWS_GLOBAL = "_METAL_INVARIANT_VIEWS"
#: The generated module global naming the tensors the plan staged because
#: their matrix dims' strides are run-time values, each to those dims
#: (``MppPlan.runtime_strides``), for the refusals that staging causes
#: (:func:`stride_hint`).
RUNTIME_STRIDES_GLOBAL = "_METAL_MPP_RUNTIME_STRIDES"
#: A fragment operand built before its loop (``fragment_mma``'s
#: ``codegen_fragment_hoist``): its marker and the loop that builds it.
FRAG_HOIST = f"{MARKER_PREFIX}frag_hoist"
FRAG_HOIST_LOOP = f"{MARKER_PREFIX}frag_hoist_loop"
_ELEMENT_LOOPS = (
    ELEMENTS,
    FRAG_RUN,
    FRAG_A,
    FRAG_B,
    REG_RUN,
    REG_A,
    REG_B,
    REG_EPILOGUE,
    LINES,
    LINE_RED,
    HOLD_LOOP,
    FRAG_HOIST_LOOP,
)
BIND = f"{MARKER_PREFIX}bind"
STAGE = f"{MARKER_PREFIX}stage"
#: Name prefix of the threadgroup tile a 4-bit view's codes are staged in
#: (:func:`stages_nibbles`), as int8 codes or as the bytes; a pipelined copy's
#: second tile and its registers take the same prefix.
NIBBLE_TILE = "_mpp_nib"
MAT = f"{MARKER_PREFIX}materialize"
#: A barrier that makes this threadgroup's earlier device writes visible.
FENCE = f"{MARKER_PREFIX}fence"
#: A threadgroup barrier between two tiles that share storage (tile_sharing).
BARRIER = f"{MARKER_PREFIX}barrier"
#: Name prefix of a materialization's threadgroup tile.
MAT_TILE = "_mpp_mat"
#: An in-place element-wise update of a cooperative accumulator.
UPDATE = f"{MARKER_PREFIX}update"
#: The element loop's write of an updated element.
PUT = f"{MARKER_PREFIX}put"
#: Name prefix of a staged per-element operand's threadgroup tile.
VEC_TILE = "_mpp_vec"
#: A float rounded to the nearest bfloat, ties to even, kept as a float.
ROUND = "helion_bf16_rne"
#: Torch's float -> bfloat rule in integer arithmetic: a NaN stays a NaN
#: (tested on the bits, which fast math keeps), and bfloat subnormals stay,
#: which Metal's own cast flushes.
ROUND_PREAMBLE = f"""inline float {ROUND}(float v) {{
    uint u = as_type<uint>(v);
    uint r = (u & 0x7FFFFFFFu) > 0x7F800000u ? (u | 0x00400000u) : u + 0x7FFFu + ((u >> 16) & 1u);
    return as_type<float>(r & 0xFFFF0000u);
}}"""
#: A bfloat operand is already rounded: its overload returns it as is, as
#: ``static_cast<bfloat>`` would, NaN payload included.
BF16_CAST_PREAMBLE = f"""template <typename T>
inline bfloat {BF16_CAST}(T v) {{
    return as_type<bfloat>(ushort(as_type<uint>({ROUND}(float(v))) >> 16));
}}
inline bfloat {BF16_CAST}(bfloat v) {{
    return v;
}}"""

#: Each matmul's (acc, lhs, rhs) argument positions; None for no acc.  The
#: lowering of ``aten.bmm.dtype`` drops its dtype argument and lowers it as
#: ``aten.bmm``; its node keeps its float32 result.
_MATMULS: dict[object, tuple[int | None, int, int]] = {
    torch.ops.aten.addmm.default: (0, 1, 2),
    dot: (2, 0, 1),
    torch.ops.aten.mm.default: (None, 0, 1),
    torch.ops.aten.bmm.default: (None, 0, 1),
    torch.ops.aten.bmm.dtype: (None, 0, 1),
    torch.ops.aten.baddbmm.default: (0, 1, 2),
}
#: The aten matmuls among them, which lower on MPP, on fragments or on the
#: scalar contraction as ``hl.dot`` does.
ATEN_MATMULS = tuple(target for target in _MATMULS if target is not dot)
_BATCHED = (
    torch.ops.aten.bmm.default,
    torch.ops.aten.bmm.dtype,
    torch.ops.aten.baddbmm.default,
)
_IOTA = torch.ops.prims.iota.default
_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
#: The operand dtypes of an op: float ones accumulate in float32, int8 in
#: int32 (``matmul2d``'s ``int8_t x int8_t -> int32_t``).
_OPERAND_DTYPES = (*_DTYPES, torch.int8)
_INT_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
#: The ops that write a tensor: stores and atomics.
WRITES = (
    store,
    atomic_ops.atomic_add,
    atomic_ops.atomic_xchg,
    atomic_ops.atomic_and,
    atomic_ops.atomic_or,
    atomic_ops.atomic_xor,
    atomic_ops.atomic_max,
    atomic_ops.atomic_min,
    atomic_ops.atomic_cas,
)

#: One ``matmul2d`` op's hardware-validated tile range (M, N, K).
MAX_OP_TILE = (128, 128, 256)
#: M or N up to this when the op's scope has ``WIDE_MIN_SIMDGROUPS`` or more.
#: Measured on an M4 Pro: a wide M or N miscomputes on one SIMD group and a
#: wide N on two, while device views, staged and transposed operands, loaded
#: seeds, f16, bf16 and f32, M, N and K tails and K 16 to 256 are exact on
#: four and eight.
WIDE_TILE = 256
WIDE_MIN_SIMDGROUPS = 4

_REBIND = (
    "an MPP epilogue re-run at each cooperative element would read another element"
)
_STAGE_REBIND = (
    "a staged MPP operand is written into its tile by block, so it would hold "
    "another element"
)
_MAT_REBIND = (
    "a value read from an MPP result in the Scalar layout would hold another element"
)


@_decorators.api()
def _mpp_mat(value: torch.Tensor) -> torch.Tensor:
    """A cooperative value read in the Scalar layout: the cooperative tensor
    is written to a threadgroup tile and each thread reads its elements."""
    raise AssertionError("this should never be called")


@_decorators.api()
def _mpp_coop(value: torch.Tensor) -> torch.Tensor:
    """A Scalar value that seeds a cooperative accumulator: the threads that
    hold it stage it into a threadgroup tile, which fills the tensor."""
    raise AssertionError("this should never be called")


@_decorators.api()
def _mpp_upd(carry: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """``value``, an element-wise update of the cooperative ``carry``,
    written back into the carry's own elements by an element loop."""
    raise AssertionError("this should never be called")


@_decorators.api()
def _mpp_hoist(value: torch.Tensor) -> torch.Tensor:
    """A staged operand that its loop doesn't change, computed before the
    loop: the threads that hold it stage it there once, into the tile the
    op reads in every iteration."""
    raise AssertionError("this should never be called")


@_decorators.api()
def _mpp_vec(value: torch.Tensor) -> torch.Tensor:
    """A Scalar value over some of a group's M, N and batch blocks that an
    element loop reads at any element: the threads that hold it stage it
    into a threadgroup tile, which the loop reads at the element."""
    raise AssertionError("this should never be called")


@_decorators.api()
def _mpp_round(value: torch.Tensor) -> torch.Tensor:
    """``value.to(torch.bfloat16)`` held as a float (:func:`_stage_in_float`);
    its node keeps the conversion's bfloat meta."""
    raise AssertionError("this should never be called")


class _NotAView(Exception):
    """An operand that is not a device view; staging takes it.  ``strides``,
    when the reason is run-time strides on its matrix dims: the tensor's name
    and those dims (:func:`stride_hint`)."""

    def __init__(
        self, message: str, strides: tuple[str, tuple[int, ...]] | None = None
    ) -> None:
        super().__init__(message)
        self.strides = strides


#: While :func:`plan_mpp_matmuls` runs the kept plan's ``_plan_matmuls``
#: (not ``_takes_dots``'s trial plans): the operands it stages because their
#: matrix dims' strides are run-time values (:func:`_view`), each tensor's host
#: expression to those dims, which the plan keeps (``MppPlan.runtime_strides``).
_RUNTIME_STRIDE_OPERANDS: contextvars.ContextVar[dict[str, tuple[int, ...]] | None] = (
    contextvars.ContextVar("_RUNTIME_STRIDE_OPERANDS", default=None)
)


def stride_hint(runtime_strides: Mapping[str, tuple[int, ...]] | None) -> str:
    """For a refusal that staging may cause: the operands the plan staged
    because their strides are run-time values (``runtime_strides``, the
    plan's ``RUNTIME_STRIDES_GLOBAL``, keyed by their host expressions) and
    the ``hl.specialize`` calls that make those strides compile-time facts,
    which MPP needs to read an operand as a device view instead of staging
    it.  Empty when there are none."""
    if not runtime_strides:
        return ""
    calls = ", ".join(
        f"hl.specialize({name}.stride({d}))"
        for name, dims in sorted(runtime_strides.items())
        for d in dims
    )
    one = len(runtime_strides) == 1
    return (
        f"; {', '.join(sorted(runtime_strides))} {'is' if one else 'are'} staged "
        f"because {'its' if one else 'their'} matrix dims' strides are run-time "
        f"values: {calls} make them compile-time facts, which MPP needs to read "
        f"{'it as a device view' if one else 'them as device views'}"
    )


def run_operand(call: ast.Call, side: int) -> list[ast.expr]:
    """The arguments of operand ``side`` (0 the lhs, 1 the rhs) of a
    ``_helion_mpp_run`` call, its tensor or staged tile first."""
    start = 2 + RUN_OPERAND_ARGS * side
    return call.args[start : start + RUN_OPERAND_ARGS]


def run_spaces(call: ast.Call) -> list[int]:
    """A ``_helion_mpp_run`` call's ``spaces``: per operand, 1 when it is
    staged in a threadgroup tile, 0 when the op views it in device memory."""
    (spaces,) = [ast.literal_eval(k.value) for k in call.keywords if k.arg == "spaces"]
    return spaces


def metal_unsupported(msg: str) -> exc.BackendUnsupported:
    return exc.BackendUnsupported("metal", msg)


def launch_thread_count(cg: GenerateAST) -> int:
    """The launch's thread count as far as the kernel has claimed it, over
    every root lowered so far (``MetalBackend.launch_axis_sizes``)."""
    backend = cast("MetalBackend", CompileEnvironment.current().backend)
    return math.prod(backend.launch_axis_sizes(cg).values())


@dataclasses.dataclass
class Dim:
    block_id: int
    #: The ``hl.arange`` node of a ``base + hl.arange`` index; None for a tile.
    iota: Node | None = None
    #: The uniform base added to the iota, or to the tile's index (``base +
    #: tile.index``, with ``iota`` None); None for no base.
    base: Node | int | None = None
    #: The load's index node on this dim (the iota, or the ``base + ...``).
    index: Node | None = None
    #: The bound of a mask ``index < bound``; None for no mask.
    bound: Node | int | None = None
    #: The mask's comparison node.
    mask: Node | None = None
    #: A widened ``hl.arange`` (``factored_dims.widened_iota``): the dim has
    #: length ``factor * block`` from ``factor * tile_begin(block)``.
    factor: int = 1
    #: Origin 0, extent the size: a ``:`` slice, or a 4-bit view's whole K
    #: step (:func:`_nibble_view`).
    full: bool = False


@dataclasses.dataclass
class View:
    tensor: torch.Tensor
    dims: tuple[Dim, Dim]
    #: The tensor dims the op's two dims read.
    positions: tuple[int, int]
    #: Their strides, compile-time facts: the descriptor's transpose flag
    #: and the view's unit-stride dim depend on them.
    strides: tuple[int, int]
    #: ``(tensor dim, index)`` of every other dim, each a uniform integer.
    outer: tuple[tuple[int, Node | int], ...]
    #: ``(tensor dim, block)`` of a batched matmul's batch tile, whose one
    #: index at codegen is its offset.
    batch: tuple[int, int] | None = None
    #: A 4-bit view (:func:`_nibble_view`): MPP's ``int4b_format`` (signed)
    #: or ``uint4b_format`` (unsigned) element type, read from the bytes of
    #: ``tensor``, two elements to a byte along its unit-stride dim, the low
    #: nibble first.  ``positions`` name the byte tensor's dims; ``strides``
    #: count elements (a byte stride of ``s`` across the bytes is ``2 s``),
    #: as the outer dims' strides do at codegen (``view_args``).
    nibbles: str | None = None
    #: True when :func:`_nibble_view` matched unsigned 4-bit codes centered by
    #: subtracting 8 (``(nib - 8).to(torch.int8)``) rather than two's-complement
    #: codes (``((nib ^ 8) - 8)``).  Lowered only through int8-expanded staging
    #: (``metal_mpp_stage_nibbles`` 1 or 3), never raw ``int4b_format``.
    centered: bool = False


def view_size(view: View, position: int) -> int | torch.SymInt:
    """The size, in the view's elements, of the tensor dim at ``position``:
    a 4-bit view's packed dim, its K (``positions[0]``), holds two to a
    byte."""
    size = view.tensor.size(position)
    if view.nibbles is not None and position == view.positions[0]:
        return 2 * size
    return size


@dataclasses.dataclass
class _Operand:
    """A matmul operand: a device view, or, with no view, a value the Scalar
    layout computes, which the threads that hold it write into a threadgroup
    tile before the op (staging)."""

    dtype: torch.dtype
    view: View | None = None
    #: The ``_mpp_hoist`` node that stages it before its loop; None to stage
    #: it at the op.
    hoist: Node | None = None
    #: The hoisted tile, set by the ``_mpp_hoist`` codegen.
    tile: str | None = None
    #: A bfloat operand staged into a float32 tile (:func:`_stage_in_float`).
    float_tile: bool = False
    #: An operand staged transposed (``[cols][rows]``) and read with a
    #: transposed descriptor: either a K-major rhs from a ``torch.stack``
    #: merged into its K (:func:`_k_major`), or a transposed materialized-dot
    #: operand sharing one staging tile with its untransposed peer
    #: (:func:`_share_transposed_staged_operands`).
    k_major: bool = False
    #: The group from whose element loop the operand is staged
    #: (:func:`_link_element_staging`); None to stage it from the Scalar layout.
    elements: int | None = None
    #: A few-row activation read as the 16-bit view it widens
    #: (:func:`_operand`), whose transposed group's runs order their MMAs
    #: fragment by fragment (``fragment_mma``).
    few_rows: bool = False
    #: A computed operand a lane can recompute at any element, which a launch
    #: of one SIMD group builds in registers instead of staging
    #: (``mpp_registers``).
    registers: bool = False
    #: A computed operand that widens a 16-bit device view (``x.to(float32)``):
    #: the view, which a register run may read instead (``mpp_registers``)
    #: and a fragment run may copy, as its 16-bit elements, into a
    #: threadgroup tile whose fragment loads widen them
    #: (``fragment_mma.can_stage``).
    widened: View | None = None
    #: The float32 device view a 16-bit operand rounds (``x.to(float16)``,
    #: each element to nearest even, :func:`_narrowed_view`).  The fragment
    #: lowering holds the operand as that view (``view``), rounding each
    #: element as a lane reads it or as the threads copy it into a tile
    #: (``fragment_mma``); MPP stages the operand, and a grid run reads the
    #: view instead, rounding each element as a lane reads it
    #: (``mpp_registers``).  On a staged operand (MPP's, or a view
    #: :func:`_order_memory` stages again) it is that record alone.
    narrowed: View | None = None
    #: A load before its loop: the view a pass that reads invariant loads at
    #: the op takes instead (:func:`_invariant_view`), on a staged operand,
    #: or, on a view, the view such a pass takes.
    invariant: View | None = None
    #: The 4-bit view that an odd (or unknown) K extent alone declines
    #: (:func:`_nibble_view`), the codes computed instead: beside an int8
    #: left the op they leave is int8 x int8, which :func:`_int8_sum_exact`
    #: bounds.
    odd_codes: View | None = None

    @property
    def staged(self) -> bool:
        return self.view is None


@dataclasses.dataclass
class MppGroup:
    gid: int
    matmul: Node
    #: The node that emits the cooperative tensor: a constant fill or a
    #: ``_mpp_coop``; None for a matmul with no acc, whose op emits it.
    seed: Node | None
    m_block: int
    n_block: int
    k_block: int
    lhs: _Operand
    rhs: _Operand
    #: A no-acc op over its own root grid's K tile, not a K-loop product.
    grid_product: bool = False
    #: Stores of the cooperative value; each becomes an element loop.
    stores: list[Node] = dataclasses.field(default_factory=list)
    #: K's length is ``k_factor`` x its block's: a K held as per-thread parts.
    k_factor: int = 1
    #: The control-flow levels the accumulator's storage crosses, the K loop
    #: first.
    levels: list[_Level] = dataclasses.field(default_factory=list)
    #: Values the op updates in place: a reader other than the update needs a
    #: snapshot taken where the value is defined.
    old: set[Node] = dataclasses.field(default_factory=set)
    #: The computed lhs a fragment group falls back to from the float32 view
    #: its lhs rounds (``_Operand.narrowed``), where that view transposes the
    #: group (:func:`_keep_rows`); None where it doesn't, or can't be.
    computed_lhs: _Operand | None = None
    #: Whether something besides the group's element loops reads its result
    #: (:func:`_reads_result`).
    reads_result: bool = False
    #: The current values: the op's result and each level's exit.
    cur: set[Node] = dataclasses.field(default_factory=set)
    #: ``(value, user)`` pairs that pass the storage along.
    plumbing: set[tuple[Node, Node]] = dataclasses.field(default_factory=set)
    #: Element-wise values an element loop computes from the result.
    derived: set[Node] = dataclasses.field(default_factory=set)
    #: Reads of a cooperative value in the Scalar layout, each through a
    #: materialization taken right after the value's definition.
    mats: dict[Node, Node] = dataclasses.field(default_factory=dict)
    #: The values an element loop may compute at any element.
    recomputable: Recomputable = dataclasses.field(init=False)
    #: A batched matmul's batch block (``bmm``, ``baddbmm``): one rank-2 op per
    #: batch index, so the block must hold one index at codegen.  None for a
    #: rank-2 matmul or a batch dim of size 1.
    batch_block: int | None = None
    #: The element-wise nodes that compute the acc from the K loop's carry
    #: before the op, in graph order; an element loop runs them in place.
    update: list[Node] = dataclasses.field(default_factory=list)
    #: The ``_mpp_upd`` node that writes the update back.
    upd: Node | None = None
    #: The ``_mpp_vec`` nodes that stage the update's Scalar operands.
    vecs: list[Node] = dataclasses.field(default_factory=list)
    #: The K loop's carry and its copies, which an element loop may read
    #: before the update or the op writes them (:func:`_before_write`).
    early: set[Node] = dataclasses.field(default_factory=set)
    #: The carry's aliases and the derived values that read them: only uses
    #: before the op's write read them (:func:`_classify_uses`).
    carry_reads: set[Node] = dataclasses.field(default_factory=set)
    #: Values staged as other groups' operands from this group's element
    #: loop, each to those matmuls (:func:`_link_element_staging`).
    stage_uses: dict[Node, set[Node]] = dataclasses.field(default_factory=dict)
    #: A per-tile product's fold: the group of the K loop carry that each
    #: tile's product updates element-wise.
    fold: MppGroup | None = None
    #: A fold's product group, whose op's layout it takes and whose result
    #: its update reads at each element.
    product: MppGroup | None = None
    #: A fold's carry dtype where the product's op has no destination tensor
    #: of it: a float32 carry of an int8 product, which a destination tensor
    #: of the op's own type, int32, holds as its bits (:func:`_plan_fold`).
    #: None for a carry of the op's destination type.
    bits_of: torch.dtype | None = None
    #: The groups of this group's layout class that element-wise ops read
    #: together with it (:func:`_classify_partner_uses`), whose results the
    #: first one's element loops read at their own index.
    partners: list[MppGroup] = dataclasses.field(
        default_factory=list, repr=False, compare=False
    )
    #: Values over the group's M block that its element loops read in place
    #: (``fragment_lines``: a fragment group's row values, held per lane).
    lines: set[Node] = dataclasses.field(default_factory=set)
    #: Reductions over the group's N block of its cooperative values that
    #: give such row values (``fragment_lines``).
    line_reds: set[Node] = dataclasses.field(default_factory=set)
    #: ``(update node, input)`` pairs of a fragment group's update whose
    #: input :func:`_plan_update` left for ``fragment_lines`` to keep as a
    #: row value or stage (:func:`stage_update_vecs`).
    pending_vecs: list[tuple[Node, Node]] = dataclasses.field(default_factory=list)
    #: A fragment group whose computed rhs the SIMD groups splitting its rows
    #: build once, into a threadgroup tile they all read
    #: (``fragment_mma.share_operands``); it keeps the lhs as the MMA's A.
    share: bool = False
    #: The matmuls chained ahead of the group's op on its accumulator, in run
    #: order (:func:`_chain_links`): each runs into the group's cooperative
    #: tensor with operands of its own, before the next.
    links: list[MppLink] = dataclasses.field(default_factory=list)

    @property
    def acc_dtype(self) -> torch.dtype:
        """The cooperative tensor's dtype: float32, or int32 for int8 operands
        (a fold's too: its tensor has its product's type)."""
        return acc_dtype(self.lhs.dtype)

    @property
    def value_dtype(self) -> torch.dtype:
        """The dtype of the values the cooperative tensor holds: its own, or a
        fold's carry dtype that it holds as bits (``bits_of``)."""
        return self.bits_of or self.acc_dtype


@dataclasses.dataclass
class _Level:
    """A control-flow level the accumulator's storage crosses: ``owner``
    takes ``arg`` in as ``placeholder`` and gives the updated value back as
    ``exit``, which ``phi`` merges with ``arg`` after it."""

    owner: Node
    arg: Node
    placeholder: Node
    exit: Node
    phi: Node
    #: The owner's graph output slot that holds the updated value.
    slot: int


@dataclasses.dataclass
class MppLink:
    """A matmul chained ahead of its group's op on the group's accumulator,
    as ``m1`` is in ``m2 = baddbmm(m1, a2, b2)`` for ``m1 = baddbmm(acc, a1,
    b1)``: its operands, run into the group's cooperative tensor by the
    group's op type (:func:`_plan_link`)."""

    matmul: Node
    lhs: _Operand
    rhs: _Operand


MATERIALIZED_DOTS_PREFIX = "_helion_mpp_materialized_dots_"


@dataclasses.dataclass
class MppPlan:
    #: Use the bounded Scalar-layout handoff for locally connected dots.
    materialized_dots: bool = False
    by_matmul: dict[Node, MppGroup] = dataclasses.field(default_factory=dict)
    #: Each chained matmul (``MppGroup.links``) to its group and its index
    #: among the group's links.
    by_link: dict[Node, tuple[MppGroup, int]] = dataclasses.field(default_factory=dict)
    by_seed: dict[Node, MppGroup] = dataclasses.field(default_factory=dict)
    #: Seeds that start a fragment group's K loop from another fragment
    #: group's result, which each lane copies from that group's elements in
    #: its registers (:func:`_carry_seeds`): the seed, to its source group.
    carried: dict[Node, MppGroup] = dataclasses.field(default_factory=dict)
    #: Fragment tile sides' threadgroup tiles (``fragment_mma.tile_buffer``),
    #: each with the loops whose runs copy into it.
    frag_tiles: dict[str, tuple[tuple[str, int], list[Node]]] = dataclasses.field(
        default_factory=dict
    )
    #: The kernel's graphs as the planner read them.
    graphs: Graphs | None = None
    #: Threadgroup tiles staged at codegen, by the value they hold and how
    #: (:func:`_shared_stage_key`): a later op of the same chain reading the
    #: same value reads the tile an earlier op's staging wrote.
    staged_by_value: dict[tuple[object, ...], str] = dataclasses.field(
        default_factory=dict
    )
    by_mat: dict[Node, MppGroup] = dataclasses.field(default_factory=dict)
    by_vec: dict[Node, MppGroup] = dataclasses.field(default_factory=dict)
    #: Each ``_mpp_hoist`` node's group and operand side (0 lhs, 1 rhs).
    by_hoist: dict[Node, tuple[MppGroup, int]] = dataclasses.field(default_factory=dict)
    #: Loads of a staged operand that read a tensor the kernel writes: each
    #: runs after a device-memory barrier.
    fenced: set[Node] = dataclasses.field(default_factory=set)
    #: The storages the kernel writes, keyed by fake storage so views of one
    #: tensor fall together (as ``free_arange._check_write_once``).
    written: set[StorageWeakRef] = dataclasses.field(default_factory=set)
    #: Each op's (M, N) when either is over ``MAX_OP_TILE``'s, checked against
    #: the launch's SIMD groups (``check_mpp_launch``).
    wide: dict[int, tuple[int, int]] = dataclasses.field(default_factory=dict)
    #: The tensors staged because their matrix dims' strides are run-time
    #: values, each to those dims (:func:`plan_mpp_matmuls`), which codegen
    #: publishes as ``RUNTIME_STRIDES_GLOBAL``.
    runtime_strides: dict[str, tuple[int, ...]] = dataclasses.field(
        default_factory=dict
    )
    #: The lowering of every group when the config asks for fragments.
    fragment: FragmentLowering | None = None
    #: The lowering of computed operands in registers (``mpp_registers``),
    #: under an MPP config; codegen takes it for a group where the launch
    #: is one SIMD group.
    registers: RegisterLowering | None = None
    #: The groups whose ops take their operands in registers, each to the
    #: launch's threads codegen saw, which ``check_mpp_launch`` checks.
    register_groups: dict[int, int] = dataclasses.field(default_factory=dict)
    #: Each group's register run, or None for the staged op, decided once at
    #: its accumulator (:func:`_acc_expr`), which its run then follows:
    #: inside a loop the launch's thread axes codegen sees differ.
    register_specs: dict[int, RegisterRun | None] = dataclasses.field(
        default_factory=dict
    )
    #: The SIMD groups that split each group's K loop (``num_warps``): a
    #: fragment group's (``fragment_mma``) or a register run's
    #: (``mpp_registers``), each running the tile's 32-thread layout.
    split: int = 1
    #: A fragment plan's row values (``fragment_lines``), each to its M block.
    lines: dict[Node, int] = dataclasses.field(default_factory=dict)
    #: Each row reduction of a fragment result to its group.
    line_reds: dict[Node, MppGroup] = dataclasses.field(default_factory=dict)
    #: Each ``_frag_line_seed`` node, which seeds a loop-carried row value,
    #: to its M block.
    line_seeds: dict[Node, int] = dataclasses.field(default_factory=dict)
    #: Stores of row values, which lanes holding column 0 of their row write.
    line_stores: set[Node] = dataclasses.field(default_factory=set)
    #: Each ``_frag_hold`` node, an element value computed once into a
    #: fragment group's registers (``fragment_lines``), to its group.
    holds: dict[Node, MppGroup] = dataclasses.field(default_factory=dict)
    #: The SIMD groups that split each fragment group's grid rows
    #: (``metal_fragment_row_split``, ``fragment_mma.row_split_refusal``):
    #: each runs the tiles, as with a K split, on its share of the rows.
    row_split: int = 1
    #: Whether fragment runs load their device-view operands from
    #: threadgroup tiles (``metal_fragment_stage``,
    #: ``fragment_mma.tile_side``).
    stage: bool = False
    #: Whether non-natural 8x8 fragment runs keep matching 16-bit operand
    #: dtypes (``half`` or ``bfloat``) in their operand fragments instead of
    #: widening to ``simdgroup_float8x8`` (``metal_fragment_native_dtype``).
    native_fragment_dtype: bool = False
    #: How an MPP op stages a 4-bit view (``metal_mpp_stage_nibbles``,
    #: :func:`stages_nibbles`): 0 reads the view in place, 1 stages its codes
    #: as int8, 2 its bytes as they are, 3 its codes as int8 in an even-odd K
    #: order, which each SIMD group's op steps over (:func:`steps_nibbles`).
    stage_nibbles: int = 0
    #: The threadgroup tiles a staged 4-bit view's K loop alternates
    #: (``metal_mpp_stage_buffers``): 2 copies the next K tile's codes (or the
    #: stepped form's next half) into one while the op reads the other.
    stage_buffers: int = 1
    #: Whether the plan's fragment runs take the M5's 16x16 atom, decided
    #: at codegen's first fragment group (``fragment_mma.plan_atom``).
    nax: bool | None = None
    #: The stores that write exactly a group's tile of a tensor, each to the
    #: view of the tile it writes (:func:`_plan_tile_stores`): its element
    #: loop writes the values into a cooperative tensor of the tensor's
    #: dtype, which one ``cooperative_tensor::store`` writes to the view.
    tile_stores: dict[Node, View] = dataclasses.field(default_factory=dict)
    #: The element-loop stores to a tensor a later ``hl.barrier()`` phase
    #: reads (:func:`_order_memory`): that phase reaches it through a
    #: ``coherent(device)`` alias, which a cooperative tile store's tensor
    #: view can't write through, so they keep the element loop.
    handed_on: set[Node] = dataclasses.field(default_factory=set)

    #: Each group's op at the threadgroup's scope, by gid, as its
    #: accumulator's codegen declares it (``coop_layout.DestinationOp``);
    #: None for an op on register operands or fragments.  ``mpp_lines``
    #: reads the layouts of the ops lines lie over from it.
    dest_ops: dict[int, DestinationOp | None] = dataclasses.field(default_factory=dict)
    #: The bytes of threadgroup memory the line reductions' exchanges take,
    #: set when the kernel's launch is known (``mpp_lines.publish_lines``).
    line_exchange_bytes: int = 0

    def groups(self) -> list[MppGroup]:
        """Every group that holds a cooperative tensor: each matmul's, and
        each per-tile product's fold (:func:`_plan_fold`)."""
        out: list[MppGroup] = []
        for group in self.by_matmul.values():
            out.append(group)
            if group.fold is not None:
                out.append(group.fold)
        return out

    def invariant_views(self) -> list[View]:
        """The views of loads before their loops that ops read at the op
        (:func:`_invariant_view`): a pass under ``invariant_views``, and the
        ops of loops that run at most one trip (:func:`_once_views`)."""
        return [
            operand.view
            for group in self.groups()
            for _, *operands in op_sides(group)
            for operand in operands
            if operand.view is not None and operand.invariant is not None
        ]

    def invariant_tiles(self) -> set[str]:
        """The tiles that operands staged before their loops
        (:func:`_hoist_invariant`) are staged into, of the operands that are
        loads there, which their ops could read as device views instead
        (:func:`_invariant_view`); set by the hoists' codegen."""
        return {
            operand.tile
            for group, side in self.by_hoist.values()
            for operand in [(group.lhs, group.rhs)[side]]
            if operand.invariant is not None and operand.tile is not None
        }


def _node(value: object) -> Node:
    assert isinstance(value, Node)
    return value


def _seq(value: object) -> Sequence[object]:
    assert isinstance(value, (list, tuple))
    return value


def matmul_operands(matmul: Node) -> tuple[Node | None, Node, Node]:
    """A matmul's acc (None for none), lhs and rhs nodes."""
    acc, lhs, rhs = _MATMULS[matmul.target]
    return (
        None if acc is None or matmul.args[acc] is None else _node(matmul.args[acc]),
        _node(matmul.args[lhs]),
        _node(matmul.args[rhs]),
    )


class Graphs:
    """Follows values across the control-flow graphs of one kernel."""

    def __init__(self, graphs: list[GraphInfo]) -> None:
        # A rolled body can be listed again under a bookkeeping ID.
        # Only its first ID has the original enclosing control flow.
        self.graph_id = {g.graph: g.graph_id for g in reversed(graphs)}
        self.infos = {g.graph_id: g for g in graphs}
        #: Each while loop's condition and body graphs, to the loop.
        self.whiles: dict[object, Node] = {}
        #: Each control-flow graph's owner node and the arguments it passes in.
        self.owners: dict[object, tuple[Node, Sequence[object]]] = {}
        for g in graphs:
            for n in g.graph.nodes:
                if _tracing_ops.is_for_loop_target(n.target):
                    # Rolling can append an analysis copy of the body
                    # after the reachable owner. Keep the first call as
                    # control_flow_parent_entries does.
                    self.owners.setdefault(n.args[0], (n, _seq(n.args[3])))
                elif n.target is _tracing_ops._if:
                    self.owners.setdefault(n.args[1], (n, _seq(n.args[3])))
                    self.owners.setdefault(n.args[2], (n, _seq(n.args[4])))
                elif n.target is _tracing_ops._while_loop:
                    self.whiles[n.args[0]] = self.whiles[n.args[1]] = n

    @functools.cached_property
    def free_blocks(self) -> frozenset[int]:
        """Free ``hl.arange`` block ids of this kernel, computed once per pass."""
        return frozenset(free_arange_blocks())

    def info(self, gid: object) -> GraphInfo:
        """The graph a control-flow node's graph-id argument names."""
        assert isinstance(gid, int)
        return self.infos[gid]

    def if_branch(self, gid: object) -> tuple[IfGraphInfo, list[tuple[int | str, ...]]]:
        """An if branch graph's info and its ``branches_outputs``: per
        variable the ``_if`` gives back, its slot in each branch graph's
        output, or its name for the branch that leaves it as it was."""
        from ..device_ir import IfGraphInfo

        info = self.info(gid)
        assert isinstance(info, IfGraphInfo) and info.branches_outputs is not None
        return info, info.branches_outputs

    def owner(self, node: Node) -> Node | None:
        entry = self.owners.get(self.graph_id[node.graph])
        return entry[0] if entry is not None else None

    def within(self, graph: Graph, outer: Graph) -> bool:
        """Whether ``graph`` is ``outer`` or runs inside control flow in it."""
        while graph is not outer:
            gid = self.graph_id[graph]
            node = self.owners[gid][0] if gid in self.owners else self.whiles.get(gid)
            if node is None:
                return False
            graph = node.graph
        return True

    def carried(self, placeholder: Node) -> bool:
        """Whether ``placeholder`` is a value its graph's own loop carries, or
        an input of a while loop's graph, rather than a value passed in once."""
        gid = self.graph_id[placeholder.graph]
        if gid in self.whiles:
            return True
        owner = self.owner(placeholder)
        return (
            owner is not None
            and _tracing_ops.is_for_loop_target(owner.target)
            and _carry(placeholder, owner) is not None
        )

    def outer(self, placeholder: Node) -> object:
        """The value the enclosing graph passes in for ``placeholder``."""
        _, args = self.owners[self.graph_id[placeholder.graph]]
        return args[_placeholder_index(placeholder)]

    def origin(self, node: Node) -> Node:
        """Follow ``_new_var`` and placeholders out to the defining node.

        A placeholder that its loop carries holds the passed-in value only on
        the first iteration, so the walk stops there.
        """
        while True:
            if node.target is _tracing_ops._new_var:
                node = _node(node.args[0])
                continue
            owner = self.owner(node) if node.op == "placeholder" else None
            if owner is None:
                return node
            if (
                _tracing_ops.is_for_loop_target(owner.target)
                and _carry(node, owner) is not None
            ):
                return node
            outer = self.outer(node)
            if not isinstance(outer, Node):
                return node
            node = outer


def _placeholder_index(placeholder: Node) -> int:
    return list(placeholder.graph.find_nodes(op="placeholder")).index(placeholder)


def _carry(placeholder: Node, loop: Node) -> Node | None:
    """The getitem of ``loop`` that carries ``placeholder`` into the next
    iteration, or None for a read-only input: the loop's argument for a
    carried name meets its output in a ``_phi`` after the loop."""
    arg = _seq(loop.args[3])[_placeholder_index(placeholder)]
    if not isinstance(arg, Node):
        return None
    for user in arg.users:
        if user.target is _tracing_ops._phi and user.args[0] is arg:
            out = user.args[1]
            if (
                isinstance(out, Node)
                and out.target is operator.getitem
                and out.args[0] is loop
            ):
                return out
    return None


def block_id_of(size: object) -> int | None:
    return CompileEnvironment.current().resolve_block_id(size)


def _dim_of(size: object) -> tuple[int, int] | None:
    """A matmul dim as ``(block, factor)``: a block, or a dim of length
    ``factor * block`` held as per-thread parts."""
    block = block_id_of(size)
    return (block, 1) if block is not None else factored_size(size)


def _uniform_int(value: object, graphs: Graphs) -> bool:
    """Every thread holds the same integer: a Python or symbolic int, or a 0-d
    tensor of an integer dtype.  A view's origin and extent are cast to
    ``long``, which would truncate a fractional base or bound."""
    if not isinstance(value, Node):
        return isinstance(value, int) and not isinstance(value, bool)
    val = graphs.origin(value).meta.get("val")
    if isinstance(val, torch.Tensor):
        return val.ndim == 0 and val.dtype in _INT_DTYPES
    return isinstance(val, (int, torch.SymInt)) and not isinstance(val, bool)


def _scalar_index(index: object, graphs: Graphs) -> bool:
    """Whether a subscript entry selects one element of its tensor dim, the
    same for every thread.  As ``SubscriptIndexing.compute_shape`` decides,
    an int or a SymInt that is not a block size drops its dim; it is uniform
    when every symbol in it is a loop offset (an ``hl.grid`` index, a
    ``tile.begin`` or a ``tile.id``) or a host value.  A 0-d integer tensor
    is one value for every thread."""
    if isinstance(index, int):
        return not isinstance(index, bool)
    if not isinstance(index, Node):
        return False
    val = index.meta.get("val")
    if isinstance(val, torch.SymInt):
        expr = val._sympy_()
        origins = HostFunction.current().expr_to_origin
        for sym in expr.free_symbols:
            info = origins.get(sym)
            if info is None or isinstance(info.origin, BlockSizeOrigin):
                return False
            origin = info.origin
            loop_offset = type(origin) is GridOrigin or isinstance(
                origin, (TileBeginOrigin, TileIdOrigin)
            )
            if not (loop_offset or origin.is_host()):
                return False
        return True
    return _uniform_int(index, graphs)


def _tile_base(node: Node, graphs: Graphs) -> tuple[int, Node | int] | None:
    """``(block, base)`` of ``base + tile.index`` (an ``add`` with alpha 1 of
    a tile's index and a uniform integer)."""
    if node.target is not torch.ops.aten.add.Tensor or node.kwargs.get("alpha", 1) != 1:
        return None
    a, b = node.args
    for t, other in ((a, b), (b, a)):
        if (
            isinstance(t, Node)
            and t.target is tile_index
            and _uniform_int(other, graphs)
        ):
            block = block_id_of(_node(t.args[0]).meta["val"])
            if block is not None:
                assert isinstance(other, (Node, int))
                return block, other
    return None


def _view_dim(index: object, size: object, graphs: Graphs) -> Dim:
    """A view dim from a load index: a tile, ``base + tile.index``, ``base +
    hl.arange(block)``, a widened ``hl.arange``, or a ``:`` slice (``size``
    is the dim's size in the load's value)."""
    if isinstance(index, slice):
        block = block_id_of(size)
        if index != slice(None) or block is None:
            raise _NotAView(f"an MPP view index {index!r}")
        return Dim(block, full=True)
    if not isinstance(index, Node):
        raise _NotAView(f"an MPP view index {index!r}")
    if isinstance(index.meta["val"], torch.SymInt):
        block = block_id_of(index.meta["val"])
        if block is None:
            raise _NotAView("an MPP view index that is not a tile")
        return Dim(block)
    node = graphs.origin(index)
    index_node = node
    base: Node | int | None = None
    if widened := widened_iota(node):
        block, factor = widened
        return Dim(block, iota=node, index=node, factor=factor)
    if tb := _tile_base(node, graphs):
        return Dim(tb[0], base=tb[1], index=node)
    if node.target is torch.ops.aten.add.Tensor:
        # aten.add.Tensor(x, y, alpha=a) is x + a * y: only alpha 1 adds a
        # unit-step index.
        a, b = node.args
        if node.kwargs.get("alpha", 1) != 1:
            a = b = None
        if isinstance(a, Node) and a.target is _IOTA:
            node, other = a, b
        elif isinstance(b, Node) and b.target is _IOTA:
            node, other = b, a
        else:
            raise _NotAView("an MPP view index that is not base + hl.arange")
        if not _uniform_int(other, graphs):
            raise _NotAView("an MPP view index base that is not a uniform integer")
        assert isinstance(other, (Node, int))
        base = other
    if node.target is not _IOTA:
        raise _NotAView("an MPP view index that is not a tile or base + hl.arange")
    if node.kwargs.get("start", 0) != 0 or node.kwargs.get("step", 1) != 1:
        raise _NotAView("an MPP view hl.arange with a start or a step")
    block = block_id_of(node.meta["val"].size(0))
    if block is None:
        raise _NotAView("an MPP view hl.arange whose length is not a block")
    env = CompileEnvironment.current()
    if not env.block_sizes[block].reduction and block not in graphs.free_blocks:
        if (
            isinstance(base, Node)
            and (origin := graphs.origin(base)).target is tile_begin
            and block_id_of(_node(origin.args[0]).meta["val"]) == block
        ):
            return Dim(block, index=index_node)
        raise _NotAView("an MPP view hl.arange over an active tile block")
    return Dim(block, iota=node, base=base, index=index_node)


def _broadcasts(size: int | torch.SymInt, dim: Dim) -> bool:
    """Whether a tensor dim of ``size`` that ``dim`` indexes broadcasts:
    Helion's loads drop a dim of size 1, reading its element 0 at every
    index, where a view reads it once at the index's origin.  Only a plain
    tile index of a tile one element wide reads that element as a view
    does, from the origin 0 that ``view_args`` gives such a dim at any
    begin of the tile."""
    env = CompileEnvironment.current()
    if not env.known_equal(size, 1):
        return False
    if dim.base is not None or dim.iota is not None or dim.factor != 1 or dim.full:
        return True
    extent = env.block_sizes[env.canonical_block_id(dim.block_id)].size
    return not (isinstance(extent, (int, torch.SymInt)) and env.known_equal(extent, 1))


def _view(
    operand: Node,
    dims: tuple[tuple[int, int], tuple[int, int]],
    batch: int | None,
    graphs: Graphs,
) -> View:
    """A device view: a load, or its transpose, whose value is 2-D, or 3-D
    for a batched matmul's operand.  Its two matrix dims are indexed by
    tiles, ``base + tile.index``, ``base + hl.arange``, a widened
    ``hl.arange`` or ``:``, with an optional mask ``index < bound`` on one
    ``hl.arange`` dim; a batched operand's leading dim by the batch tile, or
    ``:`` over a dim of size 1; every other tensor dim by a uniform integer,
    which drops it."""
    permute = torch.ops.aten.permute.default
    rank = operand.meta["val"].ndim
    swap = [1, 0] if rank == 2 else [0, 2, 1]
    transposed = operand.target is permute and list(_seq(operand.args[1])) == swap
    if transposed:
        operand = _node(operand.args[0])
    if operand.target is not load:
        raise _NotAView("an MPP operand that is not a load")
    host, subscript, extra_mask = operand.args[:3]
    assert isinstance(host, Node)
    index = _seq(subscript)
    tensor = host.meta["val"]
    value = operand.meta["val"]
    assert isinstance(tensor, torch.Tensor) and isinstance(value, torch.Tensor)
    if len(index) != tensor.ndim:
        raise _NotAView("an MPP view whose subscript does not index every tensor dim")
    if tensor.dtype not in _OPERAND_DTYPES:
        raise metal_unsupported(f"an MPP operand of dtype {tensor.dtype}")
    positions: list[int] = []
    outer: list[tuple[int, Node | int]] = []
    batch_dim: tuple[int, int] | None = None
    for i, x in enumerate(index):
        if not _scalar_index(x, graphs):
            positions.append(i)
            continue
        assert isinstance(x, (Node, int))
        outer.append((i, x))
    if len(positions) != rank:
        raise _NotAView(
            "an MPP view whose load is not 2-D, or batched 3-D, after its scalar "
            "indices"
        )
    if rank == 3:
        # The value's leading dim is the batch: the batch tile's index, whose
        # block _mnk matched, or ':' over a batch of size 1 (one index, 0).
        b = positions.pop(0)
        x = index[b]
        val = x.meta.get("val") if isinstance(x, Node) else None
        if batch is not None and isinstance(val, torch.SymInt):
            if _broadcasts(tensor.size(b), Dim(batch)):
                raise _NotAView(
                    "an MPP view of a batch of 1 that the batch tile broadcasts"
                )
            batch_dim = (b, batch)
        elif batch is None and x == slice(None):
            outer.append((b, 0))
        else:
            raise _NotAView("an MPP view whose batch index is not the batch tile")
    # The matrix dims' strides decide the descriptor's transpose flag and the
    # view's unit-stride dim, so they must be compile-time facts.  A symbolic
    # size, or an outer dim's stride, only moves the handle's base or bounds
    # its extents, which the view reads at run time (view_args).
    env = CompileEnvironment.current()
    known = [env.known_stride(tensor, p) for p in positions]
    if None in known:
        # A hint only for a host tensor whose traced layout has the unit
        # stride a view needs: fixing its strides is then what stands between
        # it and a device view (stride_hint).
        # The hints, which record no guard (a symbolic stride == 1 would).
        traced = [env.size_hint(tensor.stride(p)) for p in positions]
        hint = None
        if host.target is _tracing_ops._host_tensor and 1 in traced:
            strided = tuple(
                p for p, s in zip(positions, known, strict=True) if s is None
            )
            hint = (cast("str", host.args[0]), strided)
        raise _NotAView(
            "an MPP view whose matrix dims have run-time strides", strides=hint
        )
    strides = cast("list[int]", known)
    if 1 not in strides:
        raise _NotAView("an MPP view without a unit stride")
    first = rank - 2
    value_dims = [
        _view_dim(index[p], value.size(first + j), graphs)
        for j, p in enumerate(positions)
    ]
    if any(
        _broadcasts(tensor.size(p), d)
        for p, d in zip(positions, value_dims, strict=True)
    ):
        # The load repeats the dim's one element along the tile; a view
        # would read it once.
        raise _NotAView("an MPP view of a size-1 dim that a tile broadcasts")
    # A widened dim's extent is its size (view_args), a literal; a run-time
    # size is c x the loop's end only through the binding's key
    # (factored_dims._check_extent), so the operand is staged instead.
    from .backend import static_extent

    if any(
        d.factor != 1 and static_extent(tensor.size(p)) is None
        for d, p in zip(value_dims, positions, strict=True)
    ):
        raise _NotAView("an MPP view of a widened dim of run-time size")
    if extra_mask is not None:
        if rank == 3:
            raise _NotAView("a masked batched MPP view")
        _view_mask(extra_mask, value_dims, graphs)
    if transposed:
        value_dims.reverse()
        positions.reverse()
        strides.reverse()
    view_dims = (value_dims[0], value_dims[1])
    if tuple((d.block_id, d.factor) for d in view_dims) != dims:
        raise metal_unsupported("an MPP view whose dims are not the matmul's blocks")
    return View(
        tensor,
        view_dims,
        (positions[0], positions[1]),
        (strides[0], strides[1]),
        tuple(outer),
        batch_dim,
    )


def _producers(node: Node, graphs: Graphs) -> list[Node]:
    """The nodes a staged operand is computed from, out to its loads,
    placeholders and constants."""
    out: list[Node] = []
    work = [node]
    seen = {node}
    while work:
        n = graphs.origin(work.pop())
        if n.op != "call_function":
            continue
        out.append(n)
        if n.target is load:
            continue
        for inp in n.all_input_nodes:
            if inp not in seen:
                seen.add(inp)
                work.append(inp)
    return out


def _nested_loads(node: Node, graphs: Graphs) -> list[Node]:
    """The loads in the graphs a control-flow node runs, at any depth."""
    if _tracing_ops.is_for_loop_target(node.target):
        ids = [node.args[0]]
    elif node.target is _tracing_ops._if:
        ids = [node.args[1], node.args[2]]
    elif node.target is _tracing_ops._while_loop:
        ids = [*node.args[:2], *node.args[3:4]]
    else:
        return []
    out: list[Node] = []
    for gid in ids:
        if gid is None:
            continue
        for n in graphs.info(gid).graph.nodes:
            out += [n] if n.target is load else _nested_loads(n, graphs)
    return out


def _operand(
    node: Node,
    dims: tuple[tuple[int, int], tuple[int, int]],
    batch: int | None,
    graphs: Graphs,
    widen: bool = False,
    invariant_views: bool = False,
    nibbles: bool = False,
    left: _Operand | None = None,
    narrow: bool = False,
    centered_nibbles: bool = False,
) -> _Operand:
    """A device view when the operand is one, else staged.  The threads
    compute a staged operand in the Scalar layout, one element per block
    coordinate (``c`` parts on a factored K), and write it into the tile at
    those coordinates, so every node it is computed from must meet its
    operands' dims by block.  A staged float32 operand that widens a 16-bit
    view records the view (``widened``), which MPP's register runs may read
    instead (``mpp_registers``).  Under the fragment lowering, with
    ``widen`` (:func:`_widen`), an lhs of float32 that widens a 16-bit view
    (:func:`_widened_view`) of at most :data:`_WIDENED_ROWS` rows, as a
    decode's activation does, is that view, read and widened at each
    element (``few_rows``).  A load before the operand's loop is its device
    view under ``invariant_views``, and records the view otherwise
    (:func:`_invariant_view`).  With ``nibbles`` (a right operand, on MPP's
    cooperative ops, beside the left operand ``left``), 4-bit codes
    unpacked from bytes along K are the 4-bit view of the bytes
    (:func:`_nibble_view`).  A staged 16-bit operand that rounds a float32
    view (:func:`_narrowed_view`) records the view (``narrowed``), and is
    that view with ``narrow`` (the fragment lowering)."""
    try:
        view = _view(node, dims, batch, graphs)
    except _NotAView as not_a_view:
        val = node.meta["val"]
        assert isinstance(val, torch.Tensor)
        odd_codes = None
        if nibbles and batch is None and left is not None:
            nibble_view = _nibble_view(
                node, dims, graphs, left, centered=centered_nibbles
            )
            if nibble_view is not None:
                return _Operand(val.dtype, nibble_view)
            odd_codes = _nibble_view(
                node, dims, graphs, left, odd_k=True, centered=centered_nibbles
            )
        widened = _widened_view(node, dims, batch, graphs)
        if widened is not None and widen and _few_rows(widened):
            return _Operand(val.dtype, widened, few_rows=True)
        narrowed = _narrowed_view(node, dims, batch, graphs)
        if narrowed is not None and narrow:
            return _Operand(val.dtype, narrowed, narrowed=narrowed)
        if val.dtype not in _OPERAND_DTYPES:
            raise metal_unsupported(f"an MPP operand of dtype {val.dtype}") from None
        invariant = _invariant_view(node, dims, batch, graphs)
        if invariant is not None and invariant_views:
            return _Operand(invariant.tensor.dtype, invariant, invariant=invariant)
        positional_rebind.check_positional_merges(
            _producers(node, graphs), _STAGE_REBIND
        )
        seen = _RUNTIME_STRIDE_OPERANDS.get()
        if not_a_view.strides is not None and seen is not None:
            name, strided = not_a_view.strides
            seen[name] = tuple(sorted({*seen.get(name, ()), *strided}))
        return _Operand(
            val.dtype,
            widened=widened,
            narrowed=narrowed,
            invariant=invariant,
            odd_codes=odd_codes,
        )
    return _Operand(view.tensor.dtype, view)


def _nonnegative_outer(x: object) -> bool:
    """Whether a view's outer index is an int literal (which ``view_args``
    normalizes when negative) or a provably non-negative ``SymInt`` (so the
    MPP view's ``0 <= idx < size`` guard matches Scalar Metal's indexing)."""
    if isinstance(x, int):
        return True
    if not isinstance(x, Node):
        return False
    val = x.meta.get("val")
    return isinstance(val, torch.SymInt) and not scalar_index_may_be_negative(val)


def _invariant_view(
    node: Node,
    dims: tuple[tuple[int, int], tuple[int, int]],
    batch: int | None,
    graphs: Graphs,
) -> View | None:
    """The device view of a value its K loop takes from before the loop, a
    load there indexed by tiles and ``:`` alone, which reads at the op what
    the load read: every index is a provably non-negative tile offset or a
    literal, the same in every iteration.  A pass reads it so (:func:`_operand`'s
    ``invariant_views``) when staging it before the loop would leave too
    little threadgroup memory (``MetalBackend.finalize_kernel_def``), for an
    MPP op in a loop that runs at most one trip (:func:`_once_views`), and in
    materialized multi-dot plans whose writes are all fresh allocations; a
    view of a tensor the kernel writes is staged again
    (:func:`_order_memory`)."""
    origin = graphs.origin(node)
    loop = _enclosing_loop(node.graph, graphs)
    if loop is None or not graphs.within(loop.graph, origin.graph):
        return None
    try:
        view = _view(origin, dims, batch, graphs)
    except (_NotAView, exc.BackendUnsupported):
        return None
    if any(not _nonnegative_outer(x) for _, x in view.outer) or any(
        d.iota is not None or d.base is not None or d.bound is not None or d.factor != 1
        for d in view.dims
    ):
        return None
    return view


#: The most rows a fragment group's activation may have to be read as the
#: view it widens (:func:`_operand`): a few-row matmul's.
_WIDENED_ROWS = 16


def _widen(allowed: bool, weight: Node, graphs: Graphs) -> bool:
    """Whether a fragment group (``allowed``: its K tiles whole and not
    loaded a tile ahead) may read its lhs, a few-row activation, as the
    16-bit view it widens (:func:`_operand`), which transposes the group
    (``fragment_mma.transposed``): the rhs ``weight`` then is the MMA's A.
    Only for the weights that form was measured to pay on: codes unpacked
    from integer words by shifts (as 4- and 8-bit affine weights are), each
    tensor read once per element and none at an index read from memory.  Codes that straddle two words (5 or 6 bits) ran slower in that
    form and stay untransposed, as do other computed weights (a dense int8
    weight, a lookup table's), whose transposed form wasn't measured."""
    if not allowed:
        return False
    producers = _producers(weight, graphs)
    loads = [n for n in producers if n.target is load]
    keys = [storage_key(n) for n in loads]
    codes = any(
        isinstance(val := n.meta.get("val"), torch.Tensor)
        and not val.dtype.is_floating_point
        for n in loads
    )
    unpacked = any(
        isinstance(n.target, torch._ops.OpOverload)
        and n.target.overloadpacket in _SHIFTS
        for n in producers
    )
    gathered = any(
        m.target is load
        for n in loads
        for index in n.all_input_nodes
        for m in _producers(index, graphs)
    )
    return codes and unpacked and not gathered and len(keys) == len(set(keys))


#: The right shifts that unpack codes from words (:func:`_widen`).
_SHIFTS = (torch.ops.aten.__rshift__, torch.ops.aten.bitwise_right_shift)


def _widened_view(
    node: Node,
    dims: tuple[tuple[int, int], tuple[int, int]],
    batch: int | None,
    graphs: Graphs,
) -> View | None:
    """The 16-bit device view a float32 operand widens (``x.to(float32)``),
    exactly, or None."""
    return _converted_view(
        node, (torch.float32,), (torch.float16, torch.bfloat16), dims, batch, graphs
    )


def _narrowed_view(
    node: Node,
    dims: tuple[tuple[int, int], tuple[int, int]],
    batch: int | None,
    graphs: Graphs,
) -> View | None:
    """The float32 device view a 16-bit operand rounds (``x.to(float16)``),
    or None.  Only a view over tiles (or ``:`` slices): a view's element
    past its extent reads 0, which along a ``base + hl.arange`` dim is the
    tensor's end or the load's bound, where the computed operand is 0 past
    its K loop's end (the run's ``k_live``)."""
    view = _converted_view(
        node, (torch.float16, torch.bfloat16), (torch.float32,), dims, batch, graphs
    )
    if view is None or any(
        d.iota is not None or d.base is not None or d.bound is not None or d.factor != 1
        for d in view.dims
    ):
        return None
    return view


def _converted_view(
    node: Node,
    to: tuple[torch.dtype, ...],
    of: tuple[torch.dtype, ...],
    dims: tuple[tuple[int, int], tuple[int, int]],
    batch: int | None,
    graphs: Graphs,
) -> View | None:
    """The device view of a dtype in ``of`` that ``node`` converts to a dtype
    in ``to``, or None."""
    val = node.meta["val"]
    if node.target not in CONVERSIONS or val.dtype not in to:
        return None
    source = node.args[0]
    if not isinstance(source, Node):
        return None
    source_val = source.meta.get("val")
    if not isinstance(source_val, torch.Tensor) or source_val.dtype not in of:
        return None
    try:
        return _view(source, dims, batch, graphs)
    except (_NotAView, exc.BackendUnsupported):
        return None


#: The ops of a dtype conversion (``x.to(dtype)``).
CONVERSIONS = (
    torch.ops.prims.convert_element_type.default,
    torch.ops.aten._to_copy.default,
)

#: MPP's 4-bit right-operand element types (``MPPTensorOpsMatMul2d.h``), by
#: whether the codes are signed, with the left operand dtypes each pairs
#: with: ``int8_t x int4b_format -> int32_t`` and ``half`` or ``bfloat`` x
#: either format -> float.
NIBBLE_FORMATS = ("int4b_format", "uint4b_format")
_NIBBLE_LEFTS = {
    True: (NIBBLE_FORMATS[0], (torch.int8, torch.float16, torch.bfloat16)),
    False: (NIBBLE_FORMATS[1], (torch.float16, torch.bfloat16)),
}


#: The largest int32 sum an int8 MPP op keeps exact on every GPU measured:
#: an M4 Pro rounds past 2**24. Larger accumulators split their bits
#: between two tensors on such GPUs (``msl_ast_walker._emit_coop_run``).
_INT8_EXACT = 1 << 24


def _int8_sum_exact(group: MppGroup) -> bool:
    """Keep the staging policy for signed nibbles strictly below 2**24."""
    bound = _int8_sum_bound(group, 8)
    return bound is not None and bound < _INT8_EXACT


def _int8_sum_bound(group: MppGroup, rhs_bound: int) -> int | None:
    """An absolute bound on an int8 x int8 op's partial sums, each product
    at most 128 x ``rhs_bound`` (8 for signed nibbles, 128 for full int8).
    A product the op starts afresh
    at each K tile (no seed) sums the tile, a static block's or at most an
    op's; an accumulator the op carries across the K loop from a
    constant fill sums the fill and the K loop's codes.  A staged seed, an
    update of the accumulator before each op and a carry across an
    enclosing loop add what this doesn't count."""
    from .backend import static_extent

    codes = static_extent(CompileEnvironment.current().block_sizes[group.k_block].size)
    start = 0
    if group.seed is None:
        # A product the op starts afresh sums one K tile: a static block's
        # codes, else at most an op's widest K (``MAX_OP_TILE``), which
        # ``_codegen_matmul`` refuses a larger op tile past.
        tile = _static_tile(group.k_block)
        codes = tile if tile is not None else MAX_OP_TILE[2]
    else:
        if group.seed.target is not full or group.update or len(group.levels) > 1:
            return None
        fill = group.seed.args[1]
        assert isinstance(fill, (int, float))
        start = abs(int(fill))
    return None if codes is None else start + codes * group.k_factor * 128 * rhs_bound


def _nibble_view(
    node: Node,
    dims: tuple[tuple[int, int], tuple[int, int]],
    graphs: Graphs,
    left: _Operand,
    odd_k: bool = False,
    centered: bool = False,
) -> View | None:
    """The 4-bit view (``View.nibbles``) of a right operand that unpacks
    4-bit codes from bytes packed two to a byte along K, or None.

    The operand, ``[K, N]`` or the transpose of ``[N, K]``, converts codes
    to a dtype MPP pairs the codes with, as it does the left operand
    (``left``): ``c.to(dtype)`` for the unsigned codes ``c
    = (byte >> ((k % 2) * 4)) & 15`` (``uint4b_format``), or for the signed
    ``((c ^ 8) - 8)`` (``int4b_format``), where ``byte`` loads element ``k
    // 2`` of a uint8 or int8 tensor dim of unit stride, ``w[n, k.index //
    2]`` (optionally through an integer ``.to``), with no mask, ``k`` the K
    tile's index, and the shift broadcast along K.  A 3-D tensor holds the
    bytes one K step at a time, ``w[s, n, b]`` for step ``s`` (a K-step-major
    layout, each step's rows contiguous): its leading dim takes a uniform
    index, ``w[s, n, (k.index - k.begin) // 2]``, and each K tile is one
    whole step (a fixed ``block_size`` of the step's codes, over a loop of
    whole steps), its codes read from the step's start; the step index
    moves the view's base (an outer dim).  MPP pairs an int8 left
    operand with signed codes only and a 16-bit float with either; it reads
    the bytes itself, two codes to a byte with the even k in the low nibble,
    as the expression unpacks them, so the codes need no unpacking or
    staging.  The K loop must start at an even k, so that each tile's
    first code is a low nibble, and end at an even one (``odd_k`` drops
    that condition alone, for :func:`_operand` to tell codes that an odd K
    extent alone keeps computed), the bytes' and the loop's extents must be
    static, and
    their codes must span fewer than 2**31 elements at the widest op tile,
    which an MPP handle indexes in int32.
    Bytes with a dim of size 1 stay a computed operand: Helion's loads
    drop such a dim, repeating its element wherever a tile indexes it.  A
    staged bfloat left operand may be staged into a float32 tile
    (:func:`_stage_in_float`), which MPP doesn't pair with 4-bit codes, so
    codes beside one stay a computed operand, as do codes in any other
    expression, including signed codes written another way."""
    (k_block, k_factor), (n_block, n_factor) = dims
    if k_factor != 1 or n_factor != 1:
        return None
    value = graphs.origin(node)
    # The K axis of the value the conversion and the unpacking compute.
    k_axis = 0
    if value.target is torch.ops.aten.permute.default and list(_seq(value.args[1])) == [
        1,
        0,
    ]:
        value = graphs.origin(_node(value.args[0]))
        k_axis = 1
    if value.target is not _CONVERT or not isinstance(value.args[0], Node):
        return None
    out_dtype = value.meta["val"].dtype
    codes = graphs.origin(value.args[0])
    signed = False
    is_centered = False
    if (
        codes.target is torch.ops.aten.sub.Tensor
        and codes.args[1] == 8
        and codes.kwargs.get("alpha", 1) == 1
        and isinstance(codes.args[0], Node)
    ):
        flipped = graphs.origin(codes.args[0])
        if (
            flipped.target is torch.ops.aten.bitwise_xor.Scalar
            and flipped.args[1] == 8
            and isinstance(flipped.args[0], Node)
        ):
            codes = graphs.origin(flipped.args[0])
            signed = True
        elif centered and out_dtype == torch.int8 and left.dtype == torch.int8:
            codes = flipped
            signed = True
            is_centered = True
        else:
            return None
    fmt, lefts = _NIBBLE_LEFTS[signed]
    if out_dtype not in lefts or left.dtype not in lefts:
        return None
    if left.staged and left.dtype == torch.bfloat16:
        return None
    if not (
        codes.target is torch.ops.aten.bitwise_and.Scalar
        and codes.args[1] == 15
        and isinstance(codes.args[0], Node)
    ):
        return None
    shifted = graphs.origin(codes.args[0])
    if not (
        isinstance(shifted.target, torch._ops.OpOverload)
        and shifted.target.overloadpacket in _SHIFTS
        and all(isinstance(a, Node) for a in shifted.args[:2])
    ):
        return None
    byte = graphs.origin(_node(shifted.args[0]))
    if byte.target is _CONVERT and byte.meta["val"].dtype in _INT_DTYPES:
        byte = graphs.origin(_node(byte.args[0]))
    if byte.target is not load or byte.args[2] is not None:
        return None
    host = byte.args[0]
    assert isinstance(host, Node)
    tensor = host.meta["val"]
    index = _seq(byte.args[1])
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.dtype not in (torch.uint8, torch.int8)
        or tensor.ndim not in (2, 3)
        or len(index) != tensor.ndim
        or not _parity_shift(_node(shifted.args[1]), k_block, k_axis, graphs)
    ):
        return None
    # A 3-D tensor's leading dim is the K step, the same for every thread.
    steps = tensor.ndim == 3
    if steps and not _scalar_index(index[0], graphs):
        return None
    lead = int(steps)
    k_pos, n_pos = lead + k_axis, lead + 1 - k_axis
    half = index[k_pos]
    if not isinstance(half, Node):
        return None
    half = graphs.origin(half)
    if not (
        half.target is torch.ops.aten.div.Tensor_mode
        and half.kwargs.get("rounding_mode") == "floor"
        and half.args[1] == 2
        and (
            _local_tile_index(half.args[0], k_block, graphs)
            if steps
            else _is_tile_index(half.args[0], k_block, graphs)
        )
    ):
        return None
    try:
        n_dim = _view_dim(index[n_pos], byte.meta["val"].size(n_pos - lead), graphs)
    except _NotAView:
        return None
    if n_dim.block_id != n_block or n_dim.factor != 1:
        return None
    from .backend import static_extent

    env = CompileEnvironment.current()
    k_stride = env.known_stride(tensor, k_pos)
    n_stride = env.known_stride(tensor, n_pos)
    k_size = static_extent(tensor.size(k_pos))
    n_size = static_extent(tensor.size(n_pos))
    codes = static_extent(env.block_sizes[k_block].size)
    if (
        k_stride != 1
        or n_stride is None
        or k_size is None
        or n_size is None
        # A view whose K ends in an odd code multiplies the last byte's
        # other code by the left operand's next element (M5 Max, macOS 27:
        # 92% of the elements wrong at K = 271): the codes stay computed.
        or (not odd_k and (codes is None or codes % 2 == 1))
        # The codes' span at the widest op tile, which can pass the
        # tensor's extents (``view_span``, which codegen checks): an MPP
        # handle indexes in int32, while the bytes' loads compute 64-bit
        # offsets.
        or max(2 * k_size, MAX_OP_TILE[2]) + (max(n_size, WIDE_TILE) - 1) * 2 * n_stride
        > 2**31 - 1
        or env.known_equal(tensor.size(k_pos), 1)
        or env.known_equal(tensor.size(n_pos), 1)
        or not _even_begin(byte, k_block, graphs)
    ):
        return None
    k_dim, outer = Dim(k_block), ()
    if steps:
        # The tile's local codes are [0, tile) of its step, which the view
        # reads whole: so the tile is the step, a fixed ``block_size``, and
        # every tile of the loop is whole.
        tile = _static_tile(k_block)
        extent = static_extent(env.block_sizes[k_block].size)
        if tile is None or tile != 2 * k_size or extent is None or extent % tile:
            return None
        step = index[0]
        assert isinstance(step, (Node, int))
        k_dim, outer = Dim(k_block, full=True), ((0, step),)
    return View(
        tensor,
        (k_dim, n_dim),
        (k_pos, n_pos),
        (1, 2 * n_stride),
        outer,
        nibbles=fmt,
        centered=is_centered,
    )


def nibble_stageable(group: MppGroup) -> bool:
    """Whether ``metal_mpp_stage_nibbles`` can stage the group's rhs: a 4-bit
    view of signed codes (:func:`_nibble_view`, either two's-complement
    ``((nib ^ 8) - 8)`` or centered unsigned ``(nib - 8)``) beside an int8 lhs,
    which the staged tile holds as int8 codes, in an op of its own (no chained
    ops share its accumulator)."""
    rhs = group.rhs
    return (
        rhs.view is not None
        and rhs.view.nibbles == NIBBLE_FORMATS[0]
        and group.lhs.dtype == torch.int8
        and not group.links
    )


def stages_nibbles(group: MppGroup, operand: _Operand) -> bool:
    """Whether the op stages ``operand``, its rhs, in a threadgroup tile of
    int8 codes rather than reading its 4-bit view in place
    (``metal_mpp_stage_nibbles``): every thread of the threadgroup copies its
    share of each K tile's bytes into the tile (:func:`_stage_nibbles`),
    which all the op's SIMD groups read, so the codes leave device memory
    once per threadgroup rather than once per SIMD group's rows.  Only on
    MPP's own ops (not a fragment or register run)."""
    plan = current_plan()
    return (
        plan.stage_nibbles > 0
        and operand is group.rhs
        and plan.fragment is None
        and plan.register_specs.get(group.gid) is None
        and nibble_stageable(group)
    )


def steps_nibbles(group: MppGroup) -> bool:
    """Whether the group's op steps K over its staged int8 codes, a SIMD
    group at a time (``metal_mpp_stage_nibbles=3``).  The tile holds each
    32 codes' even K positions, then the odd ones, which the threads expand
    from the packed bytes with three operations per four codes (the low
    nibbles of a 16-byte word, then the high ones), rather than the
    interleave that puts them in K order.  Each SIMD group runs its own op
    over :data:`STEP_ROWS` rows of the tile, :data:`STEP_K` codes a step,
    its left input built in registers from the activation's K positions in
    the tile's order, each lane's elements of a row a few aligned words of
    the row (``msl_ast_walker._StepGather``): the integer dot over a step,
    and so the run, is that of the two operands in K order.  The steps run
    four at a time in a loop the compiler keeps rolled, whose unrolled body
    of eight steps ran 1.4 to 2.6 times as long (M5 Max, the int8 x 4-bit
    GEMMs of MG1.5 at 128 rows)."""
    return current_plan().stage_nibbles == 3 and stages_nibbles(group, group.rhs)


def _local_tile_index(node: object, block: int, graphs: Graphs) -> bool:
    """Whether ``node`` is a tile's index from its own start, ``tile.index -
    tile.begin``, of the tile over ``block``."""
    if not isinstance(node, Node):
        return False
    node = graphs.origin(node)
    if (
        node.target is not torch.ops.aten.sub.Tensor
        or node.kwargs.get("alpha", 1) != 1
        or not _is_tile_index(node.args[0], block, graphs)
    ):
        return False
    begin = node.args[1]
    if not isinstance(begin, Node):
        return False
    begin = graphs.origin(begin)
    return (
        begin.target is tile_begin
        and block_id_of(_node(begin.args[0]).meta["val"]) == block
    )


def _even_begin(node: Node, k_block: int, graphs: Graphs) -> bool:
    """Whether the loop over ``k_block`` that ``node`` runs in starts at an
    even index, known at compile time: an even literal, or a product with
    one; no such loop (a ``:`` K) starts at 0."""
    graph = node.graph
    while (loop := _enclosing_loop(graph, graphs)) is not None:
        if _tracing_ops.is_for_loop_target(loop.target):
            ids = cast("ForLoopGraphInfo", graphs.info(loop.args[0])).block_ids
            if k_block in ids:
                return _even(_seq(loop.args[1])[ids.index(k_block)])
        graph = loop.graph
    return True


def _even(value: object) -> bool:
    if isinstance(value, int):
        return value % 2 == 0
    if not isinstance(value, Node) or value.target not in (
        operator.mul,
        torch.ops.aten.mul.Tensor,
        torch.ops.aten.mul.Scalar,
    ):
        return False
    return any(isinstance(a, int) and a % 2 == 0 for a in value.args[:2])


def _is_tile_index(node: object, block: int, graphs: Graphs) -> bool:
    if not isinstance(node, Node):
        return False
    node = graphs.origin(node)
    if node.target is not tile_index:
        return False
    return block_id_of(_node(node.args[0]).meta["val"]) == block


def _parity_shift(node: Node, k_block: int, k_axis: int, graphs: Graphs) -> bool:
    """Whether ``node`` is ``(k % 2) * 4`` of the K tile's index ``k``,
    broadcast along the value's K axis ``k_axis`` (``[None, :]`` for 1,
    ``[:, None]`` for 0, as :func:`_broadcast_source` reads them; a 1-D
    value broadcasts along the last axis)."""
    node, entries = _broadcast_source(node, graphs)
    if k_axis == 1:
        k_entries: tuple[list[object], ...] = ([None, slice(None)], [slice(None)])
    else:
        k_entries = ([slice(None), None],)
    if entries not in k_entries:
        return False
    if node.target is not torch.ops.aten.mul.Tensor:
        return False
    a, b = node.args[:2]
    parity = a if b == 4 else b if a == 4 else None
    if not isinstance(parity, Node):
        return False
    parity = graphs.origin(parity)
    if parity.target is not torch.ops.aten.remainder.Scalar or parity.args[1] != 2:
        return False
    return _is_tile_index(parity.args[0], k_block, graphs)


def _few_rows(view: View) -> bool:
    """Whether an lhs ``view``'s rows number at most :data:`_WIDENED_ROWS`. A
    fragment group that reads such an activation as its view, beside a
    computed weight over a K not held as parts, takes the transposed form
    (``fragment_mma.transposed``): the weight is the MMA's A, each lane's
    elements one run of K positions of one row."""
    from .backend import static_extent

    rows = static_extent(view.tensor.size(view.positions[0]))
    return rows is not None and rows <= _WIDENED_ROWS


def _view_mask(extra_mask: object, dims: Sequence[Dim], graphs: Graphs) -> None:
    assert isinstance(extra_mask, Node)
    mask = graphs.origin(extra_mask)
    if not _broadcast_view(mask):
        raise _NotAView("an MPP view mask that is not a broadcast of a 1-D mask")
    inner, sub = _broadcast_source(mask, graphs)
    if len(sub) != len(dims):
        raise _NotAView("an MPP view mask whose dims are not the load's")
    positions = [i for i, s in enumerate(sub) if s is not None]
    if len(positions) != 1:
        raise _NotAView("an MPP view mask over more than one dim")
    dim = dims[positions[0]]
    cmp = graphs.origin(inner)
    if cmp.target not in (torch.ops.aten.lt.Tensor, torch.ops.aten.lt.Scalar):
        raise _NotAView("an MPP view mask that is not index < bound")
    lhs, bound = cmp.args
    # The bound becomes the view's extent from the tensor's origin, so the
    # mask must compare the absolute index the load reads, the same node.
    # A tile's own mask is its loop's end; only an hl.arange dim takes one.
    if (
        dim.iota is None
        or dim.index is None
        or not (isinstance(lhs, Node) and graphs.origin(lhs) is dim.index)
    ):
        raise _NotAView(
            "an MPP view mask that does not compare the load's own index on that dim"
        )
    if not _uniform_int(bound, graphs):
        raise _NotAView(
            "an MPP view mask index < bound with a bound that is not a uniform integer"
        )
    assert isinstance(bound, (Node, int))
    dim.bound = bound
    dim.mask = cmp


def plan_mpp_matmuls(
    graphs: list[GraphInfo],
    threaded: set[int],
    fragment: FragmentLowering | None = None,
    widen_k: Callable[[int], bool] | None = None,
    registers: RegisterLowering | None = None,
    invariant_views: bool = False,
    nibble_k: Callable[[int], bool] | None = None,
    lines: MppLines | None = None,
    once_k: Callable[[int], bool] | None = None,
    centered_nibbles: bool = False,
    *,
    allow_materialized_dots: bool = True,
    allow_mpp_carry: bool = True,
) -> MppPlan:
    """Admit each aten matmul (``addmm``, ``mm``, ``bmm``, ``baddbmm``), each
    ``hl.dot`` over a K held as per-thread parts, and the other ``hl.dot`` calls
    when the planner takes every one of them (:func:`_takes_dots`), of the
    kernel's live graphs as a cooperative group, or raise ``BackendUnsupported``.
    ``threaded`` holds the blocks the config's tile strategies spread over more
    than one thread; ``fragment`` (a ``fragment_mma.FragmentLowering`` under
    the config's ``metal_matmul="fragment"``) lowers every group on
    simdgroup-matrix fragments, or raises ``BackendUnsupported`` for one that
    can't be; ``widen_k`` says of a K block whether the config's tiles of
    it are whole and loaded in their own iteration, where a few-row
    activation may be read as the view it widens (:func:`_widen`; None:
    they are); ``registers`` (``mpp_registers.REGISTER_LOWERING`` under
    the config's ``metal_matmul="mpp"``) marks the computed operands it can
    build in registers, which codegen does where the launch is one SIMD
    group, instead of staging them; ``lines`` (``fragment_lines.MPP_LINES``
    for a kernel with row reductions) keeps an MPP plan's row values in
    registers (``mpp_lines``); ``invariant_views`` reads each operand
    that is a load before its loop as its device view at the op instead of
    staging it there (:func:`_invariant_view`); ``nibble_k`` says of a K
    block whether the config's tile of it is one a cooperative op over 4-bit
    codes runs, where a right operand of codes unpacked along K is their
    4-bit view (:func:`_nibble_view`; None: no such view); ``once_k`` says
    of a loop's block whether the loop runs at most one trip each time it is
    entered, where an MPP op in it reads an operand loaded before the loop
    as its device view (:func:`_once_views`).

    Each use of a group's cooperative value is decided from the FX graph: an
    element-wise use or a store that an element loop can evaluate at any
    element stays cooperative; every other use reads the value through a
    ``_mpp_mat`` node, a materialization into the Scalar layout inserted
    right after the value's definition, so it reads the version it names.  A
    seed that is not a constant fill reaches the K loop through a
    ``_mpp_coop`` node, which stages it into the cooperative tensor.

    Only the graphs the kernel runs (``live_graphs``) are scanned.  The plan
    keeps the operands it staged because their strides are run-time values
    (``runtime_strides``).
    """
    from .backend import scalar_contraction_blocks

    dots = [
        n
        for g in live_graphs(graphs)
        for n in g.graph.find_nodes(op="call_function", target=dot)
        if not _factored_dot(n)
    ]
    # Decided for the whole kernel: a cooperative group changes its staging,
    # thread checks and lane splitting, so one hl.dot the planner can't take
    # keeps every other one on the scalar contraction (matmul_ops).
    dot_ks = scalar_contraction_blocks(graphs)
    admissible = bool(dots) and all(_dot_admissible(m, dot_ks) for m in dots)
    take_dots = admissible and _takes_dots(
        graphs, threaded, fragment, widen_k, nibble_k, centered_nibbles
    )
    ir = HostFunction.current().device_ir
    materialized_dots = (
        allow_materialized_dots
        and admissible
        and not take_dots
        and fragment is None
        and len(ir.root_ids) == len(ir.phases) == 1
        and not any(_node(m.args[0]).meta["val"].dtype == torch.int8 for m in dots)
        and all(
            m.target is dot and not _factored_dot(m)
            for g in live_graphs(graphs)
            for m in g.graph.nodes
            if m.target in _MATMULS
        )
        and any(_local_dot_fan_in(m) for m in dots)
        and _takes_dots(
            graphs,
            threaded,
            None,
            widen_k,
            nibble_k,
            centered_nibbles,
            invariant_views=invariant_views,
            once_k=once_k,
            materialized=True,
        )
    )
    # Only the kept plan's operands: _takes_dots's trial plans record none.
    runtime_strides: dict[str, tuple[int, ...]] = {}
    token = _RUNTIME_STRIDE_OPERANDS.set(runtime_strides)
    try:
        plan = _plan_matmuls(
            graphs,
            take_dots or materialized_dots,
            fragment,
            widen_k,
            None if materialized_dots else registers,
            invariant_views,
            nibble_k,
            None if materialized_dots else lines,
            once_k,
            centered_nibbles,
            materialized=materialized_dots,
            allow_mpp_carry=allow_mpp_carry,
        )
    finally:
        _RUNTIME_STRIDE_OPERANDS.reset(token)
    plan.runtime_strides = runtime_strides
    return plan


def _once_views(live: list[GraphInfo], written: set[StorageWeakRef]) -> bool:
    """Whether an MPP op in a loop that runs at most one trip each time it
    is entered reads each operand loaded before the loop as its device view
    (:func:`_invariant_view`) instead of staging it: the op reads the
    operand once either way, so the view skips the staging and its barrier.
    Only where every tensor the kernel writes is its own fresh allocation,
    and every tensor it loads has a known storage that none of those writes
    (``CompileEnvironment.tensor_storage_provenance``, as
    ``tensors_have_proven_disjoint_storage``): a write to a tensor that
    could share an operand's storage at the call (an argument, a field or
    global, either side of a host join) could change what the op reads,
    which ``metal_jit`` refuses only for the retry's views."""
    env = CompileEnvironment.current()
    for gi in live:
        for n in gi.graph.nodes:
            if n.target in WRITES:
                tensor = _accessed(n)
                if env.tensor_storage_provenance(tensor) != (
                    (tensor.untyped_storage(), True),
                ):
                    return False
            elif n.target is load:
                origins = env.tensor_storage_provenance(_accessed(n))
                if origins is None or any(
                    StorageWeakRef(origin) in written for origin, _ in origins
                ):
                    return False
    return True


def has_matmuls(graphs: list[GraphInfo]) -> bool:
    """Whether any of the kernel's graphs holds a node
    :func:`plan_mpp_matmuls` plans, an aten matmul or an ``hl.dot``: a cheap
    test before planning, which needs the kernel's ``DeviceIR`` to find the
    live graphs."""
    return any(
        n.op == "call_function" and n.target in _MATMULS
        for g in graphs
        for n in g.graph.nodes
    )


def _plan_matmuls(
    graphs: list[GraphInfo],
    take_dots: bool,
    fragment: FragmentLowering | None = None,
    widen_k: Callable[[int], bool] | None = None,
    registers: RegisterLowering | None = None,
    invariant_views: bool = False,
    nibble_k: Callable[[int], bool] | None = None,
    lines: MppLines | None = None,
    once_k: Callable[[int], bool] | None = None,
    centered_nibbles: bool = False,
    *,
    materialized: bool = False,
    allow_mpp_carry: bool = True,
) -> MppPlan:
    from ..device_ir import ForLoopGraphInfo

    plan = MppPlan(
        materialized_dots=materialized, fragment=fragment, registers=registers
    )
    if fragment is not None:
        lines = None
    taken: set[Node] = set()
    products: list[MppGroup] = []
    live = live_graphs(graphs)
    known = Graphs(graphs)
    plan.graphs = known
    derived = _derived_dot_sides(live, known) if materialized else set()
    plan.written = {
        storage_key(n) for gi in live for n in gi.graph.nodes if n.target in WRITES
    }
    once_views = (
        fragment is None and once_k is not None and _once_views(live, plan.written)
    )
    # Collected first: planning inserts conversion nodes into these graphs.
    matmuls = [
        (g, n)
        for g in live
        for n in g.graph.nodes
        if n.op == "call_function" and n.target in _MATMULS
    ]
    # A matmul chained ahead of another on its accumulator over a K loop is
    # planned with that one's group (:func:`_chain_links`), on MPP's
    # cooperative ops.
    linked = (
        set()
        if fragment is not None
        else {
            link
            for g, n in matmuls
            if isinstance(g, ForLoopGraphInfo)
            and n.target in ATEN_MATMULS
            and _full_k(n) is None
            for link in _chain_links(n)
        }
    )
    for g, matmul in matmuls:
        if matmul in linked:
            continue
        if matmul.target is dot and not _factored_dot(matmul):
            if not take_dots:
                continue
        elif matmul.target is dot:
            if matmul.args[2] is None:
                raise metal_unsupported(
                    "an hl.dot over a K held as per-thread parts without an acc "
                    "argument"
                )
            if not _exact_out(matmul):
                raise metal_unsupported(
                    f"an hl.dot over per-thread parts with out_dtype={matmul.args[3]}"
                )
        k_block = _full_k(matmul)
        tile_product = grid_product = False
        if k_block is None and matmul_operands(matmul)[0] is None:
            # Over a tiled K, a matmul without an acc argument gives each K
            # tile's product alone: one op over the tile, at the top level of
            # a loop over its K alone.  Elsewhere (under an if, in an inner
            # loop, K tiled with another block or by the grid) an aten one
            # lowers on the scalar contraction; an hl.dot there is refused
            # here, so that _takes_dots keeps every dot of the kernel there.
            # The local handoff also admits a grid-owned K tile. This is
            # one product, not a K loop to fold or split.
            k_block = _tile_product_k(g, matmul)
            tile_product = k_block is not None
            if k_block is None and materialized and matmul.target is dot:
                k_block = _grid_product_k(matmul, known)
                grid_product = k_block is not None
            if k_block is None:
                if matmul.target is dot:
                    raise metal_unsupported(
                        "a per-K-tile hl.dot (without an acc argument) not at the "
                        "top level of a loop over its K alone"
                    )
                continue
        loop_k = k_block is None
        if loop_k:
            if not isinstance(g, ForLoopGraphInfo) or len(g.block_ids) != 1:
                raise metal_unsupported(
                    "a matmul over a tiled K outside its K loop; loop over K "
                    "with hl.tile, or take K whole with a ':' slice"
                )
            k_block = g.block_ids[0]
        assert k_block is not None
        widen = fragment is not None and (widen_k is None or widen_k(k_block))
        # 4-bit views are for MPP's cooperative ops at a K tile they run
        # (``nibble_k``); fragment MMAs read elements of 8 bits or more.
        nibbles = fragment is None and nibble_k is not None and nibble_k(k_block)
        # The loop the matmul runs in (its K loop, or the loop around a
        # matmul over a ``:`` K): at most one trip each time it is entered,
        # the op reads an operand loaded before it once either way
        # (:func:`_once_views`).
        views = (
            invariant_views
            or (materialized and once_views)
            or (
                once_k is not None
                and once_views
                and isinstance(g, ForLoopGraphInfo)
                and len(g.block_ids) == 1
                and once_k(g.block_ids[0])
            )
        )
        if loop_k:
            group = _plan_group(
                len(plan.by_matmul),
                matmul,
                k_block,
                known,
                widen,
                defer_vecs=fragment is not None or lines is not None,
                invariant_views=views,
                nibbles=nibbles,
                take_links=fragment is None and matmul.target in ATEN_MATMULS,
                narrow=fragment is not None and fragment.narrow,
                centered_nibbles=centered_nibbles,
                sibling_seeds=plan.by_seed if materialized else None,
            )
        else:
            group = _plan_full_k(
                len(plan.by_matmul),
                matmul,
                k_block,
                known,
                widen,
                views,
                nibbles,
                narrow=fragment is not None and fragment.narrow,
                centered_nibbles=centered_nibbles,
            )
        group.grid_product = grid_product
        # Each group's op updates its storage in place, so one value can hold
        # only one group's cooperative tensor.
        storage = group.old | group.cur
        if storage & taken:
            raise metal_unsupported(
                "two MPP K loops whose accumulators start from one value, such as "
                "one hl.zeros seeding both; give each loop its own"
            )
        taken |= storage
        plan.by_matmul[matmul] = group
        for i, link in enumerate(group.links):
            plan.by_link[link.matmul] = (group, i)
        if group.seed is not None:
            plan.by_seed[group.seed] = group
        for vec in group.vecs:
            plan.by_vec[vec] = group
        if tile_product:
            products.append(group)
    if linked - plan.by_link.keys():
        raise metal_unsupported(
            "a matmul chained on another's accumulator outside a K loop that "
            "the planner takes"
        )
    # Folds are optional, so they are planned once every group has claimed its
    # storage: a fold takes only storage that no group's op updates, whatever
    # the order of the loops.
    for group in products:
        fold = _plan_fold(group, known, taken, plan.written)
        if fold is not None:
            taken |= fold.old | fold.cur
            assert fold.seed is not None
            plan.by_seed[fold.seed] = fold
    if fragment is not None or allow_mpp_carry:
        _carry_seeds(plan)
    if fragment is not None:
        if fragment.share:
            # Before any planning reads a group's orientation
            # (``fragment_mma.transposed``).
            fragment.share_operands(plan)
    if plan.by_matmul:
        if materialized:
            # Set shared transpose flags before ``_classify_partner_uses``
            # groups dots by descriptor orientation.
            _share_transposed_staged_operands(plan)
        if fragment is None:
            if lines is not None:
                # Row values over the ops' rows (``mpp_lines``), before the
                # partners join element-wise ops of several groups.
                lines.plan_lines(plan, known)
            _classify_partner_uses(plan, known)
        else:
            fragment.plan_lines(plan, known)
            # Before any planning reads a group's orientation: the line
            # planner reads none (``fragment_lines.line_rows`` checks it at
            # codegen), and narrowing is off under sharing.
            _keep_rows(plan)
            # A fragment group's accumulator elements sit at fixed lane slots
            # of its grid, so an element-wise op over two groups of one
            # layout reads both at one slot, as a fold's update reads its
            # product's (``silu(gate) * up``).
            _classify_partner_uses(plan, known)
        _link_element_staging(plan)
        _order_memory(plan, live, known)
        _prune_partners(plan)
        _unlink_dropped(plan)
        if fragment is None and lines is not None:
            _check_line_inputs(plan)
        if fragment is not None:
            fragment.plan_holds(plan, known)
        elif lines is not None:
            # Only over blocks whose rows hold lines, whose layouts
            # ``mpp_lines.publish_lines`` checks.
            lines.plan_holds(plan, known)
        for group in plan.groups():
            odd = group.rhs.odd_codes
            if (
                odd is not None
                # A fold has no op of its own (its product's group is
                # checked), and bytes the kernel writes stay computed at any
                # K (:func:`_order_memory`), as they did before.
                and group.product is None
                and group.lhs.dtype == torch.int8
                and StorageWeakRef(odd.tensor.untyped_storage()) not in plan.written
                and not _int8_sum_exact(group)
            ):
                raise metal_unsupported(
                    "an int8 x 4-bit MPP matmul whose K loop ends in an odd code "
                    "keeps its codes an int8 operand, and the int8 op's sum could "
                    "pass 2**24, which GPUs before the M5 round"
                )
            _stage_epilogue_vecs(group, plan, known)
            _finalize(group, plan, known)
            if fragment is not None:
                fragment.check_group(group, plan, known)
            else:
                _plan_tile_stores(group, plan, known)
            if registers is not None:
                registers.check_group(group, plan, known)
    if materialized:
        _check_dot_handoffs(plan, derived, known)
    return plan


def _carry_seeds(plan: MppPlan) -> None:
    """Start a group's K loop from another group's result in registers: a
    seed (``_mpp_coop``) of a value in which the other group's storage is
    current (``MppGroup.cur``: its op's result, a level's exit or its merge),
    as an earlier K loop gives it back (an attention over two key ranges in
    turn, such as full and partial BlockMask walks), each lane copies from
    the source's elements instead of staging through ``_mpp_seed``.

    For MPP plans, only K-loop accumulators with matching descriptor keys
    qualify; codegen also verifies the two ops' final ``DestinationOp``
    objects are identical before emitting the register copy."""
    groups = list(plan.by_matmul.values())

    def mpp_key(g: MppGroup) -> tuple[object, ...]:
        return (
            g.m_block,
            g.n_block,
            g.k_block,
            g.batch_block,
            g.acc_dtype,
            g.k_factor,
            g.lhs.dtype,
            g.rhs.dtype,
            g.lhs.staged,
            g.rhs.staged,
            _transposed(g.lhs),
            _transposed(g.rhs),
        )

    for group in groups:
        seed = group.seed
        if seed is None or seed.target is not _mpp_coop:
            continue
        arg = _node(seed.args[0])
        source = next((g for g in groups if g is not group and arg in g.cur), None)
        if source is None:
            continue
        if plan.fragment is not None:
            same = (
                source.m_block,
                source.n_block,
                source.batch_block,
                source.acc_dtype,
            ) == (group.m_block, group.n_block, group.batch_block, group.acc_dtype)
        else:
            same = (
                bool(source.levels)
                and bool(group.levels)
                and mpp_key(source) == mpp_key(group)
            )
        if same:
            plan.carried[seed] = source


def _link_element_staging(plan: MppPlan) -> None:
    """Stage each staged operand that is an element-wise function of another
    group's cooperative value from that group's element loop: each thread
    writes the elements MPP gives it, computed from its own cooperative
    elements, so the value needs no materialization and no Scalar staging.
    Its other inputs must be recomputable at any element of the source tile
    and both matmuls in one graph; a value the source op updates in place is
    read before the write.  An element-wise function of the source's value
    lies over the source's M and N, in their order (a permute is not
    element-wise), so the operand's blocks need no check."""
    written = plan.written
    groups = list(plan.by_matmul.values())
    for g in groups:
        _, lhs, rhs = matmul_operands(g.matmul)
        for operand, node in ((g.lhs, lhs), (g.rhs, rhs)):
            if not operand.staged:
                continue
            for h in groups:
                if h.matmul.graph is not g.matmul.graph:
                    continue
                chain = _element_chain(node, h, g.matmul)
                if chain is None:
                    continue
                # The element loop re-runs the chain's loads on the threads MPP
                # gives each element, which no barrier orders after another
                # thread's write.
                if any(
                    storage_key(ld) in written
                    for c in chain
                    for a in c.all_input_nodes
                    for ld in h.recomputable.nodes(a)
                    if ld.target is load
                ):
                    continue
                h.derived |= chain
                h.stage_uses.setdefault(node, set()).add(g.matmul)
                operand.elements = h.gid
                break


def _check_line_inputs(plan: MppPlan) -> None:
    """Ask for a pass without lines (``MppLinesUnavailable``) when pruning
    has moved to the Scalar layout a value the lines need in registers:
    ``_prune_derived`` drops a value with a Scalar consumer after the lines
    are planned, but a line reduction re-runs its input at each element it
    holds, and a value that reads a line reads it at its element's row."""
    groups = list(plan.by_matmul.values())

    def in_registers(n: Node) -> bool:
        return any(n in g.cur or n in g.derived or n in g.update for g in groups)

    for red, group in plan.line_reds.items():
        src = red.args[0]
        if isinstance(src, Node) and src not in group.cur | group.derived:
            raise MppLinesUnavailable(
                f"the row reduction {red.name} reads {src.name}, which another "
                "use keeps in the Scalar layout"
            )
    for line in plan.lines:
        for user in line.users:
            if (
                user in plan.lines
                or user in plan.line_stores
                or user in plan.line_seeds
                or user.op == "output"
                or user.target is torch.ops.aten.sym_size.int
                or in_registers(user)
            ):
                continue
            raise MppLinesUnavailable(
                f"{user.name} reads the row value {line.name}, but another use "
                "keeps it in the Scalar layout"
            )


def _unlink_dropped(plan: MppPlan) -> None:
    """Stage a linked operand from the Scalar layout again when pruning
    dropped its value from the source group's cooperative values (another
    use of it needs the Scalar layout)."""
    groups = {group.gid: group for group in plan.by_matmul.values()}
    for g in plan.by_matmul.values():
        _, lhs, rhs = matmul_operands(g.matmul)
        for operand, node in ((g.lhs, lhs), (g.rhs, rhs)):
            if operand.elements is not None and not _elementwise_of(
                node, groups[operand.elements]
            ):
                operand.elements = None


def _elementwise_of(node: Node, group: MppGroup) -> bool:
    return node in group.cur | group.derived | group.early


def _element_chain(node: Node, h: MppGroup, consumer: Node) -> set[Node] | None:
    """The element-wise nodes that compute ``node`` from ``h``'s cooperative
    value, its other inputs recomputable at any element of ``h``'s tile, or
    None when it isn't such a value.  A chain that reads the value the op
    updates in place runs, with its consumer, before the op writes it."""
    chain: set[Node] = set()
    reached = reached_early = False
    work = [node]
    seen: set[Node] = set()
    while work:
        n = work.pop()
        if n in seen:
            continue
        seen.add(n)
        if n in h.cur:
            reached = True
        elif n in h.early:
            reached = reached_early = True
        elif n in h.derived:
            # Its other inputs are what _inputs_kept admitted at any element.
            chain.add(n)
            work += [a for a in n.all_input_nodes if _elementwise_of(a, h)]
        elif not h.recomputable(n):
            if not _pointwise(n):
                return None
            chain.add(n)
            work += n.all_input_nodes
    if not reached or (reached_early and not (chain | {consumer}) <= _before_write(h)):
        return None
    return chain


def _factored_dot(matmul: Node) -> bool:
    return factored_size(_node(matmul.args[0]).meta["val"].size(-1)) is not None


def _derived_dot_sides(
    live: Sequence[GraphInfo], graphs: Graphs
) -> set[tuple[Node, int]]:
    return {
        (m, side)
        for g in live
        for m in g.graph.find_nodes(op="call_function", target=dot)
        for side in (0, 1)
        if _matmul_derived(_node(m.args[side]), graphs)
    }


def _handoff_op(node: Node) -> bool:
    """Ops a local handoff may run in Scalar at the same block coordinate."""
    return (
        _pointwise(node)
        or _moves_elements(node)
        or node.target in (_tracing_ops._new_var, _tracing_ops._mask_to, _mpp_round)
        or _matrix_transpose(node)
    )


def _matrix_transpose(node: Node) -> bool:
    return node.target is torch.ops.aten.permute.default and tuple(
        _seq(node.args[1])
    ) == (1, 0)


def _local_dot_fan_in(matmul: Node) -> bool:
    """Cheap trigger for trying the bounded handoff, not its legality proof."""
    for operand in matmul_operands(matmul)[1:]:
        sources: set[Node] = set()
        work = [operand]
        seen: set[Node] = set()
        while work:
            n = work.pop()
            if n in seen or n.graph is not matmul.graph:
                continue
            seen.add(n)
            if n.target is dot:
                sources.add(n)
                if len(sources) == 2:
                    return True
            elif _handoff_op(n):
                work += n.all_input_nodes
    return False


def _check_dot_handoffs(
    plan: MppPlan, derived: set[tuple[Node, int]], graphs: Graphs
) -> None:
    """Prove each new operand edge on the final, rewritten plan."""
    groups = plan.by_matmul
    joined = False
    for matmul, side in derived:
        group = groups[matmul]
        operand, blocks, _ = group_sides(group)[side]
        if operand.elements is not None:
            continue
        if (
            not operand.staged
            or operand.hoist is not None
            or group.k_factor != 1
            or group.batch_block is not None
            or blocks[0] == blocks[1]
        ):
            raise metal_unsupported("a dot handoff outside plain Scalar tile staging")
        value = _node(matmul_operands(matmul)[1 + side])
        work = [value]
        seen: set[Node] = set()
        sources: set[int] = set()
        while work:
            n = work.pop()
            if n in seen:
                continue
            seen.add(n)
            source = plan.by_mat.get(n)
            if source is not None:
                if (
                    n.graph is not matmul.graph
                    or n.args[0] is not source.matmul
                    or source.seed is not None
                    or source.fold is not None
                    or source.batch_block is not None
                    or source.k_factor != 1
                    or {source.m_block, source.n_block} != set(blocks)
                ):
                    raise metal_unsupported(
                        "a dot handoff from a different tile or scope"
                    )
                sources.add(source.gid)
            elif n.graph is matmul.graph and _handoff_op(n):
                work += n.all_input_nodes
            elif _matmul_derived(n, graphs):
                raise metal_unsupported(
                    "a dot handoff through a nonlocal or non-elementwise value"
                )
        if not sources:
            raise metal_unsupported("a dot handoff without a materialized source")
        joined |= len(sources) > 1
    if not joined:
        raise metal_unsupported(
            "a materialized dot plan without a local multi-producer handoff"
        )


def _stage_value_key(node: Node) -> object:
    """Canonical SSA identity of a staged operand (merging per-matmul RNE copies)."""
    if node.target is _mpp_round and len(node.args) == 1:
        return (_mpp_round, node.args[0])
    return node


def _share_transposed_staged_operands(plan: MppPlan) -> None:
    """When two materialized dots in the same graph stage the same 2-D value
    both directly and transposed (``aten.permute(x, [1, 0])``), mark the
    transposed side ``k_major`` so both share one threadgroup staging tile and
    MPP performs the transpose in its descriptor.

    Runs before ``_classify_partner_uses`` (so partner descriptor classes see
    the final ``k_major`` flags), before ``hoist``, ``elements``, or
    ``float_tile`` are set."""
    direct: set[tuple[Graph, object, torch.dtype]] = set()
    transposed: list[tuple[Graph, object, torch.dtype, _Operand]] = []
    for matmul, group in plan.by_matmul.items():
        if group.k_factor != 1 or group.batch_block is not None:
            continue
        for side, (operand, _, _) in enumerate(group_sides(group)):
            if not operand.staged or operand.k_major:
                continue
            fx_value = _node(matmul_operands(matmul)[1 + side])
            dtype = operand.dtype
            if _matrix_transpose(fx_value):
                base = _node(fx_value.args[0])
                transposed.append(
                    (matmul.graph, _stage_value_key(base), dtype, operand)
                )
            else:
                direct.add((matmul.graph, _stage_value_key(fx_value), dtype))
    for graph, base_key, dtype, operand in transposed:
        if (graph, base_key, dtype) in direct:
            operand.k_major = True


def _takes_dots(
    graphs: list[GraphInfo],
    threaded: set[int],
    fragment: FragmentLowering | None = None,
    widen_k: Callable[[int], bool] | None = None,
    nibble_k: Callable[[int], bool] | None = None,
    centered_nibbles: bool = False,
    *,
    invariant_views: bool = False,
    once_k: Callable[[int], bool] | None = None,
    materialized: bool = False,
) -> bool:
    """Whether the planner takes the kernel's ``hl.dot`` calls: it
    plans a copy of the graphs with them, with ``fragment``'s lowering when
    given, without a rejection, no operand MPP stages lies over an M or N
    tile that every config makes 1, which codegen rejects, and each operand
    computed from a matmul's result is staged from that matmul's element
    loop, or, for the alternate trial, a proved materialized handoff.  Such a
    kernel keeps the scalar contraction at a config whose
    threads codegen rejects around one of its ops (:func:`_foreign_threads`).
    Planning rewrites the graphs it plans, so it runs on copies, as each
    codegen does (``build_codegen_graphs``)."""
    copies = [g.copy() for g in graphs]
    known = Graphs(copies)
    derived = _derived_dot_sides(live_graphs(copies), known)
    try:
        plan = _plan_matmuls(
            copies,
            take_dots=True,
            fragment=fragment,
            widen_k=widen_k,
            invariant_views=invariant_views,
            nibble_k=nibble_k,
            once_k=once_k,
            centered_nibbles=centered_nibbles,
            materialized=materialized,
        )
    except exc.BackendUnsupported:
        return False
    if any(
        (operand.staged and fragment is None and _static_tile(block) == 1)
        # The legacy plan requires source-element staging. The alternate
        # trial checked its concrete materializations in _plan_matmuls.
        or (
            not materialized
            and operand.elements is None
            and (group.matmul, side) in derived
        )
        for group in plan.by_matmul.values()
        if group.matmul.target is dot
        for side, (operand, block) in enumerate(
            ((group.lhs, group.m_block), (group.rhs, group.n_block))
        )
    ):
        return False
    return not derived or not any(
        _foreign_threads(group, threaded, known) for group in plan.by_matmul.values()
    )


def _static_tile(block: int) -> int | None:
    """The block's tile when no config changes it: a ``:`` slice's length
    rounded up to a power of two, a fixed block size, or 1 over an extent of
    1; None otherwise."""
    from .backend import static_extent

    env = CompileEnvironment.current()
    info = env.block_sizes[block]
    if info.reduction:
        extent = static_extent(info.size)
        return next_power_of_2(extent) if extent is not None else None
    source = info.block_size_source
    if isinstance(source, FixedBlockSizeSource):
        return source.value if isinstance(source.value, int) else None
    if isinstance(info.size, (int, torch.SymInt)) and env.known_equal(info.size, 1):
        return 1
    return None


def _dot_admissible(matmul: Node, dot_ks: set[int]) -> bool:
    """Whether an ``hl.dot`` may go to the planner: no product rounded to
    another ``out_dtype``, and each dim whose tile no config changes within
    one op.  An operand computed from a matmul's result and the planner's
    own rejections (a per-K-tile product not at the top level of its K loop)
    are :func:`_takes_dots`'s.  A config MPP can't run falls back to another
    lowering when it names none (``search_surface.MatmulFallback``)."""
    lhs, rhs = matmul.args[:2]
    # The result takes the acc's dtype, so a float32 acc can still carry a
    # product rounded to another out_dtype.
    if not _exact_out(matmul):
        return False
    lval, rval = _node(lhs).meta["val"], _node(rhs).meta["val"]
    env = CompileEnvironment.current()
    for size, low, high, is_k in (
        (lval.size(-2), 8, WIDE_TILE, False),
        (rval.size(-1), 8, WIDE_TILE, False),
        (lval.size(-1), 16, MAX_OP_TILE[2], True),
    ):
        block = block_id_of(size)
        if block is None or (tile := _static_tile(block)) is None:
            continue
        if env.block_sizes[block].reduction:
            if not is_k and block not in dot_ks:
                # A ':' M or N becomes a lane loop around the op wherever
                # Scalar work sits beside it, and the jam runs at most
                # MAX_LANE_COPIES copies.  The lane floor gives an hl.dot's K
                # enough threads to walk at most that many lanes
                # (backend._lane_floor).
                high = min(high, MAX_LANE_COPIES)
        elif tile == 1 and not is_k:
            # op_dims widens it to 8; a staged operand over it is
            # _takes_dots' check.
            continue
        if not low <= tile <= high:
            return False
    return True


def _matmul_derived(node: Node, graphs: Graphs) -> bool:
    """Whether a matmul's result reaches ``node``: through its producers,
    each placeholder's value from the enclosing graph, each loop-carried
    placeholder's carried-back value, each for loop's output value in its
    body and each ``if`` result's branch output, or the outer value a branch
    passes through, up to loads and shape reads.

    Unlike :func:`_producers`, which stops at a carried placeholder (a staged
    operand's positional check needs only its first-iteration value), this
    follows every value an operand can hold."""
    work = [node]
    seen: set[Node] = set()
    while work:
        n = work.pop()
        if n in seen:
            continue
        seen.add(n)
        if n.target in _MATMULS:
            return True
        if n.target in (load, torch.ops.aten.sym_size.int):
            continue
        if n.op == "placeholder":
            owner = graphs.owner(n)
            if owner is None:
                continue
            outer = graphs.outer(n)
            if isinstance(outer, Node):
                work.append(outer)
            if (
                _tracing_ops.is_for_loop_target(owner.target)
                and _carry(n, owner) is not None
            ):
                work.append(_carry_update(n, owner, graphs))
            continue
        flow = n.args[0] if n.target is operator.getitem and n.args else None
        if isinstance(flow, Node) and _tracing_ops.is_for_loop_target(flow.target):
            (output,) = graphs.info(flow.args[0]).graph.find_nodes(op="output")
            value = _seq(output.args[0])[cast("int", n.args[1])]
            if isinstance(value, Node):
                work.append(value)
            continue
        if isinstance(flow, Node) and flow.target is _tracing_ops._if:
            value = _if_result(flow, cast("int", n.args[1]), graphs)
            if value is not None:
                work.append(value)
            continue
        work += n.all_input_nodes
    return False


def _if_result(if_node: Node, index: int, graphs: Graphs) -> Node | None:
    """The value result ``index`` of ``if_node`` takes: a branch output, or
    for a variable only the other branch writes, the outer value this branch
    passes through (``IfGraphInfo.result_source``); None for a value that is
    not a node."""
    info, _ = graphs.if_branch(if_node.args[1])
    source = info.result_source(if_node, index)
    if not isinstance(source, tuple):
        return source
    graph_id, slot = source
    (output,) = graphs.info(graph_id).graph.find_nodes(op="output")
    value = _seq(output.args[0])[slot]
    return value if isinstance(value, Node) else None


def _plan_group(
    gid: int,
    matmul: Node,
    k_loop_block: int,
    graphs: Graphs,
    widen: bool = False,
    defer_vecs: bool = False,
    invariant_views: bool = False,
    nibbles: bool = False,
    take_links: bool = False,
    narrow: bool = False,
    centered_nibbles: bool = False,
    sibling_seeds: Mapping[Node, MppGroup] | None = None,
) -> MppGroup:
    """The group of ``matmul``, accumulated across its K loop over
    ``k_loop_block``; ``take_links``: whether the matmuls chained ahead of it on
    its accumulator (:func:`_chain_links`) join it as links, whose first
    acc then is the group's; ``widen``: whether a fragment group may read a few-row
    activation as the 16-bit view it widens (:func:`_widen`); ``narrow``:
    whether its operands may be the float32 views they round
    (:func:`_operand`).  ``defer_vecs``
    (a fragment plan, or an MPP plan with lines) leaves the update's
    operands that no element recomputes unstaged, in ``pending_vecs``: they
    may be row values ``fragment_lines`` keeps in registers.  ``invariant_views``: see
    :func:`plan_mpp_matmuls`."""
    acc, lhs, rhs = matmul_operands(matmul)
    assert acc is not None
    links = _chain_links(matmul) if take_links else []
    if links:
        acc = matmul_operands(links[0])[0]
        assert acc is not None
    placeholder = acc
    while placeholder.target is _tracing_ops._new_var:
        placeholder = _node(placeholder.args[0])
    loop = graphs.owner(placeholder) if placeholder.op == "placeholder" else None
    carry = _carry(placeholder, loop) if loop is not None else None
    update: list[Node] = []
    if carry is None:
        chain = _update_chain(matmul, acc, graphs)
        if chain is not None:
            placeholder, update = chain
            loop = graphs.owner(placeholder)
            assert loop is not None
            carry = _carry(placeholder, loop)
    if carry is None:
        if _updates_carry(acc, graphs):
            raise metal_unsupported(
                "a matmul whose acc is computed from a loop carry that its "
                "result does not replace"
            )
        raise metal_unsupported("a matmul whose acc is not its K loop's carry")
    assert loop is not None
    (output,) = matmul.graph.find_nodes(op="output")
    slot = carry.args[1]
    assert isinstance(slot, int)
    if _seq(output.args[0])[slot] is not matmul:
        raise metal_unsupported("a matmul whose result is not its K loop's carry")
    m, n, kdim, batch = _mnk(matmul, k_loop_block)
    levels = _levels(placeholder, loop, carry, matmul, graphs, sibling_seeds)
    outer = levels[-1]
    seed = graphs.origin(outer.arg)
    fill = seed.args[1] if seed.target is full else None
    if not (isinstance(fill, (int, float)) and math.isfinite(fill)):
        seed = _scalar_seed(outer, m, n, batch, graphs)
    lhs_operand = _operand(
        lhs,
        ((m, 1), kdim),
        batch,
        graphs,
        _widen(widen, rhs, graphs),
        invariant_views,
        narrow=narrow,
    )
    group = MppGroup(
        gid,
        matmul,
        seed,
        m,
        n,
        kdim[0],
        lhs_operand,
        _k_major(
            rhs,
            graphs,
            _operand(
                rhs,
                (kdim, (n, 1)),
                batch,
                graphs,
                invariant_views=invariant_views,
                nibbles=nibbles,
                left=lhs_operand,
                narrow=narrow,
                centered_nibbles=centered_nibbles,
            ),
        ),
        k_factor=kdim[1],
        levels=levels,
        batch_block=batch,
    )
    _check_dtypes(group)
    group.links = [
        _plan_link(link, group, k_loop_block, graphs, invariant_views, nibbles)
        for link in links
    ]
    if update:
        upd = _insert(_mpp_upd, acc, args=(placeholder, acc))
        for user in list(acc.users):
            if user is not upd:
                user.replace_input_with(acc, upd)
        group.upd = upd
        group.update = update
        _storage(group, upd)
        # The op updates the written-back value in place, so its other
        # readers take a snapshot of it (_finalize), as of the seed's.
        group.old.add(upd)
        group.plumbing.add((placeholder, upd))
        group.recomputable = Recomputable(group, graphs)
        _plan_update(group, graphs, defer_vecs)
    else:
        _storage(group, acc)
        group.recomputable = Recomputable(group, graphs)
    # The chain passes the storage from the acc through each link to the op.
    ops = [link.matmul for link in group.links] + [matmul]
    group.plumbing.add((group.upd or acc, ops[0]))
    group.plumbing |= set(itertools.pairwise(ops))
    _classify_uses(group, graphs)
    if narrow:
        _note_rows(
            group,
            graphs,
            lambda: _operand(
                lhs,
                ((m, 1), kdim),
                batch,
                graphs,
                _widen(widen, rhs, graphs),
                invariant_views,
            ),
        )
    return group


def _chain_links(matmul: Node) -> list[Node]:
    """The matmuls chained ahead of ``matmul`` on its accumulator, in run
    order: ``m1`` of ``m2 = baddbmm(m1, a2, b2)``, ``m1 = baddbmm(acc, a1,
    b1)``, and the links ahead of ``m1`` in turn.  Each is an aten matmul of
    ``matmul``'s graph whose one use is the next one's acc, with an acc of
    its own; the first one's acc is the chain's."""
    links: list[Node] = []
    user = matmul
    acc = matmul_operands(user)[0]
    while (
        acc is not None
        and acc.target in ATEN_MATMULS
        and acc.graph is user.graph
        and list(acc.users) == [user]
        and acc not in matmul_operands(user)[1:]
        and matmul_operands(acc)[0] is not None
        and _full_k(acc) is None
    ):
        links.insert(0, acc)
        user = acc
        acc = matmul_operands(user)[0]
    return links


def _plan_link(
    link: Node,
    group: MppGroup,
    k_loop_block: int,
    graphs: Graphs,
    invariant_views: bool,
    nibbles: bool,
) -> MppLink:
    """The operands of ``link``, a matmul chained ahead of ``group``'s op on
    its accumulator, which runs into the group's cooperative tensor by the
    group's op type: so it takes the group's M, N and K blocks, batch and
    operand dtypes (:func:`_check_links` checks the rest once the planner
    has decided how each operand is held)."""
    m, n, kdim, batch = _mnk(link, k_loop_block)
    if (m, n, kdim[0], kdim[1], batch) != (
        group.m_block,
        group.n_block,
        group.k_block,
        group.k_factor,
        group.batch_block,
    ):
        raise metal_unsupported(
            "MPP matmuls chained on one accumulator over different tiles (each "
            "runs the accumulator's op type, of one M, N and K)"
        )
    _, lhs, rhs = matmul_operands(link)
    lhs_operand = _operand(lhs, ((m, 1), kdim), batch, graphs, False, invariant_views)
    rhs_operand = _k_major(
        rhs,
        graphs,
        _operand(
            rhs,
            (kdim, (n, 1)),
            batch,
            graphs,
            invariant_views=invariant_views,
            nibbles=nibbles,
            left=lhs_operand,
        ),
    )
    return MppLink(link, lhs_operand, rhs_operand)


def _check_links(group: MppGroup) -> None:
    """Refuse a link (``MppGroup.links``) whose op the group's op type can't
    run, once the planner has decided how each operand is held: every run
    on a cooperative tensor is its group's op, whose descriptor fixes each
    operand's element type and whether it is read transposed
    (``msl_ast_walker._emit_coop_run``)."""

    def form(operand: _Operand) -> tuple[object, ...]:
        dtype = torch.float32 if operand.float_tile else operand.dtype
        return dtype, operand.staged, operand.k_major, _transposed(operand)

    for link in group.links:
        if (form(link.lhs), form(link.rhs)) != (form(group.lhs), form(group.rhs)):
            raise metal_unsupported(
                "MPP matmuls chained on one accumulator whose operands differ in "
                "element type, staging or orientation (each runs the "
                "accumulator's op type)"
            )
        if any(
            o.dtype not in _DTYPES
            or (o.view is not None and o.view.nibbles is not None)
            for o in (group.lhs, group.rhs, link.lhs, link.rhs)
        ):
            # An int8 op's int32 accumulation, or 4-bit codes' format, which
            # the op's handles carry: a chain takes float operands.
            raise metal_unsupported(
                "MPP matmuls chained on one accumulator over integer or 4-bit "
                "operands (a chain takes float16, bfloat16 or float32 operands)"
            )


def op_sides(group: MppGroup) -> list[tuple[Node, _Operand, _Operand]]:
    """The group's ops in run order, each matmul with its lhs and rhs: its
    links' (``MppGroup.links``), then its own."""
    return [
        *((link.matmul, link.lhs, link.rhs) for link in group.links),
        (group.matmul, group.lhs, group.rhs),
    ]


def _update_chain(
    matmul: Node, acc: Node, graphs: Graphs
) -> tuple[Node, list[Node]] | None:
    """``(placeholder, nodes)`` when ``acc`` is computed from the carry of the
    matmul's K loop whose exit is the matmul: the carry's placeholder and,
    in graph order, every node on a path from it to ``acc``.  Each must be
    element-wise (or a ``_new_var``) and feed only the update, but ``acc``
    may have other readers.  None when ``acc`` doesn't read that carry."""
    graph = matmul.graph
    loop = graphs.owner(matmul)
    assert loop is not None
    (output,) = graph.find_nodes(op="output")
    slots = [i for i, v in enumerate(_seq(output.args[0])) if v is matmul]
    if len(slots) != 1:
        return None
    # Helion carries every loop output into the loop (a value first assigned
    # in the loop can't be read after it), so the slot has one placeholder.
    (placeholder,) = [
        p
        for p in graph.find_nodes(op="placeholder")
        if (c := _carry(p, loop)) is not None and c.args[1] == slots[0]
    ]
    carry = set(_aliases(placeholder))
    reads = _reached(graph, _cone(acc), carry)
    chain = [n for n in graph.nodes if n in reads and n not in carry]
    if acc not in reads:
        # Read only through a shape (``c[tm, tn]`` in the loop reads tm's
        # size from the carry): not a value of the carry.
        return None
    for n in chain:
        if not (n.target is _tracing_ops._new_var or _pointwise(n)):
            raise metal_unsupported(
                f"a matmul whose acc is computed from its K loop's carry by {n.name}, "
                "which is not element-wise (only an element-wise update of the "
                "carry before the op stays cooperative)"
            )
        if n is not acc and any(u not in reads for u in n.users):
            raise metal_unsupported(
                f"an update of an MPP accumulator whose intermediate value {n.name} "
                "has another reader; only the updated acc may be read"
            )
    return placeholder, chain


def _plan_update(group: MppGroup, graphs: Graphs, defer_vecs: bool = False) -> None:
    """Admit the update's other operands: each is recomputable at any
    element, or a Scalar value over the group's blocks, which a ``_mpp_vec``
    node stages for the element loop (with ``defer_vecs``, later:
    :func:`stage_update_vecs`)."""
    coop = set(group.update) | set(_aliases(group.levels[0].placeholder))
    recomputable = group.recomputable
    for node in group.update:
        for a in list(node.all_input_nodes):
            if a in coop or recomputable(a):
                continue
            val = a.meta.get("val")
            if not isinstance(val, torch.Tensor):
                raise metal_unsupported(
                    f"an update of an MPP accumulator reads {a.name}, a scalar "
                    "that isn't a tensor and changes between iterations"
                )
            if not _mn_dims(group, val):
                raise metal_unsupported(
                    f"an update of an MPP accumulator reads {a.name}, which is "
                    "neither recomputable at any element nor a value over "
                    "the tile's M or N blocks"
                )
            group.pending_vecs.append((node, a))
    if not defer_vecs:
        stage_update_vecs(group, graphs)


def stage_update_vecs(group: MppGroup, graphs: Graphs) -> None:
    """Stage each of the update's pending operands that is not a row value
    the group's element loops read in place (``group.lines``) into a
    ``_mpp_vec`` tile, inserted before its first reader in the update."""
    staged: dict[Node, Node] = {}
    for node, a in group.pending_vecs:
        if a in group.lines:
            continue
        vec = staged.get(a)
        if vec is None:
            vec = staged[a] = _stage_vec(a, node, graphs)
            group.vecs.append(vec)
        node.replace_input_with(a, vec)
    group.pending_vecs = []


def _mn_dims(group: MppGroup, val: torch.Tensor) -> set[int | None]:
    """The group's M and N blocks among the dims of ``val``, or none when a
    dim is neither 1 nor one of the group's M, N and batch blocks.  A
    ``_mpp_vec`` tile can hold a value over one or both."""
    blocks = {group.m_block, group.n_block, group.batch_block}
    blocks.discard(None)
    dims = {block_id_of(s) for s in val.size() if s != 1}
    if not dims <= blocks:
        return set()
    return dims & {group.m_block, group.n_block}


def _stage_vec(value: Node, before: Node | None, graphs: Graphs) -> Node:
    positional_rebind.check_positional_merges(_producers(value, graphs), _STAGE_REBIND)
    return _insert(_mpp_vec, value, before=before)


def _mnk(matmul: Node, k_block: int) -> tuple[int, int, tuple[int, int], int | None]:
    """The matmul's M and N blocks, its K as ``(block, factor)``, whose block
    must be *k_block*, and a batched matmul's batch block.

    A batched matmul (``bmm``, ``baddbmm``) is one rank-2 op per batch index:
    its batch dim is a tile whose block must hold one index at codegen
    (:func:`_check_batch`), or a dim of size 1 (batch block None).  The acc
    is checked here against the operands' blocks: ``baddbmm``'s traced
    value takes the acc's shape, so ``positional_rebind``'s accumulator
    check compares the acc with itself.
    """
    acc, lhs, rhs = matmul_operands(matmul)
    lval, rval = lhs.meta["val"], rhs.meta["val"]
    out = matmul.meta["val"]
    batch: int | None = None
    if matmul.target in _BATCHED:
        b1, b2 = lval.size(0), rval.size(0)
        if isinstance(b1, int) and isinstance(b2, int) and b1 == b2 == 1:
            batch = None
        else:
            batch = block_id_of(b1)
            if batch is None or block_id_of(b2) != batch:
                raise metal_unsupported(
                    "a batched MPP matmul whose operands' batch dims are not one "
                    "block, or all of size 1"
                )
        lval, rval = lval[0], rval[0]
        out = out[0]
    m, n = block_id_of(lval.size(0)), block_id_of(rval.size(1))
    kdim, kdim2 = _dim_of(lval.size(1)), _dim_of(rval.size(0))
    if (
        m is None
        or n is None
        or kdim is None
        or kdim != kdim2
        or kdim[0] != k_block
        or len({m, n, kdim[0]}) != 3
    ):
        raise metal_unsupported("a matmul whose blocks are not M, N and the loop's K")
    if acc is not None and matmul.target in _BATCHED:
        aval = acc.meta["val"]
        assert isinstance(aval, torch.Tensor)
        if aval.ndim != 3 or (
            (aval.size(0) != 1 if batch is None else block_id_of(aval.size(0)) != batch)
            or [block_id_of(aval.size(1)), block_id_of(aval.size(2))] != [m, n]
        ):
            raise metal_unsupported(
                "a batched matmul whose acc's dims are not its batch, M and N "
                "blocks in place"
            )
    if out.dtype != acc_dtype(lval.dtype):
        raise metal_unsupported(
            f"a matmul of {lval.dtype} operands whose acc is {out.dtype}; MPP "
            f"accumulates them in {acc_dtype(lval.dtype)}"
        )
    return m, n, kdim, batch


def _check_dtypes(group: MppGroup) -> None:
    """Refuse operands of two dtypes unless both are float dtypes, which
    Metal multiplies into a float accumulator on either path: MPP's
    ``matmul2d`` takes every pair of half, bfloat and float
    (MPPTensorOpsMatMul2d.h), and ``simdgroup_multiply_accumulate`` takes
    any floating-point ``a``, ``b``, ``c`` and ``d`` (metal_simdgroup_matrix:
    ``is_floating_point_v`` of each, 8x8x8), which a fragment run meets with
    float fragments (``fragment_mma.run_form``)."""
    lhs, rhs = group.lhs.dtype, group.rhs.dtype
    if lhs != rhs and not (lhs in _DTYPES and rhs in _DTYPES):
        raise metal_unsupported(
            f"matmul operands of two dtypes ({lhs} and {rhs}): Metal multiplies "
            "operands of two dtypes only when both are half, bfloat or float "
            "(MPP matmul2d; simdgroup_multiply_accumulate, is_floating_point_v)"
        )


def acc_dtype(operand: torch.dtype) -> torch.dtype:
    """The dtype an op over *operand* elements accumulates in."""
    return torch.int32 if operand == torch.int8 else torch.float32


def _exact_out(matmul: Node) -> bool:
    """Whether the matmul's ``out_dtype`` is its op's accumulator dtype (or
    unset): another would round each product."""
    _, lhs, _ = matmul_operands(matmul)
    out_dtype = matmul.args[3] if matmul.target is dot else None
    return out_dtype in (None, acc_dtype(lhs.meta["val"].dtype))


def _tile_product_k(graph: GraphInfo, matmul: Node) -> int | None:
    """The block of a tiled K whose loop body *graph* holds the matmul: the
    graph of a loop over that block alone.  None elsewhere."""
    from ..device_ir import ForLoopGraphInfo

    _, lhs, _ = matmul_operands(matmul)
    block = block_id_of(lhs.meta["val"].size(-1))
    if isinstance(graph, ForLoopGraphInfo) and graph.block_ids == [block]:
        return block
    return None


def _grid_product_k(matmul: Node, graphs: Graphs) -> int | None:
    """K of a no-acc product held by the grid of this dot's own root."""
    _, lhs, _ = matmul_operands(matmul)
    block = block_id_of(lhs.meta["val"].size(-1))
    ir = HostFunction.current().device_ir
    for root, ids in zip(ir.root_ids, ir.grid_block_ids, strict=True):
        if block in ids and graphs.within(matmul.graph, graphs.info(root).graph):
            return block
    return None


def _full_k(matmul: Node) -> int | None:
    """The block of the matmul's K when K is a ``:`` slice: a reduction
    dimension, which no loop iterates."""
    _, lhs, _ = matmul_operands(matmul)
    block = block_id_of(lhs.meta["val"].size(-1))
    if block is None or not CompileEnvironment.current().block_sizes[block].reduction:
        return None
    return block


def _plan_full_k(
    gid: int,
    matmul: Node,
    k_block: int,
    graphs: Graphs,
    widen: bool = False,
    invariant_views: bool = False,
    nibbles: bool = False,
    narrow: bool = False,
    centered_nibbles: bool = False,
) -> MppGroup:
    """A matmul over a ``:`` K: one op over the whole K, seeded by a constant
    fill or a Scalar value of the op's own graph, or, with no acc, by zeros
    the op emits itself.  Also a matmul with no acc in the loop over its
    tiled K (:func:`_tile_product_k`): one op per K tile, from zeros.
    ``invariant_views``: see :func:`plan_mpp_matmuls`; ``widen`` and
    ``narrow``: see :func:`_plan_group`."""
    acc, lhs, rhs = matmul_operands(matmul)
    m, n, kdim, batch = _mnk(matmul, k_block)
    seed = acc
    while seed is not None and seed.target is _tracing_ops._new_var:
        seed = _node(seed.args[0])
    if seed is not None and seed.op == "placeholder":
        raise metal_unsupported(
            "a matmul over a ':' K whose acc an enclosing loop or if passes in"
        )
    fill = seed.args[1] if seed is not None and seed.target is full else None
    if acc is not None and not (isinstance(fill, (int, float)) and math.isfinite(fill)):
        # Staging writes each thread's element at its M and N position, so a
        # seed broadcast along M or N fills the tile; a seed whose dims meet
        # M and N out of place fails the acc rule on the group's slice, and
        # its producers' merges are checked here.
        positional_rebind.check_positional_merges(
            _producers(acc, graphs), _STAGE_REBIND
        )
        seed = _insert(_mpp_coop, acc, before=matmul)
        matmul.replace_input_with(acc, seed)
        acc = seed
    lhs_operand = _operand(
        lhs,
        ((m, 1), kdim),
        batch,
        graphs,
        _widen(widen, rhs, graphs),
        invariant_views,
        narrow=narrow,
    )
    group = MppGroup(
        gid,
        matmul,
        seed,
        m,
        n,
        kdim[0],
        lhs_operand,
        _k_major(
            rhs,
            graphs,
            _operand(
                rhs,
                (kdim, (n, 1)),
                batch,
                graphs,
                invariant_views=invariant_views,
                nibbles=nibbles,
                left=lhs_operand,
                narrow=narrow,
                centered_nibbles=centered_nibbles,
            ),
        ),
        batch_block=batch,
    )
    _check_dtypes(group)
    _storage(group, acc)
    group.recomputable = Recomputable(group, graphs)
    _classify_uses(group, graphs)
    if narrow:
        _note_rows(
            group,
            graphs,
            lambda: _operand(
                lhs,
                ((m, 1), kdim),
                batch,
                graphs,
                _widen(widen, rhs, graphs),
                invariant_views,
            ),
        )
    return group


def _note_rows(
    group: MppGroup, graphs: Graphs, computed: Callable[[], _Operand]
) -> None:
    """Record whether something besides the group's element loops reads its
    result (:func:`_reads_result`), and, where its lhs is the float32 view
    it rounds (``_Operand.narrowed``) beside a computed rhs, which
    transposes the group (``fragment_mma.transposed``: its accumulator's
    rows then hold N), the computed lhs ``computed()`` builds, as a plan
    without such views builds it (:func:`_keep_rows`)."""
    group.reads_result = _reads_result(group, graphs)
    lhs, rhs = group.lhs, group.rhs
    if (
        lhs.view is None
        or lhs.narrowed is None
        or not rhs.staged
        or group.k_factor != 1
    ):
        return
    try:
        group.computed_lhs = computed()
    except exc.BackendUnsupported:
        # Then a plan without such views refuses the group anyway.
        group.computed_lhs = None


def _reads_result(group: MppGroup, graphs: Graphs) -> bool:
    """Whether something besides the group's element loops reads its
    result: what :func:`_finalize` materializes, or what later planning
    takes from its rows (a reduction's row values, another matmul's
    operand, a partner's element-wise op, a fold, a carried seed)."""
    keep = group.cur | group.derived | set(group.stores) | set(group.update)
    for node in group.old | group.cur | group.derived:
        for user in node.users:
            if not (
                (node, user) in group.plumbing
                or user in keep
                or user.target is torch.ops.aten.sym_size.int
                or (user.op == "output" and not _live_exit(node, user, graphs))
            ):
                return True
    return False


def reads_narrowed_views(plan: MppPlan) -> bool:
    """Whether a fragment plan reads some operand as the float32 view it
    rounds (``_Operand.narrowed``), not as a computed operand."""
    return any(
        operand.view is not None and operand.narrowed is not None
        for group in plan.by_matmul.values()
        for operand in (group.lhs, group.rhs)
    )


def _keep_rows(plan: MppPlan) -> None:
    """Plan every fragment group's lhs that its float32 view would transpose
    computed, as before such views were read (:func:`_note_rows`), when the
    kernel holds row values (``fragment_lines.plan_lines``' lines, whether
    or not they read a matmul's result) or some group's result is read
    besides by its element loops: the fragment forms that take values over
    a group's rows (lines, chains, partners, folds, carried seeds) need
    every group over those rows untransposed (``fragment_lines.line_rows``,
    ``fragment_mma.check_fragment_group``).  A group's fold holds the
    group's operands (:func:`_plan_fold`), so it takes the computed lhs
    too: its update reads the product at its own grid's slots."""
    groups = list(plan.by_matmul.values())
    if (
        plan.lines
        or plan.line_seeds
        or plan.line_reds
        or any(g.reads_result for g in groups)
    ):
        for group in groups:
            if group.computed_lhs is not None:
                group.lhs = group.computed_lhs
                if group.fold is not None:
                    group.fold.lhs = group.computed_lhs


def _plan_fold(
    product: MppGroup,
    graphs: Graphs,
    taken: set[Node],
    written: set[StorageWeakRef],
) -> MppGroup | None:
    """Keep the K loop carry that each K tile's product updates element-wise
    (``acc = acc + d * scale``) in the product op's layout: a second
    destination tensor of the same op and type, which an element loop over
    it updates after each op, reading the product at the same index.  Two
    destination tensors of one op, descriptor, scope and element type hold
    the same element at each index; MPP's layout is implementation defined
    and depends on the destination type (``MPPTensorOpsMatMul2d.h``).  A
    float32 carry of an int8 product (grouped quantization: each K tile's
    int32 product scaled into a float accumulator) has no such tensor, as
    MPP has no float32 destination for int8 operands: an int32 tensor of
    the product's op holds the carry's bits (``bits_of``), which its
    element loops read and write as float32.  Without a fold the product is
    read in the Scalar layout, through a materialization per K tile: a
    round trip through threadgroup memory, which also takes a tile of it.

    Returns the fold's group, or None, with the graph untouched, when:

    - the product is batched;
    - it updates no carry so, or more than one;
    - the carry's dtype is neither the op's (float32, or int32 for int8
      operands) nor float32 over an int8 product where the GPU keeps its
      bits in an int32 tensor (``coop_layout.int_destination_keeps_bits``),
      or the carry is not over the product's M and N;
    - the carry's levels don't resolve (``_levels``: it is not given back
      by the loop, or has no merge after it), or its seed is not a constant
      fill;
    - the update reads a value no element can recompute, a load of a
      tensor the kernel writes, or a value that is, or is computed from,
      the carry's storage by another name;
    - the update's nodes would merge positions (``positional_rebind``);
    - another group already holds the carry's storage.

    The carry then stays in the Scalar layout.  The caller plans only a
    per-tile product, in the body of a loop over its K alone
    (:func:`_tile_product_k`), with no per-thread K parts."""
    matmul = product.matmul
    graph = matmul.graph
    loop = graphs.owner(matmul)
    assert loop is not None and _tracing_ops.is_for_loop_target(loop.target)
    assert product.k_factor == 1
    if product.batch_block is not None:
        return None
    (output,) = graph.find_nodes(op="output")
    outs = _seq(output.args[0])
    found: list[tuple[Node, Node, Node, list[Node]]] = []
    for placeholder in graph.find_nodes(op="placeholder"):
        carry = _carry(placeholder, loop)
        if carry is None:
            continue
        slot = carry.args[1]
        assert isinstance(slot, int)
        new = outs[slot]
        if not isinstance(new, Node):
            continue
        chain = _fold_chain(new, set(_aliases(placeholder)), product.cur)
        if chain is not None:
            found.append((placeholder, carry, new, chain))
    if len(found) != 1:
        return None
    ((placeholder, carry, new, chain),) = found
    val = placeholder.meta["val"]
    if not (
        isinstance(val, torch.Tensor)
        and tuple(block_id_of(s) for s in val.size())
        == (product.m_block, product.n_block)
    ):
        return None
    # coop_layout imports this module (through affine_fold).
    from .coop_layout import int_destination_keeps_bits

    # Two destination tensors of one op share a layout when their element
    # types are one; MPP's layout is implementation defined, and depends on
    # the destination type too.  So the fold's tensor takes the product's
    # type, which holds a float32 carry of an int8 product as its bits.
    if val.dtype == product.acc_dtype:
        bits_of = None
    elif (
        val.dtype == torch.float32
        and product.acc_dtype == torch.int32
        and int_destination_keeps_bits(
            CompileEnvironment.current().device.type == "mps"
        )
    ):
        bits_of = torch.float32
    else:
        return None
    try:
        levels = _levels(placeholder, loop, carry, new, graphs)
    except exc.BackendUnsupported:
        return None
    seed = graphs.origin(levels[-1].arg)
    fill = seed.args[1] if seed.target is full else None
    if not (isinstance(fill, (int, float)) and math.isfinite(fill)):
        return None
    fold = MppGroup(
        product.gid,
        matmul,
        seed,
        product.m_block,
        product.n_block,
        product.k_block,
        product.lhs,
        product.rhs,
        levels=levels,
        product=product,
        bits_of=bits_of,
    )
    storage = {
        *_aliases(placeholder),
        *_aliases(seed),
        *(a for level in levels for a in _aliases(level.placeholder)),
        *(a for level in levels for a in (level.exit, *_aliases(level.phi))),
    }
    fold.recomputable = recomputable = Recomputable(fold, graphs)
    coop = set(chain) | set(_aliases(placeholder)) | product.cur
    inputs = [a for n in chain for a in n.all_input_nodes if a not in coop]
    if not all(map(recomputable, inputs)):
        return None
    reruns = [n for a in inputs for n in recomputable.nodes(a)]
    # A value the update reads that is, or is computed from, the carry's
    # storage by another name (acc = seed, then acc + d * (seed * 2)) reads
    # the cooperative tensor the update writes in place.
    if any(n in storage or graphs.origin(n) in storage for n in (*inputs, *reruns)):
        return None
    # The element loop re-runs them on the thread MPP gives each element,
    # which no barrier orders after another thread's write.
    if any(n.target is load and storage_key(n) in written for n in reruns):
        return None
    try:
        positional_rebind.check_positional_merges(chain + reruns, _REBIND)
    except exc.BackendUnsupported:
        return None
    if storage & taken:
        return None
    upd = _insert(_mpp_upd, new, args=(placeholder, new))
    for user in list(new.users):
        if user is not upd:
            user.replace_input_with(new, upd)
    fold.upd = upd
    fold.update = chain
    _storage(fold, None, upd)
    fold.plumbing.add((placeholder, upd))
    _classify_uses(fold, graphs)
    product.derived -= set(chain)
    product.fold = fold
    return fold


def _cone(node: Node) -> set[Node]:
    """``node`` and every node it reads, transitively."""
    cone: set[Node] = set()
    work = [node]
    while work:
        n = work.pop()
        if n not in cone:
            cone.add(n)
            work += n.all_input_nodes
    return cone


def _reached(graph: Graph, cone: set[Node], sources: set[Node]) -> set[Node]:
    """``sources`` and the nodes of ``cone`` (in ``graph``) on a path from one
    of them: each reads a source or a node reached so.  A shape read
    (``sym_size``) carries no value, so it reaches nothing."""
    reached = set(sources)
    for n in graph.nodes:
        if (
            n in cone
            and n not in reached
            and n.target is not torch.ops.aten.sym_size.int
            and reached & set(n.all_input_nodes)
        ):
            reached.add(n)
    return reached


def _fold_chain(new: Node, carry: set[Node], product: set[Node]) -> list[Node] | None:
    """The nodes, in graph order, on a path from the carry (``carry``, its
    placeholder and copies) or the product (``product``, the op's result and
    copies) to ``new``, the carry's next value, when ``new`` reads both and
    each is element-wise and feeds only the chain; None otherwise."""
    cone = _cone(new)
    reach_carry = _reached(new.graph, cone, carry)
    reach_product = _reached(new.graph, cone, product)
    if new not in reach_carry or new not in reach_product:
        return None
    reached = (reach_carry | reach_product) - carry - product
    chain = [n for n in new.graph.nodes if n in reached]
    members = set(chain)
    for n in chain:
        if not (n.target is _tracing_ops._new_var or _pointwise(n)):
            return None
        if n is not new and any(u not in members for u in n.users):
            return None
    return chain


def _hoist_invariant(group: MppGroup, plan: MppPlan, graphs: Graphs) -> None:
    """Stage each staged operand that its loop doesn't change once, before
    the loop: the loop must be outermost (its own graph runs in no loop),
    and the operand computed element-wise, in the loop, from values passed
    in from before it (no carry, no load in the loop, nothing over the
    loop's own block), constants and constant fills.  A view is a load at
    the op, so it is never hoisted, nor is a load before the loop that its
    op reads as a view (:func:`_invariant_view`)."""
    from ..device_ir import ForLoopGraphInfo

    loop = _enclosing_loop(group.matmul.graph, graphs)
    if (
        loop is None
        or not _tracing_ops.is_for_loop_target(loop.target)
        or _enclosing_loop(loop.graph, graphs) is not None
    ):
        return
    info = graphs.info(loop.args[0])
    assert isinstance(info, ForLoopGraphInfo)
    _, lhs, rhs = matmul_operands(group.matmul)
    for side, (node, operand) in enumerate(((lhs, group.lhs), (rhs, group.rhs))):
        if not operand.staged:
            # A view of a load before the loop (:func:`_invariant_view`).
            continue
        if side == 1 and group.share:
            # Built at each run into the tiles its SIMD groups share.
            continue
        cone = _invariant_cone(node, loop, info.graph, set(info.block_ids), graphs)
        if cone is None:
            continue
        clones = _clone_before(loop, info.graph, cone, graphs)
        operand.hoist = _insert(_mpp_hoist, clones[node])
        plan.by_hoist[operand.hoist] = (group, side)


def _clone_before(
    loop: Node, body: Graph, cone: list[Node], graphs: Graphs
) -> dict[Node, Node]:
    """Clone ``cone`` right before ``loop``: each body placeholder becomes
    the value the loop passes in, and each if's placeholder its outer
    value's clone."""
    env: dict[Node, Node] = {}
    with loop.graph.inserting_before(loop):
        for n in cone:
            if n.op == "placeholder":
                outer = _node(graphs.outer(n))
                env[n] = outer if n.graph is body else env[outer]
            else:
                env[n] = loop.graph.node_copy(n, lambda a: env[a])
    return env


def _invariant_cone(
    node: Node, loop: Node, body: Graph, blocks: set[int], graphs: Graphs
) -> list[Node] | None:
    """The tensors ``node`` is computed from inside the loop, in dependency
    order, down to the body's placeholders, when the loop doesn't change
    it; None otherwise.  Only ``if`` graphs lie between the loop's body and
    ``node``'s graph (``_enclosing_loop``), so a placeholder outside the
    body is an if's, followed out."""
    out: list[Node] = []
    seen: set[Node] = set()

    def visit(n: Node) -> bool:
        if n in seen:
            return True
        seen.add(n)
        val = n.meta.get("val")
        # Only tensors: a loop offset or index is a symbol.
        if not isinstance(val, torch.Tensor):
            return False
        if n.op == "placeholder":
            if n.graph is body:
                ok = _carry(n, loop) is None
            else:
                ok = visit(_node(graphs.outer(n)))
        else:
            # A value over the loop's tile is masked by it in each iteration.
            ok = (
                (
                    n.target in (full, _tracing_ops._new_var, _tracing_ops._mask_to)
                    or _pointwise(n)
                )
                and not any(block_id_of(s) in blocks for s in val.size())
                and all(visit(a) for a in n.all_input_nodes)
            )
        if ok:
            out.append(n)
        return ok

    return out if visit(node) else None


_NOT_RELOADED = (
    "a bfloat MPP operand staged inside a while loop, or over a K held as "
    "per-thread parts, from a value the loop does not reload every iteration, "
    "which Metal miscompiles; compute it from loads inside the loop, or use "
    "float16"
)


def _stage_in_float(group: MppGroup, plan: MppPlan, graphs: Graphs) -> None:
    """Stage in float32 each bfloat operand staged inside a for loop from a
    value the loop doesn't reload every iteration (:func:`_reloaded`).
    Metal miscompiles bfloat threadgroup stores of such a value, and float
    -> bfloat conversions on its way to them: at some thread layouts part
    of the tile reads back wrong.  float16 and float32 stores stay exact.  A
    float32 tile of the operand's bfloat values, with every conversion
    rounded in integer arithmetic (:func:`_round_conversions`), stays exact
    too, and MPP multiplies it by the other operand's bfloat handle.  The
    operand of a while loop, or over a factored K, is rejected."""
    loop = _enclosing_loop(group.matmul.graph, graphs)
    if loop is None:
        return
    in_for = _tracing_ops.is_for_loop_target(loop.target)
    for matmul, *operands in op_sides(group):
        _, lhs, rhs = matmul_operands(matmul)
        for node, operand in zip((lhs, rhs), operands, strict=True):
            if (
                not operand.staged
                or operand.hoist is not None
                or operand.elements is not None
                or operand.dtype != torch.bfloat16
                or (
                    in_for
                    and _reloaded(
                        node,
                        cast("ForLoopGraphInfo", graphs.info(loop.args[0])),
                        graphs,
                    )
                )
            ):
                continue
            if not in_for or group.k_factor != 1:
                raise metal_unsupported(_NOT_RELOADED)
            _round_conversions(matmul, node, plan, graphs)
            operand.float_tile = True


_CONVERT = torch.ops.prims.convert_element_type.default
#: Nodes that pass bfloat values on without computing new ones, besides the
#: views that only add size-1 dims (:func:`_broadcast_view`).  The other
#: value of a ``_mask_to`` is a Python constant (its signature), emitted as a
#: bfloat literal: no conversion runs, and it is the same as a float.
_BF16_MOVES = (_tracing_ops._new_var, _tracing_ops._mask_to)
#: Inputs that can't hold a bfloat value or a conversion: sizes, block
#: sizes, offsets, indices and scalar kernel arguments.  Following a size of
#: the acc would reach its carry.
_SCALARS = (torch.SymInt, torch.SymFloat)


def _op_name(node: Node) -> str:
    assert callable(node.target)
    return node.target.__name__


def _not_followed(source: str) -> exc.BackendUnsupported:
    return metal_unsupported(
        f"a bfloat MPP operand staged inside a loop from {source}, whose bfloat "
        "conversions the planner does not follow (a loop, an if or a node with "
        "several outputs), which Metal miscompiles; compute the value inside the "
        "matmul's loop"
    )


def _carry_update(placeholder: Node, loop: Node, graphs: Graphs) -> Node:
    """The value ``loop``'s body gives back for the carried ``placeholder``."""
    slot = _node(_carry(placeholder, loop)).args[1]
    assert isinstance(slot, int)
    (output,) = graphs.info(loop.args[0]).graph.find_nodes(op="output")
    return _node(_seq(output.args[0])[slot])


def _op_value(node: Node) -> bool:
    """Whether ``node`` is a matmul or an updated acc: another MPP op's float
    value, which the plan holds by identity."""
    return node.target in _MATMULS or node.target is _mpp_upd


def _round_conversions(matmul: Node, node: Node, plan: MppPlan, graphs: Graphs) -> None:
    """Re-point ``matmul`` from its operand ``node`` to a copy of ``node``'s
    chain in which each float -> bfloat conversion is a ``_mpp_round``.

    The walk back from ``node`` stops at loads and at another op's float
    value (:func:`_op_value`), and must see every producer of the value: a
    placeholder leads to the value its for loop or if passes in, a carry to
    its seed and its update, a non-bfloat register line from an earlier
    for loop (``n in plan.lines``) to that loop's exit expression, and any
    other input that is neither a tensor nor a scalar (a loop's, an if's or
    a multi-output node's result), or a while loop's placeholder, raises.  Of the bfloat values it reaches, only a
    conversion in ``matmul``'s graph and not through a carry is rounded;
    data moves pass, and every other bfloat value raises.  A float value is
    computed in float, from its bfloat inputs promoted exactly.

    The copy covers every node on a path from a rounded conversion to
    ``node``, a load included (a gather whose index the path computes),
    whose copy keeps its fence.  Another op's value is never copied: it
    keeps reading the original nodes, which stay for it."""
    graph = matmul.graph
    converts: list[Node] = []
    seen: set[Node] = set()
    work: list[tuple[Node, bool]] = [(node, False)]
    visited: set[tuple[Node, bool]] = set()
    while work:
        item = work.pop()
        if item in visited:
            continue
        visited.add(item)
        n, via_carry = item
        if n.op == "placeholder":
            owner = graphs.owner(n)
            if owner is None:
                raise _not_followed("a while loop's input")
            if (
                _tracing_ops.is_for_loop_target(owner.target)
                and _carry(n, owner) is not None
            ):
                seed = _node(graphs.outer(n))
                work += [(seed, True), (_carry_update(n, owner, graphs), True)]
            else:
                work.append((_node(graphs.outer(n)), via_carry))
            continue
        seen.add(n)
        if n.target is load or _op_value(n):
            continue
        val = n.meta["val"]
        if isinstance(val, torch.Tensor) and val.dtype == torch.bfloat16:
            if n.target is _CONVERT:
                if via_carry or n.graph is not graph:
                    raise metal_unsupported(
                        "a bfloat MPP operand staged inside a loop from a bfloat "
                        "conversion before the loop, in another graph of the loop "
                        "or in a carry, which Metal miscompiles; convert it inside "
                        "the loop, in the matmul's own block"
                    )
                converts.append(n)
            elif (
                n.target not in _BF16_MOVES
                and not _broadcast_view(n)
                # A proved local handoff may transpose exactly the same
                # Scalar element. Its float-stage RNE still follows and
                # rewrites the conversion below this relabeling.
                and not (plan.materialized_dots and _matrix_transpose(n))
            ):
                raise metal_unsupported(
                    "a bfloat MPP operand staged inside a loop from a bfloat value "
                    f"computed by {_op_name(n)} that the loop does not reload, which "
                    "Metal miscompiles; compute it in float32 and convert it with "
                    ".to(torch.bfloat16)"
                )
        for a in n.all_input_nodes:
            v = a.meta.get("val")
            if isinstance(v, torch.Tensor):
                work.append((a, via_carry))
            elif (
                n.target is operator.getitem
                and n in plan.lines
                and _tracing_ops.is_for_loop_target(a.target)
                and isinstance(val, torch.Tensor)
                and val.dtype != torch.bfloat16
            ):
                # Follow a non-bfloat register line carried out of an earlier
                # for-loop (e.g. float32 running max m_i from a sibling walk)
                # through its exit expression inside the loop graph so pure-
                # float line carries do not fail BF16 staging.
                info = graphs.info(a.args[0])
                slot = cast("int", n.args[1])
                (out_node,) = info.graph.find_nodes(op="output")
                work.append((_node(_seq(out_node.args[0])[slot]), True))
            elif not isinstance(v, _SCALARS):
                raise _not_followed(f"the output of {_op_name(a)}")
    if not converts:
        return
    # Every node on a path from a conversion to ``node`` is in ``graph``: a
    # path that left it would come back through a loop's or an if's result.
    order = {n: i for i, n in enumerate(graph.nodes)}
    path = set(converts)
    for n in sorted((m for m in seen if m.graph is graph), key=order.__getitem__):
        if not _op_value(n) and any(a in path for a in n.all_input_nodes):
            path.add(n)
    copies: dict[Node, Node] = {}
    for n in sorted(path, key=order.__getitem__):
        if n in converts:
            src = _node(n.args[0])
            copies[n] = _insert(_mpp_round, n, args=(copies.get(src, src),))
        else:
            with graph.inserting_after(n):
                copies[n] = graph.node_copy(n, lambda a: copies.get(a, a))
            if n in plan.fenced:
                plan.fenced.add(copies[n])
    matmul.replace_input_with(node, copies[node])
    for n in sorted(path, key=order.__getitem__, reverse=True):
        if not n.users:
            graph.erase_node(n)


def _enclosing_loop(graph: Graph, graphs: Graphs) -> Node | None:
    """The innermost for or while loop *graph* runs in, or None."""
    while True:
        gid = graphs.graph_id[graph]
        if gid in graphs.whiles:
            return graphs.whiles[gid]
        if gid not in graphs.owners:
            return None
        owner = graphs.owners[gid][0]
        if _tracing_ops.is_for_loop_target(owner.target):
            return owner
        graph = owner.graph


def _reloaded(node: Node, loop: ForLoopGraphInfo, graphs: Graphs) -> bool:
    """Whether every value *node* is computed from is a load inside *loop*'s
    body, a constant fill, or the index of a tile *loop* iterates beside such
    a load (the nibble a dequantized weight element takes from its loaded
    word is ``tile_k.index % 8``; the index alone may repeat its values every
    iteration).  A load ends its path: its index and mask decide where it
    reads, not whether the loop reloads it."""
    work, seen = [node], {node}
    loaded = indexed = False
    while work:
        n = graphs.origin(work.pop())
        if n.op != "call_function":
            return False
        if n.target is load:
            if not graphs.within(n.graph, loop.graph):
                return False
            loaded = True
            continue
        if n.target is tile_index:
            if block_id_of(n.meta["val"].size(0)) not in loop.block_ids:
                return False
            indexed = True
            continue
        if n.target is full:
            value = n.args[1]
            inputs = [value] if isinstance(value, Node) else []
        else:
            inputs = []
            for i in n.all_input_nodes:
                val = i.meta.get("val")
                if isinstance(val, torch.Tensor):
                    inputs.append(i)
                elif not _launch_constant(val):
                    return False
            if not inputs:
                return False
        for i in inputs:
            if i not in seen:
                seen.add(i)
                work.append(i)
    return loaded or not indexed


def _launch_constant(val: object) -> bool:
    """A symbolic number whose symbols are all block sizes or host values (a
    shape or a scalar kernel argument): the same in every iteration of every
    loop."""
    if not isinstance(val, (torch.SymInt, torch.SymFloat)):
        return False
    origins = HostFunction.current().expr_to_origin
    for sym in val._sympy_().free_symbols:
        info = origins.get(sym)
        if info is None or not (
            isinstance(info.origin, BlockSizeOrigin) or info.origin.is_host()
        ):
            return False
    return True


def _updates_carry(acc: Node, graphs: Graphs) -> bool:
    """Whether ``acc`` is computed element-wise, in its own graph, from a
    value its loop carries."""
    work, seen = [acc], {acc}
    while work:
        node = work.pop()
        if node.target is _tracing_ops._new_var or _pointwise(node):
            inputs = node.all_input_nodes
        elif node.op == "placeholder":
            loop = graphs.owner(node)
            if (
                loop is not None
                and _tracing_ops.is_for_loop_target(loop.target)
                and _carry(node, loop) is not None
            ):
                return True
            inputs = []
        else:
            inputs = []
        for inp in inputs:
            if inp not in seen:
                seen.add(inp)
                work.append(inp)
    return False


def _levels(
    placeholder: Node,
    loop: Node,
    carry: Node,
    matmul: Node,
    graphs: Graphs,
    sibling_seeds: Mapping[Node, MppGroup] | None = None,
) -> list[_Level]:
    """The control-flow levels from the K loop out to the seed's graph.

    ``run`` updates the cooperative tensor in place, so every level the seed
    crosses on its way in must give the updated value back at the same
    variable: a loop's carry, or an if output the else branch leaves as it
    was.  Then the storage is one variable throughout, and each level's exit
    holds its current value.
    """
    levels = [_level(loop, placeholder, carry, matmul, graphs)]
    while True:
        node = levels[-1].arg
        while node.target is _tracing_ops._new_var:
            node = _node(node.args[0])
        owner = graphs.owner(node) if node.op == "placeholder" else None
        if owner is None:
            return levels
        inner = levels[-1].phi
        if _tracing_ops.is_for_loop_target(owner.target):
            exit_ = _carry(node, owner)
        else:
            exit_ = _if_exit(owner, node, inner, graphs)
        if exit_ is None:
            raise metal_unsupported(
                "an MPP accumulator passed into a loop or an if that doesn't give "
                "it back as the same variable"
            )
        if sibling_seeds and _sibling_carry_boundary(
            owner, exit_, levels[-1], sibling_seeds
        ):
            # Keep the enclosing loop in Scalar layout. The sibling's seed
            # reads a snapshot of this loop's result, not its storage; each
            # group remains the sole in-place owner of its cooperative carry.
            return levels
        levels.append(_level(owner, node, exit_, inner, graphs))


def _sibling_carry_boundary(
    owner: Node, exit_: Node, current: _Level, seeds: Mapping[Node, MppGroup]
) -> bool:
    """A later sibling already has a private seed of this loop's exit.

    The outer carry returns that sibling's updated value, not this group's.
    Only cut a direct SSA chain of two sibling for loops, with no other use
    of this phi, so even zero-trip loops preserve the Scalar carry.
    """
    if not _tracing_ops.is_for_loop_target(owner.target):
        return False
    (output,) = current.phi.graph.find_nodes(op="output")
    updated = _seq(output.args[0])[cast("int", exit_.args[1])]
    if not isinstance(updated, Node) or updated.target is not _tracing_ops._phi:
        return False
    seed = _node(updated.args[0])
    sibling = seeds.get(seed)
    if sibling is None or seed.target is not _mpp_coop or not sibling.levels:
        return False
    following = sibling.levels[-1]
    return (
        following.phi is updated
        and _tracing_ops.is_for_loop_target(following.owner.target)
        and following.owner.graph is current.owner.graph
        and _seq(following.owner.args[3]).count(seed) == 1
        and list(current.phi.users) == [seed]
        and seed.args == (current.phi,)
    )


def _level(
    owner: Node, placeholder: Node, exit_: Node, inner: Node, graphs: Graphs
) -> _Level:
    arg = _node(graphs.outer(placeholder))
    slot = exit_.args[1]
    assert isinstance(slot, int)
    if _tracing_ops.is_for_loop_target(owner.target):
        out_slot = slot
    else:
        _, branches = graphs.if_branch(graphs.graph_id[placeholder.graph])
        out_slot = branches[slot][0]
        assert isinstance(out_slot, int)
    (output,) = placeholder.graph.find_nodes(op="output")
    if _seq(output.args[0])[out_slot] is not inner:
        raise metal_unsupported(
            "an MPP accumulator whose loop or if gives back another value than "
            "the updated one"
        )
    phis = [
        u for u in exit_.users if u.target is _tracing_ops._phi and u.args[1] is exit_
    ]
    if len(phis) != 1:
        raise metal_unsupported("an MPP accumulator read past its loop without a merge")
    return _Level(owner, arg, placeholder, exit_, phis[0], out_slot)


def _if_exit(
    owner: Node, placeholder: Node, inner: Node, graphs: Graphs
) -> Node | None:
    """The getitem of ``owner``, an ``_if`` whose if branch holds
    ``placeholder``, for the output that holds ``inner``, when the else
    branch leaves that variable as it was."""
    if graphs.graph_id[placeholder.graph] != owner.args[1]:
        return None
    _, branches = graphs.if_branch(graphs.graph_id[placeholder.graph])
    (output,) = placeholder.graph.find_nodes(op="output")
    outs = _seq(output.args[0])
    for i, (if_index, else_side) in enumerate(branches):
        if (
            isinstance(else_side, str)
            and isinstance(if_index, int)
            and outs[if_index] is inner
        ):
            for u in owner.users:
                if u.target is operator.getitem and u.args[1] == i:
                    return u
    return None


def _scalar_seed(
    outer: _Level, m: int, n: int, batch: int | None, graphs: Graphs
) -> Node:
    """Route a seed that is not a constant fill through a ``_mpp_coop`` node
    before the outermost level, which stages it into the cooperative tensor;
    the seed's other readers keep its Scalar value."""
    arg = outer.arg
    val = arg.meta["val"]
    assert isinstance(val, torch.Tensor)
    want = (m, n) if val.ndim == 2 else (batch, m, n)
    if val.ndim not in (2, 3) or tuple(block_id_of(s) for s in val.size()) != want:
        raise metal_unsupported("an MPP accumulator seed whose dims are not M and N")
    positional_rebind.check_positional_merges(_producers(arg, graphs), _STAGE_REBIND)
    coop = _insert(_mpp_coop, arg, before=outer.owner)
    outer.owner.replace_input_with(arg, coop)
    outer.phi.replace_input_with(arg, coop)
    outer.arg = coop
    return coop


def _insert(
    op: Callable[..., object],
    src: Node,
    *,
    before: Node | None = None,
    args: tuple[Node, ...] | None = None,
) -> Node:
    """A call of ``op`` on ``args`` (default ``(src,)``) with ``src``'s meta,
    inserted before ``before`` or right after ``src``'s definition (after the
    graph's placeholders for one)."""
    graph = src.graph
    if before is not None:
        ctx = graph.inserting_before(before)
    elif src.op == "placeholder":
        ctx = graph.inserting_after(list(graph.find_nodes(op="placeholder"))[-1])
    else:
        ctx = graph.inserting_after(src)
    with ctx:
        node = graph.call_function(op, args or (src,), {})
    node.meta.update(src.meta)
    node.meta["lowering"] = APIFuncLowering(op)
    return node


def _aliases(node: Node) -> list[Node]:
    """``node`` and the ``_new_var`` copies of it."""
    out = [node]
    for user in node.users:
        if user.target is _tracing_ops._new_var:
            out += _aliases(user)
    return out


def _storage(group: MppGroup, acc: Node | None, result: Node | None = None) -> None:
    """Sort the values that hold the cooperative storage into ``old`` (the
    seed and each level's input, which the op updates in place) and ``cur``
    (the op's result, or a fold's ``result``, and each level's exit), and
    record the uses that only pass the storage along."""
    plumbing = group.plumbing
    if result is None:
        result = group.matmul
    if acc is not None:
        plumbing.add((acc, group.matmul))
    if group.levels:
        (output,) = result.graph.find_nodes(op="output")
        plumbing.add((result, output))
    group.cur |= set(_aliases(result))
    for i, level in enumerate(group.levels):
        group.old |= set(_aliases(level.placeholder))
        plumbing |= {(level.arg, level.owner), (level.arg, level.phi)}
        plumbing.add((level.exit, level.phi))
        group.cur |= {level.exit, *_aliases(level.phi)}
        if i + 1 < len(group.levels):
            (out,) = level.phi.graph.find_nodes(op="output")
            plumbing.add((level.phi, out))
    seed = group.levels[-1].arg if group.levels else acc
    while seed is not None and seed.target is _tracing_ops._new_var:
        seed = _node(seed.args[0])
    if seed is not None:
        group.old |= set(_aliases(seed))
    for node in group.old:
        plumbing |= {(node, u) for u in node.users if u.target is _tracing_ops._new_var}
    for node in group.cur:
        plumbing |= {(node, u) for u in node.users if u.target is _tracing_ops._new_var}


def _broadcast_view(node: Node) -> bool:
    """Whether ``node`` only adds size-1 dims to its input: an
    ``hl.subscript`` of ``None`` and ``:`` entries, as ``x[None, :]`` lowers
    in the kernel body, or one of the ops the same subscript traces as in a
    helper function the kernel calls, an ``aten.unsqueeze`` and a full
    ``aten.slice.Tensor`` (``aten_lowering.is_full_slice``, which lowers as
    an alias)."""
    if node.target is view_ops.subscript:
        return all(x is None or x == slice(None) for x in _seq(node.args[1]))
    return node.target is torch.ops.aten.unsqueeze.default or is_full_slice(node)


def _broadcast_source(node: Node, graphs: Graphs) -> tuple[Node, list[object]]:
    """``node`` as a subscript of the value a chain of :func:`_broadcast_view`
    ops starts from: that value and the entries, one per dim of ``node``,
    ``None`` for a size-1 dim the chain added and ``slice(None)`` for each
    of the value's dims, in order.  A helper function's ``x[None, :]`` is
    an unsqueeze then a full slice, the kernel body's one subscript.  A node
    that is no such view is its own value, under ``slice(None)`` entries."""
    node = graphs.origin(node)
    entries: list[object] | None = None
    while _broadcast_view(node) and isinstance(node.args[0], Node):
        source = node.args[0]
        rank = source.meta["val"].ndim
        if node.target is view_ops.subscript:
            own = list(_seq(node.args[1]))
        elif node.target is torch.ops.aten.unsqueeze.default:
            dim = cast("int", node.args[1])
            dim = dim + rank + 1 if dim < 0 else dim
            own = [slice(None)] * dim + [None] + [slice(None)] * (rank - dim)
        else:
            own = [slice(None)] * rank
        if entries is None:
            entries = own
        else:
            # Compose with the outer view: each dim the outer view keeps is,
            # in order, one dim of this view's result, which this view's own
            # entry says it adds (``None``) or keeps from its source (``:``).
            kept = iter(own)
            entries = [None if e is None else next(kept) for e in entries]
        node = graphs.origin(source)
    if entries is None:
        val = node.meta.get("val")
        entries = [slice(None)] * (val.ndim if isinstance(val, torch.Tensor) else 0)
    return node, entries


def _pointwise(node: Node) -> bool:
    target = node.target
    if _broadcast_view(node):
        return True
    if target is _philox_uniform:
        # Element-wise over its offsets, with a 0-d seed (``random_ops``).
        return True
    return isinstance(target, torch._ops.OpOverload) and (
        torch.Tag.pointwise in target.tags
        or target is torch.ops.prims.convert_element_type.default
    )


def _moves_elements(node: Node) -> bool:
    """Whether ``node`` hands each element of its input on in place: an alias,
    or a bitcast to a type of the same width (``x.view(dtype)`` traces as
    both; ``codegen_view_dtype_metal`` refuses another width).  A value
    computed through one is recomputable where its input is, but no
    cooperative value's update: an alias of the carry names its storage."""
    if node.target is torch.ops.aten.alias.default:
        return True
    return (
        node.target is torch.ops.aten.view.dtype
        and _node(node.args[0]).meta["val"].dtype.itemsize
        == node.meta["val"].dtype.itemsize
    )


class Recomputable:
    """Whether a value can be computed at any (m, n) of a group's tile, by
    any thread, from uniform values, the M and N indices and loads alone.

    A 0-d tensor is admitted without looking inside it: it has no block dim,
    so every thread holds the same value, and :func:`elementize` reads it by
    name.  It may hold a threadgroup reduction, whose collective stays at its
    own statement.  Every other admitted value is an iota, a fill, a load,
    an element-wise op, an alias or a same-width bitcast
    (:func:`_moves_elements`), none of which exchanges data between threads,
    so every collective statement an element loop can reach computes a 0-d
    value.
    """

    def __init__(self, group: MppGroup, graphs: Graphs) -> None:
        self.group = group
        self.graphs = graphs
        self.memo: dict[Node, bool] = {}

    def __call__(self, value: object) -> bool:
        if not isinstance(value, Node):
            return True
        node = self.graphs.origin(value)
        if self._updated_in_place(node):
            return False
        val = node.meta.get("val")
        if isinstance(val, torch.Tensor) and val.ndim == 0:
            return True
        if isinstance(val, (torch.SymInt, int, float)) or _launch_constant(val):
            # A SymFloat of host values is a float kernel argument (or math
            # on them): uniform, as a SymInt is.
            return True
        if node not in self.memo:
            self.memo[node] = False
            self.memo[node] = self._compute(node, val)
        return self.memo[node]

    def _updated_in_place(self, node: Node) -> bool:
        """Every reader of a value the op updates in place reads a snapshot in
        the Scalar layout (:func:`_finalize`), even a constant fill's, so no
        element loop may recompute it."""
        return node in self.group.old

    def blocks(self) -> set[int]:
        """The blocks a recomputable value may lie over: the group's M and
        N, and its batch block, which holds one index (_check_batch), the
        same at every element."""
        blocks = {self.group.m_block, self.group.n_block, self.group.batch_block}
        blocks.discard(None)
        return cast("set[int]", blocks)

    def _compute(self, node: Node, val: object) -> bool:
        blocks = self.blocks()
        if node.target is _IOTA:
            assert isinstance(val, torch.Tensor)
            size0 = val.size(0)
            ok = (
                (isinstance(size0, int) and size0 == 1) or block_id_of(size0) in blocks
            ) and all(map(self, node.all_input_nodes))
        elif node.target is tile_index:
            # The element loop binds the thread and lanes that hold the element
            # in the Scalar layout, which give the tile's index.
            ok = block_id_of(_node(node.args[0]).meta["val"]) in blocks
        elif node.target is full:
            ok = isinstance(node.args[1], (int, float))
        elif node.target is load:
            ok = all(map(self, _seq(node.args[1]))) and self(node.args[2])
        elif _pointwise(node) or _moves_elements(node):
            ok = all(map(self, node.all_input_nodes))
        else:
            ok = False
        if ok and isinstance(val, torch.Tensor):
            ok = all(s == 1 or block_id_of(s) in blocks for s in val.size())
        return ok

    def nodes(self, value: object) -> list[Node]:
        """The admitted nodes ``value`` is computed from."""
        out: list[Node] = []
        work = [value]
        while work:
            v = work.pop()
            if isinstance(v, (list, tuple)):
                work += v
                continue
            if not isinstance(v, Node):
                continue
            node = self.graphs.origin(v)
            if not self.memo.get(node) or node in out:
                continue
            out.append(node)
            if node.target is load:
                work += [*_seq(node.args[1]), node.args[2]]
            else:
                work += node.all_input_nodes
        return out


def _classify_uses(group: MppGroup, graphs: Graphs, masks: bool = False) -> None:
    """Find the uses an element loop evaluates on the cooperative tensor's
    own elements: element-wise ops whose other inputs are recomputable at
    any element (``derived``), and stores of the result or such an op at a
    recomputable index and mask (``stores``).  Every other use reads the
    value in the Scalar layout (:func:`_finalize`).

    The K loop's carry (``early``) counts as cooperative for the uses that
    run before the op first writes it in place: an element loop there reads
    the value from before the write.  A use after the write that reads the
    carry, through any chain, needs its snapshot.

    With ``masks`` (a fragment plan, whose element loops every lane runs
    alike) a ``_mask_to`` is element-wise too: a select on the tile masks,
    which an element loop recomputes at its element.
    """
    recomputable = group.recomputable
    group.early = _carry_aliases(group)
    before_write = _before_write(group)
    work = list(group.cur) + list(group.early)
    reads_carry: set[Node] = set(group.early)
    while work:
        node = work.pop()
        for user in node.users:
            if (
                (node, user) in group.plumbing
                or user.target is torch.ops.aten.sym_size.int
                or user in group.derived
            ):
                continue
            early = any(a in reads_carry for a in user.all_input_nodes)
            if early and user not in before_write:
                continue
            if user.target is store:
                if _admits_store(user, node, recomputable, group.stores):
                    group.stores.append(user)
                continue
            element_wise = _pointwise(user) or (
                masks and user.target is _tracing_ops._mask_to
            )
            if element_wise and _inputs_kept(
                user, group.cur | group.derived | group.early, group
            ):
                group.derived.add(user)
                work.append(user)
                if early:
                    reads_carry.add(user)
    group.carry_reads = reads_carry


def _admits_store(
    st: Node, value: Node, recomputable: Recomputable, taken: Collection[Node]
) -> bool:
    """Whether an element loop over ``value`` can take the store ``st``: it
    stores ``value`` itself at an index and a mask recomputable at any
    element, and no element loop took it (``taken``)."""
    return (
        st.args[2] is value
        and all(map(recomputable, _seq(st.args[1])))
        and recomputable(st.args[3])
        and st not in taken
    )


def _carry_aliases(group: MppGroup) -> set[Node]:
    """The K loop's carried placeholder and its copies: values the op updates
    in place.  Only their users in the op's own graph can run before the
    write (:func:`_before_write`)."""
    if not group.levels:
        return set()
    return set(_aliases(group.levels[0].placeholder))


def _before_write(group: MppGroup) -> set[Node]:
    """The nodes of the op's graph that run before the update or the op
    first writes the cooperative storage in place."""
    first = group.links[0].matmul if group.links else group.matmul
    write = group.upd if group.upd is not None else first
    out: set[Node] = set()
    for n in group.matmul.graph.nodes:
        if n is write:
            break
        out.add(n)
    return out


def _inputs_kept(node: Node, coop: set[Node], group: MppGroup) -> bool:
    """Whether an element loop over the cooperative tensor can evaluate
    ``node``: each input is cooperative, recomputable at any element or a
    vector a tile can stage (:func:`_vec_input`)."""
    return all(
        a in coop or a in group.lines or group.recomputable(a) or _vec_input(group, a)
        for a in node.all_input_nodes
    )


def _vec_input(group: MppGroup, value: Node) -> bool:
    """Whether a derived value's input that no element can recompute can be
    staged into a ``_mpp_vec`` tile: a row or a column vector of the tile
    (over one of its M and N blocks, and its batch block).  A value over both
    M and N stays in the Scalar layout: staged, it would take as much
    threadgroup memory as the materialization it avoids.  So does a value the
    op updates in place, such as a ``:`` K op's constant seed over one block:
    its readers read its materialization (:func:`_finalize`)."""
    val = value.meta.get("val")
    return (
        value not in group.old
        and isinstance(val, torch.Tensor)
        and len(_mn_dims(group, val)) == 1
    )


def _prune_derived(group: MppGroup) -> None:
    """Keep a derived value cooperative only while every input of it is
    cooperative or recomputable and every use of it is another kept one or
    an element-loop store; a store keeps its element loop only while its
    value is cooperative.  A dropped value is computed in the Scalar layout,
    so a kept value that read it would read one thread's element at every
    cooperative element."""
    while True:
        coop = group.cur | group.derived | group.early
        stores = [s for s in group.stores if s.args[2] in coop]
        # A partner's derived value may read this group's at its own index
        # (:func:`_classify_partner_uses`), and this group's its partners'.
        keep = set(stores) | group.derived | group.line_reds
        shared: set[Node] = set()
        for partner in group.partners:
            keep |= partner.derived
            shared |= partner.cur | partner.derived
        drop = {
            d
            for d in group.derived
            if any(
                u not in keep
                and u.target is not torch.ops.aten.sym_size.int
                and u not in group.stage_uses.get(d, ())
                for u in d.users
            )
            or not _inputs_kept(d, coop | shared, group)
        }
        if not drop and len(stores) == len(group.stores):
            return
        group.derived -= drop
        group.stores = stores


def _layout_key(
    group: MppGroup, plan: MppPlan, graphs: Graphs
) -> tuple[object, ...] | None:
    """What decides a group's op type and where it runs: the op's blocks,
    each operand's (:func:`_operand_key`) and the loop it runs in.  None for
    a group whose layout another op's is never matched with: a fold or its
    product (which share theirs, :func:`_plan_fold`), a batched op, a K held
    as per-thread parts, or an operand without a key."""
    from ..device_ir import ForLoopGraphInfo

    if (
        group.fold is not None
        or group.product is not None
        or group.batch_block is not None
        or group.k_factor != 1
        or group.links
    ):
        return None
    loop = _enclosing_loop(group.matmul.graph, graphs)
    info = None
    if loop is not None and _tracing_ops.is_for_loop_target(loop.target):
        info = graphs.info(loop.args[0])
        assert isinstance(info, ForLoopGraphInfo)
    keys = []
    for side in (0, 1):
        key = _operand_key(group, side, plan, graphs, info)
        if key is None:
            return None
        keys.append(key)
    owner = group.levels[0].owner if group.levels else group.matmul.graph
    return (group.m_block, group.n_block, group.k_block, *keys, owner)


def _operand_key(
    group: MppGroup,
    side: int,
    plan: MppPlan,
    graphs: Graphs,
    loop: ForLoopGraphInfo | None,
) -> tuple[object, ...] | None:
    """What decides how the group's op takes an operand, whichever way
    codegen takes it: a view's dtype, dims and strides (the descriptor's
    transposes); a computed operand's dtype, widened or narrowed view and K-major
    staging (``_Operand.k_major``: the descriptor reads such a tile
    transposed), and under register runs what decides theirs
    (``RegisterLowering.operand_key``).
    None where a decision the planner makes later could set two operands of
    one key apart: an operand reading a tensor the kernel writes, which
    ``_order_memory`` stages and ``check_register_operands`` keeps from
    registers, or a computed operand that its for loop doesn't recompute
    from a load in the loop every iteration (:func:`_reloaded`), which
    ``_hoist_invariant`` and ``_stage_in_float`` stage apart."""
    operand = (group.lhs, group.rhs)[side]
    node = matmul_operands(group.matmul)[1 + side]
    assert node is not None
    loads: list[Node] = []
    work, seen = [node], {node}
    while work:
        n = graphs.origin(work.pop())
        if n.target is load:
            loads.append(n)
            continue
        for i in n.all_input_nodes:
            if i not in seen:
                seen.add(i)
                work.append(i)
    if any(storage_key(ld) in plan.written for ld in loads):
        return None
    if operand.view is not None:
        view = operand.view
        return (
            operand.dtype,
            view.positions,
            view.strides,
            operand.few_rows,
            view.nibbles,
            operand.narrowed is not None,
        )
    if (
        loop is None
        or not any(graphs.within(ld.graph, loop.graph) for ld in loads)
        or not _reloaded(node, loop, graphs)
    ):
        return None
    widened, narrowed = operand.widened, operand.narrowed
    key: tuple[object, ...] = (
        operand.dtype,
        None
        if widened is None
        else (widened.tensor.dtype, widened.positions, widened.strides),
        None if narrowed is None else (narrowed.positions, narrowed.strides),
        operand.few_rows,
        # The descriptor reads a K-major tile transposed.
        operand.k_major,
    )
    if plan.registers is not None:
        key += plan.registers.operand_key(group, side, graphs)
    return key


def _classify_partner_uses(plan: MppPlan, graphs: Graphs) -> None:
    """Let an element-wise op read the results of several groups of one layout
    key (:func:`_layout_key`): ops of one descriptor, scope and element types
    in one loop, whose destination tensors hold the same element at each
    index, as a fold's and its product's do (:func:`_plan_fold`).  An element
    loop over one of them reads the others at its own index (``elementize``,
    which checks that the ops it emits match).  So the op, and every
    element-wise op that reads it, joins the derived values of the group of
    the smallest gid among the groups such ops read together, and their
    stores its stores: ``silu(gate) * up`` over the gate and up projections
    of one input needs no materialization of either.  Those groups are
    partners, which codegen keeps on one run (``_class_spec``); a group of
    the class that no such op reads keeps its own (:func:`_classify_uses`)."""
    classes: dict[tuple[object, ...], list[MppGroup]] = {}
    for group in plan.groups():
        key = _layout_key(group, plan, graphs)
        if key is not None:
            classes.setdefault(key, []).append(group)
    for members in classes.values():
        if len(members) < 2:
            continue
        first = min(members, key=lambda g: g.gid)
        recomputable = first.recomputable
        # A value a member's op updates in place, such as its seed, reaches
        # the owner's element loop, after every op, only through a snapshot,
        # as do the values recomputed from it.
        olds: set[Node] = set().union(*(g.old for g in members))
        #: Each cooperative value to the groups whose results it is computed
        #: from.
        source: dict[Node, frozenset[int]] = {
            n: frozenset([g.gid])
            for g in members
            for n in g.cur | g.derived
            # The owner's element loop runs after every op's write.
            if n not in g.carry_reads
        }
        stored = {st for g in members for st in g.stores}
        joined: list[Node] = []
        #: Each joined store and the value it stores.
        stores: list[tuple[Node, Node]] = []
        work = list(source)
        while work:
            node = work.pop()
            for user in node.users:
                if user in source or user.target is torch.ops.aten.sym_size.int:
                    continue
                if user.target is store:
                    if len(source[node]) > 1 and _admits_store(
                        user, node, recomputable, stored
                    ):
                        stores.append((user, node))
                        stored.add(user)
                    continue
                if not _pointwise(user) or not all(
                    a in source
                    or (recomputable(a) and olds.isdisjoint(recomputable.nodes(a)))
                    or (a not in olds and _vec_input(first, a))
                    for a in user.all_input_nodes
                ):
                    continue
                gids = frozenset().union(
                    *(source[a] for a in user.all_input_nodes if a in source)
                )
                if len(gids) > 1:
                    joined.append(user)
                    source[user] = gids
                    work.append(user)
        # Each set of groups that ops read together: its ops join its first
        # group.
        for groups in _linked(members, [source[node] for node in joined]):
            if len(groups) < 2:
                continue
            gids = {g.gid for g in groups}
            owner = min(groups, key=lambda g: g.gid)
            for group in groups:
                group.partners = [g for g in groups if g is not group]
            owner.derived |= {n for n in joined if source[n] <= gids}
            owner.stores += [st for st, value in stores if source[value] <= gids]


def _linked(
    groups: list[MppGroup], reads: list[frozenset[int]]
) -> list[list[MppGroup]]:
    """``groups`` in the sets that ``reads`` link, each read the gids of the
    groups one op reads together."""
    link = {g.gid: g.gid for g in groups}

    def root(gid: int) -> int:
        while link[gid] != gid:
            gid = link[gid]
        return gid

    for gids in reads:
        first, *rest = sorted(gids)
        for gid in rest:
            link[root(gid)] = root(first)
    linked: dict[int, list[MppGroup]] = {}
    for group in groups:
        linked.setdefault(root(group.gid), []).append(group)
    return list(linked.values())


def _prune_partners(plan: MppPlan) -> None:
    """Prune every partner group again until none changes: a value one group
    drops can be one another group's derived value reads
    (:func:`_prune_derived`).  Partners whose first group keeps no value
    read from another's result then part, each keeping its own run."""
    groups = [g for g in plan.groups() if g.partners]
    while True:
        before = [(len(g.derived), len(g.stores)) for g in groups]
        for group in groups:
            _prune_derived(group)
        if before == [(len(g.derived), len(g.stores)) for g in groups]:
            break
    for owner in groups:
        if not owner.partners or owner.gid > min(p.gid for p in owner.partners):
            continue
        others = {n for p in owner.partners for n in p.cur | p.derived}
        if not any(a in others for d in owner.derived for a in d.all_input_nodes):
            for group in [owner, *owner.partners]:
                group.partners = []


def _accessed(node: Node) -> torch.Tensor:
    """The fake tensor a load or a write accesses."""
    tensor = node.args[0]
    if isinstance(tensor, (list, tuple)):
        tensor = tensor[0]
    assert isinstance(tensor, Node)
    return tensor.meta["val"]


def storage_key(node: Node) -> StorageWeakRef:
    """The fake storage a load or a write accesses."""
    return StorageWeakRef(_accessed(node).untyped_storage())


def _order_memory(plan: MppPlan, live: list[GraphInfo], graphs: Graphs) -> None:
    """MPP gives each element to a thread of its own choosing, and no barrier
    orders device memory around an op.  So an element-loop store must write
    a tensor nothing else accesses and re-run no load of a tensor the kernel
    writes, and an operand view must not read such a tensor.  A store that
    can't keep that takes the Scalar layout, where the thread that writes an
    element is the one the Scalar program names, and a view is staged by
    the threads that hold it.  Tensors are keyed by fake storage, so views of
    one tensor fall together (as ``free_arange._check_write_once``).

    Accesses in another ``hl.barrier()`` phase don't count against a store:
    the barrier orders device memory between phases, whichever thread wrote
    an element (``ticketed_phases.py``, ``tile_completion.py``)."""

    accesses: dict[StorageWeakRef, list[Node]] = {}
    written = plan.written
    phase_of = _graph_phases(graphs)
    for g in live:
        for n in g.graph.nodes:
            if n.target is load or n.target in WRITES:
                accesses.setdefault(storage_key(n), []).append(n)
    for group in plan.groups():
        _prune_derived(group)
        recomputable = group.recomputable
        derived_loads = [
            n
            for d in group.derived
            for a in d.all_input_nodes
            for n in recomputable.nodes(a)
            if n.target is load
        ]
        if group.partners and group.gid < min(p.gid for p in group.partners):
            # The owner's element loop reruns the partners' derived values
            # its own read (:func:`_classify_partner_uses`), and their loads.
            derived_loads += [
                n
                for partner in group.partners
                for d in partner.derived
                for a in d.all_input_nodes
                for n in partner.recomputable.nodes(a)
                if n.target is load
            ]
        kept: list[Node] = []
        for st in group.stores:
            reloads = derived_loads + [
                n
                for n in recomputable.nodes(st.args[2])
                + recomputable.nodes(st.args[1])
                + recomputable.nodes(st.args[3])
                if n.target is load
            ]
            others = [n for n in accesses[storage_key(st)] if n is not st]
            if any(phase_of(n) & phase_of(st) for n in others) or any(
                storage_key(ld) in written for ld in reloads
            ):
                continue
            if others:
                plan.handed_on.add(st)
            kept.append(st)
        group.stores = kept
        _prune_derived(group)
        # The update's element loop re-runs its recomputable operands on the
        # thread MPP gives each element, and unlike a store it can't take the
        # Scalar layout: the op reads its result.
        for ld in _update_reruns(group):
            if ld.target is load and storage_key(ld) in written:
                raise metal_unsupported(
                    f"an update of an MPP accumulator reads {ld.name}, a load of a "
                    "tensor the kernel writes, which its element loop would re-run "
                    "on another thread than the one that wrote it"
                )
        if group.product is not None:
            # A fold has no op of its own: its product's operands are checked
            # with the product.
            continue
        for matmul, *operands in op_sides(group):
            _, lhs, rhs = matmul_operands(matmul)
            for operand, node in zip(operands, (lhs, rhs), strict=True):
                view = operand.view
                if view is not None and (
                    StorageWeakRef(view.tensor.untyped_storage()) in written
                ):
                    operand.view = None
                if operand.staged:
                    for ld in _operand_loads(node, matmul.graph, graphs):
                        if storage_key(ld) in written:
                            _fence(plan, group, ld)


def _graph_phases(graphs: Graphs) -> Callable[[Node], frozenset[int]]:
    """The ``hl.barrier()`` phase each node runs in: its root graph's,
    found through the control-flow nodes that own the graphs between them;
    every phase for a node whose root can't be found."""
    from ..device_ir import RootGraphInfo

    device_ir = HostFunction.current().device_ir
    everywhere = frozenset(range(max(len(device_ir.phases), 1)))
    if len(device_ir.phases) < 2:
        return lambda node: everywhere

    def phases(graph: Graph) -> frozenset[int]:
        for _ in range(len(graphs.infos) + 1):
            gid = graphs.graph_id.get(graph)
            if gid is None:
                return everywhere
            info = graphs.infos[gid]
            if isinstance(info, RootGraphInfo):
                return frozenset({info.phase_index})
            owner = graphs.owners.get(gid)
            loop = graphs.whiles.get(gid)
            if owner is not None:
                graph = owner[0].graph
            elif loop is not None:
                graph = loop.graph
            else:
                return everywhere
        return everywhere

    return lambda node: phases(node.graph)


def _operand_loads(node: Node, body: Graph, graphs: Graphs) -> list[Node]:
    """Every load in the K loop's ``body``, at any depth, that a staged operand
    reads: the loads it is computed from, those inside control flow it is
    computed from, and the loads their indices and masks are computed from.  A
    load outside the body runs in the Scalar layout before the loop, as it
    does without MPP, and the threads that stage the operand read its value
    from their own registers."""
    out: list[Node] = []
    work = [node]
    while work:
        for p in _producers(work.pop(), graphs):
            for ld in [p] if p.target is load else _nested_loads(p, graphs):
                if ld not in out and graphs.within(ld.graph, body):
                    out.append(ld)
                    work += [a for a in ld.all_input_nodes if a is not ld.args[0]]
    return out


def _fence(plan: MppPlan, group: MppGroup, ld: Node) -> None:
    """Order ``ld``, a staged operand's load of a tensor the kernel writes,
    after this threadgroup's earlier device writes.  The Scalar threads that
    stage the operand are not the ones that wrote its elements, and Metal
    orders device memory between threads only at a barrier, which every
    thread reaches in the op's own graph (:func:`check_uniform`)."""
    if ld.graph is not group.matmul.graph:
        raise metal_unsupported(
            f"a staged MPP operand computed from {ld.name}, a load of a tensor the "
            "kernel writes, inside control flow in its K loop's body"
        )
    plan.fenced.add(ld)


def _finalize(group: MppGroup, plan: MppPlan, graphs: Graphs) -> None:
    """Route every remaining use of a cooperative value through a
    materialization, and check that the code each layout runs meets dims by
    block (``positional_rebind``)."""
    # After ``_order_memory``, so an operand it demotes to staged is checked.
    # A fragment group's operands never reach threadgroup memory: each lane
    # computes its own elements at the op, or, hoisted (the config's
    # ``metal_fragment_hoist``), builds them into fragments before the loop.
    if group.product is None and (plan.fragment is None or plan.fragment.hoist):
        _hoist_invariant(group, plan, graphs)
    if plan.fragment is None and group.product is None:
        _stage_in_float(group, plan, graphs)
    _check_links(group)
    coop = group.cur | group.derived
    # The update's nodes read the carry where the update's element loop
    # runs them, before the op; a fold's element loop computes the folded
    # nodes from this group's result.
    keep = coop | set(group.stores) | set(group.update) | group.line_reds
    if group.fold is not None:
        keep |= set(group.fold.update)
    # A seed this group's result carries into a later K loop reads its
    # elements in registers (:func:`_carry_seeds`).
    keep |= {seed for seed, source in plan.carried.items() if source is group}
    # A partner's element loop reads this group's result at its own index
    # (:func:`_classify_partner_uses`), after the op: a value the op updates
    # in place, such as its seed, reaches it through a snapshot.
    joined: set[Node] = set().union(*(p.derived for p in group.partners))
    recomputable = group.recomputable
    readers: list[tuple[Node, Node]] = []
    for node in sorted(group.old | group.cur, key=lambda n: n.name):
        for user in list(node.users):
            if (
                (node, user) in group.plumbing
                or user in keep
                or (node in group.cur and user in joined)
                or user in group.stage_uses.get(node, ())
                or user.target is torch.ops.aten.sym_size.int
                or (user.op == "output" and not _live_exit(node, user, graphs))
            ):
                continue
            readers.append((node, user))
    for node, user in readers:
        mat = group.mats.get(node)
        if mat is None:
            mat = group.mats[node] = _insert(_mpp_mat, node)
            plan.by_mat[mat] = group
        user.replace_input_with(node, mat)
    rerun = sorted(coop, key=lambda n: n.name) + list(group.stores) + group.update
    for n in [*group.derived, *group.stores]:
        for a in n.all_input_nodes:
            if a not in coop:
                rerun += recomputable.nodes(a)
    rerun += _update_reruns(group)
    check_uniform(group.matmul, graphs, "a cooperative MPP op")
    positional_rebind.check_positional_merges(rerun, _REBIND)
    positional_rebind.check_positional_merges(
        _forward_slice(list(group.mats.values()), graphs), _MAT_REBIND
    )


#: The 16-bit float dtypes a ``matmul2d`` destination may take when both
#: inputs have it (MPPTensorOpsMatMul2d.h: ``half x half -> half``, ``bfloat
#: x bfloat -> bfloat``); any op's destination may take its accumulator's.
_TILE_STORE_DTYPES = (torch.float16, torch.bfloat16)


def _plan_tile_stores(group: MppGroup, plan: MppPlan, graphs: Graphs) -> None:
    """Record each of ``group``'s stores that writes exactly its tile
    (:func:`_tile_store_view`) in ``plan.tile_stores``, but for those a later
    phase reads (``plan.handed_on``)."""
    for st in group.stores:
        if st in plan.handed_on:
            continue
        view = _tile_store_view(group, st, graphs)
        if view is not None:
            plan.tile_stores[st] = view


def _tile_store_view(group: MppGroup, st: Node, graphs: Graphs) -> View | None:
    """The view of the tile ``st`` writes, when it writes exactly the
    group's M x N tile: its two non-scalar subscript entries are the M and
    N tiles' own indices, in that order, over dims with compile-time
    strides, N's 1; every other entry is a uniform integer; it has no mask
    of its own; its tensor's dtype is one the op's destination can take
    (:data:`_TILE_STORE_DTYPES`); and every thread reaches it.  A store
    under any other condition keeps its element-wise form, as does one
    whose loop ends turn out at codegen not to be the tensor's sizes
    (:func:`tile_store_keyword`)."""
    host, subscript, value, extra_mask = st.args[:4]
    if extra_mask is not None or group.batch_block is not None:
        return None
    assert isinstance(host, Node) and isinstance(value, Node)
    tensor = host.meta["val"]
    val = value.meta["val"]
    assert isinstance(tensor, torch.Tensor) and isinstance(val, torch.Tensor)
    # The op's input types: a bfloat operand staged in float is a float one
    # (``_acc_expr``).
    lhs, rhs = (
        torch.float32 if o.float_tile else o.dtype for o in (group.lhs, group.rhs)
    )
    if not (
        tensor.dtype == group.acc_dtype
        or (tensor.dtype == lhs == rhs and tensor.dtype in _TILE_STORE_DTYPES)
    ):
        return None
    index = _seq(subscript)
    if len(index) != tensor.ndim or val.ndim != 2:
        return None
    positions: list[int] = []
    outer: list[tuple[int, Node | int]] = []
    for i, x in enumerate(index):
        if _scalar_index(x, graphs):
            assert isinstance(x, (Node, int))
            outer.append((i, x))
        else:
            positions.append(i)
    if len(positions) != 2:
        return None
    dims: list[Dim] = []
    for j, p in enumerate(positions):
        try:
            dim = _view_dim(index[p], val.size(j), graphs)
        except _NotAView:
            return None
        if dim.iota is not None or dim.base is not None or dim.full or dim.factor != 1:
            return None
        dims.append(dim)
    if (dims[0].block_id, dims[1].block_id) != (group.m_block, group.n_block):
        return None
    env = CompileEnvironment.current()
    strides = [env.known_stride(tensor, p) for p in positions]
    # A destination's handle lists N first, with no transpose flag: N is the
    # unit-stride dim.
    if None in strides or strides[1] != 1:
        return None
    try:
        check_uniform(st, graphs, "a cooperative store")
    except exc.BackendUnsupported:
        return None
    return View(
        tensor,
        (dims[0], dims[1]),
        (positions[0], positions[1]),
        (cast("int", strides[0]), cast("int", strides[1])),
        tuple(outer),
    )


def _stage_epilogue_vecs(group: MppGroup, plan: MppPlan, graphs: Graphs) -> None:
    """Stage each input of a kept derived value that no element can
    recompute (:func:`_vec_input`) into a ``_mpp_vec`` tile, right after the
    input's definition, so ahead of every derived reader."""
    staged: dict[Node, Node] = {}
    for d in sorted(group.derived, key=lambda n: n.name):
        for a in list(d.all_input_nodes):
            if a in group.lines or group.recomputable(a) or not _vec_input(group, a):
                continue
            vec = staged.get(a)
            if vec is None:
                vec = staged[a] = _stage_vec(a, None, graphs)
                plan.by_vec[vec] = group
            d.replace_input_with(a, vec)


def _update_reruns(group: MppGroup) -> list[Node]:
    """The nodes the update's element loop re-runs for its recomputable
    operands; the carry, the update's own nodes and a staged vector are not
    recomputable, so they contribute none."""
    return [
        n
        for u in group.update
        for a in u.all_input_nodes
        for n in group.recomputable.nodes(a)
    ]


def is_tile_product(group: MppGroup) -> bool:
    """Whether ``group`` is a per-K-tile product: an op over one K tile of
    its loop, from zeros, as :func:`_tile_product_k` plans it (a whole-K op
    has a ``:`` K, an accumulator's op levels)."""
    return not group.levels and not group.grid_product and _full_k(group.matmul) is None


def check_uniform(
    node: Node,
    graphs: Graphs,
    what: str,
    threaded: Callable[[int], bool] | None = None,
) -> None:
    """Every thread of the threadgroup reaches ``node``, ``what``: no
    enclosing if or while tests a per-element predicate.  A cooperative op,
    the barriers of a staged tile or a materialization, and a reduction's
    threadgroup collective need all of them.  Checking an op covers its
    group's seed and materializations, which sit in the graphs of its
    levels, each the op's graph or one enclosing it.  Given ``threaded``,
    whether a block's tile spreads over threads, a predicate over blocks
    that don't (a block walked in lanes) is the same on every thread, so
    every thread takes the same branch."""

    def varies(val: object) -> bool:
        if not isinstance(val, torch.Tensor) or val.ndim == 0:
            return False
        if threaded is None:
            return True
        return any(
            (block := block_id_of(size)) is None or threaded(block)
            for size in val.size()
            if not (isinstance(size, int) and size == 1)
        )

    while True:
        gid = graphs.graph_id[node.graph]
        if gid in graphs.owners:
            node = graphs.owners[gid][0]
            test = node.args[0] if node.target is _tracing_ops._if else None
            per_element = (
                node.target is _tracing_ops._if
                and graphs.if_branch(node.args[1])[0].predicate_is_tensor
                and (
                    threaded is None
                    or not isinstance(test, Node)
                    or varies(test.meta.get("val"))
                )
            )
        elif gid in graphs.whiles:
            node = graphs.whiles[gid]
            (output,) = graphs.info(node.args[0]).graph.find_nodes(op="output")
            (test,) = _seq(output.args[0])
            per_element = isinstance(test, Node) and varies(test.meta.get("val"))
        else:
            return
        if per_element:
            raise metal_unsupported(
                f"{what} under an if or a while on a per-element predicate; "
                "every thread of the threadgroup must reach it"
            )


def _live_exit(node: Node, output: Node, graphs: Graphs) -> bool:
    """Whether a getitem of the graph's owner reads one of ``output``'s slots
    that hold ``node``.  A branch graph also outputs the variables local to
    it, which the ``_if`` does not give back, so their slots are dead."""
    owner = graphs.owner(output)
    if owner is None:
        return True
    slots = {i for i, v in enumerate(_seq(output.args[0])) if v is node}
    if owner.target is _tracing_ops._if:
        info, _ = graphs.if_branch(owner.args[1])
        gid = graphs.graph_id[output.graph]
        live = {(gid, slot) for slot in slots}
        return any(
            u.target is operator.getitem
            and info.result_source(owner, cast("int", u.args[1])) in live
            for u in owner.users
        )
    return any(u.target is operator.getitem and u.args[1] in slots for u in owner.users)


def _forward_slice(starts: list[Node], graphs: Graphs) -> list[Node]:
    """Every node that reads one of ``starts``, directly or through other
    nodes, control-flow arguments and outputs included."""
    out: list[Node] = []
    seen = set(starts)
    work = list(starts)
    while work:
        node = work.pop()
        for user in node.users:
            targets = [user]
            if (
                _tracing_ops.is_for_loop_target(user.target)
                or user.target is _tracing_ops._if
            ):
                for gid, args in (
                    [(user.args[0], user.args[3])]
                    if user.target is not _tracing_ops._if
                    else [(user.args[1], user.args[3]), (user.args[2], user.args[4])]
                ):
                    placeholders = list(
                        graphs.info(gid).graph.find_nodes(op="placeholder")
                    )
                    for i, a in enumerate(_seq(args)):
                        if a is node and i < len(placeholders):
                            targets.append(placeholders[i])
            elif user.op == "output":
                owner = graphs.owner(user)
                if owner is not None:
                    targets += [u for u in owner.users if u.target is operator.getitem]
            for t in targets:
                if t not in seen:
                    seen.add(t)
                    out.append(t)
                    work.append(t)
    return out


def check_mpp_launch(plan: MppPlan, block_dims: Sequence[int]) -> None:
    """Every thread joins each MPP op, whose scope is the launch's SIMD
    groups.  A fragment group's tile takes one SIMD group's 32 threads,
    ``block_dims``, which each of the ``split`` SIMD groups of the launch
    runs; so does a register run's when SIMD groups split its K loop
    (``mpp_registers.register_split``)."""
    if not plan.by_matmul:
        return
    threads = math.prod(block_dims)
    if plan.fragment is not None:
        if threads != 32:
            raise metal_unsupported(
                f"a fragment matmul (metal_matmul='fragment') whose tile takes "
                f"{threads} threads; it runs on a 32-thread SIMD group (change "
                "num_threads or the block sizes)"
            )
        if plan.split > 32:
            raise metal_unsupported(
                f"a fragment K loop split over {plan.split} SIMD groups (num_warps); "
                "a threadgroup holds at most 32"
            )
        return
    if threads > 1024 or threads % 32:
        raise metal_unsupported(
            f"a cooperative MPP matmul in a threadgroup of {threads} threads; it "
            "needs whole 32-thread SIMD groups and at most 1024 threads (change "
            "num_threads or the block sizes)"
        )
    # Codegen builds operands in registers only for the launch it sees
    # (``mpp_registers.register_run_spec``), whose SIMD groups a split
    # stacks (``register_split`` checked both).
    assert all(t == threads for t in plan.register_groups.values()), (
        threads,
        plan.register_groups,
    )
    assert plan.split == 1 or (threads == 32 and plan.split * 32 <= 1024), (
        threads,
        plan.split,
    )
    for m, n in plan.wide.values():
        if threads // 32 < WIDE_MIN_SIMDGROUPS:
            raise metal_unsupported(
                f"an MPP matmul tile {m}x{n} on {threads // 32} SIMD groups; over "
                f"{MAX_OP_TILE[0]} rows or columns it needs {WIDE_MIN_SIMDGROUPS} "
                "(raise num_warps)"
            )


def current_plan() -> MppPlan:
    from .backend import MetalBackend

    backend = CompileEnvironment.current().backend
    assert isinstance(backend, MetalBackend) and backend.mpp_plan is not None
    return backend.mpp_plan


def _k_major(node: Node, graphs: Graphs, operand: _Operand) -> _Operand:
    """*operand*, the rhs ``[K, N]`` of a matmul, marked K-major when it is
    staged at the op and is a ``torch.stack`` merged by a view into its K
    (dim 0) from a ``:`` slice (:func:`_stacked_from_slice`), as a key
    tile's words are unpacked over the head dim
    (``factored_dims.merged_stack``).  Each thread holds a run of adjacent K
    elements of one column, and the threads that hold a ``:`` slice hold
    consecutive positions of it: a K-major tile puts their runs one after
    another, where a row-major one would put each run's elements a row
    apart, on one threadgroup memory bank.  A tile staged before its loop
    (``_mpp_hoist``) takes the same writes (:func:`_stage_tile`) and handle
    (:func:`_staged_args`)."""
    if operand.view is not None:
        return operand
    view = graphs.origin(node)
    if view.target not in (torch.ops.aten.view.default, torch.ops.aten.reshape.default):
        return operand
    stack = graphs.origin(_node(view.args[0]))
    if stack.target is not torch.ops.aten.stack.default:
        return operand
    dim = stack.args[1] if len(stack.args) > 1 else stack.kwargs.get("dim", 0)
    ndim = stack.meta["val"].ndim
    if (
        ndim == 3
        and isinstance(dim, int)
        and dim % ndim == 1
        and _stacked_from_slice(stack)
    ):
        operand.k_major = True
    return operand


def _stacked_from_slice(stack: Node) -> bool:
    """Whether a stacked rhs ``[K / c, c, N]`` takes its K positions from a
    ``:`` slice (a persistent reduction dim), whose positions are strided
    over its threads (``_BlockLayout``), so the threads that stage the parts
    hold consecutive runs of K.  A K loop's tile is laid out by its tile
    strategy, whose threads may walk N instead, so a K-major tile would put
    consecutive threads a column apart: its stacks keep the row-major tile."""
    env = CompileEnvironment.current()
    block = env.resolve_block_id(stack.meta["val"].shape[0])
    return block is not None and env.block_sizes[block].reduction


def _k_major_tile(group: MppGroup, k_pos: int) -> bool:
    """Whether the staged tile whose K is at ``k_pos`` is stored transposed
    (``[cols][rows]``) and read with a transposed descriptor."""
    operand = group.lhs if k_pos == 1 else group.rhs
    return operand.k_major


def _transposed(operand: _Operand) -> bool:
    """Whether MPP reads an operand transposed: a view whose rows aren't
    contiguous, or a staged tile marked ``k_major``; any other staged tile is
    written row-major."""
    if operand.view is None:
        return operand.k_major
    return transposed_view(operand.view)


def transposed_view(view: View) -> bool:
    """Whether a 2-D view's rows aren't contiguous: MPP reads it transposed."""
    return view.strides[1] != 1


def view_span(view: View, tile: Sequence[int]) -> int:
    """The elements a view's handle over ``tile`` spans from its origin;
    MPP tensor handles index in int32."""
    return 1 + sum((b - 1) * s for b, s in zip(tile, view.strides, strict=True))


def staged_seed(group: MppGroup) -> bool:
    """Whether the group's accumulator starts from a tile its threads stage
    (``_mpp_coop``), not from a constant fill."""
    return group.seed is not None and group.seed.target is _mpp_coop


def group_sides(group: MppGroup) -> tuple[tuple[_Operand, tuple[int, int], int], ...]:
    """The lhs and rhs, each with its blocks and the position of K in them."""
    return (
        (group.lhs, (group.m_block, group.k_block), 1),
        (group.rhs, (group.k_block, group.n_block), 0),
    )


def static_tile(cg: GenerateAST, blocks: Sequence[int]) -> list[int]:
    sizes = [cg.device_function.resolved_block_size(b) for b in blocks]
    out = [b for b in sizes if isinstance(b, int)]
    if len(out) != len(sizes):
        raise metal_unsupported(
            "an MPP matmul tile with a block size unknown at codegen time"
        )
    return out


def _expr(node: Node | int) -> str:
    if isinstance(node, int):
        return repr(node)
    code = node.meta["codegen"]
    return code.id if isinstance(code, ast.Name) else f"({ast.unparse(code)})"


@_decorators.codegen(full, "metal")
def _(state: CodegenState) -> ast.AST:
    node = state.fx_node
    assert node is not None
    group = current_plan().by_seed.get(node)
    if group is None:
        return full._codegen["common"](state)  # pyrefly: ignore[missing-attribute]
    fill = node.args[1]
    assert isinstance(fill, (int, float))
    return _acc_expr(state.codegen, group, repr(float(fill)), None)


@_decorators.codegen(_mpp_coop, "metal")
def _(state: CodegenState) -> ast.AST:
    node = state.fx_node
    assert node is not None
    plan = current_plan()
    group = plan.by_seed[node]
    cg = state.codegen
    if (source_group := plan.carried.get(node)) is not None:
        source = state.ast_arg(0)
        assert isinstance(source, ast.Name)
        expr = _acc_expr(cg, group, "0.0", None, carry=source.id)
        if plan.fragment is None:
            src_op = plan.dest_ops.get(source_group.gid)
            dst_op = plan.dest_ops.get(group.gid)
            if src_op is None or dst_op is None or src_op != dst_op:
                raise MppCarryUnavailable(
                    "a carried MPP accumulator whose source and destination ops "
                    "have different final cooperative tensor layouts"
                )
        return expr
    blocks = (group.m_block, group.n_block)
    rows, cols = static_tile(cg, blocks)
    dtype = group.acc_dtype
    buf = alloc_threadgroup_buffer(
        CompileEnvironment.current().backend.dtype_str(dtype),
        rows * cols,
        prefix="_mpp_seed",
    )
    _stage_writes(cg, buf, [state.ast_arg(0)], dtype, blocks, cols)
    return _acc_expr(cg, group, None, buf)


@_decorators.codegen(_mpp_mat, "metal")
def _(state: CodegenState) -> ast.AST:
    """Write the cooperative tensor to a threadgroup tile (all threads), and
    read this thread's element of it in the Scalar layout."""
    node = state.fx_node
    assert node is not None
    group = current_plan().by_mat[node]
    cg = state.codegen
    blocks = (group.m_block, group.n_block)
    rows, cols = static_tile(cg, blocks)
    dtype = group.value_dtype
    buf = alloc_threadgroup_buffer(
        CompileEnvironment.current().backend.dtype_str(dtype),
        rows * cols,
        prefix=MAT_TILE,
    )
    coop = state.ast_arg(0)
    assert isinstance(coop, ast.Name)
    cg.add_statement(statement_from_string(f"{MAT}({coop.id}, {buf}, {cols})"))
    zero = "0.0" if dtype.is_floating_point else "0"
    return cg.lift(_tile_read(cg, buf, blocks, zero), prefix="_mpp_v")


@_decorators.codegen(_mpp_upd, "metal")
def _(state: CodegenState) -> ast.AST:
    """``_helion_mpp_update(carry, value)``: :func:`elementize` runs ``value``'s
    statements per element of the carry and writes each result back."""
    carry, value = state.ast_arg(0), state.ast_arg(1)
    assert isinstance(carry, ast.Name) and isinstance(value, ast.Name)
    return state.codegen.lift(
        expr_from_string(f"{UPDATE}({carry.id}, {value.id})"), prefix="_mpp_u"
    )


@_decorators.codegen(_mpp_hoist, "metal")
def _(state: CodegenState) -> ast.AST:
    """Stage a hoisted operand into its tile, before its loop; a fragment
    group's builds it into fragments there
    (``FragmentLowering.codegen_hoist``)."""
    node = state.fx_node
    assert node is not None
    plan = current_plan()
    group, side = plan.by_hoist[node]
    if plan.fragment is not None:
        return plan.fragment.codegen_hoist(state, group, side)
    operand, blocks, k_pos = group_sides(group)[side]
    tile = static_tile(state.codegen, blocks)
    tile[k_pos] *= group.k_factor
    operand.tile = _stage_tile(
        state.codegen, group, operand.dtype, state.ast_arg(0), blocks, tile, k_pos
    )
    return expr_from_string("0")


@_decorators.codegen(_mpp_round, "metal")
def _(state: CodegenState) -> ast.AST:
    return state.codegen.lift(
        expr_from_string(f"{ROUND}({{value}})", value=state.ast_arg(0)),
        prefix="_rne",
    )


@_decorators.codegen(_mpp_vec, "metal")
def _(state: CodegenState) -> ast.AST:
    """Stage a Scalar value over some of the group's blocks into a
    threadgroup tile, and read it back at this thread's own position:
    re-run in an element loop, the read gives the element's value."""
    node = state.fx_node
    assert node is not None
    group = current_plan().by_vec[node]
    cg = state.codegen
    backend = CompileEnvironment.current().backend
    val = node.meta["val"]
    assert isinstance(val, torch.Tensor)
    present = {block_id_of(s) for s in val.size() if s != 1}
    blocks = [b for b in (group.m_block, group.n_block) if b in present]
    sizes = static_tile(cg, blocks)
    # A float value is staged as float32, exact for 16-bit floats, so no
    # bfloat store reaches threadgroup memory (Metal miscompiles some inside
    # a loop); any other value in its own type.
    tile_dtype = torch.float32 if val.dtype.is_floating_point else val.dtype
    buf = alloc_threadgroup_buffer(
        backend.dtype_str(tile_dtype), math.prod(sizes), prefix=VEC_TILE
    )
    _stage_writes(cg, buf, [state.ast_arg(0)], tile_dtype, blocks, sizes[-1])
    zero = "0.0" if tile_dtype.is_floating_point else "0"
    read = _tile_read(cg, buf, blocks, zero)
    if val.dtype != tile_dtype:
        read = backend.cast_ast(read, val.dtype)
    return cg.lift(read, prefix="_mpp_w")


def _acc_expr(
    cg: GenerateAST,
    group: MppGroup,
    fill: str | None,
    seed: str | None,
    carry: str | None = None,
    fresh: bool = False,
) -> ast.AST:
    """``_helion_mpp_acc(...)``: the group's op and cooperative accumulator, filled
    with the constant ``fill`` or from the staged tile ``seed``; a fragment
    group's carries its fragment grid as ``fragment=(rows, cols,
    transposed)`` (``FragmentLowering.acc_keywords``), and one that starts
    from another fragment group's result names that group's cooperative
    value as ``carry`` (:func:`_carry_seeds`).  An op over the launch's SIMD
    groups whose run writes its result (:func:`_op_mode`) says so
    (``multiply=True``), on its product's accumulator and on its fold's
    alike, and the ``fresh`` accumulator, a matmul's own result
    (:func:`_codegen_matmul`), takes no fill (``fresh=True``)."""
    lowering = current_plan().fragment
    registers = current_plan().registers
    spec = None if registers is None else _class_spec(cg, group, registers)
    current_plan().register_specs[group.gid] = spec
    tile = static_tile(cg, (group.m_block, group.n_block, group.k_block))
    tile[2] *= group.k_factor
    limits = (WIDE_TILE, WIDE_TILE, MAX_OP_TILE[2])
    if (
        lowering is None
        and spec is None
        and any(b > limit for b, limit in zip(tile, limits, strict=True))
    ):
        raise metal_unsupported(
            f"an MPP matmul tile {tile[0]}x{tile[1]}x{tile[2]}: one op covers M, "
            f"N <= {WIDE_TILE} and K <= {MAX_OP_TILE[2]}"
        )
    m, n, k = tile
    block_m, block_n = m, n
    for staged, size in ((group.lhs.staged, m), (group.rhs.staged, n)):
        # A fragment group stages nothing: a block of 1 grows to 8 and the
        # element loops skip the rows and columns past it.
        if size == 1 and staged and lowering is None:
            raise metal_unsupported("a staged MPP operand over a size-1 M or N")
    m, n = op_dims(group, m, n, cg)
    keywords = ""
    if lowering is not None:
        keywords = lowering.acc_keywords(cg, group, m, n, k)
    elif spec is not None:
        # The op on cooperative inputs (``mpp_registers``): its own M, N and K.
        assert registers is not None
        keywords = registers.acc_keywords(spec)
        m, n, k = spec.atom.m, spec.atom.n, spec.atom.k
        current_plan().register_groups[group.gid] = launch_thread_count(cg)
    elif steps_nibbles(group):
        # Each SIMD group's op over its rows of the tile, stepping K
        # (:func:`steps_nibbles`): a register run's grid of ops, whose left
        # input is cooperative and whose right is the staged tile.
        if group.lhs.view is None or group.lhs.staged:
            raise metal_unsupported(
                "metal_mpp_stage_nibbles=3 gathers the activation's codes from "
                "memory: it needs the activation as a device view, which this "
                "matmul computes"
            )
        groups = launch_thread_count(cg) // SIMD_WIDTH
        m_size = CompileEnvironment.current().block_sizes[group.m_block].size
        single_m_tile = isinstance(m_size, int) and m_size <= block_m
        grid = step_grid(m, n, groups, single_m_tile=single_m_tile)
        if grid is None or k % STEP_HALF:
            raise metal_unsupported(
                f"metal_mpp_stage_nibbles=3 over a {m}x{n}x{k} tile on {groups} "
                f"SIMD groups: it takes {STEP_ROWS} rows per SIMD group, "
                f"{STEP_COLUMNS} columns and whole {STEP_HALF}-code halves of K"
            )
        sg_m, sg_n, atom_n = grid
        atom = (
            STEP_ROWS,
            atom_n,
            STEP_K,
            "int8_t",
            "int8_t",
            "int",
            False,
            True,
            False,
            True,
        )
        keywords = f", registers={atom!r}, grid=({sg_m}, {sg_n})"
        m, n, k = STEP_ROWS, atom_n, STEP_K
        current_plan().register_groups[group.gid] = launch_thread_count(cg)
    else:
        if m > MAX_OP_TILE[0] or n > MAX_OP_TILE[1]:
            current_plan().wide[group.gid] = (m, n)
        # MPP's static_asserts for a SIMD-group scope (MPPTensorOpsMatMul2dImpl.h).
        if m % 8 or n % 8 or (m % 16 and n % 16) or k % 16:
            raise metal_unsupported(
                f"an MPP matmul tile {m}x{n}x{k}: matmul2d needs M and N multiples "
                "of 8, one of them of 16, and K a multiple of 16"
            )
        mode = _op_mode(group)
        if mode == "multiply":
            keywords += ", multiply=True"
            if fresh:
                keywords += ", fresh=True"
    binds = virtual_thread(cg, ((group.m_block, "_e_m"), (group.n_block, "_e_n")))
    dtype_str = CompileEnvironment.current().backend.dtype_str
    # MSL's char is not int8_t (signed char), the only 8-bit integer type
    # matmul2d takes; the walker casts each char pointer to it.
    # A 4-bit view staged as int8 codes (:func:`stages_nibbles`) is an int8
    # threadgroup tile to the op; staged as its bytes, a 4-bit one.
    expand = [stages_nibbles(group, o) for o in (group.lhs, group.rhs)]
    int8_tile = current_plan().stage_nibbles in (1, 3)
    if any(expand) and int8_tile and not fresh and group.product is None:
        _check_int8_chain(group)
    lhs_dtype, rhs_dtype = (
        "int8_t"
        if e and int8_tile
        else o.view.nibbles
        if o.view is not None and o.view.nibbles is not None
        else "int8_t"
        if o.dtype == torch.int8
        else dtype_str(torch.float32 if o.float_tile else o.dtype)
        for o, e in zip((group.lhs, group.rhs), expand, strict=True)
    )
    dtypes = (lhs_dtype, rhs_dtype, dtype_str(group.acc_dtype))
    if (
        dtypes == ("int8_t", "int8_t", "int")
        and group.seed is not None
        and group.product is None
        and not any(expand)  # _check_int8_chain has proved these
        and ((bound := _int8_sum_bound(group, 128)) is None or bound > _INT8_EXACT)
    ):
        keywords += ", split_int=True"
    staged = [
        int(o.staged or e) for o, e in zip((group.lhs, group.rhs), expand, strict=True)
    ]
    # Imported here: coop_layout builds on affine_fold, which imports this
    # module.
    from .coop_layout import DestinationOp

    current_plan().dest_ops[group.gid] = (
        None
        if lowering is not None or spec is not None or steps_nibbles(group)
        else DestinationOp.of_acc(
            (m, n, k),
            dtypes,
            (_transposed(group.lhs), _transposed(group.rhs)),
            (bool(staged[0]), bool(staged[1])),
            _op_mode(group),
        )
    )
    if group.product is not None:
        # A fold's tensor: the walker reads its product's at the same index.
        keywords += ", fold=True"
    if group.bits_of is not None:
        # The tensor holds float32 values as their bits (:func:`_plan_fold`).
        keywords += f", bits={dtype_str(group.bits_of)!r}"
    if carry is not None:
        keywords += f", carry={carry!r}"
    # Rows past M's loop end that nothing reads (:func:`rows_unobserved`), in
    # the stepped form (:func:`steps_nibbles`): its element loops read a
    # row-masked load at the loop's last row there
    # (``operand_elements.clamp_past_end``), and the walker's gather leaves
    # them unmasked where its view's rows are the tile's.  At 508 rows on the
    # M5 Max the stepped GEMM ran 1.01-1.05x as fast; the view form's ran
    # 0.99-1.05x, so it keeps its masks.  ``rows=(mask, index, offset, end)``
    # holds M's names as strings: a cooperative statement reads no lane's.
    if steps_nibbles(group) and rows_unobserved(group):
        # Imported here: operand_elements imports this module.
        from .operand_elements import static_int
        from .operand_elements import static_loop
        from .operand_elements import tile_mask

        past = tile_mask(cg, group.m_block)
        loop = static_loop(cg, group.m_block)
        end = None if loop is None else static_int(loop[0].end_expr)
        if past is not None and loop is not None and end is not None and end > loop[1]:
            keywords += f", rows={(*past, end)!r}"
    return expr_from_string(
        f"{ACC}({group.gid}, {m}, {n}, {k}, {dtypes!r}, "
        f"{int(_transposed(group.lhs))}, {int(_transposed(group.rhs))}, "
        f"{fill}, [{', '.join(binds)}], {staged[0]}, {staged[1]}, "
        f"{block_m}, {block_n}, {seed!r}{keywords})"
    )


def _check_int8_chain(group: MppGroup) -> None:
    """Refuse staging a 4-bit view's codes as int8 (``metal_mpp_stage_nibbles``
    1 or 3) for an accumulator the op carries across the K loop whose sum
    :func:`_int8_sum_exact` can't keep below 2**24: the int8 x int8 op that
    results rounds there before the M5, which the view's int8 x int4b op
    isn't known to.  A fold's products (``group.product``) are the op's per
    K tile, which its element loops add."""
    if not _int8_sum_exact(group):
        raise metal_unsupported(
            "metal_mpp_stage_nibbles 1 or 3 over an int8 accumulator the op "
            "carries across the K loop, whose sum could pass 2**24, which an "
            "int8 op rounds before the M5"
        )


def _op_mode(group: MppGroup) -> str:
    """The ``matmul2d_descriptor::mode`` of the group's op over the launch's
    SIMD groups: ``multiply`` when its one run writes a fresh result, a
    matmul with no acc (whose seed is None), so no fill of zeros is needed
    for it to add to (4-5% of an int8 x int4b GEMM whose per-K-tile product
    filled 32 slots a thread each K tile, M5 Max); else
    ``multiply_accumulate``.  A per-K-tile product and its fold are one op
    (:func:`_plan_fold`), whose fold declares the op it never runs in the
    product's mode, so the two tensors share one type and one layout.  A
    group with partners (:func:`_classify_partner_uses`), whose element loops
    read each other's tensors at one slot and so take one op type, keeps
    ``multiply_accumulate``; a fold and its product have none (their
    ``_layout_key`` is None)."""
    product = group.product or group
    if product.seed is None and not product.partners:
        return "multiply"
    return "multiply_accumulate"


def _class_spec(
    cg: GenerateAST, group: MppGroup, registers: RegisterLowering
) -> RegisterRun | None:
    """The group's register run (``mpp_registers``), or None for the staged
    op, decided with its layout class's (:func:`_classify_partner_uses`):
    their element loops read each other's tensors at one index, so their
    ops take one destination layout, which the op and the SIMD groups over
    the tile give (``RegisterLowering.acc_keywords``).  The class's key
    (:func:`_layout_key`) gives its members one op on one SIMD group but for
    the affine split, which reads an operand's form, and a launch of several
    SIMD groups takes grid runs for all of them or none
    (``mpp_registers._grid_run``).  Where their own runs differ, every member
    takes the run without the affine split; the staged op where even those
    differ is a safeguard, on a launch of several SIMD groups, which never
    splits the K loop."""
    spec = registers.spec(cg, group)
    if not group.partners:
        return spec

    def layouts(specs: list[RegisterRun | None]) -> int:
        return len({None if s is None else registers.acc_keywords(s) for s in specs})

    if layouts([spec, *(registers.spec(cg, p) for p in group.partners)]) == 1:
        return spec
    plain = [registers.spec(cg, g, affine=False) for g in (group, *group.partners)]
    if layouts(plain) == 1:
        return plain[0]
    assert current_plan().split == 1, group.gid
    return None


def op_dims(
    group: MppGroup,
    block_m: int,
    block_n: int,
    cg: GenerateAST | None = None,
    edge: int | None = None,
) -> tuple[int, int]:
    """The op's M and N: each block, cut to its loop's static extent rounded
    up to 8 when one tile covers the loop; to ``edge`` when given, else to
    the 16x16 fragment atom's 16 for a fragment plan that takes it
    (``fragment_mma.plan_atom``, decided here first, at ``cg``).

    MPP computes every row and column of its descriptor, so a block past its
    loop's extent (M = 4 under an 8- or 16-row block) multiplies
    padding.  A row of the product depends only on its own lhs row, so the
    rows the op keeps are unchanged, and the cooperative tensor has no
    element past the op's dims for a store to reach.  A group with a
    materialization keeps its blocks: its Scalar reads cover the whole tile,
    and a reduction whose mask Helion drops (the masked value of a seed's
    fill, or of an mm under fast_math) reads the rows past the extent.  A
    cut dim never grows past its block, so a staged tile, sized by the
    block, still holds every row the op reads.  MPP needs one of M and N a
    multiple of 16: a dim this rule changed takes the extra 8, and two
    unchanged blocks are left to the caller's check.  A fragment group's op
    is a grid of 8x8 fragments, which needs no such multiple.  A per-tile
    product and its fold are one op, whose layout both tensors share
    (:func:`_plan_fold`), so a materialization of either keeps both blocks;
    so does one of a partner's (:func:`_classify_partner_uses`).
    """
    env = CompileEnvironment.current()
    plan = current_plan()
    if edge is None:
        edge = 8
        if plan.fragment is not None:
            if plan.nax is None:
                assert cg is not None, "a fragment op's dims before its atom"
                plan.fragment.atom(cg)
            edge = 16 if plan.nax else 8
    mats = not rows_unobserved(group)
    dims = []
    for block, size in ((group.m_block, block_m), (group.n_block, block_n)):
        extent = env.block_sizes[block].size
        dims.append(
            op_dim(size, extent if isinstance(extent, int) and not mats else None, edge)
        )
    m, n = dims
    if m % 16 and n % 16 and plan.fragment is None:
        if m != block_m:
            m += 8
        elif n != block_n:
            n += 8
    return m, n


def rows_unobserved(group: MppGroup) -> bool:
    """Whether nothing reads the op's rows past M's extent: no tensor of its
    op, nor of a partner's, is materialized (``mats``), whose Scalar reads
    cover the whole tile (:func:`op_dims`).  Its element loops then compute
    those rows only into its accumulator's rows past M and for stores that
    re-run the store's mask, so they may compute them from any in-bounds row
    (``operand_elements.clamp_past_end``)."""
    product = group.product or group
    return not (
        product.mats
        or (product.fold is not None and product.fold.mats)
        or any(partner.mats for partner in group.partners)
    )


def virtual_thread(cg: GenerateAST, dims: Sequence[tuple[int, str]]) -> list[str]:
    """``(name, expr)`` bindings that make a thread act, inside an element
    loop, as the thread that holds the element at index ``e`` of each block
    in ``dims`` (``(block, e)`` pairs: ``(_e_m, _e_n)`` of an accumulator) in
    the Scalar layout: ``tid`` and the blocks' lane variables."""
    comps = ["0", "0", "0"]
    binds: list[str] = []
    for block, e in dims:
        layout = _block_layout(cg, block)
        tid_e, lane_binds = layout.binds(e)
        binds += lane_binds
        if layout.axis is not None:
            # Each loop strategy gives its blocks their own axes, free blocks
            # take axes above every loop's, and every threaded ':' slice
            # its own (TileStrategyDispatch.thread_axis_for_strategy).
            assert comps[layout.axis] == "0"
            comps[layout.axis] = tid_e
    binds.insert(0, f"('tid', uint3({', '.join(comps)}))")
    return binds


@dataclasses.dataclass
class _BlockLayout:
    """Where a block's elements live in the Scalar layout, as CuTe's
    thread-value layouts describe a tile: element ``e`` is on thread ``t``
    of ``axis`` (None when one thread holds the block) and on lane ``l`` of
    the lane loop ``lane``.  A tile's lanes are blocked (``t = e / lanes``,
    ``l = e % lanes``); a ``:`` slice's are strided (``t = e % threads``,
    ``l = e / threads``) unless ``metal_blocked_slices`` blocks them too."""

    #: This thread's index within the tile.
    local: str
    axis: int | None
    lane: str | None = None
    lanes: int = 1
    #: The threads on ``axis`` that hold the block.
    threads: int = 1
    strided: bool = False

    def binds(self, e: str) -> tuple[str, list[str]]:
        """This block's ``tid`` component and lane binding for element *e*."""
        if self.lane is None:
            return e, []
        if self.strided:
            # A slice on one thread (threads 0) has no axis, so only its
            # lane, e / 1, is bound.
            t = max(self.threads, 1)
            return f"({e}) % {t}", [f"('{self.lane}', ({e}) / {t})"]
        return f"({e}) / {self.lanes}", [f"('{self.lane}', ({e}) % {self.lanes})"]


def _block_layout(cg: GenerateAST, block: int) -> _BlockLayout:
    """The Scalar layout of an MPP op's M, N or K block: a free
    ``hl.arange``, a ``:`` slice (a persistent reduction dimension) or a
    tile loop's block."""
    from ..tile_strategy import DeviceGridState
    from ..tile_strategy import DeviceLoopState
    from ..tile_strategy import FlattenedTileStrategy
    from .backend import MetalBackend
    from .reduction_strategy import MetalPaddedTwinStrategy
    from .reduction_strategy import MetalPersistentReductionStrategy

    env = CompileEnvironment.current()
    backend = env.backend
    assert isinstance(backend, MetalBackend)
    planned = backend.free_arange_plan.get(block)
    if planned is not None:
        from .free_arange import lane_name

        axis, threads, lanes = planned
        if lanes == 1:
            return _BlockLayout(f"tid[{axis}]", axis, threads=threads)
        return _BlockLayout(
            f"tid[{axis}]", axis, lane_name(block), lanes=lanes, threads=threads
        )
    if env.block_sizes[block].reduction:
        strategy = cg.device_function.tile_strategy.block_id_to_strategy[(block,)]
        # The planner's block checks reject a padded twin (its fake size is
        # no op's block), and a matmul's ':' dim is never rolled into a
        # reduction loop or repeated (repeated_blocks takes only kernels
        # without one).
        assert isinstance(strategy, MetalPersistentReductionStrategy)
        assert not isinstance(strategy, MetalPaddedTwinStrategy)
        assert strategy.position_lane(0) is None
        axis, threads, lane = strategy.thread_lanes()
        return _BlockLayout(
            f"({cg.index_var(block)} - {cg.offset_var(block)})",
            axis,
            lane,
            lanes=strategy.lane_extent,
            threads=threads,
            strided=not strategy.blocks_lanes,
        )
    states = cg.active_device_loops.get(block)
    if not states:
        raise metal_unsupported(
            f"an MPP matmul whose block {block} is neither a tile loop, a ':' slice "
            "nor a free hl.arange"
        )
    state = states[-1]
    assert isinstance(state, (DeviceLoopState, DeviceGridState))
    if isinstance(state.strategy, FlattenedTileStrategy):
        # Its offset is each thread's own index, not the tile's start.
        raise metal_unsupported(
            f"an MPP matmul whose block {block} is a single root hl.tile with no "
            "device loop inside (a flattened tile)"
        )
    # Metal configs have no cute_lane_layouts, so every lane loop is blocked.
    assert not backend.supports_config_key("cute_lane_layouts")
    lanes = [
        (var, extent)
        for var, extent in state.lane_loops
        if block in state.lane_loop_block_ids.get(var, ())
    ]
    if len(lanes) > 1 or any(
        state.lane_loop_block_ids[var] != {block} for var, _ in lanes
    ):
        raise metal_unsupported(
            f"an MPP matmul whose block {block} spans two lane loops or "
            "shares one with another block"
        )
    lane, extent = lanes[0] if lanes else (None, 1)
    axis = state.block_thread_axes.get(block)
    return _BlockLayout(
        f"({cg.index_var(block)} - {cg.offset_var(block)})",
        axis,
        lane,
        lanes=extent,
        threads=1 if axis is None else state.thread_axis_sizes.get(axis, 1),
    )


def _check_threads(cg: GenerateAST, group: MppGroup) -> None:
    """Every thread of the scope joins one ``matmul2d`` op computing one M x N
    tile, so no other block may hold threads around it: threads that differ
    in another block's index would need another tile.  The exception is a
    ``:`` slice that is none of the group's values' dims: threads that differ
    only on it hold the same element of each, staging writes from their
    thread 0 (:func:`_stage_writes`) and the element loop runs as their
    thread 0."""
    from .backend import MetalBackend

    backend = CompileEnvironment.current().backend
    assert isinstance(backend, MetalBackend)
    allowed = _thread_blocks(group)
    for states in cg.active_device_loops.values():
        for st in states:
            for block, axis in st.block_thread_axes.items():
                if block not in allowed and st.thread_axis_sizes.get(axis, 1) > 1:
                    raise metal_unsupported(
                        f"block {block} is spread over threads around a cooperative "
                        "MPP matmul; only its M, N and K blocks may hold threads"
                    )
    for block, (_axis, threads, _lanes) in backend.free_arange_plan.items():
        if block not in allowed and threads > 1:
            raise metal_unsupported(
                f"free block {block} is spread over threads around a cooperative "
                "MPP matmul; only its M, N and K blocks may hold threads"
            )


def _thread_blocks(group: MppGroup) -> set[int]:
    """The blocks that may hold threads around the group's op
    (:func:`_check_threads`)."""
    reductions = {
        b
        for b, info in enumerate(CompileEnvironment.current().block_sizes)
        if info.reduction
    }
    return {group.m_block, group.n_block, group.k_block} | (
        reductions - _group_blocks(group)
    )


def _foreign_threads(group: MppGroup, threaded: set[int], graphs: Graphs) -> bool:
    """Whether :func:`_check_threads` rejects the group's op at the config
    whose strategies spread the blocks ``threaded`` over threads: one of them
    is a grid block or a block of a loop the op runs in, and none of
    :func:`_thread_blocks`.  It counts every grid's blocks, which can only
    reject more.  Free blocks never reach here: their planner keeps each
    matmul in a loop over its own K (``free_arange._check_matmuls``), which an
    operand over another op's M and N can't share."""
    from ..device_ir import ForLoopGraphInfo

    around = {b for ids in HostFunction.current().device_ir.grid_block_ids for b in ids}
    for info in graphs.infos.values():
        if isinstance(info, ForLoopGraphInfo) and graphs.within(
            group.matmul.graph, info.graph
        ):
            around |= set(info.block_ids)
    return bool((threaded & around) - _thread_blocks(group))


def _group_blocks(group: MppGroup) -> set[int]:
    """The blocks among the dims of the op and its links (``MppGroup.links``),
    their operands and those operands' inputs, index tiles included.  The
    planner admits a seed, an update's operands, an epilogue's and a store's
    only over the group's own blocks or as 0-d values, so threads that
    differ on any other block hold the same element of every value the group
    stages or reads per element.  A loaded host tensor's dims are host
    extents, not blocks; only its load's are."""
    nodes = {
        x
        for matmul, *_ in op_sides(group)
        for x in (matmul, *matmul_operands(matmul))
        if x is not None
    }
    blocks: set[int] = set()
    for n in nodes:
        for v in (n, *n.all_input_nodes):
            if v.target is _tracing_ops._host_tensor:
                # An extent that equals a reduction dim's size would
                # resolve to that block.
                continue
            val = v.meta.get("val")
            sizes = val.size() if isinstance(val, torch.Tensor) else (val,)
            # block_id_of maps only ints and SymInts; a float kernel argument's
            # SymFloat has no block.
            blocks |= {b for s in sizes if (b := block_id_of(s)) is not None}
    return blocks


def _check_batch(cg: GenerateAST, group: MppGroup) -> None:
    """A batched matmul is one rank-2 op, so its batch block must hold one
    index.  A block of size 1 has one thread and no lanes in every strategy,
    so its tile's offset is that index, the same for every thread."""
    block = group.batch_block
    if block is None:
        return
    if static_tile(cg, [block]) != [1]:
        raise metal_unsupported(
            f"a batched MPP matmul whose batch block {block} is over 1 (one op "
            "per batch index)"
        )


def _anchor(node: Node | None) -> str | None:
    """The variable a load's index or mask statement assigns, if any."""
    assert node is not None
    code = node.meta["codegen"]
    return code.id if isinstance(code, ast.Name) else None


def tile_store_keyword(state: CodegenState, store_ast: ast.AST) -> ast.AST:
    """``store_ast``, a ``tl.store`` call, with the view of the tile it
    writes as its ``tile`` keyword when the planner took its store as a tile
    store (``MppPlan.tile_stores``), the M and N loops end at the tensor's
    sizes, as the store's tile masks then test, and an MPP handle can index
    the tile (its strides and span fit int32, and no negative literal outer
    index counts from the end of a symbolic dim): ``(origin, extent, size,
    stride)`` per dim (``view_args``, without the tensor, which is the
    store's pointer's base), its outer dims' ``(index, size, stride)``, the
    tensor's MSL element type and the M and N blocks.  The walker writes
    the stored values into a cooperative tensor and stores it to that view
    (``msl_ast_walker._coop_tile_store``), or, where it can't, emits the
    store as it stands."""
    from .backend import MetalBackend
    from .backend import static_extent

    backend = CompileEnvironment.current().backend
    assert isinstance(backend, MetalBackend)
    plan, node = backend.mpp_plan, state.fx_node
    view = None if plan is None or node is None else plan.tile_stores.get(node)
    call = tl_store(store_ast)
    if view is None or call is None:
        return store_ast
    cg = state.codegen
    for dim, i in zip(view.dims, view.positions, strict=True):
        info = cg.active_device_loops[dim.block_id][-1].block_id_to_info.get(
            dim.block_id
        )
        if info is None or not info.is_end_matching_keyed(view.tensor.size(i)):
            return store_ast
    # A negative literal outer index counts from the end of its dim, which a
    # view names only when the dim's size is static (``view_args``); the
    # element-wise store reads the size at run time.
    if any(
        isinstance(x, int) and x < 0 and static_extent(view.tensor.size(i)) is None
        for i, x in view.outer
    ):
        return store_ast
    blocks = static_tile(cg, [d.block_id for d in view.dims])
    # MPP tensor handles hold their strides, and index, in int32
    # (``view_span``); a block of one row spans less than its stride.
    if max(view_span(view, blocks), *view.strides) >= 2**31:
        return store_ast
    parts, anchors, always_live, outer = view_args(cg, view, -1, None)
    # Two tiles from their loops' offsets, no base or bound.
    assert not anchors and all(always_live), (anchors, always_live)

    def exprs(texts: Sequence[str]) -> list[ast.expr]:
        return [cast("ast.expr", expr_from_string(t)) for t in texts]

    tile = ast.Tuple(
        [
            *exprs(parts[1:]),
            ast.List(
                [ast.Tuple(exprs(entry[:3]), ast.Load()) for entry in outer],
                ast.Load(),
            ),
            ast.Constant(DTYPE_TO_METAL[view.tensor.dtype]),
            ast.Constant(blocks[0]),
            ast.Constant(blocks[1]),
        ],
        ast.Load(),
    )
    call.keywords.append(ast.keyword("tile", tile))
    return store_ast


def view_args(
    cg: GenerateAST, view: View, k_block: int, value: object
) -> tuple[
    list[str],
    list[tuple[int, str | None]],
    list[bool],
    list[tuple[str, str, str, str | None]],
]:
    """``tensor, (origin, extent, size, stride) per dim`` for ``_helion_mpp_run``,
    the anchors through which :class:`_Copies` reads a base or a bound,
    whether each dim is live by construction (a tile from its loop offset to
    the tensor's end, a widened slice or a ``:``), and each outer dim's
    ``(index, size, stride, anchor)``, anchored at the operand's *value*,
    whose definition is the load or reads it.  Per-thread parts
    (``FactoredValue``) have no one defining statement, so their outer
    indices carry no anchor, and :class:`_Copies` rejects a reassigned one.

    A view reads its base, bound and outer indices at the op, inside the K
    loop, while the Scalar load reads them where its index and its mask are
    computed and at the load itself; each anchor names that statement's
    target.
    """
    from .backend import static_extent

    fn = cg.device_function
    t = view.tensor
    value_anchor = value.id if isinstance(value, ast.Name) else None

    def size_of(i: int) -> tuple[int | None, str]:
        """Dim *i*'s size, in the view's elements, as an int (None:
        symbolic, read at run time) and as text."""
        # A 4-bit view's packed dim is static (_nibble_view).
        size = static_extent(view_size(view, i))
        return size, str(size) if size is not None else fn.literal_expr(t.size(i))

    def stride_text(i: int) -> str:
        # Read at run time unless the kernel fixes it.  A 4-bit view counts
        # its offsets in elements, two to a byte (``View.nibbles``): a fixed
        # stride doubles here, as an MSL product of two ``int`` literals
        # could overflow, and a run-time one, bound as ``long``, at run time.
        stride = fn.tensor_stride(t, i).name
        if view.nibbles is None:
            return stride
        known = CompileEnvironment.current().known_stride(t, i)
        return repr(2 * known) if known is not None else f"2 * {stride}"

    parts = [fn.tensor_arg(t).name]
    anchors: list[tuple[int, str | None]] = []
    always_live: list[bool] = []
    for dim, i, stride in zip(view.dims, view.positions, view.strides, strict=True):
        size, size_expr = size_of(i)
        if dim.full:
            parts += ["0", size_expr, size_expr, str(stride)]
            always_live.append(True)
            continue
        if dim.factor != 1:
            always_live.append(True)
            # A widened hl.arange covers [c * begin, c * end) of K, and the
            # load's lowering (factored_dims._check_extent) proved the dim is
            # c x the loop's end, a literal (_view stages one of run-time
            # size): the view's extent, the dim's size, is the live K.
            assert size is not None
            info = cg.active_device_loops[dim.block_id][-1].block_id_to_info[
                dim.block_id
            ]
            assert size % dim.factor == 0
            assert info.is_end_matching(size // dim.factor)
            origin = f"{dim.factor} * {cg.offset_var(dim.block_id)}"
            parts += [origin, str(size), str(size), str(stride)]
            continue
        if dim.iota is None:
            origin = cg.offset_var(dim.block_id)
            info = cg.active_device_loops[dim.block_id][-1].block_id_to_info.get(
                dim.block_id
            )
            if size == 1 and dim.base is None:
                # A plain tile index over a dim of size 1 (one element wide,
                # ``_broadcasts``) reads element 0 whatever the tile's begin,
                # as the load, which drops the dim, does.
                origin = "0"
            base = None if dim.base is None else _expr(dim.base)
            if base is not None:
                origin = f"{base} + {origin}"
                anchors.append((len(parts), _anchor(dim.index)))
            # The load masks K past the loop's end (the tile's mask), while the
            # view would sum those columns, so the K extent is the loop's end
            # from the same base.  Rows and columns past M's and N's loop ends
            # are computed but never stored: the element loop re-runs the
            # store's mask.
            # Only an end every call the kernel serves matches: a literal K
            # can match a dynamic loop end in the first call alone.
            if dim.block_id == k_block and not (
                base is None
                and info is not None
                and info.is_end_matching_keyed(view_size(view, i))
            ):
                assert info is not None and info.end_var_name is not None
                extent = (
                    info.end_var_name
                    if base is None
                    else f"{base} + {info.end_var_name}"
                )
                if base is not None:
                    anchors.append((len(parts) + 1, _anchor(dim.index)))
                always_live.append(False)
            else:
                extent = size_expr
                always_live.append(base is None)
        else:
            always_live.append(False)
            origin = "0" if dim.base is None else _expr(dim.base)
            if dim.bound is None:
                extent = size_expr
            elif isinstance(dim.bound, int) and size is not None:
                # Clamped here: the walker prints a literal extent beside a
                # literal size with no min.
                extent = str(max(0, min(dim.bound, size)))
            elif isinstance(dim.bound, int):
                # The walker clamps an extent beside a symbolic size to it.
                extent = str(max(0, dim.bound))
            else:
                extent = _expr(dim.bound)
            if dim.base is not None:
                anchors.append((len(parts), _anchor(dim.index)))
            if isinstance(dim.bound, Node):
                anchors.append((len(parts) + 1, _anchor(dim.mask)))
        parts += [origin, extent, size_expr, str(stride)]
    outer: list[tuple[str, str, str, str | None]] = []
    for i, x in view.outer:
        if isinstance(x, int):
            # A negative literal counts from the end, as the Scalar load reads it.
            size, size_expr = size_of(i)
            if x < 0:
                if size is None:
                    raise metal_unsupported(
                        "an MPP view indexed from the end of a symbolic dim"
                    )
                x += size
            outer.append((str(x), size_expr, stride_text(i), None))
            continue
        val = x.meta["val"]
        # A SymInt prints as the Scalar load prints its index.
        expr = fn.literal_expr(val) if isinstance(val, torch.SymInt) else _expr(x)
        outer.append((expr, size_of(i)[1], stride_text(i), value_anchor))
    if view.batch is not None:
        i, block = view.batch
        # The batch block holds one index (_check_batch): its tile's offset,
        # or 0 over a batch of 1, which the load reads at every index.
        index = "0" if size_of(i)[0] == 1 else cg.offset_var(block)
        outer.append((index, size_of(i)[1], stride_text(i), None))
    return parts, anchors, always_live, outer


def whole_dims(
    cg: GenerateAST, view: View, tile: list[int], live: list[bool]
) -> list[bool]:
    """Whether each dim of a device view spans its whole block at every tile
    the kernel runs, so the walker gives its handle that extent statically:
    a dim live by construction (``view_args``) whose size is static, and
    either a ``:`` at least the block wide or a plain tile index (no base,
    no widening) of a block above 1 (``op_dim`` grows a block of 1 to 8
    rows), whose loop starts at 0 or past and whose every tile ends inside
    the dim (``tiles_in_range``)."""
    from .backend import static_extent
    from .operand_elements import static_loop
    from .operand_elements import tiles_in_range

    out: list[bool] = []
    for dim, i, block, by_construction in zip(
        view.dims, view.positions, tile, live, strict=True
    ):
        size = static_extent(view_size(view, i))
        if not by_construction or size is None:
            out.append(False)
        elif dim.full:
            out.append(size >= block)
        else:
            loop = static_loop(cg, dim.block_id)
            out.append(
                dim.factor == 1
                and dim.iota is None
                and dim.base is None
                and block > 1
                and loop is not None
                and loop[1] >= 0
                and tiles_in_range(cg, dim.block_id, block, size)
            )
    return out


def outer_inside(cg: GenerateAST, view: View) -> list[bool]:
    """Whether each outer index ``view_args`` gives *view* lies inside its
    dim at every load, known at codegen: a literal inside a static size, or
    the batch tile's offset (its one index, ``_check_batch``) when its loop
    starts at 0 or past and its last tile starts before the dim's end."""
    from .backend import static_extent
    from .operand_elements import static_loop
    from .operand_elements import tiles_in_range

    t = view.tensor
    inside: list[bool] = []
    for i, x in view.outer:
        size = static_extent(t.size(i))
        if isinstance(x, int) and size is not None:
            inside.append(0 <= (x + size if x < 0 else x) < size)
        else:
            inside.append(False)
    if view.batch is not None:
        i, block = view.batch
        loop = static_loop(cg, block)
        inside.append(
            loop is not None
            and loop[1] >= 0
            and tiles_in_range(cg, block, 1, static_extent(t.size(i)))
        )
    return inside


def inside_dim(size: ast.expr) -> bool:
    """Whether an outer index's ``size`` in a fragment run's view is None:
    the index lies inside its dim (:func:`outer_inside`), so its loads check
    nothing."""
    return isinstance(size, ast.Constant) and size.value is None


def planned(node: Node | None) -> bool:
    """Whether the MPP planner lowers *node* cooperatively."""
    from .backend import MetalBackend

    backend = CompileEnvironment.current().backend
    assert isinstance(backend, MetalBackend)
    plan = backend.mpp_plan
    return plan is not None and (node in plan.by_matmul or node in plan.by_link)


def fenced(node: Node | None) -> bool:
    """Whether *node* is a load the MPP planner orders after this
    threadgroup's earlier device writes."""
    from .backend import MetalBackend

    backend = CompileEnvironment.current().backend
    assert isinstance(backend, MetalBackend)
    return backend.mpp_plan is not None and node in backend.mpp_plan.fenced


def _in_tile(
    cg: GenerateAST, blocks: Sequence[int]
) -> tuple[list[_BlockLayout], list[str]]:
    """Each block's layout, and the checks that this thread's index within
    the tile lies inside it on the blocks where it may not: on ``:`` slices,
    and on a tile loop's block unless its threads times lanes are exactly
    the block on a launch that runs no surplus threads on its axis
    (``MetalBackend.tile_index_inside``): a wider sibling's would index past
    the tile."""
    from .backend import MetalBackend

    backend = CompileEnvironment.current().backend
    assert isinstance(backend, MetalBackend)
    layouts = [_block_layout(cg, b) for b in blocks]
    checks = [
        f"({layout.local}) < {n}"
        for block, layout, n in zip(
            blocks, layouts, static_tile(cg, blocks), strict=True
        )
        if layout.strided
        or not backend.tile_index_inside(
            block, layout.axis, layout.threads, layout.lanes, n
        )
    ]
    return layouts, checks


def _stage_writes(
    cg: GenerateAST,
    buf: str,
    parts: Sequence[ast.AST],
    dtype: torch.dtype,
    blocks: Sequence[int],
    cols: int,
    part_pos: int | None = None,
    factor: int = 1,
    owner: bool = True,
    k_major_rows: int | None = None,
) -> None:
    """Write the elements this thread holds into the row-major tile ``buf``
    (column-major, ``[cols][k_major_rows]``, with ``k_major_rows``: a
    transposed staged operand) over one or two blocks at its index within the tile (with
    ``factor`` parts, part ``r`` at ``factor * k + r`` along the tile dim
    ``part_pos``, whose block ``k`` indexes).  A thread whose index on a block may lie
    past the block (:func:`_in_tile`) writes only inside it, and of the
    threads that hold the same element, because they differ only on another
    block's axis, the one at 0 writes it.  The write's last argument names
    those pinned axes, and the owner test is its predicate's last term.  With
    ``owner`` False there is no owner test: the write runs in another
    group's element loop, which gives each element to one thread."""
    backend = CompileEnvironment.current().backend
    layouts, pred = _in_tile(cg, blocks)
    owned = {layout.axis for layout in layouts if layout.axis is not None}
    pinned = tuple(a for a in range(3) if a not in owned)
    test = " and ".join(f"tid[{a}] == 0" for a in pinned)
    if test and owner:
        # A name assigned in the preamble, not tid[...] in the write or beside
        # it: the shared lane-loop placement takes a subscripted name for a
        # tensor access, which would make the lane nest around it inexact.
        name = cg.device_function.new_var("_mpp_owner")
        cg.device_function.preamble.append(statement_from_string(f"{name} = {test}"))
        pred.append(name)
    for r, part in enumerate(parts):
        index = [layout.local for layout in layouts]
        if part_pos is not None and factor != 1:
            index[part_pos] = f"{factor} * {index[part_pos]} + {r}"
        flat = (
            _flat(index, cols)
            if k_major_rows is None
            else f"({index[1]}) * {k_major_rows} + ({index[0]})"
        )
        cg.add_statement(
            statement_from_string(
                f"{STAGE}({buf}, {flat}, {{value}}, {' and '.join(pred) or 'True'}, {pinned!r})",
                value=backend.cast_ast(part, dtype),
            )
        )


def _flat(index: Sequence[str], cols: int) -> str:
    """The row-major index into a tile over one or two blocks."""
    if len(index) == 1:
        return index[0]
    return f"({index[0]}) * {cols} + ({index[1]})"


def _tile_read(cg: GenerateAST, buf: str, blocks: Sequence[int], zero: str) -> ast.AST:
    """This thread's element of the row-major tile ``buf`` over ``blocks``.
    A thread whose index on a block may lie past the block (:func:`_in_tile`)
    reads ``zero`` there, so its read stays inside the tile; its value is
    masked off downstream."""
    layouts, inside = _in_tile(cg, blocks)
    locs = [layout.local for layout in layouts]
    read = f"{buf}[{_flat(locs, static_tile(cg, blocks)[-1])}]"
    if not inside:
        return expr_from_string(read)
    return expr_from_string(f"({read} if {' and '.join(inside)} else {zero})")


def _stage(
    cg: GenerateAST,
    group: MppGroup,
    dtype: torch.dtype,
    value: object,
    blocks: tuple[int, int],
    tile: list[int],
    k_pos: int,
    owner: bool = True,
) -> list[str]:
    """Write a staged operand into a threadgroup tile and return its
    ``_helion_mpp_run`` arguments."""
    buf = _stage_tile(cg, group, dtype, value, blocks, tile, k_pos, owner)
    return _staged_args(cg, group, buf, tile, k_pos)


def _stage_tile(
    cg: GenerateAST,
    group: MppGroup,
    dtype: torch.dtype,
    value: object,
    blocks: tuple[int, int],
    tile: list[int],
    k_pos: int,
    owner: bool = True,
) -> str:
    """Write a staged operand into a new threadgroup tile; return its name."""
    backend = CompileEnvironment.current().backend
    rows, cols = tile
    buf = alloc_threadgroup_buffer(
        backend.dtype_str(dtype), rows * cols, prefix="_mpp_tile"
    )
    part_blocks, part_pos, factor = blocks, k_pos, group.k_factor
    if isinstance(value, FactoredValue):
        # The op's dims are the value's last two, after a batched op's batch.
        dim = value.dim - (value.part_fake.ndim - 2)
        if (value.block_id, value.factor, dim) != (
            blocks[k_pos],
            group.k_factor,
            k_pos,
        ):
            part_blocks, part_pos, factor = _merged_parts(
                group, value, dim, blocks, tile, k_pos
            )
        parts: Sequence[ast.AST] = value.parts
    elif group.k_factor != 1:
        # The planner admits a K of c * u by its size; a value of that size
        # that factored_dims doesn't build as parts (hl.full, say) has no
        # thread layout.
        raise metal_unsupported(
            f"a staged MPP operand over a K of {group.k_factor} * a block that "
            "is not held as per-thread parts (only a load at a widened "
            "hl.arange() or a merged torch.stack is)"
        )
    else:
        assert isinstance(value, ast.AST)
        parts = [value]
    k_major = _k_major_tile(group, k_pos)
    _stage_writes(
        cg,
        buf,
        parts,
        dtype,
        part_blocks,
        cols,
        part_pos,
        factor,
        owner,
        rows if k_major else None,
    )
    return buf


def _merged_parts(
    group: MppGroup,
    value: FactoredValue,
    pos: int,
    blocks: tuple[int, int],
    tile: list[int],
    k_pos: int,
) -> tuple[tuple[int, int], int, int]:
    """``(blocks, position, factor)`` to stage a value held as ``factor``
    parts over a dim the op takes whole: a ``torch.stack`` merged into a
    ``:`` dim (``factored_dims.merged_stack``), K, the rhs's N or the lhs's M
    (the tile dim ``pos``), whose length the planner reads as one block's.
    Part ``r`` at the parts' block index ``k`` is the tile's element
    ``factor * k + r`` along that dim, which the threads that hold the parts
    write.  The op's K must be its K tile's block (``k_factor`` 1): along a
    K of ``c`` times the block, such a value holds one element per thread,
    which the writes would put in only one of each ``c`` rows."""
    env = CompileEnvironment.current()
    info = env.block_sizes[value.block_id]
    if group.k_factor != 1:
        raise metal_unsupported(
            f"a staged MPP operand over a K of {group.k_factor} * a block whose "
            "parts lie over another dim (only a load at a widened hl.arange() or "
            "a torch.stack merged into K is held as parts over K)"
        )
    # A dim that hl.specialize fixed keeps a SymInt size under dynamic shapes;
    # what counts is that its length is known to be the tile's.
    if not (
        pos in (0, 1)
        and info.reduction
        and isinstance(info.size, (int, torch.SymInt))
        and env.known_equal(value.factor * info.size, tile[pos])
    ):
        raise metal_unsupported(
            f"a staged MPP operand held as {value.factor} parts over a block of "
            f"{info.size}, whose merged dim is not the op's whole tile {tile}"
        )
    merged = list(blocks)
    merged[pos] = value.block_id
    return (merged[0], merged[1]), pos, value.factor


def _shared_stage_key(
    group: MppGroup,
    fx_value: Node,
    dtype: torch.dtype,
    blocks: tuple[int, int],
    tile: list[int],
    k_pos: int,
    owner: bool,
) -> tuple[object, ...] | None:
    """What makes the staged tiles of one value that two ops share the same
    tile: either two ops of a chain (``MppGroup.links``), or two dots in the
    same graph of a materialized-dot plan staging the same 2-D value directly
    and/or transposed (``k_major``).  Returns None for a group's cooperative
    value (``old``, ``cur``, ``derived``), which an op updates in place or an
    element loop computes, so a node names more than one value."""
    plan = current_plan()
    if any(fx_value in g.old | g.cur | g.derived for g in plan.groups()):
        return None
    if group.links:
        return (group.gid, fx_value, dtype, blocks, tuple(tile), k_pos, owner)
    if (
        plan.materialized_dots
        and group.k_factor == 1
        and group.batch_block is None
        and owner
    ):
        k_major = _k_major_tile(group, k_pos)
        if k_major and _matrix_transpose(fx_value):
            base = _node(fx_value.args[0])
            base_blocks = (blocks[1], blocks[0])
            base_tile = (tile[1], tile[0])
        elif not k_major:
            base = fx_value
            base_blocks = blocks
            base_tile = (tile[0], tile[1])
        else:
            return None
        return (
            "mat_dot",
            group.matmul.graph,
            _stage_value_key(base),
            dtype,
            base_blocks,
            base_tile,
        )
    return None


def _staged_args(
    cg: GenerateAST, group: MppGroup, buf: str, tile: list[int], k_pos: int
) -> list[str]:
    """A staged tile's ``_helion_mpp_run`` arguments."""
    rows, cols = tile
    # Every handle of the op ends at the K tile's live length.  MPP takes K
    # from the rhs handle alone and reads the lhs up to it (measured on every
    # mix of device and threadgroup handles; MPPTensorOpsMatMul2d.h doesn't
    # say which handle), and a view's K extent is the live K (view_args'
    # end rules).
    info = cg.active_device_loops[group.k_block][-1].block_id_to_info[group.k_block]
    extents = [str(rows), str(cols)]
    extents[k_pos] = (
        f"{group.k_factor} * ({info.end_var_name} - {cg.offset_var(group.k_block)})"
    )
    if _k_major_tile(group, k_pos):
        # Transposed staged tile (``_Operand.k_major``): dim 0 at unit stride.
        return [
            buf,
            "0",
            extents[0],
            str(rows),
            "1",
            "0",
            extents[1],
            str(cols),
            str(rows),
        ]
    return [buf, "0", extents[0], str(rows), str(cols), "0", extents[1], str(cols), "1"]


def _codegen_matmul(
    cg: GenerateAST,
    node: Node,
    acc: object,
    values: tuple[object, object],
    env: Mapping[Node, object],
) -> ast.AST:
    link = current_plan().by_link.get(node)
    if link is None:
        group = current_plan().by_matmul[node]
        lhs, rhs = group.lhs, group.rhs
    else:
        # A chained matmul (``MppGroup.links``) runs its operands into the
        # group's cooperative tensor, which its acc names.
        group, index = link
        lhs, rhs = group.links[index].lhs, group.links[index].rhs
        assert acc is not None
    _check_threads(cg, group)
    _check_batch(cg, group)
    if acc is None:
        # A matmul with no acc writes a fresh cooperative tensor, which its
        # one run writes (an op of the launch's SIMD groups in multiply mode,
        # :func:`_op_mode`) or accumulates into zeros (every other op).
        assert group.seed is None
        acc = cg.lift(_acc_expr(cg, group, "0.0", None, fresh=True), prefix="_mpp_c")
    assert isinstance(acc, ast.Name)
    lowering = current_plan().fragment
    if lowering is not None:
        return lowering.codegen_run(cg, group, acc, values)
    registers = current_plan().registers
    # The accumulator decided the op's form (:func:`_acc_expr`).
    spec = current_plan().register_specs.get(group.gid)
    if spec is not None:
        assert registers is not None and not group.links
        return registers.codegen_run(cg, group, acc, values, env, spec)
    tiles: list[int] = []
    tile_dims: list[str] = []
    wholes: list[int] = []
    parts: list[list[str]] = []
    anchors: list[tuple[int, str | None]] = []
    outers: list[list[tuple[str, str, str, str | None]]] = []
    pos = 2
    sides = [
        (operand, blocks, k_pos)
        for operand, (_, blocks, k_pos) in zip(
            (lhs, rhs), group_sides(group), strict=True
        )
    ]
    for (operand, blocks, k_pos), value, fx_value in zip(
        sides, values, matmul_operands(node)[1:], strict=True
    ):
        tile = static_tile(cg, blocks)
        tile[k_pos] *= group.k_factor
        tiles += tile
        view = operand.view
        if operand.tile is not None:
            op_parts = _staged_args(cg, group, operand.tile, tile, k_pos)
            tile_dims += ["1", "1"]
            outers.append([])
        elif operand.float_tile:
            assert isinstance(value, ast.AST)
            plan = current_plan()
            key = (
                _shared_stage_key(
                    group, fx_value, torch.float32, blocks, tile, k_pos, True
                )
                if plan.materialized_dots
                else None
            )
            by_value = plan.staged_by_value
            if (buf := None if key is None else by_value.get(key)) is None:
                rounded = expr_from_string(f"{ROUND}({{value}})", value=value)
                buf = _stage_tile(
                    cg, group, torch.float32, rounded, blocks, tile, k_pos
                )
                if key is not None:
                    by_value[key] = buf
            op_parts = _staged_args(cg, group, buf, tile, k_pos)
            tile_dims += ["1", "1"]
            outers.append([])
        elif view is None:
            if operand.elements is not None:
                _check_source(cg, group, operand.elements, fx_value, blocks, k_pos)
            owner = operand.elements is None
            key = _shared_stage_key(
                group, fx_value, operand.dtype, blocks, tile, k_pos, owner
            )
            by_value = current_plan().staged_by_value
            if (buf := None if key is None else by_value.get(key)) is None:
                buf = _stage_tile(
                    cg, group, operand.dtype, value, blocks, tile, k_pos, owner
                )
                if key is not None:
                    by_value[key] = buf
            op_parts = _staged_args(cg, group, buf, tile, k_pos)
            tile_dims += ["1", "1"]
            outers.append([])
        else:
            # Each handle is rebased at its tile in 64 bits, so every offset
            # MPP computes inside it (in int32) is below the tile's span; the
            # outer dims are folded into the base.
            span = view_span(view, tile)
            if span >= 2**31:
                raise metal_unsupported(
                    f"an MPP view whose tile spans {span} elements (MPP tensor "
                    "handles index in int32)"
                )
            op_parts, op_anchors, flags, outer = view_args(
                cg, view, group.k_block, value
            )
            anchors += [(pos + i, a) for i, a in op_anchors]
            tile_dims += [str(int(f)) for f in flags]
            wholes += [int(w) for w in whole_dims(cg, view, tile, flags)]
            outers.append(outer)
        if len(wholes) < len(tile_dims):
            wholes += [0, 0]
        parts.append(op_parts)
        pos += len(op_parts)
    # Anchors are names, not strings, so Helion's phi renames (applied to
    # ast.Name nodes after codegen) reach them.
    anchor_list = ", ".join(f"({p}, {a})" for p, a in anchors)
    spaces = f"[{int(lhs.staged)}, {int(rhs.staged)}]"
    # A 4-bit view staged as int8 codes (:func:`stages_nibbles`): the run
    # names its operand, the threadgroup tile and the tile's row pitch, and
    # the walker copies the view into the tile before the run.
    expanded = [stages_nibbles(group, o) for o in (lhs, rhs)]
    nibbles = ""
    if any(expanded):
        side = expanded.index(True)
        k_pos = sides[side][2]
        codes, rows = tiles[2 * side + k_pos], tiles[2 * side + 1 - k_pos]
        # A row of int8 codes, or (2) of the packed bytes, then the pad; a
        # half K tile's codes where the steps alternate two tiles by half
        # (:func:`steps_nibbles`).
        form = current_plan().stage_nibbles
        buffers = current_plan().stage_buffers
        if form == 3 and buffers == 2:
            codes = STEP_HALF
        pitch = (codes // 2 if form == 2 else codes) + NIBBLE_PAD
        # 4-byte slots, stored 16 bytes at a time (the walker aligns the
        # tile); two tiles where the K loop alternates them
        # (``metal_mpp_stage_buffers``).
        buf = alloc_threadgroup_buffer(
            "uint", buffers * rows * pitch // 4, prefix=NIBBLE_TILE
        )
        nibble_view = (lhs, rhs)[side].view
        assert nibble_view is not None
        centered_kw = ", centered=True" if nibble_view.centered else ""
        nibbles = f", nibbles=[{side}, {buf}, {pitch}, {form}, {buffers}]{centered_kw}"
    outer_list = ", ".join(
        "[" + "".join(f"({e}, {s}, {st}, {a}), " for e, s, st, a in o) + "]"
        for o in outers
    )
    staged = [o for o, e in zip((lhs, rhs), expanded, strict=True) if o.staged or e]
    # Every staged tile is staged once, before the op's loop
    # (:func:`_hoist_invariant`): the walker orders its writes with
    # barriers around that loop instead of around each run.  A 4-bit view's
    # tile is staged at each run.
    invariant = ", invariant=True" if staged and all(o.tile for o in staged) else ""
    # Dims whose tiles are all whole take static extents (:func:`whole_dims`).
    whole = f", whole={wholes}" if any(wholes) else ""
    return expr_from_string(
        f"{RUN}({acc.id}, {group.gid}, {', '.join(parts[0])}, {', '.join(parts[1])}, "
        f"{', '.join(tile_dims)}, {', '.join(map(str, tiles))}, "
        f"anchors=[{anchor_list}], spaces={spaces}, outer=[{outer_list}]{invariant}{whole}"
        f"{nibbles})"
    )


def _check_source(
    cg: GenerateAST,
    group: MppGroup,
    source: int,
    value: Node,
    blocks: tuple[int, int],
    k_pos: int,
) -> None:
    """Check an operand staged from the source group's element loop.  That
    loop writes the elements of its op dims, which ``op_dims`` may cut below
    the block; the consumer reads its M or N side over its own op dims, which
    must not exceed the source's."""
    (h,) = [x for x in current_plan().by_matmul.values() if x.gid == source]
    assert _elementwise_of(value, h), value
    h_m, h_n = static_tile(cg, (h.m_block, h.n_block))
    hm, hn = op_dims(h, h_m, h_n, cg)
    g_m, g_n = static_tile(cg, (group.m_block, group.n_block))
    gm, gn = op_dims(group, g_m, g_n, cg)
    side = blocks[1 - k_pos]
    written = {h.m_block: hm, h.n_block: hn}[side]
    read = gm if k_pos == 1 else gn
    if read > written:
        raise metal_unsupported(
            "an MPP operand staged from another op's elements over a tile that "
            "op cuts to its loop's extent"
        )


def _codegen_aten_matmul(ctx: LoweringContext, node: Node) -> object:
    from ..generate_ast import GenerateAST

    cg = ctx.cg
    assert isinstance(cg, GenerateAST)
    acc, lhs, rhs = matmul_operands(node)
    if not planned(node):
        # A matmul the planner doesn't take lowers as an hl.dot would.
        return scalar_contraction(
            CodegenState(
                cg,
                fx_node=node,
                env=ctx.env,
                proxy_args=[
                    lhs.meta["val"],
                    rhs.meta["val"],
                    None if acc is None else acc.meta["val"],
                    None,
                ],
                ast_args=[
                    ctx.env[lhs],
                    ctx.env[rhs],
                    None if acc is None else ctx.env[acc],
                    None,
                ],
            )
        )
    return _codegen_matmul(
        cg,
        node,
        None if acc is None else ctx.env[acc],
        (ctx.env[lhs], ctx.env[rhs]),
        ctx.env,
    )


for _lowering in (addmm_lowering, mm_lowering, bmm_lowering, baddbmm_lowering):
    _lowering.register_codegen("metal")(_codegen_aten_matmul)


def codegen_dot_metal(state: CodegenState) -> ast.AST:
    """``hl.dot(lhs, rhs, acc=acc)`` of a planned group."""
    from ..generate_ast import GenerateAST

    node = state.fx_node
    assert node is not None
    cg = state.codegen
    assert isinstance(cg, GenerateAST)
    lhs, rhs, acc = state.ast_args[0], state.ast_args[1], state.ast_args[2]
    return _codegen_matmul(cg, node, acc, (lhs, rhs), state.env)


# MSL assembly: element loops for stores of cooperative values.


def _node_name(node: ast.AST) -> str:
    assert isinstance(node, ast.Name)
    return node.id


def call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return node.func.id
    return None


def assigned_names(node: ast.AST) -> list[str]:
    """The names ``node`` itself binds, once per binding: an assignment's
    targets (``=``, annotated, in place, ``:=``), a loop's or a
    comprehension's target, a ``with``'s variables, unpacked from tuples, or
    the name an element binding (``BIND``) binds.  A subscript or attribute
    target binds no name.  Summed over every node of a body, the count of a
    name's assignments."""
    if call_name(node) == BIND:
        assert isinstance(node, ast.Call)
        return [str(ast.literal_eval(node.args[0]))]
    targets: list[ast.expr] = []
    if isinstance(node, ast.Assign):
        targets = [*node.targets]
    elif isinstance(
        node,
        (ast.AugAssign, ast.AnnAssign, ast.NamedExpr, ast.For, ast.comprehension),
    ):
        targets = [node.target]
    elif isinstance(node, ast.withitem) and node.optional_vars is not None:
        targets = [node.optional_vars]
    names: list[str] = []
    while targets:
        target = targets.pop()
        if isinstance(target, ast.Name):
            names.append(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            targets.extend(target.elts)
        elif isinstance(target, ast.Starred):
            targets.append(target.value)
    return names


def names_read(node: ast.AST) -> set[str]:
    """The names a statement or expression reads; an element loop's own
    definitions are not reads."""
    if _is_elements(node):
        inner: set[str] = set()
        defs: set[str] = set()
        for s in node.body:
            inner |= names_read(s)
            if (t := assign_target(s)) is not None:
                defs.add(t)
            elif isinstance(s, ast.Expr) and isinstance(s.value, ast.Call):
                if call_name(s.value) == BIND:
                    defs.add(ast.literal_eval(s.value.args[0]))
        return (inner - defs) | names_read(node.iter)
    if isinstance(node, (ast.For, ast.If)):
        out = names_read(node.iter if isinstance(node, ast.For) else node.test)
        for s in (*node.body, *node.orelse):
            out |= names_read(s)
        return out
    reads = {
        sub.id
        for sub in ast.walk(node)
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
    }
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and call_name(sub) == ACC:
            carry = next(
                (ast.literal_eval(k.value) for k in sub.keywords if k.arg == "carry"),
                None,
            )
            if isinstance(carry, str):
                reads.add(carry)
    return reads


def assign_target(stmt: ast.stmt) -> str | None:
    assigned = _assigned(stmt)
    return assigned[0] if assigned is not None else None


def _assigned(stmt: ast.stmt) -> tuple[str, ast.expr] | None:
    """The name and value of a single-name assignment."""
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
    ):
        return stmt.targets[0].id, stmt.value
    return None


def _is_store(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Expr) and is_store(stmt.value)


def _is_stage(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Expr) and call_name(stmt.value) == STAGE


def _rename(expr: ast.expr, names: dict[str, str]) -> ast.expr:
    class Rename(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.Name:
            if isinstance(node.ctx, ast.Load) and node.id in names:
                return ast.Name(names[node.id], ast.Load())
            return node

    return Rename().visit(expr)


def _anchors(call: ast.Call) -> list[tuple[int, str | None]]:
    """``_helion_mpp_run``'s ``anchors=[(argument position, name or None), ...]``."""
    (kw,) = [k for k in call.keywords if k.arg == "anchors"]
    assert isinstance(kw.value, ast.List)
    out: list[tuple[int, str | None]] = []
    for e in kw.value.elts:
        assert isinstance(e, ast.Tuple)
        pos, name = e.elts
        assert isinstance(pos, ast.Constant) and isinstance(pos.value, int)
        out.append((pos.value, name.id if isinstance(name, ast.Name) else None))
    return out


def run_outer(call: ast.Call) -> list[list[list[ast.expr]]]:
    """``_helion_mpp_run``'s ``outer=[[(index, size, stride, anchor), ...] per
    operand]``, each entry's elements as a mutable list."""
    (kw,) = [k for k in call.keywords if k.arg == "outer"]
    assert isinstance(kw.value, ast.List)
    out: list[list[list[ast.expr]]] = []
    for per_operand in kw.value.elts:
        assert isinstance(per_operand, ast.List)
        out.append([])
        for e in per_operand.elts:
            assert isinstance(e, ast.Tuple)
            out[-1].append(e.elts)
    return out


def _assigns(body: list[ast.stmt]) -> list[ast.Assign]:
    return [
        n
        for n in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(n, ast.Assign)
    ]


class _Copies:
    """Copies of reassigned names, taken where a Scalar statement reads them.

    Helion writes a loop carry or an if output back into its variable's name,
    so a name read later may hold a newer value.  An element loop re-runs a
    Scalar statement at the store, and an MPP view reads its base and bound
    at the op, so each statement they may evaluate reads every name the
    kernel assigns more than once through a copy taken just before it: the
    value the Scalar statement read.

    The *recomputed* names are the bound names, the cooperative names, the
    reads of a staged vector's tile and every name assigned from one of them,
    never a collective's target (a leaf); the element loop re-runs exactly
    those.
    """

    def __init__(
        self,
        body: list[ast.stmt],
        bound: set[str],
        coop: set[str],
        leaves: set[str],
        vec_reads: set[str],
    ) -> None:
        assigns = _assigns(body)
        writes: dict[str, int] = {}
        self.defs: dict[str, list[ast.Assign]] = {}
        anchors: set[str] = set()
        for a in assigns:
            for t in a.targets:
                if isinstance(t, ast.Name):
                    writes[t.id] = writes.get(t.id, 0) + 1
            if (t := assign_target(a)) is not None:
                self.defs.setdefault(t, []).append(a)
            if isinstance(a.value, ast.Call) and call_name(a.value) == RUN:
                anchors |= {name for _, name in _anchors(a.value) if name is not None}
                anchors |= {
                    e[3].id
                    for o in run_outer(a.value)
                    for e in o
                    if isinstance(e[3], ast.Name)
                }
        self.reassigned = {n for n, c in writes.items() if c > 1}
        self.leaves = leaves
        # A staged vector's read runs after its element loop's leading
        # barrier, so the loop re-runs it, even where its index is the same
        # for every element (a block of one row).
        self.recomputed = bound | coop | vec_reads
        changed = True
        while changed:
            changed = False
            for a in assigns:
                t = assign_target(a)
                if (
                    t is not None
                    and t not in self.recomputed
                    and t not in leaves
                    and names_read(a.value) & self.recomputed
                ):
                    self.recomputed.add(t)
                    changed = True
        self.chain = self._closure((self.recomputed - bound - coop) | anchors)
        self.taken: dict[tuple[str, str], str] = {}

    def _closure(self, names: set[str]) -> set[str]:
        """``names`` and every name their definitions read, stopping at a
        reassigned name (the value a copy is taken of) and at a leaf."""
        out: set[str] = set()
        work = list(names)
        while work:
            n = work.pop()
            if n in out:
                continue
            out.add(n)
            if n in self.reassigned or n in self.leaves:
                continue
            for a in self.defs.get(n, ()):
                work += names_read(a.value)
        return out

    def take(self, s: ast.stmt) -> list[ast.stmt]:
        """The copies to emit before ``s``, which is rewritten to read them."""
        t = assign_target(s)
        if t is None or t not in self.chain or t in self.reassigned or t in self.leaves:
            return []
        assert isinstance(s, ast.Assign)
        names = sorted(
            r
            for r in names_read(s.value)
            if r in self.reassigned and r not in self.recomputed
        )
        out: list[ast.stmt] = []
        renames: dict[str, str] = {}
        for r in names:
            name = f"_mpp_snap_{len(self.taken)}"
            out.append(
                ast.Assign([ast.Name(name, ast.Store())], ast.Name(r, ast.Load()))
            )
            renames[r] = name
            self.taken[(t, r)] = name
        if renames:
            s.value = _rename(s.value, renames)
        return out

    def rewrite_run(self, call: ast.Call) -> None:
        """Read each view base, bound and outer index through the copy taken
        where the load's index or mask is computed, and drop the anchors."""
        anchors = _anchors(call)
        call.keywords = [k for k in call.keywords if k.arg != "anchors"]

        def reread(expr: ast.expr, anchor: str | None) -> ast.expr:
            reach = self._closure({anchor}) if anchor is not None else set()
            renames: dict[str, str] = {}
            for r in names_read(expr) & self.reassigned:
                copies = {self.taken[(t, r)] for t in reach if (t, r) in self.taken}
                if len(copies) != 1:
                    raise metal_unsupported(
                        f"an MPP view reads {r}, which the kernel reassigns, away "
                        "from the statement that defines the load's index or mask"
                    )
                (renames[r],) = copies
            return _rename(expr, renames)

        for pos, anchor in anchors:
            call.args[pos] = reread(call.args[pos], anchor)
        for entries in run_outer(call):
            for entry in entries:
                name = entry[3].id if isinstance(entry[3], ast.Name) else None
                entry[0] = reread(entry[0], name)
                del entry[3]


#: MSL Standard Library functions that exchange data between threads or
#: order them: SIMD-group and quad-group functions, and barriers.
_CROSS_THREAD_CALLS = ("simd_", "quad_", "threadgroup_barrier", "simdgroup_barrier")
#: Helion's markers for MPP ops and regions, for lane folds and lane
#: reductions, which combine the iterations of a lane loop, and its device
#: barrier (``multi_root.write_updates_once``).
_CROSS_THREAD_MARKERS = (MARKER_PREFIX, "_metal_lane_", DEVICE_BARRIER)


def _cross_thread(node: ast.AST, tg_buffers: frozenset[str]) -> bool:
    """Whether an MSL statement or expression exchanges data between threads.

    In a Metal kernel body that is a call into ``helion_red`` (every Metal
    reduction's combine goes through it, as ``metal_jit._uses_reductions``
    relies on), a read or write of a threadgroup buffer, a Helion MPP or
    lane marker, or an MSL SIMD, quad or barrier function.
    """
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and (
            sub.id == REDUCTION_NAMESPACE or sub.id in tg_buffers
        ):
            return True
        if isinstance(sub, ast.Call):
            f = sub.func
            name = (
                f.attr
                if isinstance(f, ast.Attribute)
                else f.id
                if isinstance(f, ast.Name)
                else ""
            )
            if name.startswith(_CROSS_THREAD_CALLS + _CROSS_THREAD_MARKERS):
                return True
    return False


def _collectives(body: list[ast.stmt], tg_buffers: frozenset[str]) -> set[str]:
    """Names assigned by a statement that exchanges data between threads."""
    out: set[str] = set()
    for a in _assigns(body):
        if _cross_thread(a.value, tg_buffers):
            out |= {t.id for t in a.targets if isinstance(t, ast.Name)}
    return out


def _materialized(body: list[ast.stmt], tg_buffers: frozenset[str]) -> set[str]:
    """Names that hold this thread's own elements of a materialized MPP
    result: a read of a materialization tile, and every name computed from
    one by a statement that exchanges no data between threads.  The planner
    never lets an element loop read one; a collective's target, which the
    planner admits only when it is 0-d, ends the chain."""
    tiles = {b for b in tg_buffers if b.startswith(MAT_TILE)}
    out: set[str] = set()
    assigns = _assigns(body)
    changed = True
    while changed:
        changed = False
        for a in assigns:
            t = assign_target(a)
            if t is None or t in out:
                continue
            reads = names_read(a.value)
            if reads & tiles or (
                reads & out and not _cross_thread(a.value, tg_buffers)
            ):
                out.add(t)
                changed = True
    return out


def elementize(
    body: list[ast.stmt],
    tensor_dtypes: Mapping[str, torch.dtype],
    tg_buffers: frozenset[str],
    tg_size: Sequence[int] | None,
    fragment: FragmentLowering,
    registers: RegisterLowering,
    runtime_strides: Mapping[str, tuple[int, ...]] | None = None,
    taken: set[str] | None = None,
) -> list[ast.stmt]:
    """Move each store of a cooperative value into a loop over the
    cooperative tensor's elements; ``tensor_dtypes`` are the kernel's tensor
    parameters' dtypes, ``tg_buffers`` its threadgroup buffer names and
    ``tg_size`` its threadgroup's threads per axis.  ``fragment`` lowers
    fragment groups' ops, and ``registers`` ops that take operands in
    registers.  ``runtime_strides`` (``RUNTIME_STRIDES_GLOBAL``) feeds a
    refusal's :func:`stride_hint`, and ``taken``, the kernel's names, keeps a
    lane loop's copies apart from them (``lane_fold.LaneJam``).

    The loop binds the Scalar layout's thread of each element and re-runs the
    recomputed statements the store reads, in body order.  A collective's
    target (a leaf) is read as it stands: the loop's threads diverge, so a
    collective can't run there, and the planner admits such a value only when
    it is 0-d, the same on every thread.

    A fragment group's op becomes its fragment run (``fragment_mma``), and an
    op with register operands its register run (``mpp_registers``), whose
    operand loops re-run, by the same rules, the statements that compute each
    operand element.
    """
    groups: dict[str, ast.Call] = {}  # cooperative root -> its _helion_mpp_acc call
    alias: dict[str, str] = {}  # cooperative name -> root

    def scan(stmts: list[ast.stmt]) -> None:
        for s in stmts:
            if (assigned := _assigned(s)) is not None:
                t, v = assigned
                if isinstance(v, ast.Call) and call_name(v) == ACC:
                    groups[t] = v
                    alias[t] = t
                elif isinstance(v, ast.Call) and call_name(v) in (RUN, UPDATE):
                    alias[t] = alias[_node_name(v.args[0])]
                elif isinstance(v, ast.Name) and v.id in alias:
                    alias[t] = alias[v.id]
            if isinstance(s, (ast.For, ast.While, ast.If)):
                scan(s.body)
                scan(s.orelse)

    scan(body)
    if not groups:
        return body
    # Each fold's tensor (``_plan_fold``) to its product's, the other
    # tensor of its group: the fold's update reads both at each element.
    folds: dict[str, str] = {}
    for root, call in groups.items():
        if any(k.arg == "fold" for k in call.keywords):
            gid = ast.literal_eval(call.args[0])
            (folds[root],) = [
                r
                for r, c in groups.items()
                if r != root and ast.literal_eval(c.args[0]) == gid
            ]
            # One op: the same descriptor, element types and thread binding,
            # so the same layout; only the fill and the seed differ.
            other = groups[folds[root]]
            assert all(
                ast.dump(a) == ast.dump(b)
                for i, (a, b) in enumerate(zip(call.args, other.args, strict=True))
                if i not in (ACC_FILL, ACC_SEED)
            ), (ast.unparse(call), ast.unparse(other))
    # Each group's tensor to those of its layout class, itself included: the
    # same op type, so the same element at each index
    # (``_classify_partner_uses``).  Only the gid, the fill, the seed and the
    # carry source may differ.
    classes: dict[str, frozenset[str]] = {}
    keyed: dict[str, list[str]] = {}
    for root, call in groups.items():
        if root in folds or root in folds.values():
            continue
        key = ast.dump(
            ast.Call(
                call.func,
                [
                    a
                    for i, a in enumerate(call.args)
                    if i not in (0, ACC_FILL, ACC_SEED)
                ],
                [
                    k
                    for k in call.keywords
                    if k.arg not in ("rows", "carry", "split_int")
                ],
            )
        )
        keyed.setdefault(key, []).append(root)
    for roots in keyed.values():
        for root in roots:
            classes[root] = frozenset(roots)

    def gid_of(root: str) -> int:
        return ast.literal_eval(groups[root].args[0])

    # A staged vector's tile is written before the element loop that reads
    # it (an update's or a store's) and read only inside it, with a barrier
    # on each side, so its reads exchange nothing at the loop and are re-run
    # like any load.
    vec_bufs = frozenset(b for b in tg_buffers if b.startswith(VEC_TILE))
    tg_buffers = tg_buffers - vec_bufs
    vec_reads = {
        t
        for a in _assigns(body)
        if (t := assign_target(a)) and names_read(a.value) & vec_bufs
    }
    leaves = _collectives(body, tg_buffers) - set(alias)
    per_thread = _materialized(body, tg_buffers)
    bound = {_bind_name(b) for acc in groups.values() for b in _binds(acc)}
    # A fragment run binds its operands' K positions too (fragment_run_binds).
    bound |= {
        _bind_name(b)
        for a in _assigns(body)
        if call_name(a.value) == RUN
        for lowering in (fragment, registers)
        for side in lowering.run_binds(cast("ast.Call", a.value))
        for b in side
    }
    # A held value (``fragment_lines``) is written per element once, and
    # every statement computed from it is re-run per element.
    held = {
        t
        for a in _assigns(body)
        if call_name(a.value) == HOLD and (t := assign_target(a)) is not None
    }
    copies = _Copies(body, bound, set(alias), leaves, vec_reads | held)
    derived: dict[str, str] = {}  # recomputed name -> its cooperative root
    # A fragment plan's row values (``fragment_lines``): each line's name to
    # its row slots, its M block and the bindings that make a lane act as
    # the thread holding a row in the Scalar layout.
    lines: dict[str, tuple[int, int, list[ast.expr]]] = {}

    def line_loop(
        stmt: ast.stmt, layout: tuple[int, int, list[ast.expr]], seen: list[ast.stmt]
    ) -> ast.For:
        """``stmt``, which assigns or stores a line, in a loop over the row
        slots that re-runs the recomputed statements it reads."""
        rows, block_m, row_binds = layout
        binds: dict[str, ast.expr] = {}
        for b in row_binds:
            assert isinstance(b, ast.Tuple)
            binds[_bind_name(b)] = b.elts[1]
        head, _ = rerun(binds, names_read(stmt), [stmt], seen)
        target = assign_target(stmt)
        targets = [] if target is None else [target]
        loop = ast.For(
            target=ast.Name("_it", ast.Store()),
            iter=ast.Call(
                ast.Name(LINES, ast.Load()),
                [
                    ast.Constant(rows),
                    ast.Constant(block_m),
                    ast.List([ast.Constant(t) for t in targets], ast.Load()),
                    ast.Constant(target is None),
                ],
                [],
            ),
            body=[*head, copy.deepcopy(stmt)],
            orelse=[],
        )
        ast.fix_missing_locations(loop)
        return loop

    def line_layout(value: ast.Call) -> tuple[int, int, list[ast.expr]]:
        """A line marker's row slots, M block and row bindings, its last
        three arguments."""
        rows, block_m, row_binds = value.args[-3:]
        assert isinstance(row_binds, ast.List)
        return ast.literal_eval(rows), ast.literal_eval(block_m), row_binds.elts

    def frag_hoist(value: ast.Call, seen: list[ast.stmt]) -> ast.For:
        """The loop that builds a hoisted fragment operand before its loop,
        each element re-running the hoisted value's statements under the
        bindings of the thread that holds it, and 0 past a K tail's live
        length, as a run's computed operand (``fragment_mma.fragment_run``)."""
        src, *form, k_live, binds_arg = value.args
        assert isinstance(src, ast.Name) and isinstance(binds_arg, ast.List)
        binds: dict[str, ast.expr] = {}
        for b in binds_arg.elts:
            assert isinstance(b, ast.Tuple)
            binds[_bind_name(b)] = b.elts[1]
        element: ast.expr = ast.Name(src.id, ast.Load())
        if not (isinstance(k_live, ast.Constant) and k_live.value is None):
            kind = ast.literal_eval(form[-1])
            zero = (
                ast.Constant(0.0)
                if kind == "float"
                else ast.Call(
                    ast.Name("static_cast", ast.Load()),
                    [ast.Name(kind, ast.Load()), ast.Constant(0.0)],
                    [],
                )
            )
            element = ast.IfExp(
                ast.Compare(ast.Name("_e_k", ast.Load()), [ast.Lt()], [k_live]),
                element,
                zero,
            )
        put = ast.Expr(ast.Call(ast.Name(PUT, ast.Load()), [element], []))
        head, _ = rerun(binds, {src.id}, [src], seen)
        loop = ast.For(
            target=ast.Name("_it", ast.Store()),
            iter=ast.Call(ast.Name(FRAG_HOIST_LOOP, ast.Load()), form, []),
            body=float_selects([*head, put]),
            orelse=[],
        )
        ast.fix_missing_locations(loop)
        return loop

    def fenced(chosen: list[ast.stmt]) -> bool:
        """Whether an element-level loop re-runs a read of a staged vector's
        tile, which barriers on each side of the loop order."""
        return any(names_read(s) & vec_bufs for s in chosen)

    #: Each held value's root (:func:`hold_loop`).
    held_roots: dict[str, str] = {}

    def partner_keywords(root: str, body: list[ast.stmt]) -> list[ast.keyword]:
        """``partners=(...)``: the other cooperative tensors an element-level
        loop over ``root`` reads, at its slot index, directly or through a
        value held of one (:func:`hold_loop`)."""
        read = {n for x in body for n in names_read(x)}
        partners = sorted(
            (
                {alias[n] for n in read if n in alias}
                | {held_roots[n] for n in read if n in held_roots}
            )
            - {root}
            - set(folds.values())
        )
        assert set(partners) <= classes.get(root, frozenset()), (root, partners)
        if not partners:
            return []
        return [
            ast.keyword(
                "partners", ast.Tuple([ast.Constant(r) for r in partners], ast.Load())
            )
        ]

    def line_keywords(
        root: str, body: list[ast.stmt], chosen: list[ast.stmt]
    ) -> list[ast.keyword]:
        """A hold's or a line reduction's partners, and ``fenced=True`` when
        it re-runs a staged vector's read (``mpp_lines``)."""
        keywords = partner_keywords(root, body)
        if fenced(chosen):
            keywords.append(ast.keyword("fenced", ast.Constant(True)))
        return keywords

    def hold_loop(t: str, value: ast.Call, seen: list[ast.stmt]) -> ast.For:
        """The loop that writes a held value at each element a lane holds of
        its root, re-running what it is computed from; its name then reads
        that register at a consumer's element."""
        (src,) = value.args
        assert isinstance(src, ast.Name)
        root = derived.get(src.id, alias.get(src.id))
        assert root is not None, src.id
        derived[t] = root
        held_roots[t] = root
        binds = {_bind_name(b): b.elts[1] for b in _binds(groups[root])}
        put = ast.Expr(
            ast.Call(ast.Name(PUT, ast.Load()), [ast.Name(src.id, ast.Load())], [])
        )
        head, chosen = rerun(binds, {src.id}, [src], seen)
        loop = ast.For(
            target=ast.Name("_it", ast.Store()),
            iter=ast.Call(
                ast.Name(HOLD_LOOP, ast.Load()),
                [ast.Name(root, ast.Load()), ast.Constant(t)],
                line_keywords(root, head, chosen),
            ),
            body=[*head, put],
            orelse=[],
        )
        ast.fix_missing_locations(loop)
        return loop

    def line_reduce(t: str, value: ast.Call, seen: list[ast.stmt]) -> ast.For:
        """A row reduction: per row slot, a fold over the lane's elements of
        its root's row, each re-run at the element, ending in
        ``_helion_mpp_line_acc(value[, mask])``."""
        op, src, mask = value.args[:3]
        assert isinstance(src, ast.Name)
        root = derived.get(src.id, alias.get(src.id))
        assert root is not None, src.id
        binds = {_bind_name(b): b.elts[1] for b in _binds(groups[root])}
        acc_args: list[ast.expr] = [ast.Name(src.id, ast.Load())]
        if not (isinstance(mask, ast.Constant) and mask.value is None):
            acc_args.append(copy.deepcopy(mask))
        acc = ast.Expr(ast.Call(ast.Name(LINE_ACC, ast.Load()), acc_args, []))
        head, chosen = rerun(binds, names_read(acc), list(acc_args), seen)
        loop = ast.For(
            target=ast.Name("_it", ast.Store()),
            iter=ast.Call(
                ast.Name(LINE_RED, ast.Load()),
                [ast.Name(root, ast.Load()), copy.deepcopy(op), ast.Constant(t)],
                line_keywords(root, head, chosen),
            ),
            body=[*head, acc],
            orelse=[],
        )
        ast.fix_missing_locations(loop)
        return loop

    def roots_of(names: set[str]) -> set[str]:
        return {alias[n] for n in names if n in alias} | {
            derived[n] for n in names if n in derived
        }

    def process(stmts: list[ast.stmt], visible: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        seen = list(visible)
        for s in stmts:
            t, value = _assigned(s) or (None, None)
            if isinstance(value, ast.Call) and call_name(value) == RUN:
                copies.rewrite_run(value)
                lowering = next(
                    (x for x in (fragment, registers) if x.run_binds(value)), None
                )
                if lowering is not None:
                    # The op on fragments or register operands: its loop, then
                    # the result's name as a reference to the accumulator it
                    # updated.
                    assert t is not None
                    src = _node_name(value.args[0])
                    out.append(
                        lowering.run(
                            value,
                            groups[alias[src]],
                            lambda b, r, c: rerun(b, r, c, seen)[0],
                        )
                    )
                    alias_stmt = ast.Assign(
                        [ast.Name(t, ast.Store())], ast.Name(src, ast.Load())
                    )
                    ast.fix_missing_locations(alias_stmt)
                    out.append(alias_stmt)
                    seen.append(alias_stmt)
                    continue
            if isinstance(value, ast.Call) and call_name(value) == UPDATE:
                assert t is not None
                carry, new = (_node_name(a) for a in value.args)
                root = alias[carry]
                # The planner's update chain is a value path from the carry.
                assert derived.get(new) == root, (new, root)
                put = ast.Expr(
                    ast.Call(ast.Name(PUT, ast.Load()), [ast.Name(new, ast.Load())], [])
                )
                out.append(element_loop(root, put, seen))
                alias_stmt = ast.Assign(
                    [ast.Name(t, ast.Store())], ast.Name(carry, ast.Load())
                )
                ast.fix_missing_locations(alias_stmt)
                out.append(alias_stmt)
                continue
            if (
                (isinstance(value, ast.Call) and call_name(value) in (ACC, RUN))
                or (isinstance(value, ast.Name) and value.id in alias)
                or _is_materialize(s)
            ):
                out.append(s)
                seen.append(s)
                continue
            for snap in copies.take(s):
                read = names_read(snap) & lines.keys()
                if read:
                    lines[cast("str", assign_target(snap))] = lines[min(read)]
                    out.append(line_loop(snap, lines[min(read)], seen))
                else:
                    out.append(snap)
            if t is not None and isinstance(value, ast.Call):
                if call_name(value) == HOLD:
                    out.append(hold_loop(t, value, seen))
                    continue
                if call_name(value) == FRAG_HOIST:
                    out.append(frag_hoist(value, seen))
                    continue
                if call_name(value) == LINE_FILL:
                    lines[t] = line_layout(value)
                    fill = ast.Assign([ast.Name(t, ast.Store())], value.args[0])
                    ast.fix_missing_locations(fill)
                    out.append(line_loop(fill, lines[t], seen))
                    continue
                if call_name(value) == LINE_REDUCE:
                    lines[t] = line_layout(value)
                    out.append(line_reduce(t, value, seen))
                    continue
            roots = (
                roots_of(names_read(s))
                if not isinstance(s, (ast.For, ast.If))
                else set()
            )
            line_reads = (
                names_read(s) & lines.keys()
                if not isinstance(s, (ast.For, ast.If))
                else set()
            )
            if line_reads and not roots:
                # A line op (or a line's copy) or a line's store: run per
                # row slot.  The planner gives a line no other reader.
                layout = lines[min(line_reads)]
                if t is not None:
                    lines[t] = layout
                elif not _is_store(s):
                    raise metal_unsupported(
                        "a fragment row value reaches a use that needs it in the "
                        "Scalar layout"
                    )
                out.append(line_loop(s, layout, seen))
                continue
            # A fold's update reads its product's elements at its own.
            roots -= {folds[r] for r in roots if r in folds}
            if len(roots) > 1:
                # Partners' results, whose ops codegen keeps of one type
                # (``_class_spec``): the element loop runs over the first and
                # reads the others at its own index.
                first = min(roots, key=gid_of)
                assert roots <= classes.get(first, frozenset()), (
                    "partners' ops of different types",
                    roots,
                )
                roots = {first}
            if t is not None and roots:
                (derived[t],) = roots
                seen.append(s)
                continue
            if roots:
                if not (_is_store(s) or _is_stage(s)):
                    raise metal_unsupported(
                        "a cooperative MPP result reaches a use that needs it in "
                        "the Scalar layout without a materialization"
                    )
                (root,) = roots
                out.append(element_loop(root, s, seen))
                continue
            if isinstance(s, ast.For):
                loop_writes = _defines_all(s.body)
                # Mark names written anywhere in the loop body as redefined for
                # outer definitions so a pre-loop assignment is never replayed
                # past a loop-carried back-edge.
                s.body = process(
                    s.body,
                    [
                        *seen,
                        ast.For(
                            ast.Name("_", ast.Store()),
                            ast.Constant(0),
                            [
                                ast.Assign([ast.Name(w, ast.Store())], ast.Constant(0))
                                for w in sorted(loop_writes)
                            ],
                            [],
                        ),
                    ]
                    if loop_writes
                    else seen,
                )
            elif isinstance(s, ast.If):
                s.body = process(s.body, seen)
                s.orelse = process(s.orelse, seen)
            out.append(s)
            seen.append(s)
        return out

    def rerun(
        binds: Mapping[str, ast.expr],
        reads: set[str],
        checked: list[ast.AST],
        seen: list[ast.stmt],
    ) -> tuple[list[ast.stmt], list[ast.stmt]]:
        """The head of a loop over elements that binds ``binds`` and re-runs,
        in body order, the recomputed statements of ``seen`` that the names
        ``reads`` depend on, and those statements.  None of them, nor any
        node of ``checked``, may exchange data between threads."""
        # Per-name timeline of (seen_pos, stmt_or_None): stmt when uniquely
        # defined at that position, None when reassigned on this path or
        # defined inside a compound block (linear in recorded def events).
        history: dict[str, list[tuple[int, ast.stmt | None]]] = {}
        seen_top: set[str] = set()
        order = {id(s): i for i, s in enumerate(seen)}
        for i, s in enumerate(seen):
            if (t := assign_target(s)) is not None:
                entries = history.setdefault(t, [])
                if t in seen_top:
                    entries.append((i, None))
                elif not entries or t not in names_read(s):
                    # First definition, or a fresh unconditional overwrite
                    # after a finished sibling block / loop-body sentinel.
                    entries.append((i, s))
                seen_top.add(t)
            else:
                for name in _defines(s):
                    history.setdefault(name, []).append((i, None))
        chosen: dict[int, ast.stmt] = {}
        reassigned_uniform = copies.reassigned - copies.recomputed

        def need(name: str, at_pos: int) -> None:
            if name in per_thread:
                raise metal_unsupported(
                    f"an element loop over a cooperative MPP result reads {name}, "
                    "this thread's own element of a materialized MPP result"
                )
            # Re-run exactly the recomputed names; any other name holds one
            # value for every element of this thread and is read as it stands,
            # and a line is read at the element's row slot.
            if (
                name in binds
                or name in alias
                or name in lines
                or name in held
                or name not in copies.recomputed
            ):
                return
            entries = history.get(name)
            s: ast.stmt | None = None
            if entries:
                idx = bisect_left(entries, at_pos, key=operator.itemgetter(0)) - 1
                if idx >= 0:
                    s = entries[idx][1]
            if (
                s is None
                # ``_Copies.take`` skips snapshots for globally reassigned
                # targets, so only replay a globally reassigned sibling-local
                # definition when it reads no reassigned uniform name.
                or (
                    name in copies.reassigned
                    and bool(names_read(s) & reassigned_uniform)
                )
            ):
                # One definition of a reassigned name is not the value the
                # store read, and a definition outside the store's blocks
                # can't be re-run here.
                raise metal_unsupported(
                    f"a statement re-run per cooperative MPP element reads {name}, a "
                    "per-thread value the kernel reassigns or defines in another "
                    "block"
                )
            if id(s) not in chosen:
                chosen[id(s)] = s
                stmt_pos = order[id(s)]
                for r in names_read(s):
                    need(r, stmt_pos)

        end_pos = len(seen)
        for r in reads:
            need(r, end_pos)
        for s in [*chosen.values(), *checked]:
            if _cross_thread(s, tg_buffers):
                raise metal_unsupported(
                    "a statement re-run per cooperative MPP element holds a "
                    f"cross-thread operation: {ast.unparse(s)[:120]}"
                )
        head: list[ast.stmt] = [
            ast.Expr(
                ast.Call(
                    ast.Name(BIND, ast.Load()), [ast.Constant(n), copy.deepcopy(e)], []
                )
            )
            for n, e in binds.items()
        ]
        ordered = sorted(chosen.values(), key=lambda s: order[id(s)])
        return head + [copy.deepcopy(s) for s in ordered], ordered

    def element_loop(root: str, store_stmt: ast.stmt, seen: list[ast.stmt]) -> ast.stmt:
        binds = {_bind_name(b): b.elts[1] for b in _binds(groups[root])}
        last: ast.AST = store_stmt
        if isinstance(store_stmt, ast.Expr) and call_name(store_stmt.value) == PUT:
            assert isinstance(store_stmt.value, ast.Call)
            last = store_stmt.value.args[0]
        # A staging write's threadgroup tile is what it exists to write.
        checked = [] if _is_stage(store_stmt) else [last]
        loop_body, chosen = rerun(binds, names_read(store_stmt), checked, seen)
        rows = next((k.value for k in groups[root].keywords if k.arg == "rows"), None)
        if rows is not None:
            # Imported here: operand_elements imports this module.
            from .operand_elements import clamp_past_end

            mask, index, offset, end = ast.literal_eval(rows)
            loop_body = clamp_past_end(
                loop_body, mask, index, offset, binds, "_e_m", last=end - 1
            )
        loop_body.append(copy.deepcopy(store_stmt))
        iter_args: list[ast.expr] = [ast.Name(root, ast.Load())]
        if fenced(chosen):
            # Barriers on each side: after the vector's staging writes, and
            # before the next writes to its tile.
            iter_args.append(ast.Constant(True))
        keywords = partner_keywords(root, loop_body)
        return ast.For(
            target=ast.Name("_it", ast.Store()),
            iter=ast.Call(ast.Name(ELEMENTS, ast.Load()), iter_args, keywords),
            body=loop_body,
            orelse=[],
        )

    result = _pipeline_loads(
        _stage_early(
            _run_lane_loops_once(
                process(body, []),
                set(alias),
                tensor_dtypes,
                tg_buffers,
                tg_size,
                runtime_strides,
                taken,
            )
        ),
        tg_buffers,
        taken,
    )
    # The planner gives a staged vector only update and kept derived nodes
    # as readers, which run in element loops, between their barriers.
    assert not _scalar_reads(result) & vec_bufs
    return result


def _scalar_reads(stmts: list[ast.stmt]) -> set[str]:
    """The names statements read outside element loops."""
    out: set[str] = set()
    for s in stmts:
        if _is_elements(s):
            continue
        if isinstance(s, (ast.For, ast.If)):
            out |= names_read(s.iter if isinstance(s, ast.For) else s.test)
            out |= _scalar_reads([*s.body, *s.orelse])
        elif (
            isinstance(s, ast.Expr)
            and isinstance(s.value, ast.Call)
            and call_name(s.value) == STAGE
        ):
            # A staging write names its tile; it doesn't read it.
            out |= set().union(*map(names_read, s.value.args[1:]))
        else:
            out |= names_read(s)
    return out


def _binds(acc: ast.Call) -> list[ast.Tuple]:
    """``_helion_mpp_acc``'s ``[(name, expr), ...]`` virtual-thread bindings."""
    binds = acc.args[8]
    assert isinstance(binds, ast.List)
    return binds.elts  # pyrefly: ignore[bad-return]


def _bind_name(bind: ast.Tuple) -> str:
    name = bind.elts[0]
    assert isinstance(name, ast.Constant) and isinstance(name.value, str)
    return name.value


def _is_materialize(s: ast.stmt) -> bool:
    return isinstance(s, ast.Expr) and call_name(s.value) == MAT


def _is_coop_stmt(s: ast.stmt, coop: set[str]) -> bool:
    if _is_materialize(s) or _is_elements(s):
        return True
    if (assigned := _assigned(s)) is not None:
        value = assigned[1]
        return call_name(value) in (ACC, RUN) or (
            isinstance(value, ast.Name) and value.id in coop
        )
    if isinstance(s, (ast.For, ast.If)):
        return any(_is_coop_stmt(x, coop) for x in (*s.body, *s.orelse))
    return False


def _dead_code(stmts: list[ast.stmt]) -> list[ast.stmt]:
    """Drop pure assignments nothing reads: the statements an element loop
    moved leave their originals' inputs dead."""
    while True:
        live = set().union(*map(names_read, stmts))
        pruned = _prune(stmts, live)
        if pruned is None:
            return stmts
        stmts = pruned


def _prune(stmts: list[ast.stmt], live: set[str]) -> list[ast.stmt] | None:
    """``stmts`` without the assignments to names outside ``live``, or None
    when there are none."""
    out: list[ast.stmt] = []
    changed = False
    for s in stmts:
        t = assign_target(s)
        if t is not None and t not in live:
            assert isinstance(s, ast.Assign)
            if call_name(s.value) not in (ACC, RUN):
                changed = True
                continue
        if isinstance(s, (ast.For, ast.While, ast.If)) and not _is_elements(s):
            for field in ("body", "orelse"):
                pruned = _prune(getattr(s, field), live)
                if pruned is not None:
                    setattr(s, field, pruned)
                    changed = True
        out.append(s)
    return out if changed else None


def _is_run(s: ast.stmt) -> bool:
    assigned = _assigned(s)
    return assigned is not None and call_name(assigned[1]) == RUN


def _is_elements(s: ast.AST) -> TypeGuard[ast.For]:
    """Whether ``s`` is an element loop or a loop of a fragment run, whose
    bindings and definitions are private to it."""
    return isinstance(s, ast.For) and call_name(s.iter) in _ELEMENT_LOOPS


def _jam_lane_loop(
    loop: ast.For, coop: set[str], taken: set[str] | None = None
) -> LaneJam:
    """``lane_fold``'s jam of a lane loop around a cooperative op: each
    cooperative statement, an element loop included, runs once where it
    stands, and the Scalar work beside it runs per lane in body order."""

    def run_once(s: ast.stmt) -> set[str] | None:
        if isinstance(s, (ast.For, ast.If)) and not _is_elements(s):
            return None
        return names_read(s) if _is_coop_stmt(s, coop) else None

    jam = LaneJam(loop, run_once, taken)
    if (why := jam.blocked()) is not None:
        raise metal_unsupported(
            f"a lane loop around an MPP op {why}, which a copy of it per lane "
            "can't hold"
        )
    if reading := jam.lane_reading_units():
        raise metal_unsupported(
            "a cooperative MPP statement reads a lane-dependent name: "
            f"{sorted(set().union(*map(names_read, reading)) & jam.dependent)}"
        )
    return jam


def _split_schedulable(loop: ast.For, coop: set[str]) -> bool:
    """Whether ``_split_lane_loop`` takes the loop: one op directly in it,
    beside register statements, staging writes, fences and cooperative
    statements only, no accumulator seeded from a staged tile, which the
    split would move ahead of the lanes that write the tile, no lane fold
    (``lane_reduction`` emits them directly in the loop), whose readers need
    every lane of the same iteration folded first, and no staged vector
    written after the op (:func:`_vec_staged_after_op`) or per lane
    (:func:`_vec_staged_per_lane`)."""
    if sum(map(_is_run, loop.body)) != 1:
        return False
    for s in loop.body:
        assigned = _assigned(s)
        value = assigned[1] if assigned is not None else None
        if isinstance(value, ast.Call) and call_name(value) == LANE_FOLD:
            return False
        if isinstance(value, ast.Call) and call_name(value) == ACC:
            seed = value.args[-1]
            if not (isinstance(seed, ast.Constant) and seed.value is None):
                return False
        is_stage = (
            isinstance(s, ast.Expr)
            and isinstance(s.value, ast.Call)
            and call_name(s.value) in (STAGE, FENCE)
        )
        if not (
            _is_run(s)
            or is_stage
            or assign_target(s) is not None
            or _is_coop_stmt(s, coop)
        ):
            return False
    return not _vec_staged_after_op(loop) and not _vec_staged_per_lane(loop)


def _is_vec_stage(s: ast.stmt) -> bool:
    """Whether ``s`` writes a staged vector's tile."""
    return (
        isinstance(s, ast.Expr)
        and isinstance(s.value, ast.Call)
        and call_name(s.value) == STAGE
        and _node_name(s.value.args[0]).startswith(VEC_TILE)
    )


def _vec_staged_after_op(loop: ast.For) -> bool:
    """Whether a staged vector's write follows the op: the split would move
    it ahead of the op, before the lane-invariant statements after the op
    that it may read, where the jam keeps body order."""
    at = next(i for i, s in enumerate(loop.body) if _is_run(s))
    return any(map(_is_vec_stage, loop.body[at + 1 :]))


def _vec_staged_per_lane(loop: ast.For) -> bool:
    """Whether a staged vector's write reads the loop's lane or a name a
    lane-variant statement assigns, as in a lane loop over M or N moved into
    its K loop (:func:`_sink_lane_loop`): the split runs its lane loop after
    the statements before the op that read the vector (an update's element
    loop), so the vector must be the same in every lane."""
    variant = {cast("ast.Name", loop.target).id}
    for s in loop.body:
        if (t := assign_target(s)) is not None and names_read(s) & variant:
            variant.add(t)
    return any(_is_vec_stage(s) and names_read(s) & variant for s in loop.body)


def _split_lane_loop(loop: ast.For, lane: str, coop: set[str]) -> list[ast.stmt]:
    """Split a lane loop at the MPP op it holds directly (its device loop's
    K tile, whose lanes compute the op's staged operands), as
    ``lane_reduction``'s ``LaneSplit`` does at its cross-lane point: the
    lane-variant statements run in one lane loop before the op, in body
    order, and the others run once, before the op if they precede it and
    after it otherwise.

    A statement is lane-variant if it reads the lane or a name an earlier
    lane-variant statement assigns.  A lane-variant name read at or before
    its assignment is carried from one lane to the next, which one register
    can't hold per lane, so it is rejected.  A lane-invariant statement then
    reads no lane-variant name, so running it once gives the value every
    lane computed.

    Only register statements, staging writes, fences and cooperative
    statements move: with no store in the body, no load can see the
    reordering (the op writes no device memory, and only the op reads a
    staged tile).  A fence reads no lane, so it runs once before the lane
    loop, ahead of every load it orders.  A lane-variant statement after the
    op moves before it, which is sound because the op reads none of its
    names.  Such a statement may read a value assigned after the op, a read
    of an in-loop materialization of the op's result, and then compute it
    stale; nothing consumes that: a store is rejected, a carry is rejected
    here, and the split never sees a lane fold.
    """
    assert _split_schedulable(loop, coop)
    (at,) = [i for i, s in enumerate(loop.body) if _is_run(s)]
    others = [s for i, s in enumerate(loop.body) if i != at]
    variant_names = {lane}
    read: set[str] = set()
    for s in others:
        reads = names_read(s)
        read |= reads
        if (t := assign_target(s)) is not None and reads & variant_names:
            if t in read:
                raise metal_unsupported(
                    f"a lane loop around an MPP op carries {t} across lanes, which "
                    "a copy of it per lane can't hold"
                )
            variant_names.add(t)
    before: list[ast.stmt] = []
    lanes: list[ast.stmt] = []
    after: list[ast.stmt] = []
    for i, s in enumerate(loop.body):
        if i == at:
            continue
        if names_read(s) & variant_names:
            # The lane loop runs after every lane-invariant statement before
            # the op, an update's element loop among them, so a staged
            # vector's writes must not vary per lane: its value is over the
            # tile's M or N blocks, not K, which it would be if it read the
            # K lane.
            assert not _is_vec_stage(s), (
                "a staged vector's tile written per lane of the op's K tile"
            )
            lanes.append(s)
        else:
            (before if i < at else after).append(s)
    if lanes:
        before.append(ast.For(loop.target, loop.iter, lanes, [], None))
    return [*before, loop.body[at], *after]


#: The most copies a staging nest is unrolled into to issue its loads early.
_PIPELINE_COPIES = 16


def _pipeline_loads(
    stmts: list[ast.stmt], tg_buffers: frozenset[str], taken: set[str] | None
) -> list[ast.stmt]:
    """Issue the device loads of an MPP K loop's staging nests early, so
    each overlaps the ops and register work before its staging writes
    (software-pipelined staging).  In a loop over K tiles (``tl.range``)
    whose body stages operands in nests of lane loops (a computed K and V
    of attention) around its ops, each nest is unrolled into its copies,
    and each copy's loads (with the index arithmetic they read) move:
    the second and later nests' to right after the nest before them, the
    first nest's to after the last one, for the next K tile, with the
    first tile's loaded ahead of the loop.  So one nest's loads are in
    flight at a time, in registers only from the previous nest's writes to
    their own.  It takes a loop of two nests or more, each before an op.
    Only device loads of tensors the kernel never stores move, each its
    statement's whole value, and only when what they read is the K loop's
    index, the copy's own lane arithmetic, names assigned before the loop
    or a literal the body assigns once, not a threadgroup or cross-thread
    value; the first nest's only when each load at the K index is masked
    below the loop's end (:func:`_bounded_on`).  A copy's names keep apart
    from *taken*, the kernel's names (:func:`_unroll_nest_apart`)."""
    stored = {_store_tensor(x) for s in stmts for x in _stmts(s) if _is_store(x)}
    # The copies' names a later K loop keeps apart from, besides *taken*: a
    # set of its own, so the lane passes after this one don't see them.
    apart = None if taken is None else set(taken)
    return _pipeline_body(stmts, stored, tg_buffers, apart, frozenset())


def _pipeline_body(
    stmts: list[ast.stmt],
    stored: set[str],
    tg_buffers: frozenset[str],
    taken: set[str] | None,
    declared: frozenset[str],
) -> list[ast.stmt]:
    """*stmts* with their K loops pipelined; *declared*, the names declared
    in the scopes around them (:func:`_pipeline_loop`)."""
    out: list[ast.stmt] = []
    for s in stmts:
        if isinstance(s, (ast.For, ast.While, ast.If)) and not _is_elements(s):
            # A loop declares its variable in its own block.
            inner = (
                declared | _defines(s.target) if isinstance(s, ast.For) else declared
            )
            s.body = _pipeline_body(s.body, stored, tg_buffers, taken, inner)
            s.orelse = _pipeline_body(s.orelse, stored, tg_buffers, taken, declared)
        if (
            isinstance(s, ast.For)
            and (piped := _pipeline_loop(s, stored, tg_buffers, taken, declared))
            is not None
        ):
            out.extend(piped)
        else:
            out.append(s)
        declared |= _always_defines(s)
    return out


def _k_range(loop: ast.For) -> tuple[ast.expr, ast.expr, ast.expr] | None:
    """``(start, end, step)`` of a ``for v in tl.range(start, end, step)``
    loop."""
    it = loop.iter
    if not (
        isinstance(it, ast.Call)
        and isinstance(it.func, ast.Attribute)
        and isinstance(it.func.value, ast.Name)
        and it.func.value.id == "tl"
        and it.func.attr == "range"
        and len(it.args) == 3
        and isinstance(loop.target, ast.Name)
    ):
        return None
    return it.args[0], it.args[1], it.args[2]


def _lane_extent(loop: ast.For) -> tuple[ast.expr, int, int] | None:
    """``(start, extent, step)`` of a staging lane loop ``range(extent)`` or
    a dealt one ``range(tid[a], extent, n)``, literal extent and step."""
    if not is_lane_loop(loop):
        return None
    args = cast("ast.Call", loop.iter).args
    if len(args) == 1:
        start, stop, step = ast.Constant(0), args[0], ast.Constant(1)
    elif len(args) == 3:
        start, stop, step = args
    else:
        return None
    if not (
        isinstance(stop, ast.Constant)
        and isinstance(stop.value, int)
        and isinstance(step, ast.Constant)
        and isinstance(step.value, int)
        and step.value > 0
        and stop.value % step.value == 0
    ):
        return None
    return start, stop.value, step.value


class _Renamer(ast.NodeTransformer):
    def __init__(self, names: Mapping[str, str]) -> None:
        self.names = names

    def visit_Name(self, node: ast.Name) -> ast.Name:
        new = self.names.get(node.id)
        return ast.Name(new, node.ctx) if new is not None else node


def _unroll_nest_apart(
    nest: ast.For, j: int, taken: set[str] | None
) -> list[ast.stmt] | None:
    """:func:`_unroll_nest` of a K loop's ``j``-th staging nest, tagged
    ``p<j>u``, or ``p<j>_<k>u`` for the first ``k`` whose copies assign no
    name in *taken*: the kernel's names and the copies of the K loops
    pipelined before."""
    tags = itertools.chain([f"p{j}u"], (f"p{j}_{k}u" for k in itertools.count()))
    for tag in tags:
        flat = _unroll_nest(nest, tag, {})
        if flat is None or not _stored_names_of(flat) & (taken or set()):
            return flat
    raise AssertionError("unreachable")


def _stored_names_of(stmts: list[ast.stmt]) -> set[str]:
    """The names *stmts* assign."""
    return set().union(*(_stored_names(x) for x in stmts))


def _unroll_nest(
    loop: ast.For, tag: str, outer: dict[str, str], copies: int = 1
) -> list[ast.stmt] | None:
    """The copies of a staging lane-loop nest as straight-line statements,
    every name it assigns renamed per copy (``<name>__<tag><copy>``), or
    None for a nest of anything but assignments, staging writes and lane
    loops of literal extents, or of more than ``_PIPELINE_COPIES`` copies
    in all (*copies*: those of the loops around *loop*), or with an inner
    lane loop that assigns a name its parent's copy has bound: the rolled
    loop carries such a value from lane to lane and out of the inner loop,
    converted to the type of its first declaration, where each copy names
    its own."""
    rng = _lane_extent(loop)
    if rng is None:
        return None
    start, stop, step = rng
    copies *= stop // step
    if copies > _PIPELINE_COPIES:
        return None
    target = cast("ast.Name", loop.target).id
    out: list[ast.stmt] = []
    for t in range(stop // step):
        names = dict(outer)
        lane = f"{target}__{tag}{t}"
        out.append(
            ast.Assign(
                [ast.Name(lane, ast.Store())],
                ast.BinOp(
                    _Renamer(names).visit(_plain_copy(start)),
                    ast.Add(),
                    ast.Constant(step * t),
                ),
            )
        )
        names[target] = lane
        for x in loop.body:
            if isinstance(x, ast.For):
                if _stored_names(x) & names.keys():
                    return None
                inner = _unroll_nest(x, f"{tag}{t}_", names, copies)
                if inner is None:
                    return None
                out += inner
            elif (assigned := _assigned(x)) is not None:
                if any(
                    isinstance(c, ast.Call) and call_name(c) == LANE_FOLD
                    for c in ast.walk(assigned[1])
                ):
                    # A fold over the loop's lanes needs the loop.
                    return None
                value = _Renamer(names).visit(_plain_copy(assigned[1]))
                new = f"{assigned[0]}__{tag}{t}"
                names[assigned[0]] = new
                out.append(ast.Assign([ast.Name(new, ast.Store())], value))
            elif isinstance(x, ast.Expr) and call_name(x.value) == STAGE:
                out.append(ast.Expr(_Renamer(names).visit(_plain_copy(x.value))))
            else:
                return None
        if len(out) > 64 * _PIPELINE_COPIES:
            return None
    return out


def _stored_names(node: ast.AST) -> set[str]:
    """The names *node* assigns anywhere in it, without its loops' targets,
    which each loop binds anew."""
    targets = {id(n.target) for n in ast.walk(node) if isinstance(n, ast.For)}
    return {
        n.id
        for n in ast.walk(node)
        if isinstance(n, ast.Name)
        and isinstance(n.ctx, ast.Store)
        and id(n) not in targets
    }


def _load_slices(
    flat: list[ast.stmt], stored: set[str], tg_buffers: frozenset[str]
) -> tuple[list[ast.stmt], set[int]] | None:
    """The statements of an unrolled nest its movable loads need, in order
    (each load of a tensor nothing stores, and the assignments it reads),
    and the indices of the loads in it.  None when a load's tensor is
    stored, a load is part of a larger value, a statement of the slice
    reads a threadgroup or cross-thread value, or the nest loads
    nothing."""
    defs: dict[str, list[int]] = {}
    for i, x in enumerate(flat):
        if (a := _assigned(x)) is not None:
            defs.setdefault(a[0], []).append(i)
    loads: set[int] = set()
    for i, x in enumerate(flat):
        assigned = _assigned(x)
        if assigned is None:
            continue
        load = tl_load(assigned[1])
        if any(n is not load and tl_load(n) is not None for n in ast.walk(assigned[1])):
            # A load inside a larger value or another load's arguments.
            return None
        if load is None:
            continue
        if pointer_base(load.args[0]) in stored:
            return None
        loads.add(i)
    if not loads:
        return None
    need: set[int] = set()
    work = sorted(loads)
    while work:
        i = work.pop()
        if i in need:
            continue
        need.add(i)
        for n in names_read(flat[i]):
            # The assignment the read sees: the last one before it.
            before = [j for j in defs.get(n, ()) if j < i]
            if before:
                work.append(before[-1])
    sl = [flat[i] for i in sorted(need)]
    if any(
        (a := _assigned(x)) is not None and _cross_thread(a[1], tg_buffers) for x in sl
    ):
        return None
    return sl, loads


def _uncast(expr: ast.expr) -> ast.expr:
    """*expr* without the ``static_cast`` calls around it."""
    while (
        isinstance(expr, ast.Call)
        and call_name(expr) == "static_cast"
        and len(expr.args) == 2
    ):
        expr = expr.args[1]
    return expr


def _bounded_on(sl: list[ast.stmt], var: str, end: ast.expr) -> bool:
    """Whether every load of *sl* whose address reads the K loop's index
    *var* (through the slice's assignments) has a mask with a conjunct
    ``i < end`` of the loop's *end* and an index ``i = var + l`` the address
    reads, ``l`` a lane offset, non-negative by its form (sums and products
    of thread ids, lane offsets and non-negative literals): issued for the
    next K tile, ``i`` is then past *end* where that tile is.  Such a load,
    or one ahead of a loop that may not run, may otherwise read past its
    tensor; a load of whole tiles has no such bound (its loop's tiles all
    lie inside the range)."""
    on_k = {var}
    advancing: set[str] = set()
    lanes: set[str] = set()
    defs: dict[str, ast.expr] = {}
    # Only a name the slice assigns once has one value to judge by.
    times: dict[str, int] = {}
    for x in sl:
        if (a := _assigned(x)) is not None:
            times[a[0]] = times.get(a[0], 0) + 1

    def lane_offset(e: ast.expr) -> bool:
        """Whether ``e`` is non-negative by its form: sums and products of
        thread ids, lane offsets and non-negative literals."""
        e = _uncast(e)
        if isinstance(e, ast.Constant):
            return isinstance(e.value, int) and e.value >= 0
        if isinstance(e, ast.Name):
            return e.id in lanes
        if isinstance(e, ast.Subscript):
            return isinstance(e.value, ast.Name) and e.value.id == "tid"
        return (
            isinstance(e, ast.BinOp)
            and isinstance(e.op, (ast.Add, ast.Mult))
            and lane_offset(e.left)
            and lane_offset(e.right)
        )

    def bounds(test: ast.expr, index: set[str], seen: frozenset[str]) -> bool:
        """Whether ``test`` has a conjunct ``i < end`` of a name ``i`` in
        ``index``, through the names it reads (``seen``: those on the way)."""
        if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
            return any(bounds(v, index, seen) for v in test.values)
        if isinstance(test, ast.BinOp) and isinstance(test.op, ast.BitAnd):
            return bounds(test.left, index, seen) or bounds(test.right, index, seen)
        if isinstance(test, ast.Name) and test.id in defs and test.id not in seen:
            return bounds(defs[test.id], index, seen | {test.id})
        left = _uncast(test.left) if isinstance(test, ast.Compare) else None
        return (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Lt)
            and isinstance(left, ast.Name)
            and left.id in index & advancing
            and ast.dump(_uncast(test.comparators[0])) == ast.dump(_uncast(end))
        )

    for x in sl:
        assigned = _assigned(x)
        if assigned is None:
            continue
        name, value = assigned
        load = tl_load(value)
        if load is not None and (index := names_read(load.args[0]) & on_k):
            # The bound is on an index the address reads itself.
            masked = load_mask_other(load)
            if masked is None or not bounds(masked[0], index, frozenset()):
                return False
        if names_read(value) & on_k:
            on_k.add(name)
        if times[name] != 1:
            continue
        sum_ = _uncast(value)
        if isinstance(sum_, ast.BinOp) and isinstance(sum_.op, ast.Add):
            sides = [_uncast(sum_.left), _uncast(sum_.right)]
            for a, b in (sides, sides[::-1]):
                if isinstance(a, ast.Name) and a.id == var and lane_offset(b):
                    advancing.add(name)
        if lane_offset(value):
            lanes.add(name)
        defs[name] = value
    return True


def _pipeline_loop(
    loop: ast.For,
    stored: set[str],
    tg_buffers: frozenset[str],
    taken: set[str] | None,
    declared: frozenset[str] = frozenset(),
) -> list[ast.stmt] | None:
    """:func:`_pipeline_loads` of one K loop: the statements that replace
    it (the first nest's loads of the first tile, then the loop), or None.
    *declared* are the names declared in the scopes around the loop."""
    k = _k_range(loop)
    if k is None:
        return None
    start, end, step = k
    var = cast("ast.Name", loop.target).id
    nests = [
        i
        for i, s in enumerate(loop.body)
        if isinstance(s, ast.For)
        and is_lane_loop(s)
        and any(_is_stage(x) for x in _stmts(s))
        and any(tl_load(n) is not None for n in ast.walk(s))
    ]
    # Two nests or more, each before an op: one nest's loads then overlap
    # the op before the next nest (K's and V's in attention).
    if len(nests) < 2 or not all(
        any(map(_is_run, loop.body[a + 1 : b]))
        for a, b in zip(nests, [*nests[1:], len(loop.body)], strict=True)
    ):
        return None
    # Names the loop body assigns outside the nests: what a moved load may
    # read of them is a literal only.
    nest_set = set(nests)
    # The copies rename what a nest assigns, so nothing outside the nest may
    # read it: not a later statement, nor the next iteration.
    live_out = _exposed(loop.body)
    for i in nests:
        if _defines(loop.body[i]) & (live_out | _exposed(loop.body[i + 1 :])):
            return None
    # A literal the body assigns once and reads only after: its copy ahead
    # of where the loads move gives them the value they read.
    literal: dict[str, ast.stmt] = {}
    assigned_in_body: set[str] = set()
    times: dict[str, int] = {}
    for i, s in enumerate(loop.body):
        for n in _defines(s):
            times[n] = times.get(n, 0) + 1
        if i in nest_set:
            continue
        assigned_in_body.update(_defines(s))
        if (a := _assigned(s)) is not None and isinstance(a[1], ast.Constant):
            literal[a[0]] = s
    # A name declared around the K loop, or the K index itself, is no
    # literal: the rolled body assigns it into that declaration, in its type.
    literal = {
        n: s
        for n, s in literal.items()
        if times[n] == 1 and n not in live_out and n not in declared and n != var
    }
    # A nest that assigns a name declared around it (before the K loop, or
    # before the nest in the K body) assigns into that declaration in the
    # rolled loop, in its type, and carries the value from lane to lane and
    # out, where each copy names its own.
    for i in nests:
        around = declared | {var} | set().union(*map(_always_defines, loop.body[:i]))
        if _stored_names(loop.body[i]) & around:
            return None
    unrolled: dict[int, list[ast.stmt]] = {}
    slices: dict[int, list[ast.stmt]] = {}
    load_ids: dict[int, set[int]] = {}
    consts: dict[int, list[ast.stmt]] = {}
    for j, i in enumerate(nests):
        flat = _unroll_nest_apart(cast("ast.For", loop.body[i]), j, taken)
        if flat is None:
            return None
        found = _load_slices(flat, stored, tg_buffers)
        if found is None:
            return None
        sl, loads = found
        # A slice assigns each name once: a statement of it that isn't a load
        # runs again in place, which would see a later assignment's value,
        # and a second load of a name, moved, would overwrite the first.
        in_slice = collections.Counter(n for x in sl for n in _defines(x))
        if any(k > 1 for k in in_slice.values()):
            return None
        # A slice statement that reassigns a name an earlier statement outside
        # the slice assigned would declare it ahead in its own type, where the
        # rolled loop converts into the first assignment's, and a moved load
        # would overwrite a value a statement that stays still reads.
        in_sl = {id(x) for x in sl}
        assigned_before: set[str] = set()
        for x in flat:
            if id(x) in in_sl:
                if _defines(x) & assigned_before:
                    return None
            else:
                assigned_before |= _defines(x)
        reads = set().union(*map(names_read, sl)) - set().union(*map(_defines, sl))
        outside = reads & assigned_in_body
        if outside - set(literal):
            return None
        unrolled[i], slices[i], load_ids[i] = flat, sl, loads
        consts[i] = [_plain_copy(literal[n]) for n in sorted(outside)]

    def at(sl: list[ast.stmt], index: ast.expr) -> list[ast.stmt]:
        return [cast("ast.stmt", _substitute(_plain_copy(x), var, index)) for x in sl]

    first = nests[0]
    if not _bounded_on(slices[first], var, end):
        return None
    body: list[ast.stmt] = []
    for i, s in enumerate(loop.body):
        if i not in nest_set:
            body.append(s)
            continue
        flat = unrolled[i]
        body += [x for n, x in enumerate(flat) if n not in load_ids[i]]
        later = [m for m in nests if m > i]
        if later:
            nxt = later[0]
            body += _plain_copy(consts[nxt] + slices[nxt])
        else:
            # The first nest's loads of the next K tile.
            nxt_index = ast.BinOp(
                ast.Name(var, ast.Load()), ast.Add(), _plain_copy(step)
            )
            body += consts[first] + at(slices[first], nxt_index)
    loop.body = body
    # The prologue reads the literals the first nest's loads read as their
    # values: assigned there, they would be declared at the K loop's scope,
    # which the rolled loop declares them in its body's.
    first_tile = _plain_copy(slices[first])
    for literal_stmt in consts[first]:
        assigned = _assigned(literal_stmt)
        assert assigned is not None
        first_tile = [
            cast("ast.stmt", _substitute(x, assigned[0], assigned[1]))
            for x in first_tile
        ]
    prologue = at(first_tile, _plain_copy(start))
    if taken is not None:
        # A later K loop's copies keep apart from these (its prologue
        # declares them at this loop's scope).
        taken |= set().union(*map(_stored_names_of, unrolled.values()))
    return [*prologue, loop]


def _substitute(node: ast.AST, name: str, value: ast.expr) -> ast.AST:
    """*node* with each read of *name* replaced by *value*."""

    class Sub(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.expr:
            if isinstance(node.ctx, ast.Load) and node.id == name:
                return _plain_copy(value)
            return node

    return Sub().visit(node)


def _plain_copy(node: _T) -> _T:
    """A deep copy of an AST as plain ``ast`` nodes: Helion's extended nodes
    take only keyword arguments, which ``copy.deepcopy`` doesn't pass."""
    if isinstance(node, list):
        return cast("_T", [_plain_copy(x) for x in node])
    if not isinstance(node, ast.AST):
        return node
    base = next(c for c in type(node).__mro__ if getattr(ast, c.__name__, None) is c)
    new = base(
        **{f: _plain_copy(getattr(node, f)) for f in node._fields if hasattr(node, f)}
    )
    for attr in ("lineno", "col_offset", "end_lineno", "end_col_offset"):
        if hasattr(node, attr):
            setattr(new, attr, getattr(node, attr))
    return cast("_T", new)


def _stage_early(stmts: list[ast.stmt]) -> list[ast.stmt]:
    """Move each element loop that stages an op's operand from a
    cooperative tensor's elements (P of attention, staged from the QK
    product's) above the line reductions before it (``mpp_lines``), as far
    as the statements it reads allow: past row values in registers
    (``fragment_lines``' line loops and line reductions), element loops that
    update another cooperative tensor and pure assignments that don't touch
    what it reads or writes.  Its tile's writes then precede the barrier of
    a line reduction's exchange, which makes them visible to the op's run
    (``msl_ast_walker.EmitState.tg_written``): the op needs no barrier of its
    own, unless that reduction is a sum whose exchange moves past its loop
    (``mpp_lines.defer_line_sums``).  A loop with no line reduction to pass
    stays where it is."""
    out: list[ast.stmt] = []
    for s in stmts:
        if isinstance(s, (ast.For, ast.While, ast.If)) and not _is_elements(s):
            s.body = _stage_early(s.body)
            s.orelse = _stage_early(s.orelse)
        if not _is_stage_loop(s):
            out.append(s)
            continue
        reads = names_read(s)
        (tile,) = _stage_tiles(s)
        at = len(out)
        while at and (defined := _passable(out[at - 1])) is not None:
            if defined & reads or tile in names_read(out[at - 1]):
                break
            at -= 1
        # Up past the nearest line reduction only: no farther move shares
        # another barrier.
        reductions = [
            i
            for i in range(at, len(out))
            if isinstance(x := out[i], ast.For) and call_name(x.iter) == LINE_RED
        ]
        out.insert(reductions[-1] if reductions else len(out), s)
    return out


def _is_stage_loop(s: ast.stmt) -> TypeGuard[ast.For]:
    """Whether ``s`` is an element loop whose only effect is staging an
    operand into one threadgroup tile."""
    if not (isinstance(s, ast.For) and call_name(s.iter) == ELEMENTS):
        return False
    return len(_stage_tiles(s)) == 1 and all(
        _is_stage(x)
        or (isinstance(x, ast.Expr) and call_name(x.value) == BIND)
        or _assigned(x) is not None
        for x in s.body
    )


def _stage_tiles(loop: ast.For) -> set[str]:
    """The tiles an element loop's staging writes write."""
    return {
        _node_name(x.value.args[0])
        for x in loop.body
        if isinstance(x, ast.Expr) and isinstance(x.value, ast.Call) and _is_stage(x)
    }


def _passable(s: ast.stmt) -> set[str] | None:
    """What a statement that a staging element loop may move above
    (:func:`_stage_early`) defines, or None when the loop may not move
    above it: a line loop that stores nothing, a line reduction, a hold, an
    element loop that updates its cooperative tensor, or an assignment
    without calls."""
    if isinstance(s, ast.For) and isinstance(s.iter, ast.Call):
        name = call_name(s.iter)
        if name == LINES and not ast.literal_eval(s.iter.args[3]):
            return _line_targets(s)
        if name == LINE_RED:
            return {ast.literal_eval(s.iter.args[2])}
        if name == HOLD_LOOP:
            return {ast.literal_eval(s.iter.args[1])}
        if name == ELEMENTS and all(
            (isinstance(x, ast.Expr) and call_name(x.value) in (BIND, PUT))
            or _assigned(x) is not None
            for x in s.body
        ):
            return {_node_name(s.iter.args[0])}
        return None
    assigned = _assigned(s)
    if assigned is None or any(
        isinstance(x, ast.Call)
        and not (isinstance(x.func, ast.Name) and x.func.id in PURE_CALLS)
        for x in ast.walk(assigned[1])
    ):
        return None
    return {assigned[0]}


def _is_line_loop(s: ast.stmt) -> TypeGuard[ast.For]:
    """Whether ``s`` is a line loop (``LINES``), which assigns its targets'
    row slots for the statements after it."""
    return isinstance(s, ast.For) and call_name(s.iter) == LINES


def _line_store(s: ast.For) -> bool:
    """Whether a line loop stores its row values rather than filling lines."""
    assert isinstance(s.iter, ast.Call)
    return bool(ast.literal_eval(s.iter.args[3]))


def _line_targets(s: ast.For) -> set[str]:
    """The lines a line loop assigns."""
    assert isinstance(s.iter, ast.Call)
    return set(ast.literal_eval(s.iter.args[2]))


def _defines(s: ast.AST) -> set[str]:
    """The names a statement leaves assigned for the statements after it:
    every name it assigns, nested bodies included, except inside an element
    loop, whose definitions are private to it (as in :func:`names_read`)."""
    if _is_elements(s):
        return set()
    if isinstance(s, ast.Name):
        return {s.id} if isinstance(s.ctx, ast.Store) else set()
    return set().union(*map(_defines, ast.iter_child_nodes(s)))


def _loaded(s: ast.AST) -> set[str]:
    """The names the pointers of a statement's ``tl.load`` calls read."""
    return set().union(
        *(names_read(load.args[0]) for node in ast.walk(s) if (load := tl_load(node)))
    )


def _stmts(s: ast.stmt) -> list[ast.stmt]:
    return [x for x in ast.walk(s) if isinstance(x, ast.stmt)]


def _store_tensor(s: ast.stmt) -> str:
    """The tensor a ``tl.store(tensor + offset, ...)`` writes."""
    assert isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
    tensor = pointer_base(s.value.args[0])
    assert tensor is not None
    return tensor


def _exposed(body: list[ast.stmt]) -> set[str]:
    """The names ``body`` reads before it assigns them, in body order, a
    nested loop's or ``if``'s own reads after their own assignments
    excepted (a nested loop's reads of names its later statements assign
    count: they carry across its iterations).  Only an assignment made on
    every path counts as made (:func:`_always_defines`)."""
    seen: set[str] = set()
    exposed: set[str] = set()
    for s in body:
        if isinstance(s, ast.For) and not _is_elements(s):
            inner = _exposed(s.body) - _defines(s.target)
            exposed |= (names_read(s.iter) | inner) - seen
        elif isinstance(s, ast.If):
            inner = _exposed(s.body) | _exposed(s.orelse)
            exposed |= (names_read(s.test) | inner) - seen
        else:
            exposed |= names_read(s) - seen
        seen |= _always_defines(s)
    return exposed


def _always_defines(s: ast.stmt) -> set[str]:
    """The names ``s`` assigns on every path through it: those both branches
    of an ``if`` assign, none of a loop's, which may run no iteration."""
    if isinstance(s, ast.If):
        return set().union(*map(_always_defines, s.body)) & set().union(
            *map(_always_defines, s.orelse)
        )
    if isinstance(s, (ast.For, ast.While)):
        return set()
    return _defines(s)


def _body_outputs(body: list[ast.stmt]) -> list[set[str]]:
    """The names each statement of ``body`` leaves assigned for the others:
    every name a simple statement assigns, and of a loop's or an ``if``'s
    only those an earlier statement assigned too or that it reads before it
    assigns them (carried through it).  A name a nested body assigns first
    is that block's own variable in the emitted MSL, which declares it there:
    a nested lane loop's index and mask, though a later loop reuses the
    name, are not the earlier loop's results."""
    out: list[set[str]] = []
    before: set[str] = set()
    for s in body:
        defs = _defines(s)
        if isinstance(s, (ast.For, ast.If)) and not _is_elements(s):
            defs = defs & (before | _exposed([s]))
        out.append(defs)
        before |= _defines(s)
    return out


def _carried(body: list[ast.stmt]) -> set[str]:
    """The names a loop body reads before it assigns them in the same
    iteration: the values its iterations carry."""
    return _exposed(body) & set().union(*map(_defines, body))


def _variant_names(stmts: list[ast.stmt], lane: str, coop: set[str]) -> set[str]:
    """The lane-variant names of a lane loop's body, statement by statement
    through its nested loops and ``if``s: the lane, and to a fixpoint every
    name a statement assigns when it reads a lane-variant name or runs under
    a loop or an ``if`` whose bounds or test read one.  A cooperative value
    (``coop``) is held by its op's layout, not per lane, so it is not."""
    variant = {lane}
    changed = True

    def add(names: set[str]) -> None:
        nonlocal changed
        new = names - coop - variant
        if new:
            variant.update(new)
            changed = True

    def visit(ss: list[ast.stmt], under: bool) -> None:
        for s in ss:
            if isinstance(s, ast.For) and not _is_elements(s):
                inner = under or bool(names_read(s.iter) & variant)
                if inner:
                    add(_defines(s.target))
                visit(s.body, inner)
            elif isinstance(s, ast.If):
                inner = under or bool(names_read(s.test) & variant)
                visit(s.body, inner)
                visit(s.orelse, inner)
            elif under or names_read(s) & variant:
                add(_defines(s))

    while changed:
        changed = False
        visit(stmts, False)
    return variant


def _sink_lane_loop(
    loop: ast.For,
    lane: str,
    coop: set[str],
    staging: list[ast.For] | None = None,
    stage_ahead: bool = True,
) -> list[ast.stmt] | None:
    """Move a lane loop into the one device loop of its body that holds the
    cooperative statements (a ``:`` dim's lanes around a kernel's whole
    body, whose K loop holds the ops), the jam's order with each copy rolled
    back into a loop: every iteration of the device loop runs every lane of
    its body, before the next iteration, as the jam runs every lane's copy
    of a statement before the next statement.  The statements before the
    device loop run once when they read no lane-variant name; a lane-variant
    one must be an assignment the lane loops that need it can repeat
    (:func:`_repeatable`), which doesn't read its target nor a name a
    statement after it assigns, so each copy reads the values it read, or
    the staging write of an operand's tile staged once before the loop, as
    attention's q is (:func:`_sinkable_stage`), where ``stage_ahead``: those
    run in a lane loop of their own ahead of the device loop, appended to
    ``staging``, which the splice deals over the threads.  The statements
    after it run once, or in a lane loop of their own when they read only
    the lane and such repeated names that neither the device loop nor a
    statement after it assigns again.  None (the jam takes the loop) when
    another device loop holds an op or a lane-variant statement is
    cooperative, when the device loop carries a lane-variant name from one
    iteration to the next, which one register can't hold per lane, or when a
    statement after it reads a lane-variant value the loop assigns.

    A name is lane-variant if it is the lane or a statement reading a
    lane-variant name assigns it, to a fixpoint; a cooperative value (the
    ops' accumulators and results, ``coop``) is held by the op's layout, not
    per lane, so it is not."""
    holders = [
        i
        for i, s in enumerate(loop.body)
        if isinstance(s, ast.For)
        and not is_lane_loop(s)
        and not _is_elements(s)
        and _is_coop_stmt(s, coop)
    ]
    if len(holders) != 1:
        return None
    (at,) = holders
    inner = loop.body[at]
    assert isinstance(inner, ast.For)
    variant = _variant_names(loop.body, lane, coop)
    never_stored = {name for x in _stmts(loop) for name in _loaded(x)} - {
        _store_tensor(x) for x in _stmts(loop) if _is_store(x)
    }
    pure: list[ast.stmt] = []
    pure_names: set[str] = set()
    before: list[ast.stmt] = []
    staged: list[ast.stmt] = []
    for i, s in enumerate(loop.body[:at]):
        if not (names_read(s) | _defines(s)) & variant:
            before.append(s)
            continue
        if stage_ahead and _sinkable_stage(
            s, loop.body[i + 1 : at], loop.body[i + 1 :], variant, pure_names, lane
        ):
            staged.append(s)
            continue
        assigned = _assigned(s)
        if (
            assigned is None
            or assigned[0] in names_read(assigned[1])
            or not _repeatable(assigned[1], never_stored)
            or _is_coop_stmt(s, coop)
            or names_read(assigned[1]) & _defines_all(loop.body[i + 1 :])
        ):
            return None
        pure.append(s)
        pure_names.add(assigned[0])
    if _carried(inner.body) & variant:
        return None
    if staged:
        # A hoisted operand's staging writes, ahead of the device loop that
        # holds the op reading them: their own lane loop, the repeated
        # assignments they read copied into it, run before the sunk loop
        # (the walker fences the tile ahead of the op that reads it), and
        # dealt over the threads as a split's staging parts are
        # (``_run_lane_loops_once``).
        writes = ast.For(
            loop.target, loop.iter, [*copy.deepcopy(pure), *staged], [], None
        )
        if staging is not None:
            staging.append(writes)
        before.append(writes)
    # A repeated name the device loop or a statement after it assigns again
    # holds that value after the loop, not the one its copy would give.
    repeated = pure_names - _defines_all(loop.body[at:])
    after: list[ast.stmt] = []
    for s in loop.body[at + 1 :]:
        reads = names_read(s) | _defines(s)
        if not reads & variant:
            after.append(s)
            continue
        if _is_coop_stmt(s, coop) or (names_read(s) & variant) - repeated - {lane}:
            return None
        after.append(
            ast.For(loop.target, loop.iter, [*copy.deepcopy(pure), s], [], None)
        )
    body: list[ast.stmt] = [
        ast.For(loop.target, loop.iter, [*copy.deepcopy(pure), *inner.body], [], None)
    ]
    sunk = ast.For(inner.target, inner.iter, body, inner.orelse, None)
    return [*before, sunk, *after]


def _sinkable_stage(
    s: ast.stmt,
    ahead: list[ast.stmt],
    rest: list[ast.stmt],
    variant: set[str],
    pure_names: set[str],
    lane: str,
) -> bool:
    """Whether ``_sink_lane_loop`` may run the staging write ``s``, a
    lane-variant statement ahead of the device loop, in a lane loop of its
    own before the sunk loop: a write of an operand's tile (not a staged
    vector's) that reads no lane-variant name but the lane and the repeated
    assignments before it (``pure_names``), whose tile and inputs no later
    statement (``rest``) writes, so every lane's write sees the values the
    jam's copy would, and whose tile no statement between it and the device
    loop (``ahead``) reads, so only the ops in that loop read it, after
    every lane's write."""
    if not _is_stage(s) or _is_vec_stage(s):
        return False
    assert isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
    tile = _node_name(s.value.args[0])
    if (names_read(s) & variant) - pure_names - {lane}:
        return False
    if any(tile in names_read(x) for x in ahead):
        return False
    later = _defines_all(rest)
    if names_read(s) & later:
        return False
    return not any(
        _is_stage(x)
        and _node_name(cast("ast.Call", cast("ast.Expr", x).value).args[0]) == tile
        for r in rest
        for x in _stmts(r)
    )


def _fresh_acc(s: ast.stmt) -> bool:
    """Whether ``s`` declares an op's accumulator from a constant fill (no
    seed value): it reads no lane and writes no memory, so it runs as well
    ahead of a run of lane-variant statements as after it."""
    assigned = _assigned(s)
    if assigned is None or call_name(assigned[1]) != ACC:
        return False
    seed = cast("ast.Call", assigned[1]).args[-1]
    return isinstance(seed, ast.Constant) and seed.value is None


def _defines_all(ss: list[ast.stmt]) -> set[str]:
    return set().union(*map(_defines, ss)) if ss else set()


#: Call prefixes whose result depends on their arguments alone: Metal's and
#: c10's math functions.
_PURE_CALL_PREFIXES = ("metal.", "c10.metal.")


def _repeatable(value: ast.expr, never_stored: set[str]) -> bool:
    """Whether a lane loop may evaluate ``value`` again where it is needed:
    its calls are pure (``PURE_CALLS``, ``ROUND``, ``BF16_CAST``, Metal's and
    c10's math functions) or load a tensor nothing in the loop stores
    (``never_stored``), which reads the same value at any point of the loop."""
    for x in ast.walk(value):
        if not isinstance(x, ast.Call):
            continue
        if isinstance(x.func, ast.Name) and (
            x.func.id in PURE_CALLS or x.func.id in (ROUND, BF16_CAST)
        ):
            continue
        func = ast.unparse(x.func)
        if func.startswith(_PURE_CALL_PREFIXES):
            continue
        if (load := tl_load(x)) is not None and (
            pointer_base(load.args[0]) in never_stored
        ):
            continue
        return False
    return True


def _distribute_lane_loop(
    loop: ast.For, lane: str, coop: set[str]
) -> list[ast.stmt] | None:
    """Distribute a lane loop around a cooperative statement that reads no
    lane-variant name (a ``:`` dim's lanes around the K loop that holds the
    ops): each run of lane-variant statements between two cooperative
    statements becomes a lane loop of its own, and every lane-invariant
    statement runs once, in body order.  That is the jam's order
    (:func:`_jam_lane_loop`) with each run's copies rolled back into a loop.

    A statement is lane-variant if it reads or assigns a lane-dependent
    name, and the lane-dependent names are the lane and, to a fixpoint,
    every name a lane-variant statement assigns.  So ``s = 0.0`` starting a
    per-row sum is lane-variant though it reads no lane; a device loop or an
    ``if`` that assigns a per-lane name runs per lane, so every other name
    it assigns is per lane too; and a lane fold's partial is lane-dependent,
    so what reads it stays after the fold.  A lane-invariant statement then
    reads and assigns no name a lane-variant one assigns, which is why it
    may run once, ahead of a run's loop or between runs; an accumulator
    filled with a constant (:func:`_fresh_acc`) moves ahead of the run
    before it, which then runs on.  None (the jam takes the loop) when a
    lane-variant statement holds a cooperative op, assigns a name an earlier
    statement read (carried across lanes), or a run reads a lane-variant
    name an earlier run assigned that it can't recompute: only a name whose
    last assignment is repeatable (:func:`_repeatable`: pure math, or a load
    of a tensor the loop never stores), doesn't read its own target, and
    reads only such names that are lane-variant is repeated.  Its inputs
    still hold the values it saw: a lane-variant one reassigned later would
    be carried across lanes, and the planner reads a lane-invariant name
    that a device loop reassigns through an ``_mpp_snap`` copy.  Also None
    when a tensor the run stores is touched by any other statement of the
    run, or is loaded by the statement that stores it: the run's lanes go
    one after another, so one lane's access would meet another lane's store
    in an order the jam, which runs every lane's copy of a statement before
    the next, doesn't have.  Within a run, a lane-invariant store of a
    tensor the run doesn't touch moves after the run's loop, and a
    lane-invariant assignment, or a line loop that fills row values, moves
    ahead of it when neither the run nor those deferred stores read the name
    it assigns or store a tensor it reads."""
    variant = {lane}
    ins = [_exposed([s]) for s in loop.body]
    outs = _body_outputs(loop.body)
    changed = True
    while changed:
        changed = False
        for i, o in zip(ins, outs, strict=True):
            if o - variant and (i | o) & variant:
                variant |= o
                changed = True
    flags = [bool((i | o) & variant) for i, o in zip(ins, outs, strict=True)]
    # A statement that assigns a name an earlier statement read moves that
    # read away from the value it read: a later lane's, or this lane's
    # earlier one a run rebuilt from the wrong assignment.  A nested
    # block's own names (a nested lane loop's target and indices), which it
    # assigns before it reads them, are neither read nor left assigned for
    # the others (``ins``, ``outs``); a statement reading its own target
    # (``s = s + v``) keeps its carry in its run.
    read: set[str] = set()
    for k, (s, v) in enumerate(zip(loop.body, flags, strict=True)):
        if v and (_is_coop_stmt(s, coop) or outs[k] & read):
            return None
        read |= ins[k]
    if not any(
        not v and _is_coop_stmt(s, coop) for s, v in zip(loop.body, flags, strict=True)
    ):
        return None
    pure: dict[str, ast.stmt] = {}
    never_stored = {name for x in _stmts(loop) for name in _loaded(x)} - {
        _store_tensor(x) for x in _stmts(loop) if _is_store(x)
    }
    out: list[ast.stmt] = []
    run: list[ast.stmt] = []
    deferred: list[ast.stmt] = []
    # The repeatable assignments as the current run began, before its own
    # assignments replaced any of them, and where in the body it began.
    run_pure: dict[str, ast.stmt] = {}
    run_start = 0

    def repeat(names: set[str], have: set[str], prefix: list[ast.stmt]) -> bool:
        for name in sorted(names - have - {lane}):
            d = run_pure.get(name)
            if d is None or not repeat(names_read(d) & variant, have, prefix):
                return False
            have.add(name)
            prefix.append(copy.deepcopy(d))
        return True

    def stored(ss: list[ast.stmt]) -> set[str]:
        return {_store_tensor(x) for s in ss for x in _stmts(s) if _is_store(x)}

    def loaded(ss: list[ast.stmt]) -> set[str]:
        return set().union(*map(_loaded, ss))

    def close() -> bool:
        nonlocal run, deferred
        effects = [s for s in run if assign_target(s) not in pure]
        if effects:
            # What the run reads before it assigns it from an earlier run:
            # its definition as the run began, repeated ahead of it.  A name
            # only the run assigns in the body it carries itself, from the
            # value it held before the lane loop.
            earlier = _defines_all(loop.body[:run_start])
            prefix: list[ast.stmt] = []
            if not repeat(_exposed(run) & variant & earlier, set(), prefix):
                return False
            out.append(ast.For(loop.target, loop.iter, [*prefix, *run], [], None))
        out.extend(deferred)
        run, deferred = [], []
        return True

    for k, (s, v) in enumerate(zip(loop.body, flags, strict=True)):
        if v and not run:
            run_pure, run_start = dict(pure), k
        written = _defines(s)
        for name in written & pure.keys():
            del pure[name]
        if v:
            if {_store_tensor(d) for d in deferred} & names_read(s):
                return None  # a deferred store's tensor read later in the run
            if stored([s]) & (_loaded(s) | loaded(run) | stored(run)) or (
                _loaded(s) & stored(run)
            ):
                return None  # its lanes would see each other's stores
            run.append(s)
            assigned = _assigned(s)
            if (
                assigned is not None
                and assigned[0] not in names_read(assigned[1])
                and _repeatable(assigned[1], never_stored)
            ):
                pure[assigned[0]] = s
        elif (
            run
            and (not _is_coop_stmt(s, coop) or _fresh_acc(s))
            and (assigned := _assigned(s)) is not None
            and assigned[0] not in set().union(*map(names_read, [*run, *deferred]))
            and not names_read(s) & (stored([*run, *deferred]) | _defines_all(run))
        ):
            # Ahead of the run's loop and the stores deferred after it: none
            # of them reads what it assigns or stores to a tensor it reads.
            out.append(s)
        elif (
            run
            and _is_line_loop(s)
            and not _line_store(s)
            and not _line_targets(s) & set().union(*map(names_read, [*run, *deferred]))
            and not names_read(s) & stored([*run, *deferred])
        ):
            # A line loop (``fragment_lines``) that fills a thread's row values
            # and reads no lane moves ahead of the run's loop as an assignment
            # does.  A line store keeps its place among the run's loads and
            # stores.
            out.append(s)
        elif (
            run
            and _is_store(s)
            and _store_tensor(s) not in set().union(*map(names_read, run))
        ):
            # A store holds no load: Helion lifts each load into an assignment
            # of its own, which the rule above checks.
            deferred.append(s)
        else:
            if not close():
                return None
            out.append(s)
    if not close():
        return None
    return out


def _loads_first_all(
    stmts: list[ast.stmt],
    split: list[ast.For],
    coop: set[str],
    tensor_dtypes: Mapping[str, torch.dtype],
    tg_buffers: frozenset[str],
    blocked: frozenset[int] = frozenset(),
    tg_size: Sequence[int] | None = None,
) -> list[ast.stmt]:
    """Rewrite each staging lane loop a split made or a deal made in blocks
    (``split``, the loop objects themselves; ``blocked``, the ``id`` of each
    of the latter) with ``_loads_first`` where no lane loop encloses it, and
    deal a block's runs whose loop it doesn't rewrite round robin over the
    threads of ``tg_size`` (:func:`_runs_round_robin`).
    Runs after every splice and jam: a jam's copies are new statements, never
    in ``split``, and an enclosing lane loop may still be jammed or unrolled
    at launch (``unroll_lane_folds``), which would interleave one copy's load
    loop with another copy's use loop over one array."""
    taken = {n.id for s in stmts for n in ast.walk(s) if isinstance(n, ast.Name)}

    def fresh_names() -> Iterator[str]:
        n = 0
        while True:
            if (name := f"_mpp_lanes_{n}") not in taken:
                yield name
            n += 1

    names = fresh_names()

    def walk(ss: list[ast.stmt], in_lane: bool) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for s in ss:
            if not in_lane and any(s is loop for loop in split):
                assert isinstance(s, ast.For)
                out += _loads_first(
                    s, coop, tensor_dtypes, tg_buffers, names, id(s) in blocked
                )
                continue
            round_robin = _runs_round_robin(s, tg_size)
            if round_robin is not None and (
                in_lane or not any(cast("ast.For", s).body[0] is loop for loop in split)
            ):
                # A block's runs that this pass doesn't rewrite: in a lane
                # loop, or a jam's copy (whose blocked loop isn't in
                # ``split``).  Blocked without their loads first, they'd be
                # slower than round robin.
                out.append(round_robin)
                continue
            if isinstance(s, (ast.For, ast.While, ast.If)) and not _is_elements(s):
                inner = in_lane or is_lane_loop(s)
                s.body = walk(s.body, inner)
                s.orelse = walk(s.orelse, inner)
            out.append(s)
        return out

    return walk(stmts, False)


#: Most lanes a loads-first split covers.  Metal miscompiles the split at 64
#: lanes when its K loop runs once (int8, uint8, int16 and float16 loads; 16
#: and 32 lanes are exact).
MAX_LOADS_FIRST_LANES = 32

#: The lanes of a run of a block whose whole lane arrays don't fit
#: (``_Replicas._deal``'s ``run``): a vector load's width
#: (``lane_vectors``), and the most whose loads fit the 32-byte budget on the
#: 4-bit attention kernels' K and V tiles (one int32 word and two half
#: scales a lane).  Only a lane of several loads runs so
#: (:func:`_lane_loads`): a lane's one load has no other to issue beside,
#: and its round robin's threads load adjacent elements.  Measured on M5
#: Max against round robin: runs 1-4% slower on the BF16 attention
#: kernels' q tiles (one bfloat a lane), 0-1.5% faster on the fp16
#: attention picks' (one half a lane).
_RUN_LANES = 4


def _lane_loads(loop: ast.For) -> int:
    """The ``tl.load`` calls written in a staging lane loop's body."""
    return sum(1 for s in loop.body for node in ast.walk(s) if tl_load(node))


def _loads_first_plan(
    loop: ast.For,
    coop: set[str],
    tensor_dtypes: Mapping[str, torch.dtype],
    tg_buffers: frozenset[str],
    wide: bool,
) -> tuple[dict[int, torch.dtype], set[int]] | None:
    """How :func:`_loads_first` splits *loop*: the loads it moves (their
    statements' indices and dtypes, in body order) and the register
    statements their pointers and masks read (``slice``); None where it
    keeps the loop.  It keeps a loop of more than
    :data:`MAX_LOADS_FIRST_LANES` lanes, one that binds a name twice
    (``_Replicas.spread`` accepts a binding repeated before a read), one
    with no load, a load nested in other code, a load whose pointer or mask
    reads a threadgroup buffer or a statement that reads one or a
    cooperative tensor, and one where a load's array would pass the budget
    (``LaneArrayBudget``, ``wide`` for 32-bit loads)."""
    body = loop.body
    lanes = const_extent(loop)
    if lanes > MAX_LOADS_FIRST_LANES:
        return None
    budget = LaneArrayBudget(lanes, wide)
    defs: dict[str, int] = {}
    for i, s in enumerate(body):
        if (t := assign_target(s)) is not None:
            if t in defs:
                return None
            defs[t] = i
    moved: dict[int, torch.dtype] = {}
    slice_: set[int] = set()
    for i, s in enumerate(body):
        assigned = _assigned(s)
        if assigned is None or (load := tl_load(assigned[1])) is None:
            continue
        # Helion spells every load's pointer ``<tensor> + <offset>``.
        ptr = load.args[0]
        if not (isinstance(ptr, ast.BinOp) and isinstance(ptr.left, ast.Name)):
            return None
        if names_read(load) & tg_buffers:
            return None
        masked = load_mask_other(load)
        if masked is not None and masked[1] is None:
            # A masked load without a fill: no value for a masked-off lane's
            # array element.
            return None
        pending = sorted(names_read(load) & defs.keys())
        while pending:
            j = defs[pending.pop()]
            if j in slice_ or j in moved:
                continue
            if j >= i or names_read(body[j]) & (coop | tg_buffers):
                return None
            slice_.add(j)
            pending += sorted(names_read(body[j]) & defs.keys())
        dtype = tensor_dtypes[ptr.left.id]
        if not budget.take(dtype):
            return None
        moved[i] = dtype
    loads = _lane_loads(loop)
    if not moved or len(moved) < loads:
        return None
    return moved, slice_


def _loads_first(
    loop: ast.For,
    coop: set[str],
    tensor_dtypes: Mapping[str, torch.dtype],
    tg_buffers: frozenset[str],
    names: Iterator[str],
    wide: bool = False,
) -> list[ast.stmt]:
    """A split's staging lane loop, or one dealt in blocks
    (``_Replicas._deal``), as two lane loops over its range: the first
    issues each lane's device loads into per-lane arrays, the second runs
    the body with each load replaced by its lane's element.

    In one loop, lane ``l + 1``'s load comes after lane ``l``'s staging
    writes, which the Metal compiler doesn't move it above, so each thread
    has one load in flight; CuTe's ``split_lane_loads`` splits for the same
    reason.  The loop holds register statements and staging writes only
    (``_split_schedulable``, ``_Replicas.spread``), with no device store, so
    a device load reads the same value ahead of earlier lanes' writes, and a
    load's pointer and mask read only register statements before it, which
    run in both loops.  The arrays share ``lane_fold.MAX_LANE_ARRAY_BYTES``
    in body order, narrower loads only, or with ``wide`` (a loop dealt in
    blocks) ``lane_fold.MAX_WIDE_LANE_ARRAY_BYTES``, 32-bit loads included;
    the loop is rewritten only when every load in it gets one
    (:func:`_loads_first_plan`): a load left in the second loop still waits
    behind the staging writes (two loads at 64 lanes, one kept: 0.74x)."""
    plan = _loads_first_plan(loop, coop, tensor_dtypes, tg_buffers, wide)
    if plan is None:
        return [loop]
    dtypes, slice_ = plan
    lane = cast("ast.Name", loop.target).id
    body = loop.body
    lanes = const_extent(loop)
    moved = {i: next(names) for i in dtypes}
    decls = [
        statement_from_string(
            f"{moved[i]} = _metal_lane_array({DTYPE_TO_METAL[dtype]!r}, {lanes})"
        )
        for i, dtype in dtypes.items()
    ]
    first: list[ast.stmt] = []
    second: list[ast.stmt] = []
    for i, s in enumerate(body):
        if i in slice_:
            first.append(copy.deepcopy(s))
        if i not in moved:
            second.append(s)
            continue
        array = moved[i]
        name, value = cast("tuple[str, ast.expr]", _assigned(s))
        load = cast("ast.Call", tl_load(value))
        first += [
            s,
            statement_from_string(f"{LANE_PUT}({array}, {lane}, {name})"),
        ]
        read = f"_metal_lane_get({array}, {lane})"
        masked = load_mask_other(load)
        if masked is None:
            second.append(statement_from_string(f"{name} = {read}"))
            continue
        mask, other = masked
        assert other is not None  # _loads_first_plan
        # The array holds ``mask ? x : other``; the select keeps the load's
        # own MSL type.
        second.append(
            statement_from_string(
                f"{name} = {read} if {{mask}} else {{other}}",
                mask=copy.deepcopy(mask),
                other=copy.deepcopy(other),
            )
        )
    return [
        *decls,
        ast.For(copy.deepcopy(loop.target), copy.deepcopy(loop.iter), first, [], None),
        ast.For(loop.target, loop.iter, second, [], None),
    ]


def _loads_first_fits(
    loop: ast.For,
    coop: set[str],
    tensor_dtypes: Mapping[str, torch.dtype],
    tg_buffers: frozenset[str],
) -> bool:
    """Whether :func:`_loads_first` rewrites *loop*, a staging lane loop dealt
    in blocks."""
    return _loads_first_plan(loop, coop, tensor_dtypes, tg_buffers, True) is not None


class _Replicas:
    """The threads that hold the same staged elements, for dealing a staging
    lane loop's lanes out over them.

    A staged operand's dims are its group's blocks, so threads that differ
    only on another block's thread axis compute the same elements, and the
    owner test of :func:`_stage_writes` lets the one at 0 write them.  In a
    lane loop over a ``:`` dim, which holds no threads, that one thread
    walks every lane while the others wait at the op's barrier (attention's
    ``q * qk_scale`` over the head dim, idle on every N thread).
    :meth:`spread` deals the lanes out over them instead (:meth:`_deal`)."""

    def __init__(
        self,
        body: list[ast.stmt],
        tg_size: Sequence[int] | None,
        tg_buffers: frozenset[str],
    ) -> None:
        self.tg_size = tg_size
        self.tg_buffers = tg_buffers
        #: Each binding of a name: the value it reads (``None``: it may vary
        #: on every axis) and the tests and loop ranges it runs under.
        self.bindings: list[tuple[str, ast.expr | None, tuple[ast.expr, ...]]] = []
        self._collect(body, ())
        self.seen = {n.id for s in body for n in ast.walk(s) if isinstance(n, ast.Name)}
        #: The loops :meth:`_deal` dealt in blocks, by ``id``.
        self.blocked: set[int] = set()
        #: The thread axes each name's value may vary on, over every binding
        #: of the name.  A name the body reads but never binds is a kernel
        #: parameter, a launch constant, ``tgid``, a threadgroup buffer or a
        #: helper (``metal_jit._generate_msl_kernel`` declares nothing else), each
        #: the same on every thread of the threadgroup.  A name not in the
        #: body at all was made after it, by splicing (a lane jam's
        #: ``t_1__lane0``), and :meth:`reads_axes` lets it vary on every axis.
        self.axes: dict[str, set[int]] = {}
        changed = True
        while changed:
            changed = False
            for name, value, control in self.bindings:
                axes = {0, 1, 2} if value is None else self.value_axes(value)
                for c in control:
                    axes |= self.value_axes(c)
                if not axes <= self.axes.get(name, set()):
                    self.axes[name] = self.axes.get(name, set()) | axes
                    changed = True

    def _collect(self, stmts: list[ast.stmt], control: tuple[ast.expr, ...]) -> None:
        for s in stmts:
            if _is_elements(s):
                # The walker emits an element loop as an isolated scope
                # (``MslWalkerState.isolated_scope``): each of its bindings
                # declares a new variable that nothing after the loop sees.
                continue
            if isinstance(s, (ast.If, ast.While, ast.For)):
                header = s.iter if isinstance(s, ast.For) else s.test
                if isinstance(s, ast.For):
                    for t in ast.walk(s.target):
                        if isinstance(t, ast.Name):
                            self.bindings.append((t.id, s.iter, control))
                self._bind_every_store(header, None, control)
                self._collect([*s.body, *s.orelse], (*control, header))
                continue
            target: ast.expr | None = None
            if (assigned := _assigned(s)) is not None:
                target = cast("ast.Assign", s).targets[0]
                self.bindings.append((*assigned, control))
            elif isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Name):
                target = s.target
                self.bindings.append((s.target.id, s.value, control))
            self._bind_every_store(s, target, control)

    def _bind_every_store(
        self, node: ast.AST, modelled: ast.expr | None, control: tuple[ast.expr, ...]
    ) -> None:
        """Bind every name *node* stores other than *modelled*, and the base
        name of every subscript or attribute it stores, to a value that may
        vary on every axis."""
        for t in ast.walk(node):
            if isinstance(t, (ast.Subscript, ast.Attribute)) and isinstance(
                t.ctx, ast.Store
            ):
                base = t.value
                while isinstance(base, (ast.Subscript, ast.Attribute)):
                    base = base.value
                if isinstance(base, ast.Name):
                    self.bindings.append((base.id, None, control))
            elif isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store):
                if t is not modelled:
                    self.bindings.append((t.id, None, control))

    def value_axes(self, node: ast.expr) -> set[int]:
        """The thread axes the value of *node* may vary on: every axis for a
        value that exchanges data between threads, else :meth:`reads_axes`."""
        if _cross_thread(node, self.tg_buffers):
            return {0, 1, 2}
        return self.reads_axes(node)

    def reads_axes(self, node: ast.AST) -> set[int]:
        """The thread axes the values *node* reads may vary on: ``tid[a]``
        varies on ``a``; a whole ``tid``, and a name not in the analysed
        body, on every axis."""
        axes: set[int] = set()
        indexed: set[int] = set()
        for sub in ast.walk(node):
            if (
                isinstance(sub, ast.Subscript)
                and isinstance(sub.value, ast.Name)
                and sub.value.id == "tid"
                and isinstance(sub.slice, ast.Constant)
            ):
                axes.add(ast.literal_eval(sub.slice))
                indexed.add(id(sub.value))
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                if sub.id == "tid":
                    if id(sub) not in indexed:
                        axes |= {0, 1, 2}
                elif sub.id in self.seen:
                    axes |= self.axes.get(sub.id, set())
                else:
                    axes |= {0, 1, 2}
        return axes

    def uniform(self, node: ast.AST) -> bool:
        """Whether every thread computes the same *node*."""
        return not self.reads_axes(node)

    def owner_axes(self, name: str) -> tuple[int, ...] | None:
        """The axes *name* pins to 0 when its only binding is an owner test
        of :func:`_stage_writes`, ``tid[a] == 0 and ...``; else ``None``."""
        values = [v for n, v, _ in self.bindings if n == name]
        if len(values) != 1 or values[0] is None:
            return None
        axes: list[int] = []
        for term in _conjuncts(values[0]):
            if not (
                isinstance(term, ast.Compare)
                and len(term.ops) == 1
                and isinstance(term.ops[0], ast.Eq)
                and isinstance(term.left, ast.Subscript)
                and isinstance(term.left.value, ast.Name)
                and term.left.value.id == "tid"
                and isinstance(term.left.slice, ast.Constant)
                and isinstance(term.comparators[0], ast.Constant)
                and term.comparators[0].value == 0
            ):
                return None
            axes.append(ast.literal_eval(term.left.slice))
        return tuple(axes)

    def spread(
        self, loop: ast.For, blocks: bool = True, run: int | None = None
    ) -> ast.For:
        """*loop*, a lane loop every thread reaches, with its lanes dealt out
        over the threads of the one axis of more than one thread that its
        staging writes pin to 0 (:meth:`_deal`: thread ``t`` of that
        axis runs a block of adjacent lanes, or lanes ``t``, ``t + n``, ...),
        so each lane still runs on exactly one thread and each element is
        still written once.  Only when the body is register
        work and such writes, all pinned to the same axes by an owner test
        that is their predicate's last term, each at an index that reads the
        lane (a flat tile index, distinct per lane), no lane reads a name an
        earlier lane assigned (no name is read before or by its assignment),
        and nothing in it but that test varies on that axis; else *loop*
        itself.  *blocks* and *run* are :meth:`_deal`'s."""
        extent = loop.iter
        assert isinstance(extent, ast.Call)
        if self.tg_size is None or not (
            len(extent.args) == 1 and isinstance(extent.args[0], ast.Constant)
        ):
            return loop
        per_lane = {cast("ast.Name", loop.target).id}
        pinned: set[tuple[int, ...]] = set()
        read: set[str] = set()
        # A name bound again to the value it holds (the same expression of
        # names no statement assigned since) is no new binding: lanes stay
        # independent.
        bound: dict[str, tuple[str, int]] = {}
        stamp: dict[str, int] = {}
        for i, s in enumerate(loop.body):
            read |= names_read(s)
            if (assigned := _assigned(s)) is not None:
                prior = bound.get(assigned[0])
                again = (
                    prior is not None
                    and prior[0] == ast.dump(assigned[1])
                    and all(
                        stamp.get(n, -1) < prior[1] for n in names_read(assigned[1])
                    )
                )
                bound[assigned[0]] = (ast.dump(assigned[1]), i)
                stamp[assigned[0]] = i
                if _cross_thread(assigned[1], self.tg_buffers) or (
                    assigned[0] in read and not again
                ):
                    return loop
                if names_read(assigned[1]) & per_lane:
                    per_lane.add(assigned[0])
                else:
                    per_lane.discard(assigned[0])
            elif isinstance(s, ast.Expr) and call_name(s.value) == STAGE:
                call = cast("ast.Call", s.value)
                axes = ast.literal_eval(call.args[4])
                owner = _conjuncts(call.args[3])[-1]
                if not (
                    isinstance(owner, ast.Name)
                    and self.owner_axes(owner.id) == axes
                    and names_read(call.args[1]) & per_lane
                    and not any(
                        _cross_thread(a, self.tg_buffers) for a in call.args[1:4]
                    )
                ):
                    return loop
                pinned.add(axes)
            else:
                return loop
        if len(pinned) != 1:
            return loop
        axes = [a for a in pinned.pop() if self.tg_size[a] > 1]
        if len(axes) != 1:
            return loop
        (axis,) = axes
        body: list[ast.stmt] = []
        for s in loop.body:
            s = copy.deepcopy(s)
            if isinstance(s, ast.Expr) and call_name(s.value) == STAGE:
                call = cast("ast.Call", s.value)
                *terms, _owner = _conjuncts(call.args[3])
                call.args[3] = (
                    ast.BoolOp(ast.And(), terms)
                    if len(terms) > 1
                    else terms[0]
                    if terms
                    else ast.Constant(True)
                )
                call.args[4] = ast.Tuple([], ast.Load())
            if axis in self.reads_axes(s):
                return loop
            body.append(s)
        lanes = extent.args[0].value
        assert isinstance(lanes, int)
        return self._deal(cast("ast.Name", loop.target), axis, lanes, body, blocks, run)

    def spread_nest(
        self, loop: ast.For, blocks: bool = True, run: int | None = None
    ) -> ast.For:
        """:meth:`spread`, or for a nest of two lane loops whose staging
        writes pin two axes of more than one thread (an operand over blocks
        that hold no threads, a ``:`` dim's parts beside a lane-only tile),
        each loop's lanes dealt out over one of those axes
        (:meth:`_deal`): thread ``(t_a, t_b)`` runs its share of the
        outer lanes and in each its share of the inner lanes, so each element
        is still written once.  The outer body is register work ahead of the inner
        loop, which :meth:`spread`'s conditions hold for but its writes'
        two axes; else *loop* itself.  *blocks* and *run* are :meth:`_deal`'s
        (a nest's *run* applies to its outer loop)."""
        dealt = self.spread(loop, blocks, run)
        if dealt is not loop or self.tg_size is None:
            return dealt
        *pre, inner = loop.body
        if not (
            isinstance(inner, ast.For)
            and is_lane_loop(inner)
            and _const_range(loop) is not None
            and _const_range(inner) is not None
        ):
            return loop
        # The names each loop's lane decides, through the assignments that
        # read them: every staging write's index must read both lanes, so
        # that the threads dealt different lanes write different elements.
        outer_lane = {cast("ast.Name", loop.target).id}
        inner_lane = {cast("ast.Name", inner.target).id}

        def follow(value: ast.expr, name: str) -> None:
            for lanes in (outer_lane, inner_lane):
                if names_read(value) & lanes:
                    lanes.add(name)
                else:
                    lanes.discard(name)

        read: set[str] = set()
        for x in pre:
            assigned = _assigned(x)
            read |= names_read(x)
            if (
                assigned is None
                or _cross_thread(assigned[1], self.tg_buffers)
                or assigned[0] in read
            ):
                return loop
            follow(assigned[1], assigned[0])
        pinned: set[tuple[int, ...]] = set()
        inner_read: set[str] = set()
        for x in inner.body:
            inner_read |= names_read(x)
            if (assigned := _assigned(x)) is not None:
                if (
                    _cross_thread(assigned[1], self.tg_buffers)
                    # The outer body read it: a carry from one outer lane to
                    # the next.
                    or assigned[0] in read
                    or (
                        assigned[0] in inner_read
                        and assigned[0] not in _stmts_bound(inner.body, x)
                    )
                ):
                    return loop
                follow(assigned[1], assigned[0])
            elif isinstance(x, ast.Expr) and call_name(x.value) == STAGE:
                call = cast("ast.Call", x.value)
                owner = _conjuncts(call.args[3])[-1]
                index = names_read(call.args[1])
                if not (
                    isinstance(owner, ast.Name)
                    and self.owner_axes(owner.id) == ast.literal_eval(call.args[4])
                    and index & outer_lane
                    and index & inner_lane
                    and not any(
                        _cross_thread(a, self.tg_buffers) for a in call.args[1:4]
                    )
                ):
                    return loop
                pinned.add(ast.literal_eval(call.args[4]))
            else:
                return loop
        if len(pinned) != 1:
            return loop
        big = [a for a in pinned.pop() if self.tg_size[a] > 1]
        if len(big) != 2:
            return loop
        outer_axis, inner_axis = big
        if any({outer_axis, inner_axis} & self.reads_axes(x) for x in pre):
            return loop
        body: list[ast.stmt] = []
        for x in inner.body:
            x = copy.deepcopy(x)
            if isinstance(x, ast.Expr) and call_name(x.value) == STAGE:
                call = cast("ast.Call", x.value)
                *terms, _owner = _conjuncts(call.args[3])
                call.args[3] = (
                    ast.BoolOp(ast.And(), terms)
                    if len(terms) > 1
                    else terms[0]
                    if terms
                    else ast.Constant(True)
                )
                call.args[4] = ast.Tuple([], ast.Load())
            if {outer_axis, inner_axis} & self.reads_axes(x):
                return loop
            body.append(x)

        assert self.tg_size is not None
        inner_extent = _const_range(inner)
        outer_extent = _const_range(loop)
        assert inner_extent is not None and outer_extent is not None
        inner_target = cast("ast.Name", inner.target)
        new_inner: list[ast.stmt]
        if inner_extent == self.tg_size[inner_axis]:
            # One lane per thread: the loop runs once, at the thread's index.
            new_inner = [
                ast.Assign([ast.Name(inner_target.id, ast.Store())], _tid(inner_axis)),
                *body,
            ]
        else:
            new_inner = [
                self._deal(inner_target, inner_axis, inner_extent, body, blocks)
            ]
        return self._deal(
            cast("ast.Name", loop.target),
            outer_axis,
            outer_extent,
            [*copy.deepcopy(pre), *new_inner],
            blocks,
            run,
        )

    def _fresh(self, name: str) -> str:
        """*name*, or with underscores appended, unused in the body."""
        while name in self.seen:
            name += "_"
        self.seen.add(name)
        return name

    def _deal(
        self,
        target: ast.Name,
        axis: int,
        extent: int,
        body: list[ast.stmt],
        blocks: bool,
        run: int | None = None,
    ) -> ast.For:
        """A staging lane loop over the lanes ``0 .. extent - 1`` of
        ``target``, dealt out over the ``n`` threads of ``axis``: with
        ``blocks``, in blocks of adjacent lanes when ``n`` divides ``extent``
        (thread ``t`` runs ``t * b .. t * b + b - 1``, a loop of ``b``
        iterations over a block index that sets the lane, recorded in
        :attr:`blocked`), else round robin (``t, t + n, ...``).  With a
        ``run`` that divides a block of more lanes, the block runs as a loop
        over its runs of ``run`` lanes, each run the loop of ``run``
        iterations recorded in :attr:`blocked`, so that each run's loads go
        first into lane arrays of ``run`` elements.  A staging nest only
        computes and writes its own lanes' elements, so which thread runs a
        lane doesn't change the tile; in blocks, a thread's lanes are
        adjacent, and so are its loads when their index steps with the lane
        (a K tile's packed words), and the loop's constant trip count lets
        them be issued first (:func:`_loads_first`)."""
        assert self.tg_size is not None
        n = self.tg_size[axis]
        # Plain ast nodes, which copy.deepcopy copies (:func:`_loads_first`).
        if blocks and extent > n and extent % n == 0:
            b = extent // n
            runs = b // run if run is not None and run < b and b % run == 0 else 1
            block = self._fresh(f"{target.id}_blk")
            start: ast.expr = ast.BinOp(_tid(axis), ast.Mult(), ast.Constant(b))
            counter = ""
            if runs > 1:
                # The runs' loop is no lane loop itself, so
                # ``_loads_first_all`` still rewrites the blocked loop in it.
                counter = self._fresh(f"_mpp_run_{target.id}")
                start = ast.BinOp(
                    start,
                    ast.Add(),
                    ast.BinOp(
                        ast.Name(counter, ast.Load()), ast.Mult(), ast.Constant(run)
                    ),
                )
            lane = ast.Assign(
                [ast.Name(target.id, ast.Store())],
                ast.BinOp(start, ast.Add(), ast.Name(block, ast.Load())),
            )
            loop = ast.For(
                ast.Name(block, ast.Store()),
                ast.Call(
                    ast.Name("range", ast.Load()),
                    [ast.Constant(b // runs)],
                    [],
                ),
                [lane, *body],
                [],
                None,
            )
            self.blocked.add(id(loop))
            if runs == 1:
                return loop
            return ast.For(
                ast.Name(counter, ast.Store()),
                ast.Call(ast.Name("range", ast.Load()), [ast.Constant(runs)], []),
                [loop],
                [],
                None,
            )
        return _round_robin(target, axis, extent, n, body)


def _round_robin(
    target: ast.Name, axis: int, extent: int, n: int, body: list[ast.stmt]
) -> ast.For:
    """A staging lane loop over the lanes ``0 .. extent - 1`` of ``target``
    dealt round robin over the ``n`` threads of ``axis``: thread ``t`` runs
    ``t, t + n, ...``."""
    return ast.For(
        target,
        ast.Call(
            ast.Name("range", ast.Load()),
            [
                ast.Subscript(
                    ast.Name("tid", ast.Load()), ast.Constant(axis), ast.Load()
                ),
                ast.Constant(extent),
                ast.Constant(n),
            ],
            [],
        ),
        body,
        [],
        None,
    )


#: The lane of a block's runs (``_Replicas._deal``): ``lane = tid * b + run *
#: r + lane_blk``.
_RUN_LANE = re.compile(
    r"static_cast\(int, tid\[(\d)\]\) \* (\d+) \+ (\w+) \* (\d+) \+ (\w+)"
)


def _runs_match(loop: ast.stmt) -> tuple[ast.For, str, re.Match[str]] | None:
    """For a loop over a block's runs (``_Replicas._deal``: ``for run in
    range(k): for lane_blk in range(r): lane = tid * b + run * r + lane_blk;
    ...``), recognized by its own statements: its blocked loop, the lane's
    name, and the match of the lane's expression (axis, ``b``, run, ``r``,
    block); None for any other statement."""
    if not (
        isinstance(loop, ast.For)
        and isinstance(loop.target, ast.Name)
        and loop.target.id.startswith("_mpp_run_")
        and len(loop.body) == 1
        and isinstance(blk := loop.body[0], ast.For)
        and isinstance(blk.target, ast.Name)
        and blk.body
        and isinstance(lane := blk.body[0], ast.Assign)
        and len(lane.targets) == 1
        and isinstance(lane.targets[0], ast.Name)
        and (m := _RUN_LANE.fullmatch(ast.unparse(lane.value))) is not None
        and m.group(3) == loop.target.id
        and m.group(5) == blk.target.id
    ):
        return None
    return blk, lane.targets[0].id, m


def _runs_round_robin(loop: ast.stmt, tg_size: Sequence[int] | None) -> ast.For | None:
    """The lanes of a loop over a block's runs (:func:`_runs_match`) dealt
    round robin instead (``for lane in range(tid, b * n, n): ...``), from
    that loop's own statements, so a jam's copy of it, its statements renamed
    per jammed lane, gives its own; None for any other statement."""
    runs = _runs_match(loop)
    if runs is None or tg_size is None:
        return None
    blk, lane, m = runs
    axis, b = int(m.group(1)), int(m.group(2))
    n = tg_size[axis]
    return _round_robin(ast.Name(lane, ast.Store()), axis, b * n, n, blk.body[1:])


def _tid(axis: int) -> ast.expr:
    """``static_cast<int>(tid[axis])`` as a plain ast node: a lane is an
    ``int``, as the round-robin loop declares it, where ``tid`` is a
    ``uint3``."""
    return ast.Call(
        ast.Name("static_cast", ast.Load()),
        [
            ast.Name("int", ast.Load()),
            ast.Subscript(ast.Name("tid", ast.Load()), ast.Constant(axis), ast.Load()),
        ],
        [],
    )


def _const_range(loop: ast.For) -> int | None:
    """The extent of a ``range(n)`` loop of a literal ``n``, else None."""
    extent = loop.iter
    if (
        isinstance(extent, ast.Call)
        and len(extent.args) == 1
        and isinstance(extent.args[0], ast.Constant)
        and isinstance(extent.args[0].value, int)
    ):
        return extent.args[0].value
    return None


def _stmts_bound(body: list[ast.stmt], upto: ast.stmt) -> set[str]:
    """Names a statement before *upto* in *body* binds to the value *upto*
    binds again (an identical re-binding, as :meth:`_Replicas.spread`
    allows)."""
    target = _assigned(upto)
    if target is None:
        return set()
    for x in body:
        if x is upto:
            break
        if (
            (a := _assigned(x)) is not None
            and a[0] == target[0]
            and ast.dump(a[1]) == ast.dump(target[1])
        ):
            return {a[0]}
    return set()


def _conjuncts(test: ast.expr) -> list[ast.expr]:
    """The terms of an ``and`` chain."""
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return [t for v in test.values for t in _conjuncts(v)]
    return [test]


def _run_lane_loops_once(
    stmts: list[ast.stmt],
    coop: set[str],
    tensor_dtypes: Mapping[str, torch.dtype],
    tg_buffers: frozenset[str],
    tg_size: Sequence[int] | None,
    runtime_strides: Mapping[str, tuple[int, ...]] | None = None,
    taken: set[str] | None = None,
) -> list[ast.stmt]:
    """Splice in the body of each lane loop that holds a cooperative
    statement: the op reads its whole tile from memory, so the loop's lanes
    would run it again.  Lane-invariant Scalar work beside it then runs once
    per iteration of the enclosing loop, as in Helion's semantics.  A lane
    loop holding the op directly beside lane-variant register and staging
    work only (the op's own K tile, whose lanes compute a staged operand) is
    split at the op.  The staging lane loops of a split, and of a loop
    distributed around the op (``_distribute_lane_loop``), have their lanes
    dealt out over the threads that hold the same elements
    (``_Replicas.spread``) where every thread reaches them, as do the lane
    loops of staging writes a sunk loop runs ahead of its device loop
    (``_sink_lane_loop``): a staged operand that doesn't vary on a thread
    axis (a weight tile on the M threads) is otherwise computed by that
    axis's thread 0 alone, the others idle at the op's barrier.  A split loop
    left whole, and one dealt in blocks, issues its loads first
    (``_loads_first_all``).  Any other loop that reads its lane is jammed
    across its lanes (``_jam_lane_loop``), at most ``MAX_LANE_COPIES``
    copies of a statement deep."""

    jammed: set[str] = set()
    copies_of: dict[int, int] = {}

    def copies(ss: list[ast.stmt]) -> int:
        """Most copies of one statement the jams inside ``ss`` made."""
        best = 1
        for s in ss:
            best = max(best, copies_of.get(id(s), 1))
            if isinstance(s, (ast.For, ast.If)) and not _is_elements(s):
                best = max(best, copies([*s.body, *s.orelse]))
        return best

    split: list[ast.For] = []
    replicas = _Replicas(stmts, tg_size, tg_buffers)
    folded = folded_lanes(stmts)

    def deal(loop: ast.For) -> tuple[ast.For, ast.For | None]:
        """*loop* dealt over the threads (``_Replicas.spread_nest``), and its
        loop dealt in blocks, if any.  A loop whose target names a lane in
        ``folded`` (``unroll_lane_folds`` unrolls every such loop across the
        whole shader and requires a constant ``range(N)`` extent) is left
        undealt.  It is dealt in blocks only where that
        loop is the outermost one dealt, or the one loop of the runs of a
        block, and its loads then go first (:func:`_loads_first_fits`): in
        blocks alone, its loads still wait behind its staging writes, at
        addresses a block apart across the SIMD group (0.92-0.95x round
        robin).  Where a whole block is turned down (its lane arrays would
        pass their budget, or it has more lanes than loads-first takes), a
        loop whose lanes each issue several loads (:func:`_lane_loads`) is
        tried in runs of :data:`_RUN_LANES` lanes, whose loads go first a
        run at a time; else the lanes are dealt round robin.  Runs that end
        up where ``_loads_first_all`` can't rewrite them are dealt round robin
        there."""
        if any(
            isinstance(n, ast.For)
            and is_lane_loop(n)
            and cast("ast.Name", n.target).id in folded
            for n in ast.walk(loop)
        ):
            return loop, None
        for run in (None, _RUN_LANES) if _lane_loads(loop) > 1 else (None,):
            before = set(replicas.blocked)
            names = set(replicas.seen)
            dealt = replicas.spread_nest(loop, run=run)
            blocked = replicas.blocked - before
            if not blocked:
                return dealt, None
            runs = _runs_match(dealt)
            inner = dealt if runs is None else runs[0]
            if id(inner) in blocked and _loads_first_fits(
                inner, coop, tensor_dtypes, tg_buffers
            ):
                return dealt, inner
            # The attempt's loops and block counters go unused.
            replicas.blocked -= blocked
            replicas.seen = names
        return replicas.spread_nest(loop, blocks=False), None

    def splice(ss: list[ast.stmt], uniform: bool = True) -> list[ast.stmt]:
        """*uniform*: every thread of the threadgroup runs ``ss``."""
        out: list[ast.stmt] = []
        for s in ss:
            if isinstance(s, ast.For) and not _is_elements(s):
                s.body = splice(s.body, uniform and replicas.uniform(s.iter))
                if is_lane_loop(s) and any(_is_coop_stmt(x, coop) for x in s.body):
                    lane = cast("ast.Name", s.target).id
                    if not any(lane in names_read(x) for x in s.body):
                        out.extend(s.body)
                    elif _split_schedulable(s, coop):
                        for part in _split_lane_loop(s, lane, coop):
                            if is_lane_loop(part):
                                dealt, blocked = deal(part) if uniform else (part, None)
                                if dealt is part:
                                    split.append(part)
                                elif blocked is not None:
                                    split.append(blocked)
                                part = dealt
                            out.append(part)
                    elif (
                        distributed := _distribute_lane_loop(s, lane, coop)
                    ) is not None:
                        for x in distributed:
                            if uniform and is_lane_loop(x):
                                x, blocked = deal(x)
                                if blocked is not None:
                                    split.append(blocked)
                            out.append(x)
                    elif (
                        sunk := _sink_lane_loop(
                            s,
                            lane,
                            coop,
                            # Staging writes ahead of the device loop only where
                            # the jam, which took such a loop before, can't.
                            staging := [],
                            const_extent(s) * copies(s.body) > MAX_LANE_COPIES,
                        )
                    ) is not None:
                        parts = []
                        for x in sunk:
                            if isinstance(x, ast.For) and any(x is w for w in staging):
                                # As a split's staging parts are.
                                dealt, blocked = deal(x) if uniform else (x, None)
                                if dealt is x:
                                    split.append(x)
                                elif blocked is not None:
                                    split.append(blocked)
                                x = dealt
                            parts.append(x)
                        out += splice(parts, uniform)
                    else:
                        if folded_lanes(s.body) - {lane}:
                            raise metal_unsupported(
                                "a lane loop around an MPP op holds a reduction "
                                "over another lane loop"
                            )
                        n = const_extent(s) * copies(s.body)
                        if n > MAX_LANE_COPIES:
                            raise metal_unsupported(
                                f"a lane loop around an MPP op would run {n} copies "
                                f"of its Scalar work per thread (max {MAX_LANE_COPIES})"
                                + stride_hint(runtime_strides)
                            )
                        jam = _jam_lane_loop(s, coop, taken)
                        body = jam.jam()
                        jammed.update(jam.dependent - {lane})
                        copies_of.update((id(x), n) for x in body)
                        out += body
                    continue
            elif isinstance(s, ast.If):
                inner = uniform and replicas.uniform(s.test)
                s.body = splice(s.body, inner)
                s.orelse = splice(s.orelse, inner)
            out.append(s)
        return out

    result = _loads_first_all(
        splice(_dead_code(stmts)),
        split,
        coop,
        tensor_dtypes,
        tg_buffers,
        frozenset(replicas.blocked),
        tg_size,
    )
    leaked = jammed & set().union(*map(names_read, result))
    assert not leaked, f"lane-dependent names read outside their copies: {leaked}"
    return result
