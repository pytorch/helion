"""Stage a row-invariant operand through shared memory once per CTA.

Role: kernel-definition pass under ``cute_share_invariant_operands`` (off by
default).  ``has_row_invariant_operands`` is the kernel structure that offers
the knob; ``heuristics.cute_shared_operand_rows`` decides per shape whether
it is live (the seeded layout exists, the operands carry at least the bytes
each row streams in, and none of this pass's known declines applies to that
layout: ``staging_declines`` reads them off the device IR), seeds it exactly
there, and the knob is pinned off elsewhere.  The pass stages only a kernel
that stores a row before its reductions, a residual sum
(``stores_a_row_before_its_reductions``, which the gate reads too): without
one the staging measured slower at equal config.

A persistent row reduction whose CTA runs several row groups (``num_threads
[R, T]``: ``thread_idx()[1]`` picks the row, ``thread_idx()[0]`` the lanes of
it) reads an operand indexed by the reduction lanes alone (a LayerNorm's
weight and bias, ``in2[:]``) in every group: each group issues the same packet
loads, after its own reductions::

    reduction_lane_base_1 = cutlass.Int32(cute.arch.thread_idx()[0]) * 8
    ...  # the row's loads, sweeps, reductions
    w0 = _cute_load_v16b_if(
        in2.iterator
        + cutlass.Int32(reduction_lane_base_1 + cutlass.Int32(0))
        * cutlass.Int32(in2.layout.stride[0]),
        reduction_lane_base_1 + cutlass.Int32(0) < 768,
        ir.VectorType.get([8], cutlass.Uint16.mlir_type),
    )

R groups read the same 3 KB of ``in2`` and ``in3`` from global memory per CTA.
Here group 0 alone issues those loads, right after the row's first loads
(before the first loop or reduction of the body), and stores each packet to a
shared image of the operands; one CTA barrier before the first use, and every
group reads its packets from the image::

    _shr_img_0 = cute.arch.alloc_smem(cutlass.Uint16, 1536, alignment=16)
    if cutlass.Int32(cute.arch.thread_idx()[1]) == cutlass.Int32(0):
        _shr_val_0 = _cute_load_v16b_if(<the same call>)
        cute.arch.store(_shr_img_0 + (reduction_lane_base_1 + cutlass.Int32(0)),
            _shr_val_0)
        ...                                   # in3's packets at 768 + E
    ...
    cute.arch.barrier()
    w0 = cute.arch.load(_shr_img_0 + (reduction_lane_base_1 + cutlass.Int32(0)),
        ir.VectorType.get([8], cutlass.Uint16.mlir_type))

On a GB300, OPT's residual add + LayerNorm of bf16 [N, 768] rows at the
configs a search picks, 2 or 4 one-warp row groups a CTA, runs 6-16% faster
cold staged than at the same config without (4 groups: 5.12 us against 6.02
at N = 4096, 6.14 against 7.30 at 6144, 9.91 against 11.07 at 12288, 23.93
against 25.80 at 32768).  The operands of one carrier
share one image, each starting on a 16-byte boundary: an allocation per
operand read slower (12288 rows on 4 groups: 10.62 us against 9.76 for one
image; 6144 rows: 7.18 against 6.18), with the same instructions (the PTX
differs in its ``.shared`` declarations only) and whatever the image's size
(3 to 8 KB read alike).  Each image element is the value the same lane of
group 0 loaded with the same call (its predicate and cache hint included), so
every group computes the same values as before.

What the pass proves before it rewrites:

* The operand.  A statement of the kernel's straight-line body (no loop, no
  branch) ``NAME = <packet load>`` (``match_packet_access``: a plain,
  cache-hinted or predicated packet) whose address is ``T.iterator + E *
  cutlass.Int32(T.layout.stride[0])`` (or ``T.iterator + E``) with stride 1
  proven along ``T``'s dimension 0, and whose index ``E`` and predicate depend
  on the thread index through ``thread_idx()[0]`` only: every name they read is
  bound once in the straight-line body to an expression of constants,
  constexpr values, the kernel's uniform arguments, ``T``'s layout, casts and
  integer arithmetic of such names and ``cute.arch.thread_idx()[0]``.  No
  block index, no other thread axis, no loop variable: the index has no row
  term.  The packet's carrier is as wide as ``T``'s elements, so the image
  indexes like ``T``.
* The CTA.  The launch shape is static and the thread axes that index no
  staged operand hold at least two threads together (the row groups); the
  lanes of axis 0 run in every group, so group 0 covers every lane.  Every
  lane's index is a multiple of the packet width and no two lanes of one
  load share it, so the lanes' packets are disjoint and the image's vector
  accesses, each part of it starting on a 16-byte boundary, are aligned as
  the global packets were.
* The image.  Two staged packets of one tensor that share an element are the
  same call (``ast.dump``): the image holds one value for each element.
* The barrier.  Every staged load is a top-level statement of a body with no
  ``return``: all threads reach the one barrier placed before the first of
  them, once.
* The effects.  Every write of the kernel names the tensors it writes
  (``one_trip_packets._writes``: a generated store's address, a subscript
  store into a kernel tensor or a register or shared-memory container; a call
  ``packet_access.call_write_roots`` does not clear, such as
  ``_cute_resident_store_vector``, or a subscript store into anything else,
  may write anything and ends the proof), every tensor they name is proven
  not to share memory with any staged tensor (``proven_disjoint_tensor_pairs``:
  two arguments may be one tensor or overlapping views), and none sits
  between the staging point and the last staged load: the image holds what
  the original loads would have read.  The packed calls
  of ``cute_pair_lane_math`` (``PACKED_LANE_CALLS``) write registers only.
* The budget.  The images (each part the span of indices the lanes of axis 0
  read, in packets) fit the target's per-block shared memory together with
  what the body already allocates (``kernel_smem_footprint``'s upper bound
  and its padding): the limit of the backend's final check
  (``target_facts.max_smem_per_block``, static allocations capped at 48 KiB
  below sm_90), so a staged kernel never fails that check.

Anything else leaves the body as it was.

Why a knob: the staging trades each group's loads of the operand for group
0's stores, a CTA barrier and the shared reads, and the trade loses on some
layouts.  At the same configs on a GB300 (cold, pass on against off): Swin's
LayerNorm of 512-wide bf16 rows on eight groups of a warp, 4 packets of 8
bytes a lane per operand, 55.8 us against 52.6, with or without the
evict_last hint its config gives the loads; a 512-wide mean on two groups,
one 32-byte packet of one operand a lane, 5.70 against 5.54 unhinted (5.84
with its ``l1_l2_last`` hint).  An L2-policy hint (``l1_l2_last``) on the
staged loads costs the lead group too: the 6144-row LayerNorm on two groups
ran 7.86 us staged with it against 7.30 unstaged, and 6.24 staged unhinted.
The search keeps the trade where it wins.  The kernel's structure offers
the knob wherever a row reduction loads such an operand
(``has_row_invariant_operands``), at every extent, so that every shape has
one structural fingerprint.  The knob is live at a shape under three
conditions: the shape holds the seeded layout on one row tile axis, the
persistent row on 2 or 4 one-warp rows at its 16-byte packet (rows on
several tile axes take that layout as a seed, with the knob pinned off:
this pass stages one row axis); the row-invariant operands carry at
least the bytes each row streams in; and none of this pass's known declines
applies to that layout (``staging_declines``: on the train kernels, exactly
where the layout stages).  Exactly there the compiler seeds carry it on
(``shared_operand_row_seed_configs``); at any other shape normalization
pins it off, an explicit True included, although this pass could stage
some layout there (4 rows of 128 threads at 2048 wide; a 512-wide mean of
one operand, where a staged config ran 3.776 us against 3.904 unstaged,
but the search with the knob live landed worse than without it).
"""

from __future__ import annotations

import ast
import dataclasses
from typing import TYPE_CHECKING
from typing import Callable

import torch

from ...language.memory_ops import load
from ...language.memory_ops import store
from ..ast_extension import iter_statements
from ..ast_extension import statement_from_string
from ..device_ir import ReductionLoopGraphInfo
from ..device_ir import RootGraphInfo
from ..fx_side_effects import is_impure_node
from ..inductor_lowering import ReductionLowering
from ..utils import indexed_dims
from ._ast_pass_utils import call_path
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import deep_clone
from ._ast_pass_utils import name_assignment
from ._ast_pass_utils import names_read
from ._ast_pass_utils import tensor_roots_may_alias
from .one_trip_packets import _stored_names
from .one_trip_packets import _writes
from .one_trip_packets import single_definitions
from .packet_access import match_packet_access
from .pair_lane_math import PACKED_LANE_CALLS
from .smem_footprint import _CUTLASS_TYPE_BYTES
from .thread_budget import thread_idx_axis
from .uniform_comparison import match_uniform_float_gt

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Mapping

    from ..device_ir import DeviceIR

# Integer casts the generated index arithmetic wraps its terms in.
_INTEGER_CASTS = frozenset(
    {"cutlass.Int32", "cutlass.Int64", "cutlass.Uint32", "cutlass.Uint64", "int"}
)
# Calls that end the run of a row's first loads: the staging goes before the
# first statement that is a loop or a branch or calls one of these.
_SYNC_CALLS = ("barrier", "warp_reduction", "reduce", "shuffle", "sync")
IMAGE_PREFIX = "_shr_img_"
VALUE_PREFIX = "_shr_val_"
# What ``cute_pair_lane_math`` puts into a lane loop for code that this proof takes:
# calls that write registers only, which ``call_write_roots`` does not list (it treats
# an unlisted call as writing anything).  Not the packed division, whose scalar form it
# declines, too.
_REGISTER_CALLS = PACKED_LANE_CALLS


@dataclasses.dataclass
class _Staged:
    index: int  # position of the load statement in the body
    target: str
    tensor: str
    access_call: ast.Call
    offset: ast.expr  # the element index E
    width: int
    carrier: str
    vector_type: ast.Call
    elements: frozenset[int]  # the indices of T the lanes of axis 0 read


class _LaneValues:
    """The integer value of a lane-only expression at lane ``t`` of axis 0,
    and the check that an expression is lane-only (see the module docstring)."""

    def __init__(
        self,
        definitions: Mapping[str, ast.expr],
        constexpr_values: Mapping[str, int],
        uniform_names: frozenset[str],
        tensor: str,
    ) -> None:
        self.definitions = definitions
        self.constexpr_values = constexpr_values
        self.uniform_names = uniform_names
        self.tensor = tensor

    def lane_only(self, node: ast.AST, seen: frozenset[str] = frozenset()) -> bool:
        if isinstance(node, ast.Constant):
            return isinstance(node.value, (int, bool))
        if (axis := thread_idx_axis(node)) is not None:
            return axis == 0
        if isinstance(node, ast.Name):
            if node.id in self.constexpr_values or node.id in self.uniform_names:
                return True
            # A name bound twice (``lane = 0`` .. ``lane = tid * 8``) may
            # hold another value at the staging point than at its load.
            if node.id in seen or node.id not in self.definitions:
                return False
            return self.lane_only(self.definitions[node.id], seen | {node.id})
        if isinstance(node, ast.BinOp):
            return isinstance(
                node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)
            ) and (self.lane_only(node.left, seen) and self.lane_only(node.right, seen))
        if isinstance(node, ast.UnaryOp):
            return isinstance(node.op, ast.USub) and self.lane_only(node.operand, seen)
        if isinstance(node, ast.Compare):
            return (
                len(node.ops) == 1
                and isinstance(node.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE))
                and self.lane_only(node.left, seen)
                and self.lane_only(node.comparators[0], seen)
            )
        if isinstance(node, ast.BoolOp):
            return isinstance(node.op, ast.And) and all(
                self.lane_only(value, seen) for value in node.values
            )
        if isinstance(node, ast.Call):
            return (
                call_path_str(node.func) in _INTEGER_CASTS
                and len(node.args) == 1
                and not node.keywords
                and self.lane_only(node.args[0], seen)
            )
        if isinstance(node, ast.Subscript):
            # ``T.layout.stride[k]`` / ``T.layout.shape[k]``: uniform.
            path = call_path(node.value)
            return (
                path is not None and path[0] == self.tensor and path[1:2] == ("layout",)
            )
        return False

    def value(self, node: ast.AST, lane: int) -> int | None:
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if thread_idx_axis(node) == 0:
            return lane
        if isinstance(node, ast.Name):
            if node.id in self.constexpr_values:
                return self.constexpr_values[node.id]
            if node.id in self.definitions:
                return self.value(self.definitions[node.id], lane)
            return None
        if isinstance(node, ast.Call) and call_path_str(node.func) in _INTEGER_CASTS:
            return self.value(node.args[0], lane) if len(node.args) == 1 else None
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            operand = self.value(node.operand, lane)
            return None if operand is None else -operand
        if isinstance(node, ast.BinOp):
            left = self.value(node.left, lane)
            right = self.value(node.right, lane)
            if left is None or right is None:
                return None
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, (ast.FloorDiv, ast.Mod)) and right > 0:
                return (
                    left // right if isinstance(node.op, ast.FloorDiv) else left % right
                )
        return None


def _one_dim_offset(pointer: ast.expr) -> tuple[str, ast.expr] | None:
    """``(T, E)`` of ``T.iterator + E * cutlass.Int32(T.layout.stride[0])``
    or ``T.iterator + E``."""
    # ``ptr = in2.iterator`` .. ``cute.arch.load(ptr, ...)`` names no index.
    if not (isinstance(pointer, ast.BinOp) and isinstance(pointer.op, ast.Add)):
        return None
    base = call_path(pointer.left)
    if base is None or len(base) != 2 or base[1] != "iterator":
        return None
    tensor = base[0]
    term = pointer.right
    if isinstance(term, ast.BinOp) and isinstance(term.op, ast.Mult):
        stride = term.right
        if (
            isinstance(stride, ast.Call)
            and call_path_str(stride.func) in _INTEGER_CASTS
        ):
            stride = stride.args[0] if len(stride.args) == 1 else stride
        if (
            isinstance(stride, ast.Subscript)
            and call_path(stride.value) == (tensor, "layout", "stride")
            and isinstance(stride.slice, ast.Constant)
            and stride.slice.value == 0
        ):
            offset = term.left
            if (
                isinstance(offset, ast.Call)
                and call_path_str(offset.func) in _INTEGER_CASTS
            ):
                offset = offset.args[0] if len(offset.args) == 1 else offset
            return tensor, offset
        # ``in2.iterator + E * 2``: no stride-1 element index of ``in2``.
        return None
    if tensor in names_read(term):
        return None
    return tensor, term


def _ends_first_loads(stmt: ast.stmt) -> bool:
    if isinstance(stmt, (ast.For, ast.While, ast.If, ast.With, ast.Try)):
        return True
    for child in ast.walk(stmt):
        if isinstance(child, ast.Call):
            name = call_path_str(child.func) or ""
            # ``cute.arch.sync_threads()`` ahead of the first loop: the
            # staging goes before it.
            if any(part in name for part in _SYNC_CALLS):
                return True
    return False


def has_row_invariant_operands(device_ir: DeviceIR) -> bool:
    """Whether the kernel loads an operand indexed by the reduction
    dimensions alone beside a row it tiles: an ``hl.load`` whose subscript is
    all full slices (``w[:]``, the weight and bias of helion.inductor's
    LayerNorm) and another whose subscript names a tile.  Structure only, so
    ``cute_share_invariant_operands`` is offered at every shape of such a
    kernel; whether a config's CTA runs several row groups and the staging
    holds is the pass's to prove at codegen."""
    invariant = tiled = False
    for info in device_ir.graphs:
        for node in info.graph.find_nodes(op="call_function", target=load):
            index = node.args[1]
            if _whole_slices(index):
                invariant = True
            elif isinstance(index, (list, tuple)) and any(
                isinstance(item, torch.fx.Node) for item in index
            ):
                tiled = True
    return invariant and tiled


def _whole_slices(index: object) -> bool:
    return (
        isinstance(index, (list, tuple))
        and bool(index)
        and all(isinstance(item, slice) and item == slice(None) for item in index)
    )


def _one_contiguous_dim(tensor_node: object) -> bool:
    """Whether the host tensor ``tensor_node`` names is one dimension of
    stride 1, in a dtype whose masked packets the pass reads: the address it
    stages, ``T.iterator + E * T.layout.stride[0]`` with that stride proven 1.
    An fp16 tensor's masked packets load through a select of the address
    (``ptr if mask else ...``), which the pass does not read.  A symbolic
    stride is not compared (that would guard it)."""
    tensor = (
        tensor_node.meta.get("val") if isinstance(tensor_node, torch.fx.Node) else None
    )
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.ndim != 1
        or tensor.dtype == torch.float16
    ):
        return False
    stride = tensor.stride(0)
    return isinstance(stride, int) and stride == 1


def _takes_more_than_one(item: slice, size: object) -> bool:
    """Whether the slice ``item`` of a dimension of ``size`` elements selects
    more than one of them.  A symbolic size or bound is not compared
    (comparing it would guard it): such a slice counts as more than one,
    unless its own bounds select at most one element whatever the size."""
    bounds = (item.start, item.stop, item.step)
    if not all(bound is None or isinstance(bound, int) for bound in bounds):
        return True
    if isinstance(size, int):
        return len(range(*item.indices(size))) > 1
    start, stop, step = item.start, item.stop, item.step or 1
    if start is None and step > 0:
        start = 0
    if start is not None and stop is not None and start >= 0 and stop >= 0:
        return len(range(start, stop, step)) > 1
    return True


def _stores_a_row(node: torch.fx.Node) -> bool:
    """Whether the ``hl.store`` ``node`` writes a row of its tensor: its
    subscript takes more than one element of some dimension (a slice that
    selects more than one, or a dimension no entry names: one an Ellipsis
    spans, or one past the subscript).  A statistic
    of the row leaves the reduction dimension out, flat (``mean[tile]``) or
    kept as a column of one element (``mean[tile, :]`` into ``[rows, 1]``,
    the keepdim form of Inductor's saved mean and rstd, or ``mean[tile, 0:1]``
    into a wider buffer).  A symbolic size counts as more than one element
    (comparing it would guard it)."""
    tensor = (
        node.args[0].meta.get("val")
        if isinstance(node.args[0], torch.fx.Node)
        else None
    )
    index = node.args[1]
    if not isinstance(tensor, torch.Tensor) or not isinstance(index, (list, tuple)):
        return False
    # The tensor dim of each entry: a None takes a position of the subscript
    # and no dim of the tensor (out0[None, tile_x, :] into [rows, 768]), an
    # Ellipsis the dims the other entries leave.
    dims = indexed_dims(tensor.ndim, index)
    if any(
        isinstance(item, slice) and _takes_more_than_one(item, tensor.shape[dim])
        for dim, item in zip(dims, index, strict=True)
        if dim is not None
    ):
        return True
    # A dim no entry names (one an Ellipsis spans, or past the subscript) is
    # taken whole.
    named = {dim for dim in dims if dim is not None}
    return any(
        not isinstance(size := tensor.shape[dim], int) or size > 1
        for dim in range(tensor.ndim)
        if dim not in named
    )


def stores_a_row_before_its_reductions(device_ir: DeviceIR) -> bool:
    """Whether the kernel stores a row whose value no reduction feeds (a
    residual sum it computes before its first reduction): a row store
    (``_stores_a_row``) of its root graph that reads none of its
    reductions' results.  The staging runs only on such a kernel: the pass
    (``passes.pipeline._share_row_invariant_operands``) and the knob's gate
    (``staging_declines``) both read this, so the knob is live only where the
    pass stages.  At equal config on GB300 the staging ran 5-10% faster with
    that store and 1-12% slower without it, at 512 and 768 wide rows, 12288 to
    32768 rows, two and four rows a CTA, bare seeds and tuned reloads and
    cache hints (OPT's residual LayerNorm with and without its stored
    residual sum, and a train LayerNorm with one added); an empirical
    structural condition.  It is a structural proxy for what ncu measured
    there: the stored row's values stay live in the unstaged kernel and raise
    its registers past an occupancy step, which the staging takes back.  It
    also admits a row store that keeps nothing live, a constant fill or a
    plain copy of an input row; the knob-off twins cover such a wrong call."""
    for info in device_ir.graphs:
        if not isinstance(info, RootGraphInfo):
            continue
        reduced: set[torch.fx.Node] = set()
        for node in info.graph.nodes:
            if node.op != "call_function":
                continue
            if isinstance(node.meta.get("lowering"), ReductionLowering) or any(
                source in reduced for source in node.all_input_nodes
            ):
                reduced.add(node)
            elif (
                node.target is store
                and len(node.args) > 2
                and isinstance(node.args[2], torch.fx.Node)
                and node.args[2] not in reduced
                and _stores_a_row(node)
            ):
                return True
    return False


def staging_declines(device_ir: DeviceIR) -> str:
    """Why this pass would leave the code of the layout the knob is seeded on
    as it was, read off the device IR; empty where none of its known declines
    applies.

    ``heuristics.cute_shared_operand_rows`` makes the knob live only where
    this is empty, so that the knob is live where it changes the seeded
    layout's code.  Binding decides that before any code is generated, so the
    facts the pass proves on the generated body are read here off the graph
    that body is generated from.  On that layout (the sole row reduction
    beside one tile axis, persistent, on one-warp rows) the body walks the row
    in a lane loop for each reduction and a last one after them.  It loads an
    operand's packets before the lane loop of the first reduction that reads
    the operand, or before the last loop when none does; it stores the row's
    tensors after the last loop; and a store that leaves the reduction
    dimension out (a statistic of the row, its mean or its rstd, flat or kept
    as a ``[rows, 1]`` column) goes where its program order puts it among
    the reductions.  So the pass declines (and so does this, in this order)
    on:

    * a branch or a loop in the row's body (a graph besides the root and its
      reduction loops): not that layout;
    * a write its proof does not read (``one_trip_packets._writes``): a
      dropout's ``rand > p``, whose cutoff the backend hoists into a helper
      call (``uniform_comparison``, ``match_uniform_float_gt``), and any
      side effect but a load or a store, an atomic say;
    * no operand it can stage: one dimension of stride 1, not fp16 (whose
      masked packets load through an address select it does not read);
    * a store into an operand it stages;
    * an operand it stages that the row's first reduction reads: that
      operand's packets load before the first lane loop, which the staging
      point may not follow;
    * a store between the row's first reduction and the loads of the last
      operand it stages (a statistic stored before that operand's sweep): a
      write between the staging point and the last staged load;
    * no row stored before the reductions (``stores_a_row_before_its_
      reductions``, which the pass reads too): there the staging measured
      slower at equal config.

    These are the declines the train kernels meet, where the knob is live
    exactly where the seeded layout stages.  That is shown, not proven: the
    pass can still decline a live knob's layout for a reason read only off
    the generated code (another call its write proof does not clear, the
    per-block budget with what the body allocates, overlapping lane packets,
    a persistent form the backend refuses, which renders looped), and that
    config then renders as its knob-off twin, which costs the search one
    timing and changes no result.

    The text completes the knob's warning, "... and at this shape <text>"."""
    roots = [info for info in device_ir.graphs if isinstance(info, RootGraphInfo)]
    # A device loop in the row's body (``for tile_n in hl.tile(n)`` summing
    # the row in pieces) is no persistent row.
    if len(roots) != 1 or any(
        not isinstance(info, (RootGraphInfo, ReductionLoopGraphInfo))
        for info in device_ir.graphs
    ):
        return "its row's body branches or loops"
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            if node.op == "call_function" and match_uniform_float_gt(node) is not None:
                return (
                    "it draws a random cutoff (a dropout's rand > p), whose helper "
                    "call the staging's write proof does not read"
                )
    nodes = [node for node in roots[0].graph.nodes if node.op == "call_function"]
    if any(
        node.target is not load and node.target is not store and is_impure_node(node)
        for node in nodes
    ):
        return (
            "it has a side effect other than a load or a store (an atomic), which "
            "the staging's write proof does not read"
        )
    operands = [
        node
        for node in nodes
        if node.target is load
        and _whole_slices(node.args[1])
        and _one_contiguous_dim(node.args[0])
    ]
    if not operands:
        return (
            "none of its row-invariant operands is one dimension of stride 1 in a "
            "dtype whose masked packets the staging reads (fp16 is not)"
        )
    staged = {id(node.args[0].meta["val"]) for node in operands}
    # ``w[:] = ...`` beside the row's ``w[:]`` loads.
    if any(
        node.target is store
        and isinstance(node.args[0], torch.fx.Node)
        and id(node.args[0].meta.get("val")) in staged
        for node in nodes
    ):
        return "it stores into a row-invariant operand"
    position = {node: number for number, node in enumerate(nodes)}
    reductions = [
        node
        for node in nodes
        if isinstance(node.meta.get("lowering"), ReductionLowering)
    ]
    # ``out[tile, :] = x[tile, :] * w[:]`` alone: no reduction to stage around.
    if not reductions:
        return "its row has no reduction"
    # Each staged operand's lane loop: the first reduction that reads it, or
    # the last loop (``len(reductions)``) when none does.
    loops = []
    for operand in operands:
        reached = {operand}
        for node in nodes[position[operand] + 1 :]:
            if any(source in reached for source in node.all_input_nodes):
                reached.add(node)
        loops.append(
            next(
                (number for number, node in enumerate(reductions) if node in reached),
                len(reductions),
            )
        )
    if min(loops) == 0:
        return (
            "its first reduction reads a row-invariant operand, whose loads then "
            "come before the staging point"
        )
    last = max(loops)
    end = position[reductions[last]] if last < len(reductions) else len(nodes)
    for node in nodes[position[reductions[0]] + 1 : end]:
        if node.target is store and not _stores_a_row(node):
            return (
                "it stores a statistic of the row (a store that leaves the "
                "reduction dimension out) after its first reduction and before "
                "a row-invariant operand loads"
            )
    if not stores_a_row_before_its_reductions(device_ir):
        return (
            "it stores no row it computes before its first reduction (a residual "
            "sum), and without one the staging measured slower at equal config"
        )
    return ""


def share_row_invariant_operands(
    definition: ast.FunctionDef,
    *,
    thread_block_dims: tuple[int, int, int] | None,
    constexpr_values: Mapping[str, int],
    uniform_names: frozenset[str],
    tensor_element_bytes: Mapping[str, int],
    proven_tensor_stride_values: Mapping[tuple[str, int], int],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]],
    footprint: Callable[[ast.FunctionDef], tuple[int | None, int]],
    smem_budget: Callable[[], int],
) -> bool:
    """Rewrite ``definition`` in place (see the module docstring); returns
    whether it staged anything.  ``tensor_element_bytes`` maps the kernel's
    tensor arguments to their element widths, ``proven_disjoint_tensor_pairs``
    holds the pairs of them proven not to share memory
    (``DeviceFunction.proven_disjoint_tensor_pairs``), ``footprint`` returns
    the upper bound (or None) and the alignment padding of the shared memory
    a kernel definition allocates, ``smem_budget`` the device's per-block
    budget."""
    # An inexact launch names no row groups (unpacking it would raise); a
    # CTA of one row group shares nothing, and staging would only add the
    # image, the lead block and its barrier around the group's own loads:
    #     _shr_img_0 = cute.arch.alloc_smem(cutlass.Uint16, 1536, alignment=16)
    #     if cutlass.Int32(cute.arch.thread_idx()[1]) == cutlass.Int32(0): ...
    if thread_block_dims is None:
        return False
    lanes_x, groups_y, groups_z = thread_block_dims
    if groups_y * groups_z < 2 or lanes_x < 1:
        return False
    body = definition.body
    # A thread that returns early never reaches the barrier the others wait
    # at before their first staged load (``if ...: return`` ahead of it).
    if any(isinstance(node, ast.Return) for stmt in body for node in ast.walk(stmt)):
        return False
    # The names the straight-line body binds once and nothing else in the
    # kernel rebinds.
    definitions = {
        name: stmt.value
        for name, stmt in single_definitions(body, _stored_names(body)).items()
    }
    staged: list[_Staged] = []
    for index, stmt in enumerate(body):
        if (assignment := name_assignment(stmt)) is None:
            continue
        target, value = assignment
        access = match_packet_access(value)
        if (
            access is None
            or not access.is_vector
            or access.width is None
            or access.carrier not in _CUTLASS_TYPE_BYTES
        ):
            continue
        located = _one_dim_offset(access.pointer)
        if located is None:
            continue
        tensor, offset = located
        if (
            tensor not in tensor_element_bytes
            or tensor_element_bytes[tensor] != _CUTLASS_TYPE_BYTES[access.carrier]
            or proven_tensor_stride_values.get((tensor, 0)) != 1
        ):
            continue
        lanes = _LaneValues(definitions, constexpr_values, uniform_names, tensor)
        reads = [offset] + ([access.predicate] if access.predicate is not None else [])
        reads += [keyword.value for keyword in access.keywords]
        # A cache hint (``cop='cs'``) is the same string for every lane; any
        # other read must be a lane value (``x < rows`` with ``rows`` no
        # uniform name may differ between group 0 and the others).
        if not all(
            lanes.lane_only(node)
            or (isinstance(node, ast.Constant) and isinstance(node.value, str))
            for node in reads
        ):
            continue
        values = [
            value
            for lane in range(lanes_x)
            if (value := lanes.value(offset, lane)) is not None
        ]
        # Every lane's packet starts on a multiple of the packet width: the
        # image's parts start on 16-byte boundaries, so its vector accesses
        # keep the alignment the global packets had.  The lanes' packets are
        # distinct, so disjoint: two lanes of one load writing one slot of the
        # image (``(tid % 16) * 8`` under ``tid < 16``) would race, and their
        # groups would read one value where they loaded two.
        if (
            len(values) != lanes_x
            or min(values) < 0
            or any(value % access.width for value in values)
            or len(set(values)) != lanes_x
        ):
            continue
        vector_type = access.vector_type
        assert vector_type is not None
        staged.append(
            _Staged(
                index,
                target,
                tensor,
                access.call,
                offset,
                access.width,
                access.carrier,
                vector_type,
                frozenset(
                    value + element
                    for value in values
                    for element in range(access.width)
                ),
            )
        )
    if not staged:
        return False
    tensors = list(dict.fromkeys(item.tensor for item in staged))
    # Two staged packets of one tensor that read an element in common must
    # be the same call: the image holds one value for each element.
    for number, item in enumerate(staged):
        for other in staged[number + 1 :]:
            if (
                item.tensor == other.tensor
                and item.elements & other.elements
                and ast.dump(item.access_call) != ast.dump(other.access_call)
            ):
                return False
    # No write of the kernel may reach a staged tensor, and every write must
    # name what it writes (``one_trip_packets._writes``: a generated store's
    # address, a subscript store into a kernel tensor; a call that may write
    # memory it does not name, a subscript store into anything else, ends
    # the proof).  A written tensor of another name must be proven apart
    # from every staged one: two arguments may be one tensor or overlapping
    # views, and a store to ``out0`` ahead of the staging point would then
    # write ``in2`` elements that group 0 loads before the barrier that made
    # another group's store visible.
    kernel_tensors = set(tensor_element_bytes)
    writes = _writes(body, kernel_tensors, register_calls=_REGISTER_CALLS)
    if writes is None or any(
        tensor_roots_may_alias(
            frozenset(tensors), write.roots, proven_disjoint_tensor_pairs
        )
        for write in writes
    ):
        return False
    # The staging point: after every name the staged calls read is bound and
    # after the row's first loads, before the first loop, branch or collective.
    needed = set().union(*(names_read(item.access_call) for item in staged))
    last_definition = max(
        (
            index
            for index, stmt in enumerate(body)
            if (assignment := name_assignment(stmt)) is not None
            and assignment[0] in needed
        ),
        default=-1,
    )
    stage_at = next(
        (
            index
            for index in range(last_definition + 1, len(body))
            if _ends_first_loads(body[index])
        ),
        None,
    )
    first_load = min(item.index for item in staged)
    # A call reading a name bound after the row's first loop (``late = base +
    # 0`` there) has no staging point ahead of its load.
    if stage_at is None or stage_at > first_load:
        return False
    last_load = max(item.index for item in staged)
    # The staged loads move up to the staging point: no write of any kernel
    # tensor may sit between it and the last of them.
    moved = {id(stmt) for stmt in iter_statements(body[stage_at:last_load])}
    if any(id(write.statement) in moved for write in writes):
        return False
    # One image of each carrier for all the staged tensors that use it, each
    # tensor's part starting on a 16-byte boundary and covering every index
    # its lanes read.  Separate allocations of the same bytes read slower
    # (GB300, 12288 x 768 LayerNorm rows on 4 groups: 10.62 us cold with an
    # image per tensor against 9.76 with one; 6144 rows: 7.18 against 6.18).
    image_carriers: dict[str, str] = {}
    tensor_lengths: dict[str, int] = {}
    for item in staged:
        # ``in2`` loaded as Uint16 and as BFloat16 packets: an image holds one.
        if image_carriers.setdefault(item.tensor, item.carrier) != item.carrier:
            return False
        end = max(item.elements) + 1
        tensor_lengths[item.tensor] = max(tensor_lengths.get(item.tensor, 0), end)
    taken = {node.id for node in ast.walk(definition) if isinstance(node, ast.Name)}

    def fresh(name: str) -> str:
        while name in taken:
            name += "_"
        taken.add(name)
        return name

    image_names: dict[str, str] = {}  # carrier -> image name
    image_lengths: dict[str, int] = {}  # carrier -> elements
    tensor_bases: dict[str, int] = {}  # tensor -> element offset in its image
    for tensor in tensors:
        carrier = image_carriers[tensor]
        if carrier not in image_names:
            image_names[carrier] = fresh(f"{IMAGE_PREFIX}{len(image_names)}")
            image_lengths[carrier] = 0
        per_packet = 16 // _CUTLASS_TYPE_BYTES[carrier]
        start = -(-image_lengths[carrier] // per_packet) * per_packet
        tensor_bases[tensor] = start
        image_lengths[carrier] = start + tensor_lengths[tensor]

    def image_pointer(item: _Staged, placeholder: str) -> str:
        # ``item``'s element in its image: ``IMAGE + ({E})`` or ``IMAGE +
        # (BASE + ({E}))``, ``{E}`` the ``placeholder`` of its index.
        name = image_names[image_carriers[item.tensor]]
        base = tensor_bases[item.tensor]
        index = f"{{{placeholder}}}"
        return f"{name} + ({index})" if base == 0 else f"{name} + ({base} + ({index}))"

    group_axes = [axis for axis, extent in ((1, groups_y), (2, groups_z)) if extent > 1]
    lead = " & ".join(
        f"(cutlass.Int32(cute.arch.thread_idx()[{axis}]) == cutlass.Int32(0))"
        for axis in group_axes
    )
    original = list(body)
    prologue: list[ast.stmt] = []
    for carrier, name in image_names.items():
        prologue.append(
            statement_from_string(
                f"{name} = cute.arch.alloc_smem({carrier}, "
                f"{image_lengths[carrier]}, alignment=16)"
            )
        )
    lead_body: list[str] = []
    placeholders: dict[str, ast.AST] = {}
    for number, item in enumerate(staged):
        value_name = fresh(f"{VALUE_PREFIX}{number}")
        placeholders[f"call_{number}"] = deep_clone(item.access_call)
        placeholders[f"offset_{number}"] = deep_clone(item.offset)
        lead_body.append(f"    {value_name} = {{call_{number}}}")
        pointer = image_pointer(item, f"offset_{number}")
        lead_body.append(f"    cute.arch.store({pointer}, {value_name})")
    prologue.append(
        statement_from_string(f"if {lead}:\n" + "\n".join(lead_body), **placeholders)
    )
    replacements: dict[int, ast.stmt] = {}
    for item in staged:
        pointer = image_pointer(item, "offset")
        replacements[item.index] = statement_from_string(
            f"{item.target} = cute.arch.load({pointer}, {{vector}})",
            offset=deep_clone(item.offset),
            vector=deep_clone(item.vector_type),
        )
    new_body: list[ast.stmt] = []
    for index, stmt in enumerate(original):
        if index == stage_at:
            new_body.extend(prologue)
        if index == first_load:
            new_body.append(statement_from_string("cute.arch.barrier()"))
        new_body.append(replacements.get(index, stmt))
    definition.body[:] = new_body
    high, padding = footprint(definition)
    if high is None or high + padding > smem_budget():
        definition.body[:] = original
        return False
    return True
