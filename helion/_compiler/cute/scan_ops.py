"""CuTe-backend codegen for ops defined in ``helion.language.scan_ops``.

Backend-specific codegen bodies live here (not in the backend-neutral language
module).  Importing this module runs the ``@_decorators.codegen(op, "cute")``
registrations; ``scan_ops`` imports it at the bottom so registration keeps the
same eager timing as before.

Lowering strategy
-----------------

``hl.associative_scan`` first tries the register / warp-shuffle lowering in
:func:`_cute_try_parallel_scan`, which reuses the per-lane values the tile body
already loaded and never re-reads global memory:

* **Lane-looped scan axis** (one thread walks the whole axis in a lane loop):
  a loop-carried in-thread prefix per stream, ``acc = combine(acc, value)``,
  seeded on the first lane.  When lane / vector loops over *other* axes are
  nested inside the scan lane loop the prefix lives in a small register
  fragment indexed by those inner lane coordinates (one slot per column).
* **Thread-split scan axis** (``T`` threads on CUDA thread axis 0): each lane
  step is a chunk of ``T`` consecutive elements, scanned with a Kogge-Stone
  warp scan (``log2(T)`` ``shfl.up`` / ``shfl.down`` steps applying the inlined
  combine).  A blocked layout with more than one element per thread is *not*
  handled here (it needs a second pass) and keeps the serial fallback; the
  strided layout visits chunks in order and carries the previous chunk's total
  across lane steps.  When the axis spans more than one warp the warp totals
  are exchanged through shared memory (two ``sync_threads`` per chunk).
* **Row held in packets** (``cute/packet_scans.py``): a full slice that the config
  gives a vector width.  Every thread holds a run of consecutive elements in each
  round, scans them in its registers, and the same warp scan and exchange combine
  the threads' totals, once a round.
* **Reverse scans** mirror the shuffles (``shfl.down``) and, for lane-looped
  axes, ask the tile strategy to visit the lanes in descending order.  A
  lane-looped scan axis that is also *vectorised* (one thread, ``V``-wide
  vectors) keeps the serial fallback for reverse scans: the vector store
  protocol collects the ``V`` results of the constexpr vector loop in
  iteration order, so that loop cannot run backwards without permuting every
  stored vector.

Any shape the geometry cannot prove (dynamic extent, unresolvable block id,
blocked multi-element thread split, vectorised thread-split axis, scan axis on
a thread axis other than 0, nested device loops inside the scan lane loop, ...)
falls back to :func:`_cute_codegen_serial_scan`, the dim-agnostic O(n) per
element rescan.  So does a scan emitted inside a lane loop that also hosts a
reduction over a lane-looped block (``hl.cumsum(row) / row.sum()``): the
two-pass lane-reduction split cannot carry the scan prefix across its
accumulate / consume passes (see :func:`_cute_scan_lane_hosts_reduction`).
The serial fallback visits the scanned positions in scan order too, i.e.
descending for a reverse scan, so both lowerings apply a non-commutative
combine with the same operand order.

Numerics: the parallel lowering only reassociates the combine (tree order
inside a warp, chunk order across lane steps); it never introduces
approximations or assumes ``0`` is an identity.  Padded / out-of-range rows of
a partial final tile are excluded through the block mask: for a forward scan
the mask is a suffix of the axis, so those rows can only feed other masked
rows and need no bookkeeping; for a reverse scan they precede every valid row
and are skipped through an explicit per-element validity flag carried next to
the values.  The combine is always applied as ``combine(earlier, current)``
in scan order, i.e. for a reverse scan ``left`` holds the suffix of the
higher-index elements, matching ``torch.associative_scan(reverse=True)``.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import itertools
import math
import operator
import re
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import sympy
import torch
from torch.utils._sympy.functions import Max
from torch.utils._sympy.functions import Min

from ... import exc
from ...language import _decorators
from ...language._tracing_ops import _if
from ...language.matmul_ops import MATMUL_FACT_ID_META
from ...language.memory_ops import store
from ...language.scan_ops import _associative_scan
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..ast_read_writes import ReadWrites
from ..compile_environment import CompileEnvironment
from ..compile_environment import _to_sympy
from ..inductor_lowering import ReductionLowering
from ._ast_pass_utils import HELION_ROW_COPY_ALIASES_ATTR
from ._ast_pass_utils import HELION_ROW_COPY_ATTR
from .cute_reshape import _resolve_dim_block_id
from .dtypes import CUTLASS_DTYPE_NAME
from .dtypes import CUTLASS_RESPELLED_DTYPES
from .dtypes import CUTLASS_UNSIGNED_DTYPE_NAMES
from .dtypes import cute_cast_text
from .dtypes import cute_unsigned_buffer_read
from .dtypes import cute_unsigned_read
from .lane_loops.row_copies import LanesTurned
from .lane_loops.row_copies import ScanViewsUnplaced
from .lane_loops.statements import _is_movable
from .packet_scans import emit_packet_scan
from .register_tile_admission import RegisterTileUnsupported
from .state import cute_codegen_state
from .state import cute_env_state
from .view_ops import _may_write_loaded_tensor
from .view_ops import calls_are_checked
from .view_ops import no_call_is_asked
from .view_ops import nodes_run_by
from .view_ops import record_reread_writer
from .view_ops import refuse_unlisted_forms

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator

    from torch.fx import Node

    from ..device_ir import DeviceIR
    from ..device_ir import HelperFunctionGraphInfo
    from ..generate_ast import GenerateAST
    from ..inductor_lowering import CodegenState
    from ..tile_dependency import _Evaluator
    from ..tile_strategy import CuteLaneAxis
    from ..tile_strategy import DeviceGridState
    from ..tile_strategy import DeviceLoopState
    from .indexing import CuteSortableLoad
    from .packet_scans import PacketScanRow


@_decorators.codegen(_associative_scan, "cute")
def _(state: CodegenState) -> ast.AST | list[ast.AST]:
    from torch.fx.node import Node

    from ..compile_environment import CompileEnvironment
    from ..device_ir import HelperFunctionGraphInfo
    from .indexing import CuteSortableLoad

    combine_graph_id = cast("int", state.proxy_arg(0))
    dim = cast("int", state.proxy_arg(2))
    reverse = bool(state.proxy_arg(3))
    is_tuple_input = bool(state.proxy_arg(4))
    input_value = state.proxy_arg(1)
    inputs = input_value if is_tuple_input else (input_value,)
    assert isinstance(inputs, (tuple, list))
    if all(
        CompileEnvironment.current().known_equal(
            cast("torch.Tensor", value).size(dim), 1
        )
        for value in inputs
    ):
        # A singleton inclusive scan seeds from its only element and never
        # invokes the combine. Preserve the already-lowered value, including
        # its source masks, dtype and payload; no scan coordinate is needed.
        if is_tuple_input:
            expressions = state.ast_args[1]
            assert isinstance(expressions, (tuple, list))
            return [cast("ast.AST", expression) for expression in expressions]
        return state.ast_arg(1)

    helper_graph_info = state.get_graph(combine_graph_id)
    assert isinstance(helper_graph_info, HelperFunctionGraphInfo)
    fx_node = state.fx_node
    if fx_node is None:
        raise exc.BackendUnsupported("cute", "associative_scan without FX node")
    raw_inputs = fx_node.args[1]
    input_nodes: list[object] = (
        list(raw_inputs) if isinstance(raw_inputs, (tuple, list)) else [raw_inputs]
    )
    parallel = _cute_try_parallel_scan(
        state, helper_graph_info, input_nodes, dim, reverse
    )
    if not isinstance(parallel, str):
        return parallel if is_tuple_input else parallel[0]

    if is_tuple_input:
        return _cute_codegen_tuple_scan(
            state, combine_graph_id, dim, reverse, parallel_declined=parallel
        )

    input_node = fx_node.args[1]
    input_tensor = fx_node.meta["val"]
    if dim < 0:
        dim += input_tensor.ndim
    sorted_source: tuple[CuteSortableLoad, bool, CuteSerialAxis, int] | None = None
    if (
        isinstance(input_node, Node)
        and input_node.target is operator.getitem
        and isinstance(input_node.args[0], Node)
        and input_node.args[0].target
        in (torch.ops.aten.sort.default, torch.ops.aten.sort.stable)
    ):
        sort_node, output = input_node.args[0], cast("int", input_node.args[1])
        load = sort_node.meta.get("cute_sort_load")
        descending = sort_node.meta.get("cute_sort_descending")
        if isinstance(load, CuteSortableLoad) and isinstance(descending, bool):
            axis = sort_node.meta["cute_sort_axis"]
            sorted_source = (load, descending, axis, output)
    if sorted_source is None or dim != input_tensor.ndim - 1:
        # The dim-agnostic serial scan folds the combine graph over the tile's
        # block-local rows and handles tile offsets and partial-tile masks, so
        # it serves scalar scans too (a last-dim rescan indexed by the global
        # position would read the first tile's rows for every other tile).
        # Only a scan over ``torch.sort`` output keeps the dedicated rescan
        # below, whose values come from the rank machinery rather than a load.
        (result,) = _cute_codegen_serial_scan(
            state,
            helper_graph_info,
            [input_node],
            dim,
            reverse,
            parallel_declined=parallel,
        )
        return result

    load, descending, axis, output = sorted_source
    dtype_str = CompileEnvironment.current().backend.dtype_str(input_tensor.dtype)

    def read(position: str, variables: list[str]) -> list[str]:
        """The value of that rank, or its index in the row."""
        lines, *outputs = cute_rank_sort_lines(
            state, load, axis, descending, position, indent="    "
        )
        return [*lines, f"    {variables[0]} = {dtype_str}({outputs[output]})"]

    (result,) = _cute_serial_fold(
        state, helper_graph_info, axis, [input_tensor.dtype], reverse, read
    )
    return result


def _cute_scan_include_expr(
    axis: CuteSerialAxis, position: str, out_pos: str, reverse: bool
) -> str:
    """Whether the scan at ``out_pos`` folds in ``position``.

    A reverse scan folds the positions after its own, which run past the
    tile's last element on a masked block; those hold no element (a padded
    zero would still fold into a product or a max).
    """
    include = f"{position} >= {out_pos}" if reverse else f"{position} <= {out_pos}"
    if reverse and (valid := axis.valid(position)) is not None:
        return f"({include}) and ({valid})"
    return include


def _cute_serial_scan_position(
    state: CodegenState, step: str, extent: int | str, reverse: bool
) -> tuple[str, list[str]]:
    """Block-local position scanned by serial step ``step`` of the fallback.

    The serial fallbacks fold ``acc = combine(acc, value)`` while walking the
    axis, so the walk order is the operand order of a non-commutative combine.
    A forward scan walks ascending (``position == step``); a reverse scan must
    walk descending so ``acc`` holds the higher-index suffix that the reference
    passes as the left operand.  Returns the position variable and the loop
    body lines (4-space indented) that define it.
    """
    if not reverse:
        return step, []
    position = state.device_function.new_var("scan_index")
    last = extent - 1 if isinstance(extent, int) else f"({extent}) - 1"
    return position, [f"    {position} = cutlass.Int32({last}) - {step}"]


def _cute_recover_scan_load(
    node: object,
) -> tuple[CuteSortableLoad, list[torch.dtype]] | None:
    """Walk back from a scan tuple-element node to its ``CuteSortableLoad``.

    The value stream is usually a direct ``load`` that already carries
    ``cute_sortable_load`` in its meta.  The index stream typically flows
    through dtype-cast / shape ops (``float().unsqueeze(1).expand_as(...)``);
    those are pass-throughs for a per-lane scalar in CuTe, so we follow them
    back to the underlying scalar load.

    Returns the load and the dtypes that its element is converted to on the way
    to the scan, in that order, or ``None`` if no load is found.
    """
    from torch.fx.node import Node

    from .indexing import CuteSortableLoad
    from .indexing import is_cute_shape_chain_target

    conversions: list[torch.dtype] = []
    current = node
    seen: set[Node] = set()
    while isinstance(current, Node) and current not in seen:
        seen.add(current)
        load = current.meta.get("cute_sortable_load")
        if isinstance(load, CuteSortableLoad):
            return load, conversions[::-1]
        converts = current.target is torch.ops.prims.convert_element_type.default
        if is_cute_shape_chain_target(current.target) or converts:
            if converts:
                conversions.append(cast("torch.dtype", current.args[1]))
            if current.args and isinstance(current.args[0], Node):
                current = current.args[0]
                continue
        break
    return None


def _cute_strip_mask_term(mask_expr: str, scan_mask_var: str | None) -> str | None:
    """Drop the scan-dimension term from a combined ``and``-mask expression.

    The recovered load's mask is built per-lane and combines one boolean per
    indexed dimension (e.g. ``(mask_0) and (mask_1)``).  When re-loading at a
    different scan position the scan-dim term is replaced by bounds on the
    re-read index (``cute_reread_index``: ``index >= 0``, ``index < size``)
    and on the block's end (``CuteSerialAxis.valid``), so here we remove the
    original scan-dim mask var and keep only the dimension-constant terms.
    Returns the remaining expression, or ``None`` if nothing is left.
    """
    if scan_mask_var is None:
        return mask_expr
    parts = [part.strip() for part in mask_expr.split(" and ")]
    kept = [part for part in parts if part.strip("()") != scan_mask_var]
    if not kept:
        return None
    return " and ".join(kept)


@dataclasses.dataclass(frozen=True)
class CuteSerialAxis:
    """The walk of a serial re-read along one dim of a tile value.

    The serial scan and the rank sort re-read a load at every position of the
    dim: position ``p`` is the element whose block index variable is
    ``base + p``, and this lane holds position ``position``.  The walk runs
    over ``extent`` positions; with a masked block only those whose index is
    below ``end`` hold an element (a partial tile, a slice shorter than its
    block's lanes, a tile range shorter than the tensor).
    """

    block_id: int
    extent: int | str
    position: str
    base: str
    index_var: str
    end: str | None

    def valid(self, position: str) -> str | None:
        """Whether ``position`` holds an element, or None if every one does."""
        if self.end is None:
            return None
        return f"(({self.base}) + ({position})) < ({self.end})"


def cute_serial_axis(
    state: CodegenState, value: torch.Tensor, dim: int, what: str
) -> CuteSerialAxis:
    """The serial walk of dim ``dim`` of ``value`` in the current scope."""
    from ..compile_environment import CompileEnvironment
    from ..tile_strategy import PerThreadFlattenedTileStrategy
    from .cute_reshape import _get_dim_local_coord
    from .emitters.memory_access import _cute_active_index_var
    from .iota_utils import cute_padded_range_length
    from .tile_ops import cute_masked_block_end

    env = CompileEnvironment.current()
    block_id = _resolve_dim_block_id(state.codegen, value, dim)
    if block_id is None:
        raise exc.BackendUnsupported("cute", f"{what} dim block id")
    index_var = _cute_active_index_var(state, block_id)
    if index_var is None:
        raise exc.BackendUnsupported("cute", f"{what} dim is not active here")

    # The walk covers the dim's block (tile): prefer the block size from
    # config, keeping a symbolic host constexpr one symbolic (the fake
    # tensor's dim may be a fresh symbol whose hint is not the tile size),
    # falling back to the fake extent's size hint.
    block_size = env.block_sizes[block_id].from_config(state.device_function.config)
    extent: int | str
    if isinstance(block_size, int):
        extent = block_size
    elif isinstance(block_size, torch.SymInt):
        extent = state.device_function.literal_expr(block_size)
    else:
        size = value.shape[dim]
        hint = env.size_hint(size) if isinstance(size, torch.SymInt) else size
        if not isinstance(hint, int):
            raise exc.BackendUnsupported("cute", f"dynamic {what} extent")
        extent = hint
    block = env.block_sizes[block_id]
    if block.reduction and isinstance(block.size, int) and isinstance(extent, int):
        # A reduction dim (a slice's) can launch more lanes than it has
        # elements; the walk covers its elements only.
        extent = min(extent, block.size)

    # Prefer the strategy's uniform tile base: the generic local-coordinate
    # helper reports the *thread* coordinate for a lane-looped flattened tile
    # (and zero for its vectorised form), which is not the element's position.
    # Without a known base fall back to the helper and derive the base as
    # ``index - local_coord``.  A flattened multi-dim tile has neither: it is
    # a run of the flat iteration space, whose ``offsets % BLOCK // ...``
    # coordinate in a permuted loop order is no tile position at all (a
    # re-read at it would address negative columns).
    tile_base = _cute_scan_tile_base(state, block_id)
    if tile_base is not None:
        position = f"({index_var}) - ({tile_base})"
    else:
        loops = state.codegen.active_device_loops.get(block_id)
        strategy = loops[-1].strategy if loops else None
        if (
            isinstance(strategy, PerThreadFlattenedTileStrategy)
            and len(strategy.block_ids) > 1
        ):
            raise exc.BackendUnsupported(
                "cute",
                f"{what} along a dim of a flattened multi-dim tile, which has "
                "no per-dim tile base for the serial walk",
            )
        position = _get_dim_local_coord(state.codegen, value, dim)
        tile_base = f"({index_var}) - ({position})"
    end = cute_masked_block_end(state.codegen, block_id, what)
    # A padded ``hl.arange`` on the lanes of this reduction dim of its padded
    # size (``cute_padded_range_reduction_block``) holds elements in its first
    # ``length`` lanes only, and the dim has no mask that says so: a sort over
    # ``hl.load(x, [i, hl.arange(5)])`` on 8 lanes must not rank the 3 past
    # it.  The walked value's own inputs name the range; a full row sorted
    # beside it walks all 8.
    assert state.fx_node is not None
    length = cute_padded_range_length(state.codegen, state.fx_node, block_id)
    if length is not None:
        if end is not None:
            raise exc.BackendUnsupported(
                "cute", f"{what} along a padded hl.arange on a masked dim"
            )
        end = str(length)
    return CuteSerialAxis(block_id, extent, position, tile_base, index_var, end)


def cute_reread_index(
    state: CodegenState,
    load: CuteSortableLoad,
    axis: CuteSerialAxis,
    position: str,
) -> tuple[list[str], list[str]]:
    """``load``'s index and mask terms at ``position`` of ``axis``.

    The dim's index is a function of the axis' block index variable
    (``x[t, 1::2]`` reads ``1 + 2 * indices_1``): the variable takes
    ``base + position``, rather than the whole index being replaced, so a
    slice's start and step are kept.  The mask bounds the position by the
    block's own end (``CuteSerialAxis.valid``) and the address by the tensor
    dim, and keeps the load's other terms.  Those are evaluated at this
    lane's own element, which is right for the other dims' masks and the
    lane-validity bounds, but not for an ``extra_mask`` that varies along
    the walked dim: such a load is refused.
    """
    from ..compile_environment import CompileEnvironment
    from .emitters.memory_access import _cute_tensor_dim_size_expr

    pattern = re.compile(rf"\b{re.escape(axis.index_var)}\b")
    positions = [
        pos for pos, expr in enumerate(load.index_exprs) if pattern.search(expr)
    ]
    if len(positions) != 1:
        raise exc.BackendUnsupported(
            "cute",
            "a serial re-read of a load whose index does not follow the walked "
            "dim through exactly one subscript",
        )
    if load.extra_mask is not None:
        env = CompileEnvironment.current()
        value = load.value
        walked = [
            dim
            for dim in range(value.ndim)
            if (block_id := _resolve_dim_block_id(state.codegen, value, dim))
            is not None
            and env.canonical_block_id(block_id)
            == env.canonical_block_id(axis.block_id)
        ]
        mask = load.extra_mask
        if len(walked) != 1 or (
            (mask_dim := mask.ndim - value.ndim + walked[0]) >= 0
            and not env.known_equal(mask.shape[mask_dim], 1)
        ):
            raise exc.BackendUnsupported(
                "cute",
                "a serial re-read of a load whose extra_mask varies along the "
                "walked dim; the mask is evaluated at this lane's own element",
            )
    (pos,) = positions
    index_exprs = list(load.index_exprs)
    index = pattern.sub(f"(({axis.base}) + ({position}))", index_exprs[pos])
    index_exprs[pos] = index
    size_expr = _cute_tensor_dim_size_expr(state, load.tensor, pos)
    bound = f"{CompileEnvironment.current().index_type()}({size_expr})"
    mask_terms = [f"({index}) >= 0", f"({index}) < {bound}"]
    if (valid := axis.valid(position)) is not None:
        mask_terms.append(valid)
    if load.mask_expr is not None:
        non_axis_mask = _cute_strip_mask_term(
            load.mask_expr, state.codegen.mask_var(axis.block_id)
        )
        if non_axis_mask is not None:
            mask_terms.append(non_axis_mask)
    return index_exprs, mask_terms


def _is_elementwise(target: object) -> bool:
    """Whether an operator computes each element of its result from one element of
    each operand, and nothing else, so from registers.  Another one, a view or a
    reduction, may ask for the dims or the threads of a tile."""
    return (
        isinstance(target, torch._ops.OpOverload)
        and torch.Tag.pointwise in target.tags
        and torch.Tag.nondeterministic_seeded not in target.tags
        and not target._schema.is_mutable
    )


def _lie_apart(evaluator: _Evaluator, load: Node, store: Node) -> bool:
    """Whether ``store`` writes no element that ``load`` read, in one iteration of the
    loops around the two, which access one storage.

    So it is for ``x[row, 16:]`` and ``x[row, :16]``, or ``x[row, 1::2]`` and
    ``x[row, ::2]``, which take no column in common.
    The indices of another view first move to where the first one has the elements: with
    ``a, b = x[:, :16], x[:, 16:]``, ``b[row, 0]`` is column 16 of ``a``.  An element
    has one such index only if both views stay in the pitch of a row.  As everywhere
    that Helion stores, a tensor of unknown strides has an address for each index."""
    from ..tile_dependency import _holds
    from ..tile_dependency import _width
    from ..tile_dependency import memory_op_ranges
    from .lane_cluster_split import _overlaps_itself

    def exprs(values: Iterable[int | torch.SymInt]) -> list[Any]:
        return [sympy.sympify(_to_sympy(v)).xreplace(evaluator.renames) for v in values]

    def holds(expr: sympy.Expr) -> bool:
        """Whether ``expr >= 0`` for each task and every size of a dynamic dimension, as
        for ``Min(12, n) - Min(8, n)``."""
        if _holds(expr, evaluator.domain):
            return True
        terms: list[Any] = [*sympy.Add.make_args(sympy.expand(expr))]
        # An added minimum and a subtracted maximum need all of their arguments, and
        # the others need one, which may be another for each of the first.
        for enough, added, subtracted in ((all, Min, Max), (any, Max, Min)):
            for term in terms:
                factor, part = term.as_coeff_Mul()
                if isinstance(part, added if factor > 0 else subtracted):
                    return enough(holds(expr - term + factor * a) for a in part.args)
        return False

    def bound(entry: object, default: object) -> sympy.Expr:
        """The start or stop of a slice: a node where a dynamic trace computes it."""
        value = entry.meta["val"] if isinstance(entry, torch.fx.Node) else entry
        if value is None:
            return sympy.sympify(default)
        return exprs([cast("int | torch.SymInt", value)])[0]

    def spans(access: Node, view: torch.Tensor) -> list[tuple[Any, Any, Any, int]]:
        """The first index that ``access`` takes along each dimension, the end of its
        indices, the dimension's size, and what all distances of the indices from the
        first one are multiples of (0 for one index)."""
        shape = exprs(view.shape)
        index, taken = memory_op_ranges(evaluator, access, shape)
        result: list[tuple[Any, Any, Any, int]] = []
        for size, entry, item in itertools.zip_longest(shape, index, taken):
            if isinstance(entry, slice) and entry.step not in (None, 1):
                start, stop = bound(entry.start, 0), bound(entry.stop, size)
                # A negative bound counts from the end.
                end = sympy.Min(stop, size) if holds(stop) else size
                known = holds(start) and type(entry.step) is int
                result.append(
                    (start, end, size, entry.step) if known else (0, size, size, 1)
                )
                continue
            # (One element is taken at any index.  ``x[row.begin - 4]`` has no item: it is
            # the fourth row from the end in the first tile.)
            anywhere = item is None or size == 1
            result.append(
                (0, size, size, 1)
                if anywhere
                else (item.lo, item.end, size, 0 if _width(item) == 1 else 1)
            )
        return result

    read, written = (
        # pyrefly: ignore [missing-attribute]
        cast("torch.Tensor", access.args[0].meta["val"])
        for access in (load, store)
    )
    strides = exprs(read.stride())
    first, second = spans(load, read), spans(store, written)
    offset, other_offset = exprs((read.storage_offset(), written.storage_offset()))
    shift = other_offset - offset
    if read.element_size() != written.element_size() or strides != exprs(
        written.stride()
    ):
        return False
    # Two addresses are as far apart as the first ones, plus a multiple of ``common``:
    # never at one place for ``x[row, 1::2]`` and ``x[row, ::2]``.
    apart = shift
    steps = []
    for stride, one, other in zip(strides, first, second, strict=True):
        apart = sympy.expand(apart + stride * (other[0] - one[0]))
        steps.append(stride * math.gcd(one[3], other[3]))
    if apart.is_Integer and all(step.is_Integer for step in steps):
        common = math.gcd(*map(int, steps))
        if apart != 0 and (common == 0 or int(apart) % common != 0):
            return True
    if not holds(shift):
        first, second, shift = second, first, -shift
    if any(map(_overlaps_itself, (read, written))) or not holds(shift):
        return False
    moves = []
    for stride in strides:
        if stride == 0 or shift == 0:
            move = sympy.Integer(0)
        elif stride.is_Integer and shift.is_Integer:
            move = shift // stride
        else:
            move = shift if stride == 1 else shift.coeff(stride)
        moves.append(move)
        shift = sympy.expand(shift - move * stride)
    if not all(map(holds, moves)):
        return False
    if shift != 0:
        # What is left lies between two elements of the last dimension.
        step = strides[-1]
        if not (shift.is_Integer and step.is_Integer and 0 < shift < step):
            return False

    def stays_in_its_row(
        dims: list[tuple[Any, Any, Any, int]], moves: list[Any], rest: sympy.Expr
    ) -> bool:
        """Whether no index of an inner dimension lies behind the next one of an outer
        dimension, once all indices move by ``moves`` and the elements by ``rest``."""
        for dim in reversed(range(1, len(strides))):
            outer, stride, size = strides[dim - 1], strides[dim], dims[dim][2]
            rest = sympy.expand(rest + stride * (size - 1 + moves[dim]))
            # By indices, for the symbols of a dynamic shape, or by the last element.
            fits = stride != 0 and holds(outer / stride - size - moves[dim])
            if not fits and not holds(outer - 1 - rest):
                return False
        return True

    def misses(
        one: tuple[Any, Any, Any, int],
        other: tuple[Any, Any, Any, int],
        move: sympy.Expr,
    ) -> bool:
        """Whether the indices ``one`` and ``other``, moved, have none in common."""
        begin, end, _, step = one
        other_begin, other_end, _, other_step = other
        distance = other_begin + move - begin
        common = math.gcd(step, other_step)
        return (
            holds(other_begin + move - end)
            or holds(begin - other_end - move)
            # Never the same column: ``1::2`` for ``::2``.
            or common > 1
            and distance.is_Integer
            and int(distance) % common != 0
        )

    if read is not written and not (
        stays_in_its_row(first, [0] * len(moves), sympy.Integer(0))
        and stays_in_its_row(second, moves, shift)
    ):
        return False
    return shift != 0 or any(map(misses, first, second, moves))


def _storage(access: Node) -> object:
    tensor = access.args[0]
    value = tensor.meta.get("val") if isinstance(tensor, torch.fx.Node) else None
    return value.untyped_storage() if isinstance(value, torch.Tensor) else access


def _scan_through_views(
    state: CodegenState, load: Node, axis: CuteSerialAxis, writes: set[Node]
) -> set[Node]:
    """Order a serial scan with stores through other arguments of the same loop.

    A later store has to wait for the copy. A store ahead of the load
    instead needs a complete pass over the lanes before even the first
    element is read, including uses of the load outside the scan.
    """
    from .lane_loops.nest_check import waits_for_threads
    from .lane_loops.split import _is_isolated_plain_store

    cg = state.codegen
    root = cg.current_root_graph_info
    assert root is not None
    unplaced = cute_env_state(CompileEnvironment.current()).unplaced_scan_views
    if root.graph_id in unplaced:
        return set()
    owned = _cute_scan_lanes(state, axis.block_id)
    if owned is None:
        return set()
    lanes, owner = owned
    if lanes.lane_var is None or lanes.extent != axis.extent:
        return set()
    _, ahead, behind = _around_in_the_lanes(state, load, axis.block_id)
    writes = writes & (ahead | behind)
    if not any(_storage(w) is not _storage(load) for w in writes):
        return set()
    if (
        cg.divergent_control_flow_depth
        or waits_for_threads()
        or _cute_scan_lane_hosts_reduction(state, enclosing=True)
        or any(
            w.target is not store
            or not isinstance(cast("Node", w.args[0]).meta.get("val"), torch.Tensor)
            for w in writes
        )
    ):
        raise ScanViewsUnplaced(root.graph_id)
    if writes <= behind and writes.isdisjoint(ahead):
        # A copy that needs a lane of another axis may have no place
        # outside this one.
        if len(owner.lane_loops) == 1:
            return writes
    if len(writes) == 1 and writes <= ahead and writes.isdisjoint(behind):
        (write,) = writes
        entries = cg.statements_owned_by_node(write)
        if (
            len(entries) == 1
            and entries[0][0] is cg.statements_stack[-1]
            and isinstance(stmt := entries[0][1], ast.stmt)
            and _is_isolated_plain_store(stmt)
        ):
            pending = state.device_function.cute_state.lanes.stores_before_scan
            required, _ = pending.setdefault(stmt, (set(), root.graph_id))
            required.add(lanes.lane_var)
            return set()
    raise ScanViewsUnplaced(root.graph_id)


def _stores_before_reread(
    state: CodegenState,
    load: Node,
    axis: CuteSerialAxis,
    k: int | None,
    onward: bool | None,
) -> set[Node]:
    """The stores and atomics of the tile loop that may change the elements of ``load``,
    or none if they stay as they are up to a re-read along ``axis``.

    One of them stands between the two.  Or it stands in the loop over the lanes that a
    thread has along the axis, which run one after the other: the store of one lane comes
    ahead of the re-read of the next (``_lanes_find_the_loaded_row`` has the exceptions).

    A call may pass the memory of ``x`` for another argument ``y``. Their
    fake storages say nothing about their relative offsets. A serial scan
    can order these accesses in one lane nest (``_scan_through_views``).
    A copy already needed for another write is refused beside them
    unless the standalone launcher checks the other writers.
    Memory that is stored through a stack tensor is none that the kernel
    loads (``hl.store``)."""
    reader, root = state.fx_node, state.codegen.current_root_graph_info
    assert reader is not None and root is not None
    env = CompileEnvironment.current()
    proof = None if calls_are_checked(env) else no_call_is_asked
    run = nodes_run_by(state.codegen, root.graph.nodes)
    writes = {
        node
        for node in run
        if _may_write_loaded_tensor(node, load, proof)
        and isinstance(node.args[0], torch.fx.Node)
    }
    if not writes:
        return set()

    evaluator = state.device_function._config_evaluator()
    others = {store for store in writes if _storage(store) is not _storage(load)}
    if others and not calls_are_checked(env):
        # A disjoint pair of the binding stays disjoint at launch: the
        # wrapper supplies a snapshot when the call overlaps the row.
        for other in others:
            record_reread_writer(state.codegen, load, other)
        writes -= others
        others = set()
    stores = {
        store for store in writes - others if not _lie_apart(evaluator, load, store)
    }

    def check_views() -> set[Node]:
        # A lane can find its element despite a store at its own
        # subscript and still lose it to a store through a shifted view.
        # Placement orders the copy by tensor name, even against a
        # write to other columns that _lie_apart proved harmless here.
        if others and onward is not None and calls_are_checked(env):
            return _scan_through_views(state, load, axis, writes)
        return set()

    if not stores:
        return check_views()
    nodes = list(reader.graph.nodes)
    here = nodes.index(reader)
    between = nodes_run_by(state.codegen, nodes[nodes.index(load) + 1 : here])
    if stores.isdisjoint(between):
        block_id = env.canonical_block_id(axis.block_id)
        if block_id not in _cute_lane_blocks(state.codegen):
            return check_views()
        if _lanes_find_the_loaded_row(state, load, axis, k, onward, stores):
            return check_views()
    if others:
        # A scan behind this one may turn the lanes, and then it needs no copy.
        cute_codegen_state(state.codegen).unordered_row_copies.append(
            exc.BackendUnsupported(
                "cute",
                "a sort, a top-k or a serial scan of a row that the loop stores to, "
                "beside a store to another tensor that may have the same memory",
            )
        )
    return stores


def _lanes_find_the_loaded_row(
    state: CodegenState,
    load: Node,
    axis: CuteSerialAxis,
    k: int | None,
    onward: bool | None,
    stores: set[Node],
) -> bool:
    """Whether each lane of a thread along ``axis`` finds in memory what ``load`` took,
    in the elements that it uses, whatever the ``stores`` of the other lanes.

    The lanes run one after the other, each through all of the body::

        for synthetic_lane_1 in range(2):
            sort_out_pos = thread + synthetic_lane_1 * 32  # < 3 in the first lane only
            ...  # ranks x[row, :]
            if sort_out_pos < 3:
                x....store(sorted_vals)

    So a lane finds all that the lanes before it store, and nothing of the lanes behind
    it.  The former have to store ahead of the load only, the latter behind it only.  Not
    all lanes and stores count:

    - Of a top-k, the lanes that hold one of its elements, as above.  The others pick
      none, and store none.  They are the first ones, if one step of all threads holds
      all k.
    - A scan takes for each element those from itself on (``onward``) or up to itself.
      So a lane needs what the lanes on one side of it store, if each stores to its own
      element.
    - ``x[row, :4] = 0`` is the store of no lane (``HeldByLanes``).  It runs ahead of all
      lanes or behind them, on the side of the load on which it stands, or the config is
      refused (``lane_loops/placement.py``).  That is not sure beside a reduction: the
      passes that split its lanes may leave all of a branch, or of a loop around the
      reduction, in one loop over the lanes.  There such a store counts behind the load.
      Ahead of it each lane stores the same once more, as it does in a loop that each
      lane runs whole: a ``while`` loop, or a ``for`` loop with work for each element.
      (Not so ``x[row, 0] = x[row, 0] + 1`` there, which is wrong without a sort too, or
      two values for one element in a ``while`` loop: ``KNOWN_GAPS.md``,
      ``cute-store-in-a-loop-of-a-length-per-thread``.)

    The lanes run upward unless a parallel reverse scan turns them.  If one does so
    later, the kernel is generated again, and this turns them (``LanesTurned``)."""
    from ..reduction_strategy import PersistentReductionStrategy
    from .held_by_lanes import HeldByLanes
    from .held_by_lanes import is_reduction
    from .held_by_lanes import repeated_sizes
    from .lane_cluster_split import _overlaps_itself

    reader, root = state.fx_node, state.codegen.current_root_graph_info
    assert reader is not None and root is not None
    # ``step``: the consecutive elements that one step of all threads holds.
    step = 1
    lane_var = ""
    owned = _cute_scan_lanes(state, axis.block_id)
    if owned is not None:
        lanes, _ = owned
        if lanes.lane_var is None:
            return False
        lane_var = lanes.lane_var
        threads, packets = lanes.threads, lanes.vec_width > 1
        if lanes.strided and not packets:
            step = threads
    else:
        loops = state.codegen.active_device_loops.get(axis.block_id)
        strategy = loops[-1].strategy if loops else None
        if not isinstance(strategy, PersistentReductionStrategy):
            return False
        # The threads have the row in packets.  No scan turns their lanes.
        threads, packets = strategy._reduction_thread_count(), True
        if threads < 1:
            return False
    results = set() if k is None else stores_of_the_result(reader)
    # A top-1 that a store repeats belongs to every lane.  So does what is stored through
    # a stack tensor, which has no guard for the lane.
    top = (
        k is not None
        and k <= step
        and all(isinstance(write.args[0], torch.fx.Node) for write in results)
        and (k > 1 or not any(map(repeated_sizes, results)))
    )
    if not top:
        results = set()
    loop, ahead, behind = _around_in_the_lanes(state, reader, axis.block_id)
    row = cast("Node", load.args[0]).meta.get("val")
    ordered = (
        onward is not None
        and step == threads
        and isinstance(row, torch.Tensor)
        and not _overlaps_itself(row)
    )
    # The stores that a lane needs ahead of the load or behind it, by the side on which
    # the lanes that run them are.
    below: set[Node] = set()
    above: set[Node] = set()
    late = set(behind)
    others = (stores - results) & (ahead | behind)
    if not others:
        return True
    reduces = any(map(is_reduction, nodes_run_by(state.codegen, root.graph.nodes)))
    held = HeldByLanes(state, axis)
    for write in others:
        repeated = write in behind and (reduces or write in ahead)
        if not repeated and not held.writes(write):
            continue
        picked = held.picked(write)
        own = ordered and _same_elements(load, write, picked=picked is not None)
        if not top and not (own and onward):
            below.add(write)
        in_first_lanes = picked is not None and picked <= step
        if not in_first_lanes and not (own and not onward):
            above.add(write)
        if packets and picked is None:
            # A packet is stored behind all of its lanes.
            late.add(write)

    def found(downward: bool) -> bool:
        before, after = (above, below) if downward else (below, above)
        return before.isdisjoint(late) and after.isdisjoint(ahead)

    if owned is None or not (below or above):
        return found(False)
    _, owner = owned
    directions = owner.scan_lane_directions
    turned = cute_env_state(CompileEnvironment.current()).turned_lane_loops
    if loop in turned and lane_var not in directions:
        turned_ok = _turn_lanes(owner, lane_var)
        assert turned_ok
    if lane_var in directions:
        return found(directions[lane_var])
    if found(True) != found(False):
        assumed = cute_codegen_state(state.codegen).ascending_lanes
        assumed.append((owner, lane_var, loop))
    return found(False)


def stores_of_the_result(top_k: Node) -> set[Node]:
    """The stores of what the top-k ``top_k`` picks.  Nothing but these and casts reads
    it (``topk_outputs_keep_sort_lanes``)."""
    users: set[Node] = set()
    pending = [top_k]
    while pending:
        new = pending.pop().users.keys() - users
        users |= new
        pending += new
    return {user for user in users if user.target is store}


def _callers(state: CodegenState) -> dict[torch.fx.Graph, Node]:
    """The loop or branch that runs each graph.  By graph: one whose reductions were
    rolled has a second id, which none calls."""
    from ..device_ir import control_flow_calls
    from ..device_ir import control_flow_child_graph_ids
    from ..device_ir import reachable_graphs

    return {
        state.get_graph(graph_id).graph: call
        for info in reachable_graphs(state.codegen.codegen_graphs)
        for call in control_flow_calls(info.graph)
        for graph_id in control_flow_child_graph_ids(call)
    }


def _tile_loop_graph_id(state: CodegenState, call: Node, block_id: int) -> int | None:
    """The body of the device loop over the tiles of ``block_id`` that ``call`` runs."""
    from ..device_ir import ForLoopGraphInfo
    from ..device_ir import control_flow_child_graph_ids

    env = CompileEnvironment.current()
    for graph_id in control_flow_child_graph_ids(call):
        info = state.get_graph(graph_id)
        if isinstance(info, ForLoopGraphInfo) and env.canonical_block_id(
            block_id
        ) in map(env.canonical_block_id, info.block_ids):
            return graph_id
    return None


def _around_in_the_lanes(
    state: CodegenState, node: Node, block_id: int
) -> tuple[tuple[int, int], set[Node], set[Node]]:
    """The loop over a thread's lanes along ``block_id`` around ``node``, and what each
    lane runs ahead of ``node`` and behind it.  Both hold all of a loop that each lane
    runs on its own around ``node``.

    The loop is named by the body of the device loop that has these lanes, or by the
    root: the same in each generation of a kernel with one config."""
    root = state.codegen.current_root_graph_info
    assert root is not None
    callers = _callers(state)
    ahead: set[Node] = set()
    behind: set[Node] = set()
    graph_id = root.graph_id
    current = node
    while True:
        nodes = list(current.graph.nodes)
        at = nodes.index(current)
        caller = callers.get(current.graph)
        tiles = None if caller is None else _tile_loop_graph_id(state, caller, block_id)
        alone = caller is not None and caller.target is not _if and tiles is None
        ahead.update(nodes_run_by(state.codegen, nodes if alone else nodes[:at]))
        behind.update(nodes_run_by(state.codegen, nodes if alone else nodes[at + 1 :]))
        if tiles is not None:
            graph_id = tiles
            break
        if caller is None:
            break
        current = caller
    loop = graph_id, CompileEnvironment.current().canonical_block_id(block_id)
    return loop, ahead, behind


def _same_elements(load: Node, store: Node, *, picked: bool = False) -> bool:
    """Whether ``store`` writes, lane for lane, the elements that ``load`` took.  The
    graph of a loop has nodes of its own for the tensor and for the tiles around it.

    If a top-k has ``picked`` the value, its first lanes store it, each at its own
    position of the last slice: ``x[row, :3]`` for ``x[row, :]``."""

    def entry(index: object) -> object:
        if isinstance(index, slice):
            start, stop, step = index.start or 0, index.stop, index.step or 1
            return tuple(map(entry, (start, stop, step)))
        value = index.meta.get("val") if isinstance(index, torch.fx.Node) else index
        return value._sympy_() if isinstance(value, torch.SymInt) else index

    def elements(access: Node) -> list[object]:
        index = [entry(item) for item in cast("Any", access.args[1])]
        if picked and index and isinstance(index[-1], tuple):
            index[-1] = index[-1][::2]
        return index

    tensors = [cast("Node", access.args[0]).meta.get("val") for access in (load, store)]
    return (
        tensors[0] is tensors[1]
        and all(isinstance(access.args[1], (list, tuple)) for access in (load, store))
        and elements(load) == elements(store)
    )


def _ahead_of_branches(
    state: CodegenState,
    load: CuteSortableLoad,
    stores: set[Node],
    at: int,
    names: set[str],
) -> tuple[list[ast.AST], int]:
    """Where to copy a loaded row: ``at`` in the statements that the load joined, or
    ahead of the branches around them.

    In a branch, each lane of a thread would repeat the copy behind the stores of the
    lanes before it::

        for synthetic_lane_1 in range(2):
            if flag:
                for reread_i in range(64): ...
                x....store(sorted_vals)

    It stays there if one of the ``stores`` runs in the branch ahead of the load, or if
    the branch assigns one of the ``names`` that the copy reads."""
    lists = state.codegen.statements_stack
    level = next(i for i, body in enumerate(lists) if body is load.statements)
    callers = _callers(state)
    node = load.node
    while (caller := callers.get(node.graph)) is not None and caller.target is _if:
        ahead = itertools.takewhile(
            lambda n, last=node: n is not last, node.graph.nodes
        )
        if not stores.isdisjoint(nodes_run_by(state.codegen, ahead)):
            break
        node = caller
        if state.device_function.constexpr_taken_graph_id(node) is not None:
            # Written where the ``if`` stands, without one.
            continue
        if names & set(ReadWrites.from_list(lists[level][:at]).writes):
            break
        # The ``if`` itself comes behind what its list holds by now.
        level -= 1
        at = len(lists[level])
    return lists[level], at


def _can_lift_scan_copy(
    state: CodegenState, axis: CuteSerialAxis, body: list[ast.AST], at: int
) -> bool:
    """Can the copy precede this lane loop without crossing another effect?

    Computing the index or mask in a branch can keep the copy in the
    branch. A fence before the load also pins it inside the loop. Keep
    the existing walk in those cases, where adding a copy would make
    the lane placement refuse even two disjoint slices of one buffer.
    """
    from ..tile_strategy import DeviceLoopState

    cg = state.codegen
    owner = cg.active_device_loops[axis.block_id][-1]
    if isinstance(owner, DeviceLoopState):
        if body is not owner.inner_statements:
            return False
    else:
        grid = cg.current_grid_state
        assert grid is not None
        if not any(
            parent is grid.hoist_parent_statements and child is body
            for parent, child in itertools.pairwise(cg.statements_stack)
        ):
            return False
    # Use placement's rule for effects. A previous scan or another
    # stream's copy can precede this one. The store check already
    # established that no earlier write reaches this load.
    return all(map(_is_movable, body[:at]))


def row_copy_position(
    state: CodegenState, body: list[ast.AST], before: tuple[ast.AST, ...]
) -> int:
    """Insert the row where its source was loaded, before a possible write."""
    grid = state.codegen.current_grid_state
    assert grid is not None and grid.hoist_parent_statements is not None
    if grid.undistributable_lane_vars & grid.constexpr_lane_vars:
        # The lanes of a slice around a vector of rows, which no pass takes apart: each
        # would copy the row again behind the stores of the lanes before it::
        #
        #     for synthetic_lane_2 in cutlass.range_constexpr(4):
        #         for vec_lane_0 in cutlass.range_constexpr(4):
        #             for reread_i in range(32): ...
        #             x....store(...)
        #             z....store(...)  # an element of the slice for each lane
        #
        # The row is none of that slice's.  A slice with a sorted or scanned row for each
        # of its elements has no ``reduction_loops`` slot, and so no register tile: a
        # sort gives values and indices, in which the slice's dim counts twice, and a
        # scan takes no such loop at all (``ReductionRoller.should_go_in_inner_graph``).
        raise RegisterTileUnsupported("a row that the loop stores to is copied")
    # Behind what stood ahead of the load and still does: a packet of a later load takes
    # the definitions that it needs out of a loop's body.
    ahead = set(map(id, before))
    return max((i for i, node in enumerate(body, 1) if id(node) in ahead), default=0)


def emit_row_copy(
    state: CodegenState,
    body: list[ast.AST],
    at: int,
    row: str,
    step: str,
    extent: int | str,
    dtype: str,
    value: str,
    aliases: set[str],
    *,
    retry_scan: bool = False,
) -> None:
    """Save a guarded row once per thread. Only a scan has an alternative
    layout to retry if the lane passes cannot order an aliasing store.
    """
    grid = state.codegen.current_grid_state
    assert grid is not None and grid.hoist_parent_statements is not None
    copy = statement_from_string(
        f"for {step} in range(cutlass.Int32(0), cutlass.Int32({extent}), cutlass.Int32(1)):\n"
        f"    {row}[{step}] = {value}"
    )
    # Both kinds use the same row storage and repetition checks. Scans
    # have their own placement across branches in _ahead_of_branches.
    setattr(copy, HELION_ROW_COPY_ATTR, "scan" if retry_scan else "gather")
    if aliases:
        root = state.codegen.current_root_graph_info
        assert root is not None
        setattr(
            copy,
            HELION_ROW_COPY_ALIASES_ATTR,
            (root.graph_id if retry_scan else None, aliases),
        )
    body.insert(at, copy)
    declaration = statement_from_string(
        f"{row} = cute.make_rmem_tensor({extent}, {dtype})"
    )
    # Not in the body, where each loop over a thread's lanes would repeat it along with
    # all that reads it.
    grid.hoist_parent_statements.append(declaration)


def cute_reread(
    state: CodegenState,
    load: CuteSortableLoad,
    axis: CuteSerialAxis,
    k: int | None = None,
    *,
    onward: bool | None = None,
) -> Callable[[str], str]:
    """The text of ``load``'s value at a position of ``axis``, for a top-k of ``k``
    elements or an op that uses all of them, those from the lane's own on (``onward``) or
    those up to it (``onward`` is False).

    It reads memory again, unless that may have changed by then
    (``_stores_before_reread``): in a row that is sorted in place, the second
    lane of a thread would rank what the first one stored.  The thread then
    keeps the row, as it is where the load stands::

        reread_row = cute.make_rmem_tensor(64, cutlass.Float32)
        for reread_i in range(64):
            reread_row[reread_i] = x[indices_0, reread_i]
        for synthetic_lane_1 in range(2):
            ...  # ranks reread_row, not x
            cute.arch.sync_threads()
            x....store(sorted_vals)

    To the passes over the lanes and threads the copy is a load like others: they take
    it out of the loop over the lanes, or refuse the config, and place the barrier.
    Beside a reduction, ``lane_loops.row_copies`` does the former, for the loops that
    ``HELION_ROW_COPY_ATTR`` marks.
    """
    from .emitters.memory_access import _cute_tensor_dim_size_expr

    env = CompileEnvironment.current()
    dtype = env.backend.dtype_str(load.dtype)

    def in_memory(position: str, guarded: bool = True) -> str:
        index_exprs, mask_terms = cute_reread_index(state, load, axis, position)
        if not guarded:
            # Ahead of the branch that may keep ``x[row.begin + 1, :]`` inside of ``x``.
            for dim, index in enumerate(index_exprs):
                size = _cute_tensor_dim_size_expr(state, load.tensor, dim)
                bound = f"{env.index_type()}({size})"
                mask_terms += [f"({index}) >= 0", f"({index}) < {bound}"]
        element = cute_unsigned_read(
            f"{load.tensor_name}[{', '.join(index_exprs)}]", load.dtype
        )
        mask_expr = " and ".join(f"({term})" for term in mask_terms)
        return f"({element} if {mask_expr} else {dtype}(0))"

    stores = _stores_before_reread(state, load.node, axis, k, onward)
    if not stores:
        return in_memory
    at = row_copy_position(state, load.statements, load.ahead)
    names = set(ReadWrites.from_ast(ast.parse(in_memory("0"))).reads)
    body, at = _ahead_of_branches(state, load, stores, at, names)
    aliases = {w for w in stores if _storage(w) is not _storage(load.node)}
    row = state.device_function.new_var("reread_row", dce=False)
    step = state.device_function.new_var("reread_i")
    value = in_memory(step, guarded=body is load.statements)
    written: set[str] = set()
    if aliases:
        # Calls to tensor_arg register arguments in graph order, even
        # though the barrier pass needs only the set of names.
        root = state.codegen.current_root_graph_info
        assert root is not None
        if not _can_lift_scan_copy(state, axis, body, at):
            raise ScanViewsUnplaced(root.graph_id)
        written = {
            state.device_function.tensor_arg(cast("Node", w.args[0]).meta["val"]).name
            for w in nodes_run_by(state.codegen, root.graph.nodes)
            if w in aliases
        }
    emit_row_copy(
        state, body, at, row, step, axis.extent, dtype, value, written, retry_scan=True
    )
    if onward is not None and any(
        not _same_elements(load.node, write) for write in stores
    ):
        # A scalar read left in the lane loop can itself cross the
        # shifted store, even if only the scan ever used the read.
        for statements, stmt in state.codegen.statements_owned_by_node(load.node):
            if isinstance(stmt, ast.Assign) and stmt.value is load.expr:
                if set(load.node.users) == {state.fx_node} and stmt in statements:
                    statements.remove(stmt)
                elif aliases:
                    element = expr_from_string(f"{row}[{axis.position}]")
                    assert isinstance(element, ast.expr)
                    # A sibling loop can widen the launch. Surplus threads
                    # have no such position in the copy. Keep the original
                    # mask and its typed zero from _cute_masked_value_expr.
                    if load.mask_expr is not None:
                        assert isinstance(stmt.value, ast.IfExp)
                        stmt.value.body = element
                    else:
                        stmt.value = element
    return lambda position: f"{row}[{position}]"


def _cute_combine_result_dtypes(helper_graph_info: object) -> list[torch.dtype | None]:
    """The dtype of each result of a scan's combine function, in the order of
    its streams (None for a result that is no tensor)."""
    from ..device_ir import HelperFunctionGraphInfo

    assert isinstance(helper_graph_info, HelperFunctionGraphInfo)
    output = next(n for n in helper_graph_info.graph.nodes if n.op == "output")
    results = output.args[0]
    if not isinstance(results, (tuple, list)):
        results = [results]
    dtypes: list[torch.dtype | None] = []
    for result in results:
        value = result.meta.get("val") if isinstance(result, torch.fx.Node) else None
        dtypes.append(value.dtype if isinstance(value, torch.Tensor) else None)
    return dtypes


def _cute_inline_combine_graph(
    state: CodegenState,
    helper_graph_info: object,
    left_vars: list[str],
    right_vars: list[str],
    indent: str = "    ",
) -> tuple[list[str], list[str]]:
    """The combine function of a scan for one element (of each stream).

    ``left_vars``/``right_vars`` are the scalar variables, or places in lists,
    that hold the left (accumulator) and the right (incoming) elements.  Returns
    the lines that compute the function, each behind ``indent``, and the
    expressions of its results.  Its calls, all elementwise, are lowered as those
    of the kernel are, so they compute in PyTorch's dtypes, with their keywords,
    and keep a NaN where it does.
    """
    from ..device_ir import HelperFunctionGraphInfo
    from ..inductor_lowering import GraphInterpreter

    assert isinstance(helper_graph_info, HelperFunctionGraphInfo)
    for node in helper_graph_info.graph.nodes:
        if node.op == "call_function" and not _is_elementwise(node.target):
            raise exc.BackendUnsupported(
                "cute", f"associative_scan combine function: {node.target}"
            )
    # The streams' left elements are the function's first arguments.
    arguments = [expr_from_string(value) for value in (*left_vars, *right_vars)]
    body: list[ast.AST] = []
    with state.codegen.set_statements(body):
        interpreter = GraphInterpreter(helper_graph_info.graph, state.codegen)
        results = interpreter.run(*arguments)
        # A scan of one tensor has a function that returns one value.
        if not isinstance(results, (tuple, list)):
            results = [results]
        # One may be a Python number.
        results = [interpreter.to_ast(result) for result in results]
    lines = [
        f"{indent}{line}"
        for statement in body
        for line in ast.unparse(statement).splitlines()
    ]
    return lines, [ast.unparse(result) for result in results]


def _cute_codegen_tuple_scan(
    state: CodegenState,
    combine_graph_id: int,
    dim: int,
    reverse: bool,
    *,
    parallel_declined: str,
) -> list[ast.AST]:
    """CuTe codegen for ``hl.associative_scan`` over a tuple of streams.

    Implements a serial per-lane inclusive scan: for each output position
    ``out_pos`` along the scan dimension, fold the user's combine graph over
    elements ``0..out_pos`` (inclusive), carrying one accumulator per tuple
    element.  This mirrors the scalar CuTe scan but supports an arbitrary
    (non-monoid) combine and multiple parallel streams (e.g. value + index for
    segmented reduction).  Correctness, not performance, is the goal: the loop
    is O(n) per lane.
    """
    from ..device_ir import HelperFunctionGraphInfo

    helper_graph_info = state.get_graph(combine_graph_id)
    assert isinstance(helper_graph_info, HelperFunctionGraphInfo)

    fx_node = state.fx_node
    if fx_node is None:
        raise exc.BackendUnsupported("cute", "associative_scan without FX node")
    input_nodes = fx_node.args[1]
    if not isinstance(input_nodes, (tuple, list)):
        raise exc.BackendUnsupported("cute", "tuple associative_scan input")

    return _cute_codegen_serial_scan(
        state,
        helper_graph_info,
        list(input_nodes),
        dim,
        reverse,
        parallel_declined=parallel_declined,
    )


def _cute_codegen_serial_scan(
    state: CodegenState,
    helper_graph_info: object,
    input_nodes: list[object],
    dim: int,
    reverse: bool,
    *,
    parallel_declined: str,
) -> list[ast.AST]:
    """Dim-agnostic serial per-lane inclusive scan shared by the scalar and
    tuple CuTe scan paths.

    ``input_nodes`` is one FX node per scanned stream (a single element for a
    scalar scan, multiple for a tuple scan).  For each output position along the
    scan dimension this folds the user's combine graph over the global rows
    ``0..out_pos`` (inclusive), carrying one accumulator per stream, re-reading
    each stream's load at every row.  Returns one output expression per stream.
    ``parallel_declined`` is why ``_cute_try_parallel_scan`` passed on the scan,
    for the refusal of a stream that is not a load.
    """

    from ..compile_environment import CompileEnvironment

    # Fake-tensor metadata lives on the per-stream input nodes (the scan node
    # itself produces a tuple and may carry no ``val``).
    vals = [cast("torch.fx.Node", n).meta["val"] for n in input_nodes]
    first_val = vals[0]
    ndim = first_val.ndim
    if dim < 0:
        dim += ndim

    env = CompileEnvironment.current()
    axis = cute_serial_axis(state, first_val, dim, "associative_scan")

    # Recover a scalar load per tuple element.
    loads: list[tuple[CuteSortableLoad, list[torch.dtype]]] = []
    for node in input_nodes:
        recovered = _cute_recover_scan_load(node)
        if recovered is None:
            raise exc.BackendUnsupported(
                "cute",
                "hl.associative_scan / hl.cumsum of a computed tile (not a "
                "load): the serial fallback re-reads loads only, and the "
                f"register scan does not apply because {parallel_declined}",
            )
        loads.append(recovered)

    new_var = state.device_function.new_var

    def read(position: str, variables: list[str]) -> list[str]:
        """Re-load each stream at the scanned position.

        The loaded element is converted to the scanned dtype as the kernel
        converts it on the way (``x[tile].to(torch.int8).to(torch.int32)``): the
        index stream is ``indices`` int64 but scanned as float32 after
        ``idxs.float()``.  Each load is guarded so an out-of-range position
        (partial final tile) reads 0 instead of faulting."""
        lines: list[str] = []
        rows: dict[Node, Callable[[str], str]] = {}
        for variable, (load, conversions) in zip(variables, loads, strict=True):
            source = load.dtype
            if load.node not in rows:
                rows[load.node] = cute_reread(state, load, axis, onward=reverse)
            text = rows[load.node](position)
            names = [new_var("scan_converted") for _ in conversions[1:]]
            for name, dtype in zip(
                [*names, variable], conversions or [source], strict=True
            ):
                type_name = env.backend.dtype_str(dtype)
                text = (
                    f"{type_name}({text})"
                    if dtype == source
                    else cute_cast_text(text, type_name, source)
                )
                lines.append(f"    {name} = {text}")
                text, source = name, dtype
        return lines

    return _cute_serial_fold(
        state, helper_graph_info, axis, [val.dtype for val in vals], reverse, read
    )


def _cute_serial_fold(
    state: CodegenState,
    helper_graph_info: object,
    axis: CuteSerialAxis,
    dtypes: list[torch.dtype],
    reverse: bool,
    read: Callable[[str, list[str]], list[str]],
) -> list[ast.AST]:
    """A loop in which every thread folds the elements along ``axis`` up to its
    own, one accumulator for each scanned stream (of ``dtypes``).

    ``read`` gives the statements, indented for the loop, that assign the
    elements at a position to the variables it is given.  Returns the
    accumulators."""
    from ..compile_environment import CompileEnvironment

    env = CompileEnvironment.current()
    index_dtype = env.index_type()
    out_pos = state.device_function.new_var("scan_out_pos")
    scan_i = state.device_function.new_var("scan_i")
    include = state.device_function.new_var("scan_include")
    initialized = state.device_function.new_var("scan_initialized")

    acc_vars = [state.device_function.new_var("scan_acc") for _ in dtypes]
    value_vars = [state.device_function.new_var("scan_value") for _ in dtypes]

    state.codegen.add_statement(
        statement_from_string(f"{out_pos} = {index_dtype}({axis.position})")
    )
    for acc_var, dtype in zip(acc_vars, dtypes, strict=True):
        state.codegen.add_statement(
            statement_from_string(f"{acc_var} = {env.backend.dtype_str(dtype)}(0)")
        )
    state.codegen.add_statement(statement_from_string(f"{initialized} = False"))
    position, position_lines = _cute_serial_scan_position(
        state, scan_i, axis.extent, reverse
    )
    value_lines = read(position, value_vars)
    include_expr = _cute_scan_include_expr(axis, position, out_pos, reverse)

    # Inline the user's combine graph (4-space indented to sit inside the scan
    # ``for`` loop).
    combine_lines, combine_exprs = _cute_inline_combine_graph(
        state, helper_graph_info, acc_vars, value_vars
    )
    # A combine that returns another dtype than its stream's (`l.float() +
    # r.float()` of fp16 values), or a Python number, casts back, as the
    # parallel scan's merge does: the loop carries each stream in its own
    # dtype.  The cast is the result's dtype to the stream's, as ``.to``
    # writes it.
    combine_exprs = [
        expr
        if result == dtype
        else cute_cast_text(expr, env.backend.dtype_str(dtype), result)
        for expr, result, dtype in zip(
            combine_exprs,
            _cute_combine_result_dtypes(helper_graph_info),
            dtypes,
            strict=True,
        )
    ]
    # Fold: when this position is included and we already have a running prefix,
    # combine; on the first included element seed the accumulator with the
    # value.  Stage combined results so reads of the old accumulator inside the
    # combine graph see the prefix from before this step.
    next_vars = [state.device_function.new_var("scan_next") for _ in acc_vars]
    fold_lines: list[str] = []
    for next_var, acc_var, val_var, combine_expr in zip(
        next_vars, acc_vars, value_vars, combine_exprs, strict=True
    ):
        fold_lines.append(
            f"    {next_var} = ({combine_expr}) if ({include} and {initialized}) "
            f"else ({val_var} if {include} else {acc_var})"
        )
    for next_var, acc_var in zip(next_vars, acc_vars, strict=True):
        fold_lines.append(f"    {acc_var} = {next_var}")
    fold_lines.append(f"    {initialized} = True if {include} else {initialized}")

    state.codegen.add_statement(
        statement_from_string(
            "\n".join(
                [
                    f"for {scan_i} in range(cutlass.Int32(0), cutlass.Int32({axis.extent}), cutlass.Int32(1)):",
                    *position_lines,
                    f"    {include} = {include_expr}",
                    *value_lines,
                    *combine_lines,
                    *fold_lines,
                ]
            )
        )
    )

    return [expr_from_string(acc_var) for acc_var in acc_vars]


def _cute_scan_tile_base(state: CodegenState, block_id: int) -> str | None:
    """Uniform first index of the active tile along ``block_id``, if known."""
    from ..reduction_strategy import PersistentReductionStrategy
    from ..tile_strategy import PerThreadFlattenedTileStrategy
    from ..tile_strategy import PerThreadNDTileStrategy

    loops = state.codegen.active_device_loops.get(block_id)
    if not loops:
        return None
    strategy = loops[-1].strategy
    if isinstance(
        strategy,
        (
            PerThreadNDTileStrategy,
            PerThreadFlattenedTileStrategy,
            PersistentReductionStrategy,
        ),
    ):
        return strategy.cute_tile_base_expr(block_id)
    return None


def _combine_regroups_exactly(helper_graph_info: HelperFunctionGraphInfo) -> bool:
    """Whether a scan may combine its elements in another grouping without
    changing a bit of the result: every value of its combine graph is an
    integer or a boolean.

    The values are the streams (the graph's inputs), what the combine
    function computes between them, and the literals it names.  An
    associative combine of integers is associative exactly; one that rounds
    on the way, such as ``(a.float() + b.float()).int()``, is associative
    only up to its rounding, like a floating-point sum, although its streams
    are integers.
    """
    for node in helper_graph_info.graph.nodes:
        value = node.meta.get("val")
        if isinstance(value, torch.Tensor):
            if value.dtype.is_floating_point or value.dtype.is_complex:
                return False
        elif isinstance(value, (float, complex)):
            return False
        if node.op == "call_function" and any(
            isinstance(arg, (float, complex)) for arg in node.args
        ):
            return False
    return True


def cute_rank_sort_lines(
    state: CodegenState,
    load: CuteSortableLoad,
    axis: CuteSerialAxis,
    descending: bool,
    out_pos: str,
    indent: str = "",
    k: int | None = None,
) -> tuple[list[str], str, str]:
    """A rank sort selecting the element of rank ``out_pos`` along ``axis``, for a
    top-k only one of the ``k`` first.

    Every candidate position is ranked against every probe position of the
    re-read load (``cute_reread``); returns the statements (two
    initializations, then the candidate loop), the selected value and the
    selected position (0 past ``k``).

    The order is the one ``selection.ordered_selection`` states: a NaN is
    above every number (last ascending, first descending), the two zeros
    are equal, and equal elements, two NaNs among them, keep their
    positions' order. A NaN compares false with everything, so a float rank
    takes two terms of its own: without them a NaN ranked first next to the
    true first element and the last ranks went to no element.
    """
    from ..compile_environment import CompileEnvironment

    env = CompileEnvironment.current()
    dtype_str = env.backend.dtype_str(load.dtype)
    index_dtype = env.index_type()
    new_var = state.device_function.new_var
    sorted_value = new_var("sorted_vals")
    sorted_index = new_var("sorted_indices")
    candidate = new_var("sort_k")
    probe = new_var("sort_j")
    candidate_rank = new_var("sort_rank")
    candidate_value = new_var("sort_candidate")
    probe_value = new_var("sort_probe")
    before = new_var("sort_before")
    selected = new_var("sort_selected")

    reread = cute_reread(state, load, axis, k)
    cmp_op = ">" if descending else "<"
    # The probe orders first, or orders equal and sits earlier.
    first = f"({probe_value} {cmp_op} {candidate_value})"
    tied = f"({probe_value} == {candidate_value})"
    candidate_lines: list[str] = []
    probe_lines: list[str] = []
    if load.dtype.is_floating_point:
        candidate_nan = new_var("sort_candidate_nan")
        probe_nan = new_var("sort_probe_nan")
        # Ascending, a number is before a NaN; descending, a NaN before a number.
        number, nan = (
            (candidate_nan, probe_nan) if descending else (probe_nan, candidate_nan)
        )
        candidate_lines = [
            f"    {candidate_nan} = {candidate_value} != {candidate_value}"
        ]
        # One statement per term: the DSL's rewrite of ``and`` / ``or``
        # repeats a nested operand.
        first_var = new_var("sort_first")
        tied_var = new_var("sort_tied")
        probe_lines = [
            f"        {probe_nan} = {probe_value} != {probe_value}",
            f"        {first_var} = {first} or ({nan} and not {number})",
            f"        {tied_var} = {tied} or ({probe_nan} and {candidate_nan})",
        ]
        first, tied = first_var, tied_var
    # Positions past a masked block's end hold no element: they neither rank
    # before a candidate nor take a rank (``x[t, n]`` of a partial tile).
    probe_valid = "" if (valid := axis.valid(probe)) is None else f"({valid}) and "
    candidate_valid = (
        "" if (valid := axis.valid(candidate)) is None else f"({valid}) and "
    )
    loop = f"range(cutlass.Int32(0), cutlass.Int32({axis.extent}), cutlass.Int32(1))"
    loop_lines = [
        f"for {candidate} in {loop}:",
        f"    {candidate_value} = {reread(candidate)}",
        *candidate_lines,
        f"    {candidate_rank} = {index_dtype}(0)",
        f"    for {probe} in {loop}:",
        f"        {probe_value} = {reread(probe)}",
        *probe_lines,
        f"        {before} = {probe_valid}({first} or ({tied} and ({probe} < {candidate})))",
        f"        {candidate_rank} = {candidate_rank} + ({index_dtype}(1) if {before} else {index_dtype}(0))",
        f"    {selected} = {candidate_valid}{candidate_rank} == {out_pos}"
        + ("" if k is None else f" and {out_pos} < {k}"),
        f"    {sorted_value} = {candidate_value} if {selected} else {sorted_value}",
        f"    {sorted_index} = {index_dtype}({candidate}) if {selected} else {sorted_index}",
    ]
    statements = [
        f"{indent}{sorted_value} = {dtype_str}(0)",
        f"{indent}{sorted_index} = {index_dtype}(0)",
        "\n".join(f"{indent}{line}" for line in loop_lines),
    ]
    return statements, sorted_value, sorted_index


# ---------------------------------------------------------------------------
# Register / warp-shuffle scan lowering
# ---------------------------------------------------------------------------

# One carry slot is needed per column a thread walks while the scan lane loop
# advances; beyond this many the lane-looped scan keeps the serial fallback.
_CUTE_SCAN_MAX_CARRY_SLOTS = 256
_CUTE_WARP_SIZE = 32


@dataclasses.dataclass(frozen=True)
class _CuteScanInnerLane:
    """A lane / vector loop over a non-scan axis nested inside the scan lane loop.

    Each such loop multiplies the number of distinct columns one thread walks
    while the scan lane loop advances, so the carried prefix needs one slot per
    combination of their coordinates.
    """

    index_expr: str
    extent: int


@dataclasses.dataclass(frozen=True)
class _CuteScanGeometry:
    """How the scan axis of one tile is distributed over threads and lanes."""

    block_id: int
    # Elements along the scan axis covered by the tile (``threads * lanes``).
    extent: int
    # Threads on CUDA thread axis 0 splitting the axis (1 = lane loop only).
    threads: int
    # Per-thread lane loop over the scan axis and its trip count.
    lane_var: str | None
    lane_steps: int
    # Constexpr vector loop over the scan axis (only with ``threads == 1``).
    vec_lane_var: str | None
    vec_width: int
    # Thread-split axis whose lane steps are ``threads``-wide chunks.
    strided: bool
    inner_lanes: tuple[_CuteScanInnerLane, ...]
    # Block mask naming the in-range rows of a partial tile (``None`` = all).
    mask_expr: str | None
    # Loop / grid state whose ``outer_prefix`` receives the carry declarations.
    owner: DeviceGridState | DeviceLoopState
    # The lane steps are rounds of one loop (``cute/packet_scans.py``, which puts a
    # barrier before the loop where it runs again): two sets of warp totals that take
    # turns need one barrier a step, not two.
    totals_take_turns: bool = False

    @property
    def carry_slots(self) -> int:
        slots = 1
        for lane in self.inner_lanes:
            slots *= lane.extent
        return slots


@dataclasses.dataclass(frozen=True)
class _CuteScanStream:
    """One scanned stream: the per-lane variable holding this element's value."""

    value: str
    dtype_str: str
    is_bool: bool


@dataclasses.dataclass(frozen=True)
class _CuteScanCarry:
    """Per-thread storage for the prefix carried across scan lane steps."""

    values: list[str]
    valid: str | None
    # Register-fragment slot for the current column (``None`` = scalar carry).
    slot: str | None


def _cute_warp_total(stream: _CuteScanStream, slot: str) -> str:
    """A warp total of ``stream`` read back from ``slot`` of its
    shared-memory buffer.  A scan of unsigned elements compiles across warps
    only since this.

    The DSL types a read through a pointer to an unsigned integer as the
    signed integer of its width, from shared memory as from global memory
    (where ``_cute_scalar_load_expr`` restores the type), so the total takes
    its stream's type back before a combine reads it: one that joins the
    reloaded total with an unsigned value, as ``torch.maximum`` selects one
    of the two, is refused when the kernel is first launched.  Every unsigned
    type is (``cute_unsigned_buffer_read``): a uint64 value is a
    ``cutlass.Uint64``."""
    return cute_unsigned_buffer_read(slot, stream.dtype_str)


def _combine_respelled_dtypes(
    helper_graph_info: HelperFunctionGraphInfo,
) -> list[str]:
    """The element types among the values of a combine function (its
    streams and what it computes between them) that generated code spells
    as another type (``CUTLASS_RESPELLED_DTYPES``), each with its spelling.

    The combine emitter computes such a value in the spelled type, so a
    combine function with one is not emitted as written: a packed
    ``float4_e2m1fn_x2`` value is its raw byte, a ``cutlass.Uint8``."""
    return sorted(
        {
            f"{value.dtype} as {CUTLASS_DTYPE_NAME[value.dtype]}"
            for node in helper_graph_info.graph.nodes
            if isinstance(value := node.meta.get("val"), torch.Tensor)
            and value.dtype in CUTLASS_RESPELLED_DTYPES
        }
    )


def _cute_scan_input_is_sorted(node: object) -> bool:
    from torch.fx.node import Node

    return (
        isinstance(node, Node)
        and node.target is operator.getitem
        and isinstance(node.args[0], Node)
        and node.args[0].target
        in (torch.ops.aten.sort.default, torch.ops.aten.sort.stable)
    )


def _cute_scan_lane_slot(
    lane_var: str, vec_lane_var: str, extent: int, width: int
) -> _CuteScanInnerLane:
    if extent == width:
        return _CuteScanInnerLane(f"cutlass.Int32({vec_lane_var})", extent)
    return _CuteScanInnerLane(
        f"cutlass.Int32({lane_var}) * {width} + cutlass.Int32({vec_lane_var})",
        extent,
    )


def _cute_scan_inner_lanes(
    owner: DeviceGridState | DeviceLoopState,
    strategy: object,
    block_id: int,
    lane_var: str,
) -> tuple[_CuteScanInnerLane, ...] | None:
    """Lane / vector loops nested inside the scan block's lane loop.

    Grid lane loops are materialized by ``DeviceGridState.wrap_body`` in
    ``lane_loops`` order (first entry outermost); device-loop lane loops follow
    the strategy's ``loop_order``.  Returns ``None`` when a vector partition
    cannot be read back.
    """
    from ..tile_strategy import DeviceGridState
    from ..tile_strategy import PerThreadNDTileStrategy
    from .lane_loops.markers import _static_lane_loop_extent

    lanes: list[_CuteScanInnerLane] = []
    if isinstance(owner, DeviceGridState):
        lane_vars = [var for var, _extent in owner.lane_loops]
        if lane_var not in lane_vars:
            return None
        for var, extent in owner.lane_loops[lane_vars.index(lane_var) + 1 :]:
            if extent <= 1:
                continue
            wrapper = owner.vec_lane_wrappers.get(var)
            if wrapper is None or wrapper.vec_lane_var == var:
                # Plain lane loop, or a persistent one-vector-per-thread lane
                # whose constexpr loop var *is* the lane var.
                lanes.append(_CuteScanInnerLane(f"cutlass.Int32({var})", extent))
                continue
            width = _static_lane_loop_extent(wrapper.vloop)
            if width is None or extent % width:
                return None
            lanes.append(_cute_scan_lane_slot(var, wrapper.vec_lane_var, extent, width))
        return tuple(lanes)
    if not isinstance(strategy, PerThreadNDTileStrategy):
        return None
    order = [strategy.block_ids[i] for i in strategy.loop_order]
    if block_id not in order:
        return None
    for other in order[order.index(block_id) + 1 :]:
        var = strategy._lane_var_by_block.get(other)
        if var is None:
            continue
        extent = strategy._elements_per_thread_for_block(other)
        if extent <= 1:
            continue
        vec_lane_var = strategy.lane_context(other).vec_lane_var
        if vec_lane_var is None:
            lanes.append(_CuteScanInnerLane(f"cutlass.Int32({var})", extent))
            continue
        width = strategy.lane_context(other).vec_width
        if extent % width:
            return None
        lanes.append(_cute_scan_lane_slot(var, vec_lane_var, extent, width))
    return tuple(lanes)


def _cute_scan_has_nested_device_loops(
    state: CodegenState, owner: DeviceGridState | DeviceLoopState
) -> bool:
    """Whether a device loop runs *inside* the owner's lane loops.

    A carried prefix is reset only at the first lane step, so a device loop
    nested inside the scan lane loop would interleave unrelated tiles into one
    carry.  Grid lane loops wrap the whole root body, so for a grid owner any
    active device loop is nested; for a device-loop owner another active device
    loop is fine only when it encloses the owner.
    """
    from ..tile_strategy import DeviceGridState
    from ..tile_strategy import DeviceLoopState

    seen: set[int] = set()
    for loops in state.codegen.active_device_loops.values():
        for loop_state in loops:
            if (
                loop_state is owner
                or id(loop_state) in seen
                or not isinstance(loop_state, DeviceLoopState)
            ):
                continue
            seen.add(id(loop_state))
            if isinstance(owner, DeviceGridState):
                return True
            if not any(
                node is owner.for_node for node in ast.walk(loop_state.for_node)
            ):
                return True
    return False


def _cute_scan_lanes(
    state: CodegenState, block_id: int
) -> tuple[CuteLaneAxis, DeviceGridState | DeviceLoopState] | None:
    """The thread / lane distribution of the scan axis and the loop that the lanes belong
    to, or ``None``."""
    from ..reduction_strategy import PersistentReductionStrategy
    from ..tile_strategy import DeviceGridState
    from ..tile_strategy import DeviceLoopState
    from ..tile_strategy import PersistentReductionState
    from ..tile_strategy import PerThreadFlattenedTileStrategy
    from ..tile_strategy import PerThreadNDTileStrategy

    cg = state.codegen
    loops = cg.active_device_loops.get(block_id)
    if not loops:
        return None
    loop_state = loops[-1]
    strategy = loop_state.strategy
    grid = cg.current_grid_state
    owner: DeviceGridState | DeviceLoopState
    if isinstance(loop_state, PersistentReductionState):
        if not isinstance(strategy, PersistentReductionStrategy) or grid is None:
            return None
        owner = grid
    elif isinstance(strategy, PerThreadNDTileStrategy) or (
        # A flattened tile only lives on the grid.
        isinstance(strategy, PerThreadFlattenedTileStrategy)
        and isinstance(loop_state, DeviceGridState)
    ):
        if not isinstance(loop_state, (DeviceGridState, DeviceLoopState)):
            return None
        owner = loop_state
    else:
        return None
    axis = strategy.cute_lane_axis(block_id)
    if axis is None or axis.extent <= 0:
        return None
    return axis, owner


def _cute_scan_geometry(state: CodegenState, block_id: int) -> _CuteScanGeometry | None:
    """Resolve the thread / lane distribution of the scan axis, or ``None``.

    ``None`` means the shape is outside what the parallel lowering proves
    correct and the caller keeps the serial fallback.
    """
    from ..tile_strategy import DeviceGridState

    owned = _cute_scan_lanes(state, block_id)
    if owned is None:
        return None
    axis, owner = owned
    cg = state.codegen
    loop_state = cg.active_device_loops[block_id][-1]
    thread_axis = loop_state.block_thread_axes.get(block_id)
    # Grid-owned declarations go to the kernel-scope statement list that later
    # receives the grid's ``outer_prefix`` and the (possibly lane-wrapped)
    # root body.
    if isinstance(owner, DeviceGridState) and owner.hoist_parent_statements is None:
        return None
    threads = axis.threads
    if threads > 1:
        # Consecutive threads of axis 0 are consecutive warp lanes, so a
        # power-of-two group of them is warp-aligned (or whole warps).
        if thread_axis != 0 or threads & (threads - 1):
            return None
        if threads > _CUTE_WARP_SIZE and threads % _CUTE_WARP_SIZE:
            return None
        # A vector chunk per thread is blocked *within* the chunk, and a
        # blocked multi-element split needs a second pass over the values.
        if axis.vec_lane_var is not None or (axis.lane_steps > 1 and not axis.strided):
            return None

    inner_lanes: tuple[_CuteScanInnerLane, ...] = ()
    if axis.lane_steps * axis.vec_width > 1:
        if axis.lane_var is None or _cute_scan_has_nested_device_loops(state, owner):
            return None
        resolved = _cute_scan_inner_lanes(
            owner, loop_state.strategy, block_id, axis.lane_var
        )
        if resolved is None:
            return None
        inner_lanes = resolved
    geometry = _CuteScanGeometry(
        block_id=block_id,
        extent=axis.extent,
        threads=threads,
        lane_var=axis.lane_var,
        lane_steps=axis.lane_steps,
        vec_lane_var=axis.vec_lane_var,
        vec_width=axis.vec_width,
        strided=axis.strided,
        inner_lanes=inner_lanes,
        mask_expr=cg.mask_var(block_id),
        owner=owner,
    )
    if geometry.carry_slots > _CUTE_SCAN_MAX_CARRY_SLOTS:
        return None
    return geometry


def _cute_lane_blocks(cg: GenerateAST) -> set[int]:
    """The canonical ids of the blocks that the active lane loops distribute."""
    from ..tile_strategy import DeviceGridState
    from ..tile_strategy import DeviceLoopState

    env = CompileEnvironment.current()
    states = [cg.current_grid_state, *itertools.chain(*cg.active_device_loops.values())]
    return {
        env.canonical_block_id(block_id)
        for state in states
        if isinstance(state, (DeviceGridState, DeviceLoopState))
        for block_id in state.lane_loop_blocks
    }


def _cute_scan_lane_hosts_reduction(
    state: CodegenState, *, enclosing: bool = False
) -> bool:
    """Whether a lane loop enclosing the scan will also host a lane reduction.

    A reduction over a lane-looped block leaves a ``_helion_lane_reduce``
    marker that ``split_lane_loop_reductions`` later turns into separate
    accumulate / consume passes over that lane loop.  The split admits only
    loop-carried scalars it can prove are updated once per tile; the scan's
    per-lane prefix carry is not one of them, and the consume pass would drop
    the carry update (and any ``sync_threads`` of a cross-warp exchange).  The
    reductions of the current graph are known before codegen reaches them
    through their :class:`ReductionLowering` (and the matmul facts of scalar
    contractions), so the scan can decline up front and keep the serial
    fallback, which carries nothing across lanes. When placing a copy
    against a store through another argument, check enclosing graphs.
    A reduction outside the scan's graph can split an enclosing loop.
    """
    from ..compile_environment import CompileEnvironment

    cg = state.codegen
    lane_canonical = _cute_lane_blocks(cg)
    if not lane_canonical:
        return False
    env = CompileEnvironment.current()

    def reduces_lane_block(block_id: int | None) -> bool:
        return (
            block_id is not None and env.canonical_block_id(block_id) in lane_canonical
        )

    fx_node = state.fx_node
    assert fx_node is not None
    graphs = [fx_node.graph]
    if enclosing:
        callers = _callers(state)
        while (caller := callers.get(graphs[-1])) is not None:
            graphs.append(caller.graph)
    for node in itertools.chain.from_iterable(graph.nodes for graph in graphs):
        lowering = node.meta.get("lowering")
        if isinstance(lowering, ReductionLowering) and reduces_lane_block(
            lowering.block_index
        ):
            return True
        fact_id = node.meta.get(MATMUL_FACT_ID_META)
        if isinstance(fact_id, int):
            fact = env.config_spec.matmul_facts[fact_id]
            if any(
                reduces_lane_block(block_id)
                for block_id in (fact.m_block_id, fact.n_block_id, fact.k_block_id)
            ):
                return True
    return False


def _cute_scan_prepare_lane_direction(
    geometry: _CuteScanGeometry, reverse: bool
) -> bool:
    """Claim the scan lane loop's traversal direction; reverse it if needed.

    Every parallel scan carried across a lane loop records the direction it
    needs; a later scan over the same lane loop must agree or it falls back.
    The record belongs to the loop's owner
    (``DeviceLoopOrGridState.scan_lane_directions``): a later loop over the
    same block has the same lane variable, and lane loops of its own to
    claim and reverse.
    Grid lane loops are reversed when ``wrap_body`` materializes them; device
    loop lane loops already exist and are rewritten in place.  The rewrite is
    transactional: every loop is checked first and nothing is mutated or
    recorded unless all of them can be reversed, so a ``False`` result leaves
    the caller free to take the serial fallback.
    """
    lane_var = geometry.lane_var
    if lane_var is None or geometry.lane_steps * geometry.vec_width <= 1:
        return True
    directions = geometry.owner.scan_lane_directions
    previous = directions.get(lane_var)
    if previous is not None:
        return previous == reverse
    if reverse:
        return _turn_lanes(geometry.owner, lane_var)
    directions[lane_var] = False
    return True


def _turn_lanes(owner: DeviceGridState | DeviceLoopState, lane_var: str) -> bool:
    """Run the lanes ``lane_var`` of ``owner`` from the last one on, if its loops can,
    and record it."""
    from ..ast_read_writes import HELION_LANE_LOOP_VAR_ATTR
    from ..tile_strategy import DeviceGridState
    from .lane_loops.markers import _lane_loop_reversible
    from .lane_loops.markers import _reverse_lane_loop_iter

    if isinstance(owner, DeviceGridState):
        # ``wrap_body`` creates the plain ``range(N)`` loop later; a
        # pre-built vector partition cannot be reversed (see the module
        # docstring), and the caller already declined that shape.
        if lane_var in owner.vec_lane_wrappers:
            return False
        owner.reversed_lane_vars.add(lane_var)
    else:
        loops = [
            node
            for node in ast.walk(owner.for_node)
            if isinstance(node, ast.For)
            and getattr(node, HELION_LANE_LOOP_VAR_ATTR, None) == lane_var
        ]
        if not loops or not all(_lane_loop_reversible(loop) for loop in loops):
            return False
        for loop in loops:
            reversed_ok = _reverse_lane_loop_iter(loop)
            assert reversed_ok
    owner.scan_lane_directions[lane_var] = True
    return True


class _CuteScanEmitter:
    """Emits the register / shuffle scan for one ``hl.associative_scan``.

    Statements go to the current codegen position (inside the innermost lane
    loop, where the per-lane values live); carry and shared-memory
    declarations are hoisted ahead of every lane loop: to the kernel-scope
    parent statements for a grid owner, to ``outer_prefix`` for a device loop.
    """

    def __init__(
        self,
        state: CodegenState,
        geometry: _CuteScanGeometry,
        helper_graph_info: HelperFunctionGraphInfo,
        reverse: bool,
    ) -> None:
        from ..compile_environment import CompileEnvironment

        self.state = state
        self.geometry = geometry
        self.helper_graph_info = helper_graph_info
        self.reverse = reverse
        self.env = CompileEnvironment.current()
        # Forward scans need no validity bookkeeping: the block mask is a
        # suffix of the axis, so masked rows only ever feed other masked rows.
        self.track_valid = reverse and geometry.mask_expr is not None
        self._blocks: list[list[str]] = []

    def new_var(self, name: str) -> str:
        return self.state.device_function.new_var(name)

    def emit(self, text: str) -> None:
        from ..ast_extension import statement_from_string

        if self._blocks:
            self._blocks[-1].append(text)
        else:
            self.state.codegen.add_statement(statement_from_string(text))

    def hoist(self, text: str) -> None:
        from ..ast_extension import statement_from_string
        from ..tile_strategy import DeviceGridState

        owner = self.geometry.owner
        if isinstance(owner, DeviceGridState):
            assert owner.hoist_parent_statements is not None
            owner.hoist_parent_statements.append(statement_from_string(text))
        else:
            owner.outer_prefix.append(statement_from_string(text))

    @contextlib.contextmanager
    def block(self, header: str) -> Iterator[None]:
        body: list[str] = []
        self._blocks.append(body)
        try:
            yield
        finally:
            self._blocks.pop()
        lines = [f"    {line}" for text in body for line in text.split("\n")]
        self.emit("\n".join([header, *lines]))

    @contextlib.contextmanager
    def capture(self) -> Iterator[list[str]]:
        """Collect the statements of the block instead of adding them to the kernel."""
        texts: list[str] = []
        self._blocks.append(texts)
        try:
            yield texts
        finally:
            self._blocks.pop()

    def stream(self, arg: ast.AST, fake_value: torch.Tensor) -> _CuteScanStream:
        dtype_str = self.env.backend.dtype_str(fake_value.dtype)
        var = self.new_var("scan_value")
        self.emit(f"{var} = {dtype_str}({ast.unparse(arg)})")
        return _CuteScanStream(var, dtype_str, fake_value.dtype is torch.bool)

    @staticmethod
    def shuffle(kind: str, expr: str, offset: str, is_bool: bool) -> str:
        function = {
            "up": "cute.arch.shuffle_sync_up",
            "down": "cute.arch.shuffle_sync_down",
            "idx": "cute.arch.shuffle_sync",
        }[kind]
        if is_bool:
            # ``shfl`` moves integer / float registers; booleans ride as Int32.
            return f"({function}(cutlass.Int32({expr}), {offset}) != cutlass.Int32(0))"
        return f"{function}({expr}, {offset})"

    def combine(
        self, streams: list[_CuteScanStream], left: list[str], right: list[str]
    ) -> list[str]:
        """What the combine function returns for ``left`` (earlier in scan order) and
        ``right``, in the dtypes of the streams."""
        lines, exprs = _cute_inline_combine_graph(
            self.state, self.helper_graph_info, list(left), list(right), indent=""
        )
        for line in lines:
            self.emit(line)
        combined: list[str] = []
        results = _cute_combine_result_dtypes(self.helper_graph_info)
        for stream, expr, result in zip(streams, exprs, results, strict=True):
            if result is None or self.env.backend.dtype_str(result) == stream.dtype_str:
                combined.append(f"{stream.dtype_str}({expr})")
            else:
                # The function returned another dtype than its stream's: its
                # result is converted as ``.to`` converts it (a signed result
                # that is narrower than an unsigned stream is not
                # zero-extended).
                combined.append(cute_cast_text(expr, stream.dtype_str, result))
        return combined

    def merge(
        self,
        streams: list[_CuteScanStream],
        left: list[str],
        right: list[str],
        take: str | None,
        *,
        left_valid: str | None = None,
        right_valid: str | None = None,
    ) -> tuple[list[str], str | None]:
        """Fold ``left`` (earlier in scan order) into ``right`` (current).

        ``take`` says whether a left operand exists at all; ``left_valid`` /
        ``right_valid`` are optional validity flags of the operands (masked
        rows).  Returns the merged per-stream variables and the validity of
        the result (``None`` when no validity is tracked).
        """
        combined = self.combine(streams, left, right)
        if left_valid is None:
            assert take is not None
            use = take
        elif take is None:
            use = left_valid
        else:
            use = self.new_var("scan_use")
            self.emit(f"{use} = ({take}) and ({left_valid})")
        outs: list[str] = []
        for left_var, right_var, merged in zip(left, right, combined, strict=True):
            out = self.new_var("scan_out")
            if right_valid is None:
                self.emit(f"{out} = ({merged}) if ({use}) else ({right_var})")
            else:
                self.emit(
                    f"{out} = ({merged}) if (({use}) and ({right_valid})) "
                    f"else (({left_var}) if ({use}) else ({right_var}))"
                )
            outs.append(out)
        if left_valid is None and right_valid is None:
            return outs, None
        if right_valid is None:
            # The right operand always exists, so the result is unconditionally
            # populated; keep the flag a DSL Boolean so loop carries type-check.
            return outs, "cutlass.Boolean(True)"
        valid = self.new_var("scan_valid")
        self.emit(f"{valid} = ({right_valid}) or ({use})")
        return outs, valid

    def declare_carry(self, streams: list[_CuteScanStream]) -> _CuteScanCarry:
        slots = self.geometry.carry_slots
        values = [self.new_var("scan_carry") for _ in streams]
        valid = self.new_var("scan_carry_valid") if self.track_valid else None
        if slots == 1:
            for var, stream in zip(values, streams, strict=True):
                self.hoist(f"{var} = {stream.dtype_str}(0)")
            if valid is not None:
                self.hoist(f"{valid} = cutlass.Boolean(False)")
            return _CuteScanCarry(values, valid, None)
        for var, stream in zip(values, streams, strict=True):
            self.hoist(f"{var} = cute.make_rmem_tensor(({slots},), {stream.dtype_str})")
        if valid is not None:
            self.hoist(f"{valid} = cute.make_rmem_tensor(({slots},), cutlass.Int32)")
        terms: list[str] = []
        stride = 1
        for lane in reversed(self.geometry.inner_lanes):
            terms.append(
                f"({lane.index_expr}) * {stride}"
                if stride > 1
                else f"({lane.index_expr})"
            )
            stride *= lane.extent
        slot = self.new_var("scan_slot")
        self.emit(f"{slot} = " + " + ".join(reversed(terms)))
        return _CuteScanCarry(values, valid, slot)

    def load_carry(self, carry: _CuteScanCarry) -> tuple[list[str], str | None]:
        if carry.slot is None:
            return list(carry.values), carry.valid
        previous: list[str] = []
        for var in carry.values:
            prev = self.new_var("scan_prev")
            self.emit(f"{prev} = {var}[{carry.slot}]")
            previous.append(prev)
        prev_valid: str | None = None
        if carry.valid is not None:
            prev_valid = self.new_var("scan_prev_valid")
            self.emit(f"{prev_valid} = {carry.valid}[{carry.slot}] != cutlass.Int32(0)")
        return previous, prev_valid

    def store_carry(
        self, carry: _CuteScanCarry, values: list[str], valid: str | None
    ) -> None:
        if carry.slot is None:
            for var, value in zip(carry.values, values, strict=True):
                self.emit(f"{var} = {value}")
            if carry.valid is not None:
                assert valid is not None
                self.emit(f"{carry.valid} = {valid}")
            return
        for var, value in zip(carry.values, values, strict=True):
            self.emit(f"{var}[{carry.slot}] = {value}")
        if carry.valid is not None:
            assert valid is not None
            self.emit(
                f"{carry.valid}[{carry.slot}] = cutlass.Int32(1) if ({valid}) "
                f"else cutlass.Int32(0)"
            )

    def emit_lane_loop_scan(self, streams: list[_CuteScanStream]) -> list[str]:
        """One thread owns the whole axis: a loop-carried in-thread prefix."""
        geometry = self.geometry
        assert geometry.lane_var is not None
        position = self.new_var("scan_pos")
        position_expr = f"cutlass.Int32({geometry.lane_var})"
        if geometry.vec_lane_var is not None:
            position_expr = (
                f"cutlass.Int32({geometry.lane_var}) * {geometry.vec_width}"
                f" + cutlass.Int32({geometry.vec_lane_var})"
            )
        self.emit(f"{position} = {position_expr}")
        first = geometry.extent - 1 if self.reverse else 0
        rest = self.new_var("scan_rest")
        self.emit(f"{rest} = {position} != cutlass.Int32({first})")
        carry = self.declare_carry(streams)
        previous, prev_valid = self.load_carry(carry)
        outs, out_valid = self.merge(
            streams,
            previous,
            [stream.value for stream in streams],
            rest,
            left_valid=prev_valid,
            right_valid=geometry.mask_expr if self.track_valid else None,
        )
        self.store_carry(carry, outs, out_valid)
        return outs

    def warp_scan(
        self,
        streams: list[_CuteScanStream],
        inclusive: list[str],
        inclusive_valid: str | None,
    ) -> tuple[str, list[str], str | None]:
        """Scan a value of each lane of the warp, or of the axis if it is shorter
        (Kogge-Stone).  Returns the lane's place in that group too."""
        group = min(self.geometry.threads, _CUTE_WARP_SIZE)
        lane = self.new_var("scan_lane")
        if group == _CUTE_WARP_SIZE:
            self.emit(f"{lane} = cutlass.Int32(cute.arch.lane_idx())")
        else:
            self.emit(f"{lane} = cutlass.Int32(cute.arch.thread_idx()[0]) % {group}")
        kind = "down" if self.reverse else "up"
        distance = 1
        while distance < group:
            peers: list[str] = []
            for stream, value in zip(streams, inclusive, strict=True):
                peer = self.new_var("scan_peer")
                self.emit(
                    f"{peer} = {self.shuffle(kind, value, str(distance), stream.is_bool)}"
                )
                peers.append(peer)
            peer_valid: str | None = None
            if inclusive_valid is not None:
                peer_valid = self.new_var("scan_peer_valid")
                self.emit(
                    f"{peer_valid} = "
                    f"{self.shuffle(kind, inclusive_valid, str(distance), True)}"
                )
            take = (
                f"{lane} < {group - distance}"
                if self.reverse
                else f"{lane} >= {distance}"
            )
            inclusive, inclusive_valid = self.merge(
                streams,
                peers,
                inclusive,
                take,
                left_valid=peer_valid,
                right_valid=inclusive_valid,
            )
            distance *= 2
        return lane, inclusive, inclusive_valid

    def last_lane_of_group(self, group: int) -> str:
        """The warp lane that holds the total of a ``warp_scan`` over ``group`` lanes."""
        if group == _CUTE_WARP_SIZE:
            return str(0 if self.reverse else _CUTE_WARP_SIZE - 1)
        source = self.new_var("scan_source_lane")
        base = f"(cutlass.Int32(cute.arch.lane_idx()) // {group}) * {group}"
        self.emit(
            f"{source} = {base}" if self.reverse else f"{source} = {base} + {group - 1}"
        )
        return source

    def emit_thread_split_scan(self, streams: list[_CuteScanStream]) -> list[str]:
        """``threads`` consecutive lanes hold one chunk: Kogge-Stone warp scan."""
        geometry = self.geometry
        threads = geometry.threads
        lane, inclusive, inclusive_valid = self.warp_scan(
            streams,
            [stream.value for stream in streams],
            geometry.mask_expr if self.track_valid else None,
        )
        chunk_total: tuple[list[str], str | None] | None = None
        if threads > _CUTE_WARP_SIZE:
            inclusive, inclusive_valid, chunk_total = self.emit_cross_warp(
                streams, lane, inclusive, inclusive_valid
            )
        if geometry.lane_steps <= 1:
            return inclusive
        # Strided chunks: fold the previous chunks' total into this chunk and
        # carry the new total (held by the chunk's last lane in scan order).
        assert geometry.lane_var is not None
        first = geometry.lane_steps - 1 if self.reverse else 0
        rest = self.new_var("scan_rest")
        self.emit(
            f"{rest} = cutlass.Int32({geometry.lane_var}) != cutlass.Int32({first})"
        )
        carry = self.declare_carry(streams)
        previous, prev_valid = self.load_carry(carry)
        outs, out_valid = self.merge(
            streams,
            previous,
            inclusive,
            rest,
            left_valid=prev_valid,
            right_valid=inclusive_valid,
        )
        if chunk_total is None:
            source = self.last_lane_of_group(min(threads, _CUTE_WARP_SIZE))
            new_values: list[str] = []
            for stream, out in zip(streams, outs, strict=True):
                new = self.new_var("scan_carry_next")
                self.emit(f"{new} = {self.shuffle('idx', out, source, stream.is_bool)}")
                new_values.append(new)
            new_valid: str | None = None
            if out_valid is not None:
                new_valid = self.new_var("scan_carry_next_valid")
                self.emit(
                    f"{new_valid} = {self.shuffle('idx', out_valid, source, True)}"
                )
        else:
            total, total_valid = chunk_total
            new_values, new_valid = self.merge(
                streams,
                previous,
                total,
                rest,
                left_valid=prev_valid,
                right_valid=total_valid,
            )
        self.store_carry(carry, new_values, new_valid)
        return outs

    def emit_cross_warp(
        self,
        streams: list[_CuteScanStream],
        lane: str,
        inclusive: list[str],
        inclusive_valid: str | None,
    ) -> tuple[list[str], str | None, tuple[list[str], str | None]]:
        """Fold the totals of the warps ahead of each into its scan; also returns the
        total of the group."""
        prefix, prefix_valid, total, total_valid = self.exchange_warp_totals(
            streams, lane, inclusive, inclusive_valid
        )
        outs, out_valid = self.merge(
            streams, prefix, inclusive, prefix_valid, right_valid=inclusive_valid
        )
        return outs, out_valid, (total, total_valid if self.track_valid else None)

    def exchange_warp_totals(
        self,
        streams: list[_CuteScanStream],
        lane: str,
        inclusive: list[str],
        inclusive_valid: str | None,
    ) -> tuple[list[str], str, list[str], str]:
        """Exchange per-warp totals through shared memory.  Returns the fold of those
        ahead of the warp and whether there are any, and the fold of them all.

        Each warp publishes its inclusive total (its last lane in scan order);
        every thread then needs the fold of the totals of the warps preceding
        its own in scan order (an exclusive prefix) and, separately, of all of
        the group's warps (the chunk total used for the lane-step carry).  It
        folds them itself, one shared-memory read per warp of the group
        (``fold_warp_totals``), or its warp scans them once
        (``scan_warp_totals``): ``cute_scan_warp_totals`` says which, and a
        config without it takes the warp scan for a scan that computes in
        integers and the fold for one with a floating-point value
        (``_combine_regroups_exactly``).  A kernel without static shapes
        folds in every case.
        """
        if any(stream.dtype_str in CUTLASS_UNSIGNED_DTYPE_NAMES for stream in streams):
            # This scan compiles only since its totals take their type back,
            # so it is not let into what the combine emitter does not emit
            # as written: it would run another function than the kernel's.
            respelled = _combine_respelled_dtypes(self.helper_graph_info)
            if respelled:
                raise exc.BackendUnsupported(
                    "cute",
                    "a scan of unsigned elements across warps whose combine function "
                    "holds a value of an element type that generated code spells as "
                    f"another type ({', '.join(respelled)}): the emitted expression "
                    "computes in that type, where PyTorch computes in the value's own",
                )
            # Nor into a kernel that holds anything but the forms listed for
            # it (``view_ops.first_unlisted_form``).
            refuse_unlisted_forms(self.state.codegen, scans=True)
        geometry = self.geometry
        warps = geometry.threads // _CUTE_WARP_SIZE
        two_sets = geometry.totals_take_turns and geometry.lane_steps > 1
        slots = _CUTE_WARP_SIZE * (2 if two_sets else 1)
        buffers: list[str] = []
        for stream in streams:
            pointer = self.new_var("scan_smem_ptr")
            buffer = self.new_var("scan_smem")
            self.hoist(f"{pointer} = cute.arch.alloc_smem({stream.dtype_str}, {slots})")
            self.hoist(f"{buffer} = cute.make_tensor({pointer}, ({slots},))")
            buffers.append(buffer)
        valid_buffer: str | None = None
        if inclusive_valid is not None:
            pointer = self.new_var("scan_smem_valid_ptr")
            valid_buffer = self.new_var("scan_smem_valid")
            self.hoist(f"{pointer} = cute.arch.alloc_smem(cutlass.Int32, {slots})")
            self.hoist(f"{valid_buffer} = cute.make_tensor({pointer}, ({slots},))")
        warp_in_group = self.new_var("scan_warp")
        self.emit(
            f"{warp_in_group} = cutlass.Int32(cute.arch.thread_idx()[0]) // {_CUTE_WARP_SIZE}"
        )
        cta_warp = self.new_var("scan_cta_warp")
        self.emit(
            f"{cta_warp} = cutlass.Int32(cute.arch.warp_idx())"
            + f" + {geometry.lane_var} % 2 * {_CUTE_WARP_SIZE}" * two_sets
        )
        group_warp = self.new_var("scan_group_warp")
        self.emit(f"{group_warp} = {cta_warp} - {warp_in_group}")
        last_lane = 0 if self.reverse else _CUTE_WARP_SIZE - 1
        with self.block(f"if {lane} == {last_lane}:"):
            for buffer, value in zip(buffers, inclusive, strict=True):
                self.emit(f"{buffer}[{cta_warp}] = {value}")
            if valid_buffer is not None:
                self.emit(
                    f"{valid_buffer}[{cta_warp}] = cutlass.Int32(1) "
                    f"if ({inclusive_valid}) else cutlass.Int32(0)"
                )
        self.emit("cute.arch.sync_threads()")
        # A config names the exchange or leaves it to the scan.  Left to it,
        # a scan that computes in integers takes the warp scan, which the
        # default config and the configs a search decodes name: it combines
        # the totals in another grouping and gives the fold's values bit for
        # bit.  A scan with a floating-point value keeps the fold, whose
        # left-to-right rounding a config written without the knob was run
        # with.  The warp scan is for a kernel with static shapes: without
        # them every scan folds, whatever a config names.
        named = self.state.device_function.config.cute_scan_warp_totals
        if not self.env.settings.static_shapes:
            named = False
        elif named is None:
            named = _combine_regroups_exactly(self.helper_graph_info)
        exchange = self.scan_warp_totals if named is True else self.fold_warp_totals
        prefix, prefix_valid, total, total_valid = exchange(
            streams, lane, buffers, valid_buffer, warp_in_group, group_warp, warps
        )
        # Every thread has read the totals before the next chunk overwrites them.
        if not geometry.totals_take_turns:
            self.emit("cute.arch.sync_threads()")
        return prefix, prefix_valid, total, total_valid

    def fold_warp_totals(
        self,
        streams: list[_CuteScanStream],
        lane: str,
        buffers: list[str],
        valid_buffer: str | None,
        warp_in_group: str,
        group_warp: str,
        warps: int,
    ) -> tuple[list[str], str, list[str], str]:
        """Every thread folds the group's warp totals itself, in scan order:
        those of the warps before its own into the prefix, all of them into
        the total.  ``warps`` shared-memory reads and merges per thread."""
        prefix = [self.new_var("scan_pre") for _ in streams]
        total = [self.new_var("scan_total") for _ in streams]
        for stream, pre_var, total_var in zip(streams, prefix, total, strict=True):
            self.emit(f"{pre_var} = {stream.dtype_str}(0)")
            self.emit(f"{total_var} = {stream.dtype_str}(0)")
        prefix_valid = self.new_var("scan_pre_valid")
        total_valid = self.new_var("scan_total_valid")
        self.emit(f"{prefix_valid} = cutlass.Boolean(False)")
        self.emit(f"{total_valid} = cutlass.Boolean(False)")
        step = self.new_var("scan_j")
        with self.block(
            f"for {step} in range(cutlass.Int32(0), cutlass.Int32({warps}), cutlass.Int32(1)):"
        ):
            order = self.new_var("scan_step")
            self.emit(
                f"{order} = cutlass.Int32({warps - 1}) - {step}"
                if self.reverse
                else f"{order} = {step}"
            )
            warp_totals: list[str] = []
            for stream, buffer in zip(streams, buffers, strict=True):
                warp_total = self.new_var("scan_warp_total")
                slot = f"{buffer}[{group_warp} + {order}]"
                self.emit(f"{warp_total} = {_cute_warp_total(stream, slot)}")
                warp_totals.append(warp_total)
            warp_total_valid: str | None = None
            if valid_buffer is not None:
                warp_total_valid = self.new_var("scan_warp_total_valid")
                self.emit(
                    f"{warp_total_valid} = "
                    f"{valid_buffer}[{group_warp} + {order}] != cutlass.Int32(0)"
                )
            merged_total, merged_total_valid = self.merge(
                streams,
                total,
                warp_totals,
                None,
                left_valid=total_valid,
                right_valid=warp_total_valid,
            )
            for total_var, merged in zip(total, merged_total, strict=True):
                self.emit(f"{total_var} = {merged}")
            self.emit(f"{total_valid} = {merged_total_valid}")
            before = self.new_var("scan_before")
            self.emit(
                f"{before} = {order} > {warp_in_group}"
                if self.reverse
                else f"{before} = {order} < {warp_in_group}"
            )
            merged_prefix, merged_prefix_valid = self.merge(
                streams,
                prefix,
                warp_totals,
                None,
                left_valid=prefix_valid,
                right_valid=warp_total_valid,
            )
            for pre_var, merged in zip(prefix, merged_prefix, strict=True):
                self.emit(f"{pre_var} = ({merged}) if {before} else ({pre_var})")
            self.emit(
                f"{prefix_valid} = ({merged_prefix_valid}) if {before} else ({prefix_valid})"
            )
        return prefix, prefix_valid, total, total_valid

    def scan_warp_totals(
        self,
        streams: list[_CuteScanStream],
        lane: str,
        buffers: list[str],
        valid_buffer: str | None,
        warp_in_group: str,
        group_warp: str,
        warps: int,
    ) -> tuple[list[str], str, list[str], str]:
        """Each warp scans the group's warp totals once (``cute_scan_warp_totals``).

        Lane ``p`` of every warp reads the total of the ``p``-th warp in scan
        order, the lanes scan them with shuffles (Kogge-Stone, as the warp's
        own elements), and each thread takes the prefix of the warps before
        its own and the group total from the lanes that hold them: one read
        and ``log2(warps)`` merges per thread where the fold makes ``warps``
        of each.  Every merge keeps the earlier operand on its left, as the
        fold's.
        """
        slot = lane
        if warps < _CUTE_WARP_SIZE:
            slot = self.new_var("scan_tot_slot")
            self.emit(
                f"{slot} = {lane} if {lane} < {warps} else cutlass.Int32({warps - 1})"
            )
        source = self.new_var("scan_tot_warp")
        self.emit(
            f"{source} = cutlass.Int32({warps - 1}) - {slot}"
            if self.reverse
            else f"{source} = {slot}"
        )
        values: list[str] = []
        for stream, buffer in zip(streams, buffers, strict=True):
            value = self.new_var("scan_tot")
            slot = f"{buffer}[{group_warp} + {source}]"
            self.emit(f"{value} = {_cute_warp_total(stream, slot)}")
            values.append(value)
        # A lane past the group's warps holds no total; it is never read
        # back, and no lane that holds one takes a value from it.
        valid: str | None = None
        if valid_buffer is not None:
            valid = self.new_var("scan_tot_valid")
            held = f"{valid_buffer}[{group_warp} + {source}] != cutlass.Int32(0)"
            self.emit(
                f"{valid} = ({held}) and ({lane} < {warps})"
                if warps < _CUTE_WARP_SIZE
                else f"{valid} = {held}"
            )
        distance = 1
        while distance < warps:
            peers: list[str] = []
            for stream, value in zip(streams, values, strict=True):
                peer = self.new_var("scan_tot_peer")
                self.emit(
                    f"{peer} = {self.shuffle('up', value, str(distance), stream.is_bool)}"
                )
                peers.append(peer)
            peer_valid: str | None = None
            if valid is not None:
                peer_valid = self.new_var("scan_tot_peer_valid")
                self.emit(
                    f"{peer_valid} = {self.shuffle('up', valid, str(distance), True)}"
                )
            values, valid = self.merge(
                streams,
                peers,
                values,
                f"{lane} >= {distance}",
                left_valid=peer_valid,
                right_valid=valid,
            )
            distance *= 2
        position = self.new_var("scan_tot_position")
        self.emit(
            f"{position} = cutlass.Int32({warps - 1}) - {warp_in_group}"
            if self.reverse
            else f"{position} = {warp_in_group}"
        )
        before = self.new_var("scan_tot_before")
        self.emit(
            f"{before} = ({position} - cutlass.Int32(1)) if {position} > 0 "
            f"else cutlass.Int32(0)"
        )
        prefix: list[str] = []
        total: list[str] = []
        for stream, value in zip(streams, values, strict=True):
            pre_var = self.new_var("scan_pre")
            self.emit(
                f"{pre_var} = {self.shuffle('idx', value, before, stream.is_bool)}"
            )
            prefix.append(pre_var)
            total_var = self.new_var("scan_total")
            self.emit(
                f"{total_var} = "
                f"{self.shuffle('idx', value, str(warps - 1), stream.is_bool)}"
            )
            total.append(total_var)
        prefix_valid = self.new_var("scan_pre_valid")
        total_valid = self.new_var("scan_total_valid")
        if valid is None:
            self.emit(f"{prefix_valid} = {position} > 0")
            self.emit(f"{total_valid} = cutlass.Boolean(True)")
        else:
            self.emit(
                f"{prefix_valid} = ({position} > 0) and "
                f"{self.shuffle('idx', valid, before, True)}"
            )
            self.emit(
                f"{total_valid} = {self.shuffle('idx', valid, str(warps - 1), True)}"
            )
        return prefix, prefix_valid, total, total_valid


def has_associative_scan(device_ir: DeviceIR) -> bool:
    """Whether the kernel scans (``torch.cumsum``, ``hl.associative_scan``).
    Structure only: whether a scan spans more than one warp, where
    ``cute_scan_warp_totals`` changes its code, is the config's to decide."""
    return any(
        info.graph.find_nodes(op="call_function", target=_associative_scan)
        for info in device_ir.graphs
    )


def _packet_scan_row(
    state: CodegenState, block_id: int
) -> tuple[str, PacketScanRow] | None:
    """The lane loop of a row that is scanned in packets, and its layout."""
    from ..reduction_strategy import PersistentReductionStrategy

    rows = state.device_function.cute_state.lanes.packet_scan_rows
    loops = state.codegen.active_device_loops.get(block_id)
    strategy = loops[-1].strategy if loops else None
    if not isinstance(strategy, PersistentReductionStrategy):
        return None
    lane_var = strategy._synthetic_cute_lane_var
    return (lane_var, rows[lane_var]) if lane_var in rows else None


def _cute_scan_axis_is_unit(size: object) -> bool:
    """Whether the scanned axis statically has exactly one element."""
    from ..compile_environment import CompileEnvironment

    if isinstance(size, int):
        return size == 1
    if isinstance(size, torch.SymInt):
        return CompileEnvironment.current().known_equal(size, 1)
    return False


def _cute_try_parallel_scan(
    state: CodegenState,
    helper_graph_info: HelperFunctionGraphInfo,
    input_nodes: list[object],
    dim: int,
    reverse: bool,
) -> list[ast.AST] | str:
    """Lower the scan on the already-loaded per-lane values when provable.

    Returns one output expression per stream, or the reason the serial
    fallback has to take the scan.  See the module docstring for the shapes
    handled.
    """
    from torch.fx.node import Node

    from .iota_utils import cute_padded_range_length

    if not input_nodes or not all(isinstance(node, Node) for node in input_nodes):
        return "an input is not a traced tile"
    if any(_cute_scan_input_is_sorted(node) for node in input_nodes):
        return "an input is torch.sort output"
    fake_values = [cast("Node", node).meta.get("val") for node in input_nodes]
    if not all(isinstance(value, torch.Tensor) for value in fake_values):
        return "an input is not a tensor"
    first = cast("torch.Tensor", fake_values[0])
    if dim < 0:
        dim += first.ndim
    if not 0 <= dim < first.ndim:
        return f"scan dim {dim} is out of range"
    ast_arg = state.ast_args[1]
    args = list(ast_arg) if isinstance(ast_arg, (tuple, list)) else [ast_arg]
    if len(args) != len(fake_values) or not all(
        isinstance(arg, ast.AST) for arg in args
    ):
        return "an input has no per-lane value"
    passthrough = [expr_from_string(ast.unparse(cast("ast.AST", arg))) for arg in args]
    if _cute_scan_axis_is_unit(first.shape[dim]):
        # An inclusive scan over one element is the identity for any combine;
        # a size-1 axis also has no tile block to resolve below.
        return passthrough
    block_id = _resolve_dim_block_id(state.codegen, first, dim)
    if block_id is None:
        return "the scan dim has no block"
    if (packets := _packet_scan_row(state, block_id)) is not None:
        value = cast("ast.AST", args[0])
        return [emit_packet_scan(state, *packets, helper_graph_info, value, first)]
    if reverse and (
        cute_padded_range_length(state.codegen, cast("Node", state.fx_node), block_id)
        is not None
    ):
        # The lanes past a padded ``hl.arange`` on the dim's lanes hold the
        # zeros its loads fill in, which a reverse scan would fold into every
        # element, and the shuffles carry no flag for them; the serial walk
        # ends at the range's length (``cute_serial_axis``).
        return "a reverse scan reads the padding lanes of an hl.arange"
    geometry = _cute_scan_geometry(state, block_id)
    if geometry is None:
        return (
            "the scan axis layout is not a lane loop or a strided thread "
            "split on thread axis 0"
        )
    if geometry.threads > _CUTE_WARP_SIZE and any(
        cast("torch.Tensor", value).dtype is torch.bool for value in fake_values
    ):
        return "a bool stream spans more than one warp"
    if geometry.extent == 1:
        return passthrough
    if reverse and geometry.vec_lane_var is not None:
        # The constexpr vector loop over the scan axis cannot run backwards:
        # the vector store protocol appends the ``V`` results in loop order.
        return "a reverse scan cannot run a vectorized lane loop backwards"
    if _cute_scan_lane_hosts_reduction(state):
        return (
            "a lane loop around it also hosts a reduction over a lane-looped "
            "block, whose two-pass split cannot carry the scan prefix (a "
            "config that puts the reduced block on threads avoids the lane loop)"
        )
    if not _cute_scan_prepare_lane_direction(geometry, reverse):
        return "the lane loop cannot be visited in scan order"
    turned = {
        loop
        for owner, lane_var, loop in cute_codegen_state(state.codegen).ascending_lanes
        if owner is geometry.owner and owner.scan_lane_directions.get(lane_var)
    }
    if turned:
        raise LanesTurned(turned)
    emitter = _CuteScanEmitter(state, geometry, helper_graph_info, reverse)
    streams = [
        emitter.stream(cast("ast.AST", arg), cast("torch.Tensor", value))
        for arg, value in zip(args, fake_values, strict=True)
    ]
    if geometry.threads == 1:
        outs = emitter.emit_lane_loop_scan(streams)
    else:
        outs = emitter.emit_thread_split_scan(streams)
    return [expr_from_string(out) for out in outs]
