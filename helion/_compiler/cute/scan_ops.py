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
If a store could replace an input before the last read, the serial walk
must finish before the store or use saved values. A scan across multiple
lane steps can retry with one thread walking that axis. A step that shares
its loop with a reduction is expanded after the split in every pass that
uses it (:func:`_defer_lane_scan`).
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
from itertools import starmap
import operator
import re
from typing import TYPE_CHECKING
from typing import cast

import torch

from ... import exc
from ...language import _decorators
from ...language.scan_ops import _associative_scan
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from .dtypes import CUTLASS_DTYPE_NAME
from .dtypes import CUTLASS_RESPELLED_DTYPES
from .dtypes import CUTLASS_UNSIGNED_DTYPE_NAMES
from .dtypes import cute_cast_text
from .dtypes import cute_unsigned_buffer_read
from .dtypes import cute_unsigned_read
from .packet_scans import emit_packet_scan
from .state import cute_env_state
from .view_ops import refuse_unlisted_forms

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Mapping

    from ..device_ir import DeviceIR
    from ..device_ir import HelperFunctionGraphInfo
    from ..inductor_lowering import CodegenState
    from ..tile_strategy import DeviceGridState
    from ..tile_strategy import DeviceLoopState
    from .indexing import CuteSortableLoad
    from .packet_scans import PacketScanRow


@_decorators.codegen(_associative_scan, "cute")
def _(state: CodegenState) -> ast.AST | list[ast.AST]:
    from torch.fx.node import Node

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

    def read(position: str, out_pos: str, variables: list[str]) -> list[str]:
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
) -> tuple[CuteSortableLoad, list[torch.dtype], torch.fx.Node] | None:
    """Walk back from a scan tuple-element node to its ``CuteSortableLoad``.

    The value stream is usually a direct ``load`` that already carries
    ``cute_sortable_load`` in its meta.  The index stream typically flows
    through dtype-cast / shape ops (``float().unsqueeze(1).expand_as(...)``);
    those are pass-throughs for a per-lane scalar in CuTe, so we follow them
    back to the underlying scalar load.

    Returns the load, the dtypes it is converted to in order, and the FX
    load node that identifies the read, or ``None`` if no load is found.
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
            return load, conversions[::-1], current
        converts = current.target is torch.ops.prims.convert_element_type.default
        if is_cute_shape_chain_target(current.target) or converts:
            if converts:
                conversions.append(cast("torch.dtype", current.args[1]))
            if current.args and isinstance(current.args[0], Node):
                current = current.args[0]
                continue
        break
    return None


def _scan_sources(
    state: CodegenState,
    block_id: int,
    inputs: list[object],
    *,
    parallel_declined: str | None = None,
) -> tuple[
    list[tuple[CuteSortableLoad, list[torch.dtype]]],
    list[torch.fx.Node],
    list[tuple[torch.fx.Node, torch.fx.Node]],
]:
    """The recovered streams and writes that can reach them.

    A serial walk requires a load for every stream. A retry that can
    run the register scan may also have computed inputs.
    """
    # scan_ops loads before helion.Config, which device_ir imports.
    from .scan_reloads import conflicting_stores

    loads: list[tuple[CuteSortableLoad, list[torch.dtype]]] = []
    sources: list[torch.fx.Node] = []
    for node in inputs:
        recovered = _cute_recover_scan_load(node)
        if recovered is None:
            if parallel_declined is None:
                continue
            raise exc.BackendUnsupported(
                "cute",
                "hl.associative_scan / hl.cumsum of a computed tile (not a "
                "load): the serial fallback re-reads loads only, and the "
                f"register scan does not apply because {parallel_declined}",
            )
        load, conversions, source = recovered
        loads.append((load, conversions))
        sources.append(source)
    return loads, sources, list(conflicting_stores(state, block_id, sources))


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
    from ..tile_strategy import PerThreadFlattenedTileStrategy
    from .cute_reshape import _get_dim_local_coord
    from .cute_reshape import _resolve_dim_block_id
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
    from .cute_reshape import _resolve_dim_block_id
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
    mask_terms = [f"({index}) >= 0", f"({index}) < cutlass.Int32({size_expr})"]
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
    helper_graph_info: HelperFunctionGraphInfo,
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

    from .lane_loops.barriers import is_barrier
    from .scan_reloads import ScanNeedsLanes
    from .scan_reloads import different_mapping
    from .scan_reloads import follows_load
    from .scan_reloads import single_step_site

    # Fake-tensor metadata lives on the per-stream input nodes (the scan node
    # itself produces a tuple and may carry no ``val``).
    vals = [cast("torch.fx.Node", n).meta["val"] for n in input_nodes]
    first_val = vals[0]
    ndim = first_val.ndim
    if dim < 0:
        dim += ndim

    env = CompileEnvironment.current()
    axis = cute_serial_axis(state, first_val, dim, "associative_scan")

    loads, sources, conflicts = _scan_sources(
        state, axis.block_id, input_nodes, parallel_declined=parallel_declined
    )
    snapshots = state.device_function.cute_state.lanes.scan_snapshots
    use_saved = False
    site = (
        single_step_site(state, axis.block_id, sources, conflicts)
        if conflicts
        else None
    )
    if conflicts and site is None:
        geometry = _cute_scan_geometry(state, axis.block_id)
        descending = bool(
            geometry is not None
            and geometry.lane_var is not None
            and geometry.owner.scan_lane_directions.get(geometry.lane_var)
        )
        for source, write in conflicts:
            if not follows_load(state, source, write) and (
                different_mapping(source, write) or descending != reverse
            ):
                raise ScanNeedsLanes(axis.block_id, source, write, one_step=True)
        if geometry is None or geometry.threads != 1 or geometry.lane_var is None:
            raise ScanNeedsLanes(axis.block_id, *conflicts[0], descending=descending)
        if any(starmap(different_mapping, conflicts)):
            _snapshot_scan_loads(state, geometry, descending, dim, conflicts)
        # Reversing the loop would reverse other accesses too. A store
        # can be safe in the original order and clobber a later load in
        # the other order.
        if (
            descending == reverse
            and geometry.vec_lane_var is None
            and not geometry.inner_lanes
            and _cute_scan_lane_hosts_reduction(state)
            and _cute_scan_prepare_lane_direction(geometry, reverse)
        ):
            if reverse and geometry.mask_expr is None:
                # A padded hl.arange ends before the last physical lane.
                geometry = dataclasses.replace(
                    geometry, mask_expr=axis.valid(axis.position)
                )
            return _defer_lane_scan(state, geometry, helper_graph_info, vals, reverse)

        # Opposite scans share one lane order. The one walking against
        # that order only needs the current element and elements *yet to
        # be visited*. Use the saved value for the current one: a store
        # may already have replaced it between the load and this scan.
        conflicts = [
            pair for pair in conflicts if (axis.block_id, pair[0]) not in snapshots
        ]
        if conflicts and not (
            descending != reverse
            and _cute_scan_prepare_lane_direction(geometry, descending)
        ):
            raise ScanNeedsLanes(axis.block_id, *conflicts[0])
        assert state.fx_node is not None
        use_saved = any(write < state.fx_node for _, write in conflicts)

    new_var = state.device_function.new_var

    def read(position: str, out_pos: str, variables: list[str]) -> list[str]:
        """Re-load each stream at the scanned position.

        The loaded element is converted to the scanned dtype as the kernel
        converts it on the way (``x[tile].to(torch.int8).to(torch.int32)``): the
        index stream is ``indices`` int64 but scanned as float32 after
        ``idxs.float()``.  Each load is guarded so an out-of-range position
        (partial final tile) reads 0 instead of faulting."""
        lines: list[str] = []
        for variable, (load, conversions), node in zip(
            variables, loads, sources, strict=True
        ):
            index_exprs, mask_terms = cute_reread_index(state, load, axis, position)
            # Each snapshot holds the original storage type. Two operands
            # can use the same load with different conversions.
            saved = snapshots.get((axis.block_id, node))
            element = cute_unsigned_read(
                saved.format(position=position)
                if saved is not None
                else f"{load.tensor_name}[{', '.join(index_exprs)}]",
                load.dtype,
            )
            mask_expr = " and ".join(f"({term})" for term in mask_terms)
            source = load.dtype
            text = f"({element} if {mask_expr} else {env.backend.dtype_str(source)}(0))"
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
        if not use_saved:
            return lines

        # The current operands have already gone through their casts.
        # Initialize the variables before the CuTe branch and run the
        # entire read, including intermediate casts, only for other lanes.
        args = state.ast_args[1]
        held = args if isinstance(args, (list, tuple)) else [args]
        current = []
        for variable, val, arg in zip(variables, vals, held, strict=True):
            assert isinstance(arg, ast.AST)
            dtype_str = env.backend.dtype_str(val.dtype)
            current.append(f"    {variable} = {dtype_str}({ast.unparse(arg)})")
        return [
            *current,
            f"    if {position} != {out_pos}:",
            *(f"    {line}" for line in lines),
        ]

    body = state.codegen.statements_stack[-1]
    start = len(body)
    result = _cute_serial_fold(
        state, helper_graph_info, axis, [val.dtype for val in vals], reverse, read
    )
    if site is not None:
        walk = body[start:]
        del body[start:]
        if any(starmap(different_mapping, conflicts)) and (
            site == len(body) or not is_barrier(body[site])
        ):
            walk.append(statement_from_string("cute.arch.sync_threads()"))
        body[site:site] = walk
    return result


def _cute_serial_fold(
    state: CodegenState,
    helper_graph_info: object,
    axis: CuteSerialAxis,
    dtypes: list[torch.dtype],
    reverse: bool,
    read: Callable[[str, str, list[str]], list[str]],
) -> list[ast.AST]:
    """A loop in which every thread folds the elements along ``axis`` up to its
    own, one accumulator for each scanned stream (of ``dtypes``).

    ``read`` gives the statements, indented for the loop, that assign the
    elements at the scanned position to the variables it is given. Its
    second argument is this lane's output position. Returns the accumulators."""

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
    value_lines = read(position, out_pos, value_vars)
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


_LANE_SCAN = "_helion_lane_scan"


def _snapshot_scan_loads(
    state: CodegenState,
    geometry: _CuteScanGeometry,
    reverse: bool,
    dim: int,
    conflicts: list[tuple[torch.fx.Node, torch.fx.Node]],
) -> None:
    """Read a row once at its load if a store can overwrite a future lane.

    A shifted slice of the same tensor or a view at another offset can
    overwrite the next element even in a register scan. Keep the values
    for every use of this load, including a scan in the other direction.
    """
    from .scan_reloads import ScanNeedsLanes
    from .scan_reloads import different_mapping
    from .scan_reloads import follows_load

    cg = state.codegen
    snapshots = state.device_function.cute_state.lanes.scan_snapshots
    for source, store in conflicts:
        key = (geometry.block_id, source)
        if not different_mapping(source, store) or key in snapshots:
            continue
        entries = cg.statements_owned_by_node(source)
        if not (
            geometry.threads == 1
            and geometry.lane_var is not None
            and all(
                follows_load(state, source, write)
                for load, write in conflicts
                if load is source
            )
            and len(entries) == 1
            and entries[0][0] is cg.statements_stack[-1]
            and isinstance(stmt := entries[0][1], ast.Assign)
            and stmt in entries[0][0]
            and _cute_scan_prepare_lane_direction(geometry, reverse)
        ):
            raise ScanNeedsLanes(geometry.block_id, source, store)
        body = entries[0][0]
        axis = cute_serial_axis(
            state, state.proxy_tensor_arg(1), dim, "associative_scan"
        )
        original = cast("CuteSortableLoad", source.meta["cute_sortable_load"])
        fill, stmt.value, snapshots[key] = _scan_snapshot(
            state, geometry, reverse, axis, original
        )
        body.insert(body.index(stmt), fill)


def _scan_snapshot(
    state: CodegenState,
    geometry: _CuteScanGeometry,
    reverse: bool,
    axis: CuteSerialAxis,
    load: CuteSortableLoad,
) -> tuple[ast.AST, ast.expr, str]:
    """A copy in the first lane, this lane's element, and access to any element."""
    fn = state.device_function
    index = fn.new_var("scan_copy")
    saved = fn.new_var("scan_saved")
    size = geometry.extent
    dtype = CompileEnvironment.current().backend.dtype_str(load.dtype)
    slots = size * geometry.carry_slots
    geometry.hoist(f"{saved} = cute.make_rmem_tensor(({slots},), {dtype})")
    base = f"({geometry.carry_index}) * {size} + " if geometry.inner_lanes else ""
    indices, terms = cute_reread_index(state, load, axis, index)
    mask = " and ".join(f"({term})" for term in terms)
    read = cute_unsigned_read(f"{load.tensor_name}[{', '.join(indices)}]", load.dtype)
    # Use the lane loop's own first-iteration test, which the placement
    # pass recognizes as an access made once per tile.
    assert geometry.lane_var is not None
    position = (
        geometry.lane_var if geometry.vec_lane_var is None else geometry.lane_position
    )
    first = size - 1 if reverse else 0
    fill = (
        f"if {position} == {first}:\n"
        f"    for {index} in range({size}):\n"
        f"        {saved}[{base}{index}] = {read} if {mask} else {dtype}(0)"
    )
    if _cute_scan_lane_hosts_reduction(state):
        # Like the scan step, fill the table in every pass that needs
        # the load. Both the load and a walk of it use the marker's result.
        table = fn.new_var("scan_table")
        fn.cute_state.lanes.lane_scans[table] = (fill, f"{table} = {saved}")
        fill = f"{table} = {_LANE_SCAN}({base}{position}, {ast.unparse(load.expr)})"
    else:
        table = saved
    element = f"{table}[{base}{{position}}]"
    current = expr_from_string(
        cute_unsigned_read(element.format(position=position), load.dtype)
    )
    assert isinstance(current, ast.expr)
    return statement_from_string(fill), current, element


def load_on_retried_scan_axis(
    state: CodegenState,
    emit: Callable[[CodegenState], object],
    retried: Mapping[int, bool | None],
) -> object:
    """A retry changes which thread sees a store first. Protect other
    loads of the same lanes too, e.g. the z in out[t] = cumsum(x[t]) + z[t]
    when all three are offset views of one allocation. In a single step
    order the access with a block barrier. Across steps keep the values
    at the original load or request the single step if that is not safe.
    """
    from .cute_reshape import _resolve_dim_block_id
    from .indexing import CUTE_SCALAR_LOAD_SITE_META
    from .indexing import CuteScalarLoadSite
    from .indexing import CuteSortableLoad
    from .lane_loops.barriers import is_barrier
    from .scan_reloads import ScanNeedsLanes
    from .scan_reloads import conflicting_stores
    from .scan_reloads import different_mapping
    from .scan_reloads import follows_load
    from .scan_reloads import one_step
    from .scan_reloads import uniform_walk

    source = state.fx_node
    assert source is not None
    if not source.users:
        # A slice used only for its shape still owns its barrier and
        # eviction slot. The ordinary emitter handles both and returns
        # no value for the scan retry to save or synchronize.
        return emit(state)
    tile = source.meta["val"]
    if not isinstance(tile, torch.Tensor):
        return emit(state)
    # A copy along one axis fixes the other coordinates. It cannot
    # protect a column a later iteration of another axis will read. A
    # barrier along one axis cannot order iterations of the other either.
    # Check the complete set before emitting any part of the load.
    active = [b for b in retried if state.codegen.active_device_loops.get(b)]
    conflicts = list(
        dict.fromkeys(
            pair
            for block in active
            for pair in conflicting_stores(state, block, [source])
        )
    )
    if not any(starmap(different_mapping, conflicts)):
        return emit(state)
    walks = [block for block in active if not one_step(state, block)]
    if not walks:
        if not uniform_walk(state):
            raise ScanNeedsLanes(active[0], *conflicts[0], one_step=True)
        # A store in another graph may be on either side of this load.
        # Even a later write in this graph can precede the next iteration.
        body = state.codegen.statements_stack[-1]
        if not body or not is_barrier(body[-1]):
            state.add_statement("cute.arch.sync_threads()")
        value = emit(state)
        if not isinstance(value, ast.expr):
            raise ScanNeedsLanes(active[0], *conflicts[0], one_step=True)
        # Materialize the value here. A barrier ahead of the expression
        # that reads the pointer would not order the read before a store.
        held = state.device_function.new_var("scan_input")
        state.add_statement(statement_from_string(f"{held} = {{value}}", value=value))
        state.add_statement("cute.arch.sync_threads()")
        return expr_from_string(held)

    block = walks[0]
    if len(active) != 1:
        # Each attempt removes a lane loop or the retry policy refuses
        # the layout if the threads cannot cover the entire tile.
        raise ScanNeedsLanes(block, *conflicts[0], one_step=True)

    descending = retried[block]
    dim = next(
        (
            d
            for d in range(tile.ndim)
            if _resolve_dim_block_id(state.codegen, tile, d) == block
        ),
        None,
    )
    geometry = _cute_scan_geometry(state, block)
    tensor = state.proxy_arg(0)
    if not (
        descending is not None
        and dim is not None
        and geometry is not None
        and geometry.threads == 1
        and geometry.lane_var is not None
        and isinstance(tensor, torch.Tensor)
        and tensor.dtype is not torch.bool
        and state.proxy_arg(2) is None
        and all(follows_load(state, source, write) for _, write in conflicts)
    ):
        # A varying extra_mask must run on its own element. A store
        # ahead of the load has to finish across the entire axis.
        raise ScanNeedsLanes(block, *conflicts[0], one_step=True)
    direction = geometry.owner.scan_lane_directions.get(geometry.lane_var, descending)
    if not _cute_scan_prepare_lane_direction(geometry, direction):
        raise ScanNeedsLanes(block, *conflicts[0], one_step=True)
    previous = source.meta.get(CUTE_SCALAR_LOAD_SITE_META)
    value = emit(state)
    site = source.meta.get(CUTE_SCALAR_LOAD_SITE_META)
    if (
        site is previous
        or not isinstance(site, CuteScalarLoadSite)
        or not isinstance(value, ast.expr)
    ):
        raise ScanNeedsLanes(block, *conflicts[0], one_step=True)
    original = CuteSortableLoad(
        value,
        tensor,
        tile,
        None,
        site.tensor_name,
        site.index_exprs,
        site.mask_expr,
        tensor.dtype,
    )
    try:
        axis = cute_serial_axis(state, tile, dim, "associative_scan")
        fill, current, saved = _scan_snapshot(
            state, geometry, direction, axis, original
        )
    except exc.BackendUnsupported as error:
        # A recorded scalar address need not follow the axis: it can
        # contain a literal zero for a singleton or an indirect index.
        # The single-step layout can still issue the original load.
        raise ScanNeedsLanes(block, *conflicts[0], one_step=True) from error
    state.device_function.cute_state.lanes.scan_snapshots[block, source] = saved
    state.codegen.add_statement(fill)
    return current


def _defer_lane_scan(
    state: CodegenState,
    geometry: _CuteScanGeometry,
    helper_graph_info: HelperFunctionGraphInfo,
    vals: list[torch.Tensor],
    reverse: bool,
) -> list[ast.AST]:
    """Keep the scan step together when a reduction splits the lane loop.

    Each pass that uses the scan walks the entire row, so it can compute
    the prefix anew, seeding it on the first lane. The split takes the
    backward slice of the reduction inputs and of the stores separately.
    Leave it one assignment depending on all streams and the lane. A
    separate carry update would be outside both slices.
    """
    emitter = _CuteScanEmitter(state, geometry, helper_graph_info, reverse)
    arg = state.ast_args[1]
    args = arg if isinstance(arg, (list, tuple)) else [arg]
    streams = [
        emitter.stream(cast("ast.AST", value), val)
        for value, val in zip(args, vals, strict=True)
    ]
    with emitter.capture() as steps:
        outs = emitter.emit_lane_loop_scan(streams)
    assert geometry.lane_var is not None
    inputs = [geometry.lane_var, *(stream.value for stream in streams)]
    if geometry.mask_expr is not None and reverse:
        inputs.append(geometry.mask_expr)
    state.device_function.cute_state.lanes.lane_scans[outs[0]] = tuple(steps)
    emitter.emit(f"{', '.join(outs)} = {_LANE_SCAN}({', '.join(inputs)})")
    return [expr_from_string(out) for out in outs]


def expand_lane_scans(
    body: list[ast.AST], scans: Mapping[str, tuple[str, ...]]
) -> None:
    """Give each copy of a scan its carry update after the lane split."""

    class Expand(ast.NodeTransformer):
        def visit_Assign(self, node: ast.Assign) -> ast.AST | list[ast.AST]:
            if (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == _LANE_SCAN
            ):
                target = node.targets[0]
                if isinstance(target, ast.Tuple):
                    target = target.elts[0]
                assert isinstance(target, ast.Name)
                return [statement_from_string(step) for step in scans[target.id]]
            return node

    Expand().visit(ast.Module(body=cast("list[ast.stmt]", body), type_ignores=[]))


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
    select_if: str | None = None,
) -> tuple[list[str], str, str]:
    """A rank sort selecting the element of rank ``out_pos`` along ``axis``.

    Every candidate position is ranked against every probe position of the
    re-read load (``cute_reread_index``); returns the statements (two
    initializations, then the candidate loop), the selected value and the
    selected position (0 where ``select_if`` is false).

    The order is the one ``selection.ordered_selection`` states: a NaN is
    above every number (last ascending, first descending), the two zeros
    are equal, and equal elements, two NaNs among them, keep their
    positions' order. A NaN compares false with everything, so a float rank
    takes two terms of its own: without them a NaN ranked first next to the
    true first element and the last ranks went to no element.
    """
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

    def reread(position: str) -> str:
        index_exprs, mask_terms = cute_reread_index(state, load, axis, position)
        expr = cute_unsigned_read(
            f"{load.tensor_name}[{', '.join(index_exprs)}]", load.dtype
        )
        mask_expr = " and ".join(f"({term})" for term in mask_terms)
        return f"({expr} if {mask_expr} else {dtype_str}(0))"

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
        + ("" if select_if is None else f" and {select_if}"),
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

    def hoist(self, text: str) -> None:
        """Place thread-private or shared storage before the lane loops."""
        from ..tile_strategy import DeviceGridState

        if isinstance(self.owner, DeviceGridState):
            assert self.owner.hoist_parent_statements is not None
            self.owner.hoist_parent_statements.append(statement_from_string(text))
        else:
            self.owner.outer_prefix.append(statement_from_string(text))

    @property
    def lane_position(self) -> str:
        """An element's position when one thread walks the axis."""
        assert self.lane_var is not None and self.threads == 1
        position = f"cutlass.Int32({self.lane_var})"
        if self.vec_lane_var is not None:
            position = (
                f"{position} * {self.vec_width} + cutlass.Int32({self.vec_lane_var})"
            )
        return position

    @property
    def carry_slots(self) -> int:
        slots = 1
        for lane in self.inner_lanes:
            slots *= lane.extent
        return slots

    @property
    def carry_index(self) -> str:
        """Flatten the nested lane coordinates, one slot per independent scan."""
        terms: list[str] = []
        stride = 1
        for lane in reversed(self.inner_lanes):
            terms.append(
                f"({lane.index_expr}) * {stride}"
                if stride > 1
                else f"({lane.index_expr})"
            )
            stride *= lane.extent
        return " + ".join(reversed(terms))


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


def _cute_scan_geometry(state: CodegenState, block_id: int) -> _CuteScanGeometry | None:
    """Resolve the thread / lane distribution of the scan axis, or ``None``.

    ``None`` means the shape is outside what the parallel lowering proves
    correct and the caller keeps the serial fallback.
    """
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
    thread_axis = loop_state.block_thread_axes.get(block_id)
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
        resolved = _cute_scan_inner_lanes(owner, strategy, block_id, axis.lane_var)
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


def _cute_scan_lane_hosts_reduction(state: CodegenState) -> bool:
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
    fallback. Where the fallback needs a carry to protect an input from
    a write, it defers the step until after this split.
    """
    from ...language.matmul_ops import MATMUL_FACT_ID_META
    from ..inductor_lowering import ReductionLowering
    from ..tile_strategy import DeviceGridState
    from ..tile_strategy import DeviceLoopState

    cg = state.codegen
    lane_blocks: set[int] = set()
    grid = cg.current_grid_state
    if isinstance(grid, DeviceGridState):
        lane_blocks |= grid.lane_loop_blocks
    for loops in cg.active_device_loops.values():
        for loop_state in loops:
            if isinstance(loop_state, DeviceLoopState):
                lane_blocks |= loop_state.lane_loop_blocks
    if not lane_blocks:
        return False
    env = CompileEnvironment.current()
    lane_canonical = {env.canonical_block_id(block_id) for block_id in lane_blocks}

    def reduces_lane_block(block_id: int | None) -> bool:
        return (
            block_id is not None and env.canonical_block_id(block_id) in lane_canonical
        )

    fx_node = state.fx_node
    assert fx_node is not None
    for node in fx_node.graph.nodes:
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
    from ..ast_read_writes import HELION_LANE_LOOP_VAR_ATTR
    from ..tile_strategy import DeviceGridState
    from .lane_loops.markers import _lane_loop_reversible
    from .lane_loops.markers import _reverse_lane_loop_iter

    lane_var = geometry.lane_var
    if lane_var is None or geometry.lane_steps * geometry.vec_width <= 1:
        return True
    directions = geometry.owner.scan_lane_directions
    previous = directions.get(lane_var)
    if previous is not None:
        return previous == reverse
    if reverse:
        owner = geometry.owner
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
    directions[lane_var] = reverse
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
        if self._blocks:
            self._blocks[-1].append(text)
        else:
            self.state.codegen.add_statement(statement_from_string(text))

    def hoist(self, text: str) -> None:
        self.geometry.hoist(text)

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
        slot = self.new_var("scan_slot")
        self.emit(f"{slot} = {self.geometry.carry_index}")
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
        self.emit(f"{position} = {geometry.lane_position}")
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

    from .cute_reshape import _resolve_dim_block_id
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
    retried = cute_env_state(CompileEnvironment.current()).retried_scan_blocks
    conflicts: list[tuple[torch.fx.Node, torch.fx.Node]] = []
    if block_id in retried:
        from .scan_reloads import different_mapping

        _, _, conflicts = _scan_sources(state, block_id, input_nodes)
        if geometry.threads > 1 and any(starmap(different_mapping, conflicts)):
            return "the stores and loads through two views need a barrier"
        # Keep the old order of all the other accesses. A reverse scan
        # previously using an ascending serial walk must not reverse the
        # loop on a retry and expose another input to an earlier store.
        direction = retried[block_id]
        if (
            conflicts
            and geometry.lane_var
            and (
                direction is None
                or not _cute_scan_prepare_lane_direction(geometry, direction)
            )
        ):
            return "the lane loop cannot keep its original order"
    if not _cute_scan_prepare_lane_direction(geometry, reverse):
        return "the lane loop cannot be visited in scan order"
    if conflicts:
        _snapshot_scan_loads(state, geometry, reverse, dim, conflicts)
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
