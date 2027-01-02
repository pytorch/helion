"""CuTe-backend codegen for the atomic ops defined in ``helion.language.atomic_ops``.

Backend-specific codegen bodies live here (not in the backend-neutral language
module).  Importing this module runs the ``@_decorators.codegen(op, "cute")``
registrations; ``atomic_ops`` imports it at the bottom so registration keeps the
same eager timing as before.
"""

from __future__ import annotations

import ast
from itertools import starmap
import math
from typing import TYPE_CHECKING

import torch
from torch.utils import _pytree as pytree

from ... import exc
from ...language import _decorators
from ...language import _tracing_ops
from ...language.atomic_ops import ATOMIC_OPS
from ...language.atomic_ops import _to_ast_values
from ...language.atomic_ops import atomic_add
from ...language.atomic_ops import atomic_and
from ...language.atomic_ops import atomic_cas
from ...language.atomic_ops import atomic_max
from ...language.atomic_ops import atomic_min
from ...language.atomic_ops import atomic_or
from ...language.atomic_ops import atomic_sem
from ...language.atomic_ops import atomic_xchg
from ...language.atomic_ops import atomic_xor
from ..ast_extension import _STATEMENT_LIST_FIELDS
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..ast_read_writes import HELION_ATOMIC_ADD_VALUE_LANES_ATTR
from ..ast_read_writes import HELION_ATOMIC_THREAD_AXES_ATTR
from ..ast_read_writes import HELION_ATOMIC_UNIFORM_LANES_ATTR
from ..ast_read_writes import HELION_FENCE_BARRIER_ATTR
from ..ast_read_writes import ReadWrites
from ..ast_read_writes import target_names
from ..compile_environment import _symint_expr
from ..dtype_utils import WIDE_INTEGERS
from ..host_function import HostFunction
from ..variable_origin import BlockSizeOrigin
from ..variable_origin import GridOrigin
from ..variable_origin import NameOrigin
from ._ast_pass_utils import HELION_ATOMIC_INDEXED_AXES_ATTR
from ._ast_pass_utils import own_nodes
from .atomic_pointer import cute_coord_pointer_expr
from .atomic_privatization import privatizes
from .cute_reshape import cute_lane_loops_active
from .cute_reshape import describe_rebound_block_dims
from .cute_reshape import subscript_rebound_block_dims
from .dtypes import cute_cast_text
from .dtypes import cute_unsigned_buffer_read
from .dtypes import cute_unsigned_read
from .iota_utils import ATOMIC_RANGE_COPIES
from .iota_utils import range_is_exact_in
from .thread_budget import MAX_THREADS_PER_BLOCK
from .thread_budget import refuse_row_of_ranks
from .tile_packing import packed_pid
from .warp_atomic import warp_atomic_candidate

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence

    import sympy

    from ..compile_environment import CompileEnvironment
    from ..device_function import DeviceFunction
    from ..device_ir import GraphInfo
    from ..host_function import SymbolOrigin
    from ..inductor_lowering import CodegenState
    from ..tile_strategy import DeviceLoopOrGridState

# Lane counts of the ``red.global.add.v{N}.f32`` forms (8 and 16 bytes).
_CUTE_VECTOR_ATOMIC_WIDTHS = (2, 4)
# A half packet of 2 / 4 / 8 lanes is one ``red.global.add.noftz{,.v2,.v4}.f16x2``
# (``bf16x2``); the scalar half atomic is a compare-and-swap loop on sm_100.
_CUTE_VECTOR_HALF_ATOMIC_WIDTHS = (2, 4, 8)
_CUTE_VECTOR_ATOMIC_HELPERS = {
    torch.float32: "_cute_red_add_f32_vec",
    torch.float16: "_cute_red_add_f16_vec",
    torch.bfloat16: "_cute_red_add_bf16_vec",
}
# ``red.global.add.v{2,4}.f32`` is an sm_90+ PTX form.
_CUTE_VECTOR_ATOMIC_MIN_CAPABILITY = (9, 0)


def _resolve_cute_atomic_kwargs(cute_func: str, requested: list[str]) -> list[str]:
    """Map our intended ``cute.arch.<cute_func>`` kwarg names onto whatever
    the live signature actually exposes.

    Helion's emitted code refers to ``cute.arch.atomic_*`` parameters by
    name (``val``, ``cmp``). Some nvidia-cutlass-dsl wheels have shipped
    with these renamed (e.g. ``val`` -> ``value``); the old emission
    style then trips a ``TypeError`` deep inside CUTLASS at run time.
    Probe the signature at codegen time and rewrite the kwarg names to
    match what the live wrapper accepts. Falls back to the requested
    name when none of the rename candidates appears, so healthy installs
    are unaffected.
    """
    import inspect

    try:
        import cutlass.cute as cute  # type: ignore[import-not-found]
    except ImportError:
        return list(requested)
    func = getattr(getattr(cute, "arch", None), cute_func, None)
    if func is None:
        return list(requested)
    try:
        params = set(inspect.signature(func).parameters)
    except (TypeError, ValueError):
        return list(requested)
    rename_candidates: dict[str, tuple[str, ...]] = {
        "val": ("val", "value", "rhs", "src", "a"),
        "cmp": ("cmp", "compare", "expected", "exp"),
    }
    resolved: list[str] = []
    for name in requested:
        candidates = rename_candidates.get(name, (name,))
        chosen = next((c for c in candidates if c in params), name)
        resolved.append(chosen)
    return resolved


_CUTE_BLOCK_BARRIER = "cute.arch.sync_threads()"

_CUTE_FLOAT_ATOMIC_HELPERS: dict[str, str] = {
    "atomic_max": "_cute_atomic_max_float32",
    "atomic_min": "_cute_atomic_min_float32",
}
# The warp-aggregated relaxed Int32 fetch-add (``warp_atomic_runtime``).
_CUTE_WARP_FETCH_ADD_HELPER = "_cute_atomic_warp_fetch_add_int32"


_CUTE_BITWISE_ATOMICS = frozenset({"atomic_and", "atomic_or", "atomic_xor"})


def cute_atomic_refusal(cute_func: str, dtype: torch.dtype) -> str | None:
    """Why the backend has no ``cute.arch.<cute_func>`` atomic for elements
    of ``dtype``, or None when it has one.

    NVVM's atomics take 32- and 64-bit integers, for which every operation
    exists; of a 16-bit integer the compare-and-swap alone; and of a 16-,
    32- or 64-bit float the add and the compare-and-swap, the exchange at 32
    and 64 bits, and no bitwise operation.  Nothing narrower has one: bool,
    the 8-bit integers, fp8 and packed fp4.  PTX has no float ``atom.max`` /
    ``atom.min`` either; the backend emulates them with integer atomics, for
    float32 alone (``_cute_atomic_callee``).

    The CuTe DSL checks none of this.  Handed another combination it ends
    in its ``INTERNAL: The compiler could not build valid IR``, and the
    exchange of a 16-bit float aborts the process inside libNVVM (measured
    for every operation and dtype with DSL 4.7.0 for sm_100a).
    """
    bits = dtype.itemsize * 8
    narrow = "atomics take elements of at least 16 bits"
    if dtype.is_floating_point:
        if bits < 16:
            return narrow
        if cute_func in _CUTE_BITWISE_ATOMICS:
            return "a bitwise atomic takes integers"
        if cute_func in _CUTE_FLOAT_ATOMIC_HELPERS and dtype is not torch.float32:
            return "a float maximum or minimum is emulated for float32 alone"
        if cute_func == "atomic_exch" and bits == 16:
            return "an atomic exchange takes elements of 32 or 64 bits"
        return None
    if dtype is torch.bool or bits < 16:
        return narrow
    if bits == 16 and cute_func != "atomic_cas":
        return "of a 16-bit integer only the compare-and-swap is atomic"
    return None


def _cute_atomic_callee(cute_func: str, target_dtype_torch: torch.dtype) -> str:
    """Pick the callee for a CuTe atomic op.

    NVVM/PTX has no native ``atom.max``/``atom.min`` for floating point, so
    float32 ``atomic_max``/``atomic_min`` are routed through runtime helpers
    that emulate them with integer atomics (registered in
    ``CuteBackend.library_imports``). All other ops, and integer max/min, use
    the native ``cute.arch.<func>`` directly; the finished kernel gets a helper
    for those of 16-bit elements (``half_atomics.py``).  A combination of operation
    and dtype that has no atomic is refused here (``cute_atomic_refusal``).
    """
    refusal = cute_atomic_refusal(cute_func, target_dtype_torch)
    if refusal is not None:
        raise exc.BackendUnsupported(
            "cute",
            f"hl.{_CUTE_ATOMIC_NAMES[cute_func]} on a {target_dtype_torch} "
            f"tensor: {refusal}",
        )
    if target_dtype_torch.is_floating_point:
        return _CUTE_FLOAT_ATOMIC_HELPERS.get(cute_func, f"cute.arch.{cute_func}")
    return f"cute.arch.{cute_func}"


def _codegen_common_cute(
    cute_func: str,
    state: CodegenState,
    *,
    value_exprs: list[ast.AST],
    keyword_names: list[str],
) -> ast.AST:
    from .memory_ops import _try_codegen_tcgen05_row_scatter
    from .memory_ops import reject_reads_of_collective_placeholders

    if cute_func == "atomic_add":
        if (scattered := _try_codegen_tcgen05_row_scatter(state)) is not None:
            return scattered

    # A thread's release / acquire orders only that thread's accesses, while
    # Helion's memory orders act for the whole program, as the Triton backend
    # implements them: a bar.sync before every release (``tl.debug_barrier``
    # in ``_sync_before_release``) and after every acquire whose result is not
    # broadcast behind one already (``_sync_after_acquire``), per-element
    # atomics included.  So a CTA barrier puts every thread's earlier
    # accesses before the release, whether each thread issues the RMW for its
    # own elements or one leader thread issues it for the elements a tile axis
    # shares, and every thread's later accesses after the acquire.  Every
    # thread reaches it: the atomics' guards wrap single accesses, never the
    # statement structure, and lane loops run the same trip counts on every
    # thread (the lane-loop placement moves the barrier with the atomic,
    # ``HELION_FENCE_BARRIER_ATTR``).  A branch or a loop may not: its condition
    # or its length (``loop_lengths.py``) can differ between SIMT threads.
    # Warp-specialized tcgen05 bodies, whose roles no CTA barrier may separate,
    # refuse such atomics (``reject_atomics_beside_warp_roles``).
    if cute_func == "atomic_add":
        from .tcgen05.store_epilogue import codegen_grouped_scatter_add

        emitted = codegen_grouped_scatter_add(state)
        if emitted is not None:
            return emitted

    sem = atomic_sem(state.proxy_args)
    reject_reads_of_collective_placeholders(state, "an atomic")
    statements = state.codegen.statements_stack[-1]
    start = len(statements)
    result = _codegen_cute_atomic_rmw(
        cute_func, state, value_exprs=value_exprs, keyword_names=keyword_names
    )
    if sem == "relaxed":
        return result
    if state.codegen.divergent_control_flow_depth > 0:
        raise exc.BackendUnsupported(
            "cute",
            f"a {sem} {cute_func} inside a branch or loop that some threads may skip: the "
            "block-wide barrier ordering the other threads' accesses around "
            "it cannot be placed where a thread may skip it",
        )
    if sem in ("release", "acq_rel"):
        # Recorded like any statement of the atomic's, then moved before it.
        barrier = _cute_fence_barrier("release")
        state.add_statement(barrier)
        statements.insert(start, statements.pop())
    if sem in ("acquire", "acq_rel"):
        if not (isinstance(result, ast.Constant) and result.value is None):
            if state.fx_node is not None and not state.fx_node.users:
                # Nothing reads the previous value: the atomic is a statement
                # of its own, which the later-axis guard wraps like any unused
                # atomic (``guard_atomics_on_later_thread_axes``).
                assert isinstance(result, ast.expr)
                state.add_statement(ast.fix_missing_locations(ast.Expr(value=result)))
                result = ast.Constant(value=None)
            else:
                result = state.codegen.lift(result, prefix="atomic_old")
        # A broadcast of the leader's result already ends in a barrier.
        if ast.unparse(statements[-1]) != _CUTE_BLOCK_BARRIER:
            state.add_statement(_cute_fence_barrier("acquire"))
    return result


def reject_atomics_beside_warp_roles(
    *,
    ctas_per_tile: str | None,
    excluded_nodes: frozenset[torch.fx.Node] = frozenset(),
    owned_atomics: Collection[torch.fx.Node] = (),
    graphs: Sequence[GraphInfo] | None = None,
) -> None:
    """Refuse the kernel's atomics a warp-specialized tcgen05 matmul would misplace.

    Its warp roles (TMA producer, MMA issuer, epilogue) each walk the tiles in
    their own loop, and the body's other statements stay outside those loops,
    run once per CTA.  A release / acquire atomic there needs a block-wide
    barrier (``_codegen_common_cute``), which would separate roles that wait
    on each other through their pipelines: a deadlock.  A relaxed atomic adds
    once per CTA, which is once per tile only when every tile has exactly one
    CTA; ``ctas_per_tile`` says why it has not (CTAs walking several tiles, or
    a two-CTA pair sharing one), None when it has. Relaxed ``hl.atomic_add``
    row-scatter sinks (``tcgen05.row_scatter``) and ``excluded_nodes``
    (relaxed row-reduction sinks from ``tcgen05.row_reduction``) run inside
    the epilogue warp role and are exempt.
    """
    from ..host_function import HostFunction
    from .tcgen05.row_scatter import tcgen05_row_scatter_owned_atomics

    owned_set = set(owned_atomics)
    target_graphs = (
        HostFunction.current().device_ir.graphs if graphs is None else graphs
    )
    owned_scatter_atomics = tcgen05_row_scatter_owned_atomics(target_graphs)
    for graph in target_graphs:
        for node in graph.graph.nodes:
            if (
                node.op != "call_function"
                or node.target not in ATOMIC_OPS
                or node in owned_scatter_atomics
                or node in excluded_nodes
                or node in owned_set
            ):
                continue
            name = node.target.__name__
            sem = atomic_sem(node.args)
            if sem != "relaxed":
                raise exc.BackendUnsupported(
                    "cute",
                    f"a {sem} hl.{name} in a warp-specialized tcgen05 matmul: the "
                    "block-wide barrier ordering it would separate the warp roles",
                )
            if ctas_per_tile is not None:
                raise exc.BackendUnsupported(
                    "cute",
                    f"hl.{name} in a tcgen05 matmul whose {ctas_per_tile}: it "
                    "would run once per CTA, not once per tile",
                )


def _cute_fence_barrier(role: str) -> ast.stmt:
    """A release (before the atomic) or acquire (after it) block barrier."""
    barrier = statement_from_string(_CUTE_BLOCK_BARRIER)
    setattr(barrier, HELION_FENCE_BARRIER_ATTR, role)
    return barrier


def _codegen_cute_atomic_rmw(
    cute_func: str,
    state: CodegenState,
    *,
    value_exprs: list[ast.AST],
    keyword_names: list[str],
) -> ast.AST:
    from ..compile_environment import CompileEnvironment
    from .emitters.memory_access import resolve_tensor_index_args
    from .handler_ops import bf16_integer_operand
    from .handler_ops import scalar_value_dtype
    from .handler_ops import unsigned_word_numeric_expr

    state = resolve_tensor_index_args(state)
    target = state.proxy_arg(0)
    index = state.proxy_arg(1)
    sem = expr_from_string(repr(atomic_sem(state.proxy_args)))

    assert isinstance(target, torch.Tensor)
    assert isinstance(index, list)

    host_function = HostFunction.current()
    if target not in host_function.tensor_to_origin:
        raise exc.AtomicOnDeviceTensor(cute_func)
    # The established slice / axis diagnostics first ("atomic slice and
    # update value use distinct tile axes"), then the operands between the
    # index and the memory order: ``val`` (and ``expected`` for atomic_cas).
    # A tile whose dim the subscript binds to another block id
    # (``hl.atomic_add(out, [tile_m, tile_n], x[...].T)``, or a lower-rank
    # value right-aligned to the index as ``tl.atomic_*`` receives it) would
    # need another thread's element; the per-thread RMW has no exchange.
    indexed_block_ids = _cute_atomic_indexed_blocks(state, index)
    for block_id in indexed_block_ids or ():
        if loops := state.codegen.active_device_loops.get(block_id):
            refuse_row_of_ranks(state.codegen, loops[-1].strategy, cute_func)
    for position in range(2, len(state.ast_args) - 2):
        operand = state.proxy_arg(position)
        if not isinstance(operand, torch.Tensor) or operand.ndim == 0:
            continue
        rebound = subscript_rebound_block_dims(
            state, target, index, operand, value_index=position, what=cute_func
        )
        if rebound:
            raise exc.BackendUnsupported(
                "cute",
                f"{cute_func} of {list(operand.shape)} re-binds "
                f"{describe_rebound_block_dims(rebound)}; the value must be "
                "held by the thread that owns the destination lane",
            )

    backend = CompileEnvironment.current().backend
    target_dtype = backend.dtype_str(target.dtype)
    callee = _cute_atomic_callee(cute_func, target.dtype)
    if (
        state.config.get("cute_warp_aggregated_atomics", False)
        and warp_atomic_candidate(state.fx_node)
        # A privatized target's adds go to a shared-memory copy, which the
        # rewrite redirects only scalar atomics to (``atomic_privatization``).
        and not privatizes(state.device_function, target)
    ):
        callee = _CUTE_WARP_FETCH_ADD_HELPER

    def cast_operand(position: int, value: ast.AST) -> ast.AST:
        # Each operand converted to the target's dtype by what it converts
        # (``dtypes.cute_cast_text``): a signed integer that is narrower than
        # an unsigned target through the signed type of the target's width,
        # where the DSL would zero-extend it, and a ``float8_e4m3fn`` value,
        # which can be the byte of a loaded element here, through its fp32
        # value.
        operand = state.proxy_arg(position)
        if target.dtype is torch.bfloat16 and (
            isinstance(operand, (int, torch.SymInt))
            or isinstance(operand, torch.Tensor)
            and operand.dtype in WIDE_INTEGERS
        ):
            return bf16_integer_operand(value, operand, state.device_function)
        dtype = scalar_value_dtype(operand)
        return expr_from_string(
            cute_cast_text("{value}", target_dtype, dtype, byte=True),
            value=unsigned_word_numeric_expr(value, dtype, state.device_function),
        )

    cast_value_exprs = list(starmap(cast_operand, enumerate(value_exprs, start=2)))
    extra_predicates: list[str] = []
    relaxed = atomic_sem(state.proxy_args) == "relaxed"
    # The single-tensor-index forms below index their values per element and
    # keep their own guards; the elision applies to the relaxed pointer form
    # only (a release / acquire RMW is a fence-carrying write in the cell's
    # modification order and is never skipped).
    elision = (
        _cute_where_zero_elision(state, target)
        if cute_func == "atomic_add" and relaxed and len(index) > 1
        else None
    )
    if elision is not None:
        # ``atomic_add(t, i, where(c, x, 0))``: add ``x`` under ``c`` and skip
        # the exact zeros (see ``_cute_where_zero_elision`` for the proof).
        predicate, kept = elision
        extra_predicates.append(predicate)
        cast_value_exprs = [cast_operand(2, kept)]
    tensor_index_stmt = _codegen_tensor_index_common_cute(
        cute_func,
        state,
        target,
        index,
        sem,
        cast_value_exprs,
        keyword_names,
        callee,
        extra_predicates=extra_predicates,
    )
    if tensor_index_stmt is not None:
        return tensor_index_stmt
    from .emitters.memory_access import _cute_access_regions
    from .emitters.memory_access import _cute_index_exprs
    from .emitters.memory_access import _cute_tag_access_regions

    ast_index = state.ast_args[1]
    assert isinstance(ast_index, (list, tuple))
    index_exprs = _cute_index_exprs(
        state, index, ast_index, tensor=target, for_store=True
    )
    tensor_name = state.device_function.tensor_arg(target).name
    pointer = cute_coord_pointer_expr(tensor_name, index_exprs)
    resolved_kwargs = _resolve_cute_atomic_kwargs(cute_func, keyword_names)
    values_section = ", ".join(
        f"{actual}={{{intent}}}"
        for intent, actual in zip(keyword_names, resolved_kwargs, strict=True)
    )
    placeholders = dict(zip(keyword_names, cast_value_exprs, strict=True))
    atomic_expr = expr_from_string(
        f"{callee}({{ptr}}, {values_section}, sem={{sem}})",
        ptr=expr_from_string(pointer),
        sem=sem,
        **placeholders,
    )
    # The elements the atomic touches, for the barrier analysis
    # (``lane_loops/placement.py``), like a store's.
    _cute_tag_access_regions(
        atomic_expr, tensor_name, _cute_access_regions(state, index, target)
    )
    if (
        cute_func == "atomic_add"
        and relaxed
        and _cute_vector_atomic_site(
            state,
            target,
            index,
            index_exprs,
            cast_value_exprs[0],
            atomic_expr,
            _cute_atomic_predicates(
                state,
                index,
                extra_predicates,
                atomic_expr,
                indexed_block_ids=indexed_block_ids,
            )[0],
        )
    ):
        return ast.Constant(value=None)
    return _guard_cute_atomic_expr(
        state,
        index,
        target_dtype,
        atomic_expr,
        extra_predicates=extra_predicates,
        indexed_block_ids=indexed_block_ids,
    )


def _cute_atomic_predicates(
    state: CodegenState,
    index: list[object],
    extra_predicates: list[str] | None,
    atomic_expr: ast.AST,
    *,
    indexed_block_ids: set[int] | None,
) -> tuple[list[str], set[int]]:
    """The guards of an atomic at this site (bounds masks of the covered
    axes, leader threads of the uncovered ones, and any caller-supplied
    predicate) and the leader axes; records the lanes the atomic is uniform
    along on ``atomic_expr`` for the lane-loop placement.
    ``indexed_block_ids`` is the caller's ``_cute_atomic_indexed_blocks(state,
    index)`` (``None`` when the coverage is unknown)."""
    leader_axes = _cute_unindexed_leader_axes(state, indexed_block_ids, atomic_expr)
    if indexed_block_ids is None:
        # Without a known coverage, a tile attribute in the index
        # (``tile.begin``) still names the thread axis of its block as one
        # the atomic does not vary along.
        leader_axes |= _cute_leader_thread_axes(state, index)
    _cute_refuse_packed_leader(state, leader_axes)
    setattr(
        atomic_expr,
        HELION_ATOMIC_UNIFORM_LANES_ATTR,
        _cute_uniform_lane_vars(state, indexed_block_ids),
    )
    setattr(
        atomic_expr,
        HELION_ATOMIC_ADD_VALUE_LANES_ATTR,
        _cute_added_value_lane_vars(state),
    )
    from .emitters.memory_access import numeric_index_bound

    scalar_bounds = []
    expressions = state.ast_args[1]
    assert isinstance(expressions, (list, tuple))
    # None inserts an output dim without consuming a source dim.
    dim = 0
    for item, expr in zip(index, expressions, strict=True):
        if item is not None:
            if isinstance(item, torch.Tensor):
                bound = numeric_index_bound(state, state.proxy_tensor_arg(0), dim, expr)
                if bound is not None:
                    scalar_bounds.append(bound)
            dim += 1
    return [
        predicate
        for predicate in (
            _cute_active_mask_predicate(state, indexed_block_ids),
            _cute_leader_predicate(leader_axes),
            *scalar_bounds,
            *(extra_predicates or []),
        )
        if predicate is not None
    ], leader_axes


def _cute_literal_positive_zero(node: object) -> bool:
    """Whether ``node`` is a literal ``+0`` operand of a ``where``: a Python
    ``0`` / ``0.0`` (not ``-0.0``, not a bool) or a ``scalar_tensor`` of one.
    A computed zero never qualifies."""
    from torch.fx.node import Node

    value: object = node
    if isinstance(node, Node):
        if node.target is not torch.ops.aten.scalar_tensor.default or not node.args:
            return False
        value = node.args[0]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return value == 0 and math.copysign(1.0, float(value)) > 0


def _cute_where_zero_elision(
    state: CodegenState, target: torch.Tensor
) -> tuple[str, ast.AST] | None:
    """``(predicate, x)`` when the relaxed ``atomic_add(t, i, where(c, x, 0))``
    may skip the zero lanes and add ``x`` under ``c`` alone; ``None`` fails
    closed.  The caller admits relaxed atomics only.

    (a) The ``where``'s other operand is the literal ``+0`` (a Python zero or
        a ``scalar_tensor`` of one); ``-0.0`` and computed zeros never
        qualify.
    (b) The atomic's old value is unused.
    (c) ``x`` already has the ``where``'s dtype and both ``where`` operands
        are generated names (``state.env``), so the predicate and the addend
        can be spelled at the site.
    (d) Integer target: nothing else.  Adding ``0`` to an integer is exact,
        so the elision is always on.
    (e) Floating target: only under the ``fast_math`` setting, and only into
        a private zero-filled sum
        (``_cute_atomic_target_is_private_zero_filled_sum``).  There is no
        bit-exact proof for floats: ``atom/red.global.add.f32`` flushes
        subnormal inputs and results to a signed zero and canonicalises NaNs
        (measured on sm_100; the Triton backend emits the same op), so adding
        ``+0.0`` rewrites a ``-0.0`` cell to ``+0.0``, a subnormal cell to a
        signed zero and a NaN payload to the canonical NaN, and a zeros-filled
        cell written only by atomic adds CAN hold ``-0.0`` (a negative result
        that underflows is flushed to ``-0.0``).  The private-sum proof buys
        admissibility instead: the target starts at ``+0.0`` and every write
        is an atomic add.  Across threads the interleaving of a kernel's
        atomics is unspecified, so scheduling every skipped ``+0.0`` add
        first (``+0.0 + +0.0 = +0.0``, exact) shows the elided result is one
        the unelided kernel may produce.  Within one thread the skipped add
        stays program-ordered after that thread's earlier adds to the cell
        (PTX orders one thread's accesses to one location), so when those
        adds have underflowed to ``-0.0`` the unelided kernel flushes the
        cell to ``+0.0`` and the elided one leaves ``-0.0``.  That sign of a
        zero reached by underflow is the residual, and it is what
        ``fast_math`` accepts.

    The non-zero adds and their interleaving are unchanged.  When the atomic
    is the ``where``'s only user the dead select is removed from the body.
    """
    from torch.fx.node import Node

    from ..compile_environment import CompileEnvironment

    fx_node = state.fx_node
    if fx_node is None or len(fx_node.args) < 3 or len(fx_node.users) != 0:
        return None
    value_node = fx_node.args[2]
    if (
        not isinstance(value_node, Node)
        or value_node.target is not torch.ops.aten.where.self
        or len(value_node.args) != 3
    ):
        return None
    condition, on_true, on_false = value_node.args
    if not isinstance(condition, Node):
        return None
    kept, negate = on_true, False
    if not _cute_literal_positive_zero(on_false):
        kept, negate = on_false, True
        if not _cute_literal_positive_zero(on_true):
            return None
    if not isinstance(kept, Node):
        return None
    where_value = value_node.meta.get("val")
    kept_value = kept.meta.get("val")
    if (
        not isinstance(where_value, torch.Tensor)
        or not isinstance(kept_value, torch.Tensor)
        or where_value.dtype != kept_value.dtype
    ):
        return None
    if target.dtype.is_floating_point and not (
        CompileEnvironment.current().settings.fast_math
        and _cute_atomic_target_is_private_zero_filled_sum(state, target)
    ):
        return None
    condition_ast = state.env.get(condition)
    kept_ast = state.env.get(kept)
    if not isinstance(condition_ast, ast.AST) or not isinstance(kept_ast, ast.AST):
        return None
    if len(value_node.users) == 1:
        state.codegen.remove_statements_owned_by_nodes((value_node,))
    predicate = ast.unparse(condition_ast)
    if negate:
        predicate = f"not ({predicate})"
    return predicate, kept_ast


def _cute_atomic_target_is_private_zero_filled_sum(
    state: CodegenState, target: torch.Tensor
) -> bool:
    """Whether ``target`` is a private sum that starts at ``+0.0`` and is only
    ever written by atomic adds while the kernel runs.

    The storage is a wrapper allocation filled with ``+0``
    (``CompileEnvironment.tensor_storage_is_zero_filled_allocation``), its
    host binding is private until the launch (``private_fresh_host_bindings``:
    bound once, never aliased, only metadata reads, the atomic destination and
    the return), and every device use of that storage is a load or the
    destination of an ``atomic_add``.  This is the premise of the
    admissible-interleaving argument in ``_cute_where_zero_elision``; it does
    not (and under flush-to-zero atomics cannot) exclude ``-0.0`` cells.
    """
    from ...language.memory_ops import load as language_load
    from ..compile_environment import CompileEnvironment
    from .atomic_output_promotions import private_fresh_host_bindings

    env = CompileEnvironment.current()
    if not env.tensor_storage_is_zero_filled_allocation(target):
        return False
    host_fn = HostFunction.current()
    origin = host_fn.tensor_to_origin.get(target)
    if type(origin) is not NameOrigin:
        return False
    if origin.name not in private_fresh_host_bindings(host_fn.body, {origin.name}):
        return False
    storages = {target.untyped_storage()}
    for graph_info in host_fn.device_ir.graphs:
        for node in graph_info.graph.nodes:
            if (
                node.op != "call_function"
                or node.target is not _tracing_ops._host_tensor
            ):
                continue
            value = node.meta.get("val")
            if (
                not isinstance(value, torch.Tensor)
                or value.untyped_storage() not in storages
            ):
                continue
            for user in node.users:
                if (
                    user.op != "call_function"
                    or not user.args
                    or user.args[0] is not node
                ):
                    return False
                if user.target is language_load:
                    continue
                if user.target is atomic_add and not any(
                    leaf is node for leaf in pytree.tree_leaves(user.args[1:])
                ):
                    continue
                return False
    return True


def _cute_lane_varying_names(
    statements: Iterable[ast.AST],
    seeds: Iterable[str],
    aliases: Callable[[str], tuple[str, ...]],
) -> set[str]:
    """The variables, each by the first of its names (``aliases``), whose
    values may differ between the lanes of a constexpr vector loop: ``seeds``
    (its lane variable, the per-element index) and everything defined from
    them, transitively through the given statements.  A loop assigns ``v_1``
    by another name, so the guard ``v_1`` of an atomic behind it varies::

        v_1 = idxs >= 0
        for tile_offset_2 in range(0, 3):
            v_4 = v_4_copy_0 + vals  # makes no other name of the loop vary
            v_3 = vals > 0  # ``v_1`` itself in the end
    """
    from .memory_ops import cute_written_variables

    def variables(names: Iterable[str]) -> set[str]:
        return {aliases(name)[0] for name in names}

    # What each statement reads and what it assigns.  All that a loop or a
    # branch assigns depends on its range or its test as well.
    flows: list[tuple[set[str], set[str]]] = []

    def collect(statements: Iterable[ast.AST], around: set[str]) -> None:
        for stmt in statements:
            if isinstance(stmt, (ast.For, ast.If)):
                head = stmt.iter if isinstance(stmt, ast.For) else stmt.test
                reads = around | variables(ReadWrites.from_ast(head).reads)
                if isinstance(stmt, ast.For):
                    flows.append((reads, variables(target_names(stmt.target))))
                collect((*stmt.body, *stmt.orelse), reads)
            else:
                reads = around | variables(ReadWrites.from_ast(stmt).reads)
                flows.append((reads, cute_written_variables(stmt, aliases)))

    collect(statements, set())
    varying = variables(seeds)
    changed = True
    while changed:
        changed = False
        for reads, writes in flows:
            if reads & varying and not writes <= varying:
                varying |= writes
                changed = True
    return varying


def _cute_vector_atomic_site(
    state: CodegenState,
    target: torch.Tensor,
    index: list[object],
    index_exprs: list[str],
    value_expr: ast.AST,
    atomic_expr: ast.AST,
    predicates: list[str],
) -> bool:
    """Defer a per-lane fp32 / half ``atomic_add`` along a vectorized tile axis
    to one ``red.global.add.v{V}.f32`` (``.noftz{,.v2,.v4}.f16x2`` /
    ``bf16x2`` for 2 / 4 / 8 half lanes) after the constexpr V-loop.

    The site follows the vector store protocol
    (``_cute_register_tile_unroll_vec_store``): the scalar atomic is emitted
    now and, when ``DeviceGridState.wrap_body`` confirms the V-loop is the
    innermost live lane loop with no barrier in the body, replaced by an
    append onto a trace-time list that one flush after the V-loop reduces.
    Admitted only on sm_90+ targets (the PTX form's minimum; unknown or lower
    capabilities keep the scalar atomic), when the atomic's old value is
    unused, the lane axis is the target's stride-1 dim indexed by the plain
    per-element index of a grid block with a vector partition, the packet is
    naturally aligned (``cute_reduction_vector_layout_aligned`` plus a
    zero-origin tile whose extent is a multiple of ``V``), and every other
    coordinate and every guard is uniform across the V lanes.  Returns whether
    the site was deferred (the caller then emits nothing else).
    """
    from ..compile_environment import CompileEnvironment
    from ..lane_loop_context import lane_context
    from ..tile_strategy import DeviceGridState
    from .emitters.memory_access import _cute_active_index_var
    from .memory_ops import _cute_defer_grid_vector_op
    from .memory_ops import _cute_tile_axis_block_id
    from .memory_ops import cute_reduction_vector_layout_aligned
    from .memory_ops import cute_written_variables

    fx_node = state.fx_node
    if (
        fx_node is None
        or len(fx_node.users) != 0
        or target.dtype not in _CUTE_VECTOR_ATOMIC_HELPERS
        or len(index) != target.ndim
        or len(index_exprs) != target.ndim
        or "None" in index_exprs
    ):
        return False
    # Fail closed to the scalar atomic when the target capability is unknown
    # or below sm_90.
    env = CompileEnvironment.current()
    capability = env.config_spec.target_device_capability
    if capability is None or capability < _CUTE_VECTOR_ATOMIC_MIN_CAPABILITY:
        return False
    # A privatized target's adds go to a shared-memory copy, which the
    # rewrite redirects only scalar atomics to (``atomic_privatization.py``).
    if privatizes(state.device_function, target):
        return False
    # An atomic that is uniform along a live lane loop must stay a scalar
    # atomic: the lane-loop placement pass pins that form to the loop's
    # first lane (or rejects it), whereas the flush protocol below would
    # re-issue the reduction once per iteration of that loop.  So does one
    # adding a lane-split matmul's per-lane partials, whose K lane loop is
    # not the vectorized axis's.
    if _cute_per_lane_atomic_lane_vars(state) or _cute_uniform_lane_vars(
        state, _cute_atomic_indexed_blocks(state, index)
    ):
        return False
    lane_axes = [
        (pos, block_id)
        for pos, idx in enumerate(index)
        if isinstance(idx, torch.SymInt)
        and (block_id := _cute_tile_axis_block_id(idx)) is not None
        # A dynamic stride (another dim's size) must not be guarded to 1
        and env.known_equal(target.stride(pos), 1)
    ]
    if len(lane_axes) != 1:
        return False
    pos, block_id = lane_axes[0]
    context = lane_context(state, block_id)
    if context is None:
        return False
    vec_width = context.vec_width
    if vec_width not in (
        _CUTE_VECTOR_ATOMIC_WIDTHS
        if target.dtype is torch.float32
        else _CUTE_VECTOR_HALF_ATOMIC_WIDTHS
    ):
        return False
    base_index_var = context.base_index_var
    lane_body = context.lane_body
    vec_lane_var = context.vec_lane_var
    vloop = context.vloop
    if (
        base_index_var is None
        or lane_body is None
        or vec_lane_var is None
        or vloop is None
    ):
        return False
    if index_exprs[pos] != _cute_active_index_var(state, block_id):
        return False
    loops = state.codegen.active_device_loops.get(block_id)
    owner = loops[-1] if loops else None
    stack = state.codegen.statements_stack
    if (
        not isinstance(owner, DeviceGridState)
        or len(stack) < 2
        or stack[-2] is not owner.hoist_parent_statements
        or not any(
            wrapper.vloop is vloop for wrapper in owner.vec_lane_wrappers.values()
        )
    ):
        return False
    fact = state.device_function.cute_state.lanes.vloop_sink_wrappers.get(vec_lane_var)
    if fact is None or fact.block_id != block_id or not fact.uniform_vector_mask:
        return False
    env = CompileEnvironment.current()
    if not cute_reduction_vector_layout_aligned(env, target, pos, vec_width):
        return False
    aliases = state.device_function.variable_aliases
    varying = _cute_lane_varying_names(
        [*owner.lane_setup_statements, *stack[-1]],
        {vec_lane_var, fact.index_var},
        aliases,
    )
    # The block's own bounds mask is uniform across the chunk (proven above).
    varying.discard(fact.mask_var or "")
    uniform_texts = [
        expr for axis, expr in enumerate(index_exprs) if axis != pos
    ] + predicates
    coordinates = {
        aliases(name)[0]
        for text in uniform_texts
        for name in ReadWrites.from_ast(ast.parse(text, mode="eval")).reads
    }
    if coordinates & varying:
        return False
    tensor_name = state.device_function.tensor_arg(target).name
    base_exprs = list(index_exprs)
    base_exprs[pos] = base_index_var
    base_pointer = cute_coord_pointer_expr(tensor_name, base_exprs)
    guard = " and ".join(predicates)
    body = stack[-1]

    def emit() -> ast.AST | None:
        from .emitters.lane_packets import CuteTileVecStoreSite
        from .lane_loops.statements import _tensor_mentions

        assert lane_body is not None

        # The flush runs after the whole V-loop: a later statement of the
        # body that touches the target would see the atomic out of order.
        site = next((i for i, stmt in enumerate(body) if stmt is scalar), len(body))
        later = body[site + 1 :]
        if any(tensor_name in _tensor_mentions(stmt) for stmt in later):
            return None
        # One that assigns a coordinate would move the packet.  The flush reads
        # the value that the coordinate has at the atomic's own place::
        #
        #     v_1_first = v_1
        #     _tile_atomic_vals_1_0.append(value)
        #     v_3 = v_1 + 1  # ``v_1`` itself in the end
        assigned = set().union(*(cute_written_variables(s, aliases) for s in later))
        first = {
            variable: state.device_function.new_var(f"{variable}_first")
            for variable in sorted(coordinates & assigned)
        }
        body[site:site] = [
            statement_from_string(f"{name} = {variable}")
            for variable, name in first.items()
        ]
        # Shares the store flush numbering so flushes keep source order, and
        # the store site record so the memory-effect checks see the append as
        # a write of the target (``_cute_statement_written_tensors``) and the
        # flush is restored to the scalar atomic like a store's would be.
        site_index = len(context.vec_stores)
        list_var = state.device_function.new_var(
            f"_tile_atomic_vals_{block_id}_{site_index}", dce=False
        )
        init_stmt = statement_from_string(f"{list_var} = []")
        lane_body.insert(context.vloop_position(), init_stmt)
        helper = _CUTE_VECTOR_ATOMIC_HELPERS[target.dtype]
        flush_call = expr_from_string(f"{helper}({base_pointer}, {list_var})")
        assert isinstance(flush_call, ast.expr)
        setattr(
            flush_call,
            HELION_ATOMIC_THREAD_AXES_ATTR,
            getattr(atomic_expr, HELION_ATOMIC_THREAD_AXES_ATTR),
        )
        setattr(
            flush_call,
            HELION_ATOMIC_INDEXED_AXES_ATTR,
            getattr(atomic_expr, HELION_ATOMIC_INDEXED_AXES_ATTR, frozenset()),
        )
        flush_stmt: ast.stmt = ast.Expr(value=flush_call)
        if guard:
            guard_expr = expr_from_string(guard)
            assert isinstance(guard_expr, ast.expr)
            flush_stmt = ast.If(test=guard_expr, body=[flush_stmt], orelse=[])
        for node in ast.walk(flush_stmt):
            if isinstance(node, ast.Name):
                node.id = first.get(aliases(node.id)[0], node.id)
        flush_stmt = ast.fix_missing_locations(flush_stmt)
        lane_body.insert(context.vloop_position() + 1 + site_index, flush_stmt)
        body_stmt = statement_from_string(
            f"{list_var}.append({{value}})", value=value_expr
        )
        context.add_vec_store(
            CuteTileVecStoreSite(
                list_var, tensor_name, body_stmt, scalar, init_stmt, flush_stmt
            )
        )
        return body_stmt

    assert isinstance(atomic_expr, ast.expr)
    scalar: ast.stmt = ast.Expr(value=atomic_expr)
    if guard:
        guard_expr = expr_from_string(guard)
        assert isinstance(guard_expr, ast.expr)
        scalar = ast.If(test=guard_expr, body=[scalar], orelse=[])
    scalar = ast.fix_missing_locations(scalar)
    if not _cute_defer_grid_vector_op(state, context, scalar, emit):
        return False
    state.codegen.add_statement(scalar)
    return True


def _guard_cute_atomic_expr(
    state: CodegenState,
    index: list[object],
    target_dtype: str,
    atomic_expr: ast.AST,
    *,
    extra_predicates: list[str] | None = None,
    indexed_block_ids: set[int] | None,
) -> ast.AST:
    predicates, leader_axes = _cute_atomic_predicates(
        state,
        index,
        extra_predicates,
        atomic_expr,
        indexed_block_ids=indexed_block_ids,
    )
    if not predicates:
        return atomic_expr
    has_users = state.fx_node is not None and len(state.fx_node.users) > 0
    broadcast = bool(leader_axes) and has_users
    if has_users and (broadcast or extra_predicates):
        # Only the leader thread of a collapsed axis performs the atomic, so
        # only it holds the previous value; it shares the value through shared
        # memory behind block-wide barriers, which every thread must reach.
        hazard = (
            "under an extra predicate"
            if extra_predicates
            else _cute_leader_broadcast_hazard(state)
        )
        if hazard is not None:
            raise exc.BackendUnsupported(
                "cute",
                "the result of an atomic issued by one leader thread is not "
                f"shared with the other threads of its tile axis {hazard}",
            )
    predicate_expr = expr_from_string(" and ".join(predicates))
    assert isinstance(predicate_expr, ast.expr)
    assert isinstance(atomic_expr, ast.expr)
    if state.fx_node is not None and len(state.fx_node.users) == 0:
        state.codegen.add_statement(
            ast.fix_missing_locations(
                ast.If(
                    test=predicate_expr,
                    body=[ast.Expr(value=atomic_expr)],
                    orelse=[],
                )
            )
        )
        return ast.Constant(value=None)

    result_var = state.device_function.new_var("_atomic_prev", dce=True)
    zero_value = expr_from_string(f"{target_dtype}(0)")
    assert isinstance(zero_value, ast.expr)
    state.codegen.add_statement(
        ast.fix_missing_locations(
            ast.Assign(
                targets=[ast.Name(id=result_var, ctx=ast.Store())],
                value=zero_value,
            )
        )
    )
    state.codegen.add_statement(
        ast.fix_missing_locations(
            ast.If(
                test=predicate_expr,
                body=[
                    ast.Assign(
                        targets=[ast.Name(id=result_var, ctx=ast.Store())],
                        value=atomic_expr,
                    )
                ],
                orelse=[],
            )
        )
    )
    if broadcast:
        result_var = _cute_broadcast_leader_value(
            state, result_var, target_dtype, leader_axes
        )
    return expr_from_string(result_var)


def _cute_leader_broadcast_hazard(state: CodegenState) -> str | None:
    """Why the leader's atomic result cannot be broadcast here, or None.

    The broadcast (``_cute_broadcast_leader_value``) needs block-wide
    barriers next to the atomic.  A branch or a loop may skip them on some
    threads (its condition or length can differ between SIMT threads), and the
    lane-loop placement (``cute/lane_loops/placement.py``) pins a barrier
    inside every lane loop while it moves a lane-invariant atomic out of
    them, which would split the broadcast from its atomic.
    """
    if state.codegen.divergent_control_flow_depth > 0:
        return "inside a branch or loop that some threads may skip"
    if cute_lane_loops_active(state.codegen):
        return "inside a lane loop"
    return None


def _cute_broadcast_leader_value(
    state: CodegenState, value_var: str, dtype: str, leader_axes: set[int]
) -> str:
    """The name that holds, on every thread, the ``value_var`` of its leader along ``leader_axes``.

    It is a new one: ``value_var`` is also assigned under a test of the thread, by which
    the barrier pass takes it for a value of each thread's own.

    The leader writes the value into a shared-memory slot indexed by its
    linear thread id (its own coordinates, zero along the leader axes), a
    barrier publishes it, and every thread reads its leader's slot.  The
    buffer holds one slot per possible thread, so the slot is in range for
    any launch shape.  A second barrier keeps a later write (the next
    iteration of a loop around the atomic) after every thread's read.
    """
    terms: list[str] = []
    stride = ""
    for axis in range(3):
        if axis not in leader_axes:
            coord = f"cutlass.Int32(cute.arch.thread_idx()[{axis}])"
            terms.append(f"{coord}{stride}")
        stride += f" * cutlass.Int32(cute.arch.block_dim()[{axis}])"
    slot = " + ".join(terms) or "cutlass.Int32(0)"
    buffer = state.device_function.new_var("_atomic_prev_smem")
    result = state.device_function.new_var("_atomic_prev", dce=True)
    leader = _cute_leader_predicate(leader_axes)
    size = MAX_THREADS_PER_BLOCK
    for statement in (
        f"{buffer} = cute.make_tensor(cute.arch.alloc_smem({dtype}, {size}), ({size},))",
        f"if {leader}:\n    {buffer}[{slot}] = {value_var}",
        _CUTE_BLOCK_BARRIER,
        f"{result} = {cute_unsigned_buffer_read(f'{buffer}[{slot}]', dtype)}",
        _CUTE_BLOCK_BARRIER,
    ):
        state.codegen.add_statement(statement_from_string(statement))
    return result


def _cute_tensor_index_leader_predicate(
    state: CodegenState,
    tensor_index: torch.Tensor,
) -> str | None:
    from ..compile_environment import CompileEnvironment

    env = CompileEnvironment.current()
    block_id = env.resolve_block_id(tensor_index.shape[0])
    if block_id is None:
        return None
    assert state.fx_node is not None
    block_id = env.resolve_codegen_block_id(
        block_id, state.codegen, state.fx_node.graph
    )
    # The gather index covers its own tile axis; the update value's tile axes
    # are varied along as well (see ``_cute_atomic_value_tile_blocks``).
    covered_block_ids = {block_id, *_cute_atomic_value_tile_blocks(state)}

    index_axes: set[int] = set()
    other_axes: set[int] = set()

    grid_state = state.codegen.current_grid_state
    if grid_state is not None:
        for candidate_block_id, thread_axis in grid_state.block_thread_axes.items():
            if candidate_block_id in covered_block_ids:
                index_axes.add(thread_axis)
            else:
                other_axes.add(thread_axis)
    for loops in state.codegen.active_device_loops.values():
        for loop_state in loops:
            for candidate_block_id, thread_axis in loop_state.block_thread_axes.items():
                if candidate_block_id in covered_block_ids:
                    index_axes.add(thread_axis)
                else:
                    other_axes.add(thread_axis)

    leader_axes = sorted(axis for axis in other_axes if axis not in index_axes)
    if not leader_axes:
        return None
    return " and ".join(
        f"(cute.arch.thread_idx()[{axis}] == 0)" for axis in leader_axes
    )


def _cute_leader_thread_axes(state: CodegenState, index: list[object]) -> set[int]:
    """Thread axes of the tile attributes (``tile.begin``, ``tile.id``) in ``index``."""
    scalar_origin_block_ids: set[int] = set()
    for idx in index:
        if not isinstance(idx, torch.SymInt):
            continue
        expr = _symint_expr(idx)
        if expr is None:
            continue
        origin_info = HostFunction.current().expr_to_origin.get(expr)
        if origin_info is None or not isinstance(origin_info.origin, GridOrigin):
            continue
        if type(origin_info.origin) is GridOrigin:
            continue
        scalar_origin_block_ids.add(origin_info.origin.block_id)
    axes: set[int] = set()
    if not scalar_origin_block_ids:
        return axes

    grid_state = state.codegen.current_grid_state
    if grid_state is not None:
        for block_id in scalar_origin_block_ids:
            thread_axis = grid_state.block_thread_axes.get(block_id)
            if thread_axis is not None:
                axes.add(thread_axis)
    for loops in state.codegen.active_device_loops.values():
        for loop_state in loops:
            for block_id in scalar_origin_block_ids:
                thread_axis = loop_state.block_thread_axes.get(block_id)
                if thread_axis is not None:
                    axes.add(thread_axis)
    return axes


def _cute_uniform_index_value_blocks(
    state: CodegenState, index: list[object]
) -> set[int] | None:
    """Tile axes a tile-uniform atomic varies along, or None when not uniform.

    A constant index, or one made of tile attributes (``tile.begin``,
    ``tile.id``), ``hl.grid`` indices (one value per program, as a block of one
    has no thread axis), host scalars and sizes, arithmetic on these
    (``tile.begin + 3``) and 0-d tensors (a scalar the body loaded or reduced,
    ``idx[tile.begin]``), addresses one element for the whole tile.  Such an atomic
    varies only along the tile axes of a tensor update value
    (``hl.atomic_add(total, [0], x[tile])``): along those axes every element
    is applied to that address; along the others the leader thread issues it
    once, outside the axis's lane loop or pinned to that loop's first lane
    (:func:`_cute_uniform_lane_vars`).  ``None`` when the index has any other
    component or a value's shape is not made of tile axes and ones.
    """
    from ..compile_environment import CompileEnvironment

    env = CompileEnvironment.current()
    origins = HostFunction.current().expr_to_origin
    for idx in index:
        if idx is None or isinstance(idx, int):
            continue
        if isinstance(idx, torch.Tensor) and idx.ndim == 0:
            continue
        if isinstance(idx, torch.SymInt):
            expr = _symint_expr(idx)
            if expr is not None and _cute_one_number_for_the_tile(
                expr, origins, env.tunable_symbols
            ):
                continue
        return None
    fx_node = state.fx_node
    if fx_node is None:
        return None
    block_ids: set[int] = set()
    for position in _cute_atomic_value_positions(state):
        value = state.proxy_arg(position)
        # A number, also one that is symbolic (a scalar argument, a tile
        # attribute): the same for every thread, with no axis of its own.
        if isinstance(
            value, (bool, int, float, torch.SymInt, torch.SymFloat, torch.SymBool)
        ):
            continue
        if not isinstance(value, torch.Tensor):
            return None
        for size in value.shape:
            if isinstance(size, int):
                if size == 1:
                    continue
                return None
            expr = _symint_expr(size)
            if expr is None or not expr.free_symbols:
                return None
            for symbol in expr.free_symbols:
                block_id = env.get_block_id(symbol)
                if block_id is None:
                    return None
                block_ids.add(
                    env.resolve_codegen_block_id(block_id, state.codegen, fx_node.graph)
                )
    return block_ids


def _cute_one_number_for_the_tile(
    expr: sympy.Expr,
    origins: dict[sympy.Basic, SymbolOrigin],
    tunables: set[sympy.Symbol],
) -> bool:
    """Whether ``expr``, an integer of an atomic's index, is one number for
    every thread of the tile.  With an origin of its own it is, whatever the
    origin (a tile attribute, an ``hl.grid`` index, a host scalar, a size),
    unless that is a block size: a block size by itself is the tile there
    and covers its axis.  Without one it is arithmetic (``tile.begin + 3``,
    ``tile.end - tile.block_size``, ``k // 2``) or a tunable that the loop's
    body declares, and it is one number when each of its symbols has an
    origin or is a tunable."""
    origin_info = origins.get(expr)
    if origin_info is not None:
        return not isinstance(origin_info.origin, BlockSizeOrigin)
    return all(symbol in origins or symbol in tunables for symbol in expr.free_symbols)


def _cute_atomic_value_positions(state: CodegenState) -> tuple[int, ...]:
    assert state.fx_node is not None
    return (2, 3) if state.fx_node.target is atomic_cas else (2,)


def _cute_atomic_indexed_blocks(
    state: CodegenState,
    index: list[object],
) -> set[int] | None:
    """Resolved ids of the tile axes the atomic varies along; None when unknown.

    A ``BlockSizeOrigin`` index covers its tile axis, a gather index every
    non-broadcast tile axis of its tensor (:func:`_cute_index_size_blocks`)
    and a slice the axis the pointer lowering assigns it.  A slice with a
    step counts only where that leaves no axis out: every dim of the index
    tensors names its blocks, and the thread axis of one of the stepped
    slices is its own (:func:`_cute_slice_axis_is_its_own`) or another
    component already names an axis.  Counted beside nothing else on an
    axis that another block shares, it would have the atomic refused where
    every thread issues it rightly; left out beside a named axis, its own
    would go to a leader that adds its first element alone.
    A tile-uniform index (a constant, a tile attribute, a host scalar,
    arithmetic on these, a 0-d tensor) covers
    nothing by itself; the atomic then varies along the tile axes of its
    update value (:func:`_cute_uniform_index_value_blocks`).  ``None`` when
    no component has a known coverage: the atomic then runs on every thread,
    as it always has.
    """
    from ..compile_environment import CompileEnvironment

    env = CompileEnvironment.current()
    indexed_block_ids: set[int] = set()
    has_block_size_index = False
    tensor_axes_known = True
    for idx in index:
        if isinstance(idx, torch.Tensor):
            # Every non-broadcast tensor-index dimension contributes, even
            # when repeated indices intentionally collide. Restricting coverage
            # to the first dimension would collapse other logical contributions
            # to their leader threads.
            for size in idx.shape:
                tensor_block_ids = _cute_index_size_blocks(env, size)
                if tensor_block_ids is None:
                    tensor_axes_known = False
                    continue
                for tensor_block_id in tensor_block_ids:
                    if state.fx_node is not None:
                        has_block_size_index = True
                        indexed_block_ids.add(
                            env.resolve_codegen_block_id(
                                tensor_block_id,
                                state.codegen,
                                state.fx_node.graph,
                            )
                        )
            continue
        if not isinstance(idx, torch.SymInt):
            continue
        expr = _symint_expr(idx)
        if expr is None:
            continue
        origin_info = HostFunction.current().expr_to_origin.get(expr)
        if origin_info is None or not isinstance(origin_info.origin, BlockSizeOrigin):
            continue
        has_block_size_index = True
        assert state.fx_node is not None
        indexed_block_ids.add(
            env.resolve_codegen_block_id(
                origin_info.origin.block_id,
                state.codegen,
                state.fx_node.graph,
            )
        )

    fx_graph = state.fx_node.graph if state.fx_node is not None else None

    if any(isinstance(idx, slice) for idx in index):
        from ..utils import compute_slice_size
        from .emitters.memory_access import _cute_resolve_active_slice_block_id
        from .emitters.memory_access import _cute_tile_position_blocks

        target = state.proxy_arg(0)
        assert isinstance(target, torch.Tensor)
        assert state.fx_node is not None
        assert fx_graph is not None
        # Match pointer lowering's choice of slice axis, including equal-sized
        # tile dimensions. A slice indexes that axis; it is not a broadcast
        # atomic that should run only on the axis's leader thread.
        used_block_ids = _cute_tile_position_blocks(env, index)
        stepped_block_ids: list[int] = []
        tensor_dim = 0
        for idx in index:
            if idx is None:
                continue
            if isinstance(idx, slice) and (
                idx.step is None or (isinstance(idx.step, int) and idx.step > 0)
            ):
                size = compute_slice_size(idx, target.shape[tensor_dim])
                block_id = _cute_resolve_active_slice_block_id(
                    state, size, used_block_ids
                )
                if block_id is not None:
                    used_block_ids.add(block_id)
                    if idx.step in (None, 1):
                        indexed_block_ids.add(
                            env.resolve_codegen_block_id(
                                block_id, state.codegen, fx_graph
                            )
                        )
                        has_block_size_index = True
                    else:
                        stepped_block_ids.append(block_id)
            tensor_dim += 1
        # Behind every other component, which say whether an axis is named,
        # and together: once one of them counts an axis is named.
        if (
            stepped_block_ids
            and tensor_axes_known
            and (
                has_block_size_index
                or any(
                    _cute_slice_axis_is_its_own(state, block_id)
                    for block_id in stepped_block_ids
                )
            )
        ):
            has_block_size_index = True
            indexed_block_ids.update(
                env.resolve_codegen_block_id(block_id, state.codegen, fx_graph)
                for block_id in stepped_block_ids
            )

        for position in _cute_atomic_value_positions(state):
            value = state.proxy_arg(position)
            if not isinstance(value, torch.Tensor):
                continue
            # A full slice can introduce a new persistent axis even when an
            # equally sized explicit tile already supplies the update value.
            # Until those coordinate systems can be remapped, do not collapse
            # the value's distinct axis to its leader and replicate one lane.
            for size in value.shape:
                if not isinstance(size, torch.SymInt):
                    continue
                expr = _symint_expr(size)
                if expr is None:
                    continue
                for symbol in expr.free_symbols:
                    value_block = env.get_block_id(symbol)
                    if (
                        value_block is not None
                        and env.resolve_codegen_block_id(
                            value_block, state.codegen, fx_graph
                        )
                        not in indexed_block_ids
                    ):
                        raise exc.BackendUnsupported(
                            "cute",
                            "atomic slice and update value use distinct tile axes",
                        )

    uniform_value_blocks = _cute_uniform_index_value_blocks(state, index)
    if uniform_value_blocks is not None:
        has_block_size_index = True
        indexed_block_ids |= uniform_value_blocks
    if not has_block_size_index:
        return None
    # The atomic varies along every tile axis of its update value, whatever
    # the index covers: ``hl.atomic_add(out, [tile_m], x[tile_b, tile_m])``
    # applies each row's element to ``out[m]``.  Collapsing such an axis to
    # its leader thread kept the first row of every tile only.
    return indexed_block_ids | _cute_atomic_value_tile_blocks(state)


def _cute_index_size_blocks(
    env: CompileEnvironment, size: object
) -> tuple[int, ...] | None:
    """The blocks whose tile axes a dim of ``size`` of an index tensor runs
    along: the size's own block, or each block of a size that is a product
    of tile sizes (``x[row, col].reshape(-1)`` runs along both tiles).
    No block for a dim of 1; ``None`` for a size that names no block."""
    block_id = env.resolve_block_id(size)
    if block_id is not None:
        return (block_id,)
    if not isinstance(size, torch.SymInt):
        return () if size == 1 else None
    expr = _symint_expr(size)
    if expr is None or not expr.is_Mul:
        return None
    block_ids: list[int] = []
    for factor in expr.args:
        factor_block_id = env.get_block_id(factor) if factor.is_Symbol else None
        if factor_block_id is None:
            return None
        block_ids.append(factor_block_id)
    return tuple(block_ids)


def _cute_slice_axis_is_its_own(state: CodegenState, block_id: int) -> bool:
    """Whether the threads of the axis of ``block_id``, a slice's block, hold
    no other block of an active loop, the blocks that share an axis by plan
    aside: a persistent reduction beside its partner
    (``_cute_axis_partner``), whose axis the leaders leave alone where the
    atomic indexes either (``_cute_unindexed_leader_axes``)."""
    from ..compile_environment import CompileEnvironment
    from ..reduction_strategy import PersistentReductionStrategy

    env = CompileEnvironment.current()
    assert state.fx_node is not None
    fx_graph = state.fx_node.graph

    def resolved(candidate: int) -> int:
        return env.resolve_codegen_block_id(candidate, state.codegen, fx_graph)

    loop_states = _cute_loop_states(state)
    shares_by_plan = {
        resolved(loop_state.strategy.block_index)
        for loop_state in loop_states
        if isinstance(loop_state.strategy, PersistentReductionStrategy)
        and loop_state.strategy._cute_axis_partner is not None
    }
    own = resolved(block_id)
    if own in shares_by_plan:
        return True
    axes = {
        axis
        for loop_state in loop_states
        for candidate, axis in loop_state.block_thread_axes.items()
        if resolved(candidate) == own
    }
    for loop_state in loop_states:
        for candidate, axis in loop_state.block_thread_axes.items():
            other = resolved(candidate)
            if axis not in axes or other == own or other in shares_by_plan:
                continue
            if _cute_block_thread_extent(loop_states, candidate, axis) == 1:
                continue
            return False
    return True


def _cute_atomic_value_tile_blocks(state: CodegenState) -> set[int]:
    """Resolved ids of the tile axes the update value(s) of an atomic span.

    Dims that are not a tile axis (ones, static sizes, symbols without a
    block) are left out; unlike :func:`_cute_uniform_index_value_blocks` this
    never gives up, because it only widens the axes the atomic varies along.
    """
    from ..compile_environment import CompileEnvironment

    fx_node = state.fx_node
    if fx_node is None:
        return set()
    env = CompileEnvironment.current()
    block_ids: set[int] = set()
    for position in _cute_atomic_value_positions(state):
        value = state.proxy_arg(position)
        if not isinstance(value, torch.Tensor):
            continue
        for size in value.shape:
            if not isinstance(size, torch.SymInt):
                continue
            expr = _symint_expr(size)
            if expr is None:
                continue
            for symbol in expr.free_symbols:
                block_id = env.get_block_id(symbol)
                if block_id is not None:
                    block_ids.add(
                        env.resolve_codegen_block_id(
                            block_id, state.codegen, fx_node.graph
                        )
                    )
    return block_ids


def _cute_unindexed_leader_axes(
    state: CodegenState,
    indexed_block_ids: set[int] | None,
    atomic_expr: ast.AST,
) -> set[int]:
    """Return the thread axes whose leader alone issues the atomic.

    Two complementary mechanisms:

    1. **Active-axis leaders (known coverage):** When an atomic op is
       invoked inside ``hl.tile([m, n])`` but varies along only a subset of
       the tile dimensions (e.g. ``hl.atomic_add(dy, [tile_i], reduced)``
       after a reduction across ``tile_j``, or ``hl.atomic_add(count, [0],
       1)``), every thread on an uncovered axis would otherwise re-issue the
       atomic with the same value.  This mechanism uses the covered tile axes
       (:func:`_cute_atomic_indexed_blocks`) to decide which currently-active
       thread axes the atomic varies along, and restricts the rest to
       ``thread_idx[axis] == 0``.  An axis that is both (a block the atomic
       indexes and a block it does not, as another root loop's row of
       another width beside the atomic's own) has no right guard here: the
       leader's would drop the elements of the row's other threads, and the
       atomic is refused.

    2. **Ghost-axis leaders (any index form):** A CTA-resident thread
       axis whose owning device loop has exited, or has not been entered
       yet (a later loop of the body, another root loop of the kernel),
       cannot be referenced by any current expression — including gather
       (``idxs[tile]``) or offset-constant (``[tile.begin]``) index forms
       whose index does not flow through a ``BlockSizeOrigin``.  Threads
       on a ghost axis still exist (the CUDA ``blockDim`` is fixed for the
       kernel) and would re-issue the atomic with whatever value the
       surviving expression resolved to, multiplying the result by the
       ghost axis's size. Predicate the ghost axis to leader unconditionally.
       The canonical case is ``examples.matmul_split_k`` under
       autotune-picked configs that pack the inner-K loop onto a CTA
       thread axis.

    The ghost axes go by the launch as far as codegen has claimed it here
    (``GenerateAST.launch_thread_axis_sizes``: every strategy's axes, entered
    or not, and the free ``hl.arange`` dims' so far).  A free ``hl.arange``
    dim emitted after the atomic claims its axis later
    (``synthetic_axes.allocate_arange_coord``): the axes decided here are
    recorded on ``atomic_expr`` (``HELION_ATOMIC_THREAD_AXES_ATTR``), and
    ``guard_atomics_on_later_thread_axes`` runs the atomic on the leader of
    the rest once codegen is done.
    """
    from ..compile_environment import CompileEnvironment
    from ..reduction_strategy import PersistentReductionStrategy

    env = CompileEnvironment.current()
    fx_graph = state.fx_node.graph if state.fx_node is not None else None
    leader_axes: set[int] = set()
    active_thread_axes: set[int] = set()
    indexed_thread_axes: set[int] = set()
    loop_states = _cute_loop_states(state)

    def collect(thread_axes: dict[int, int]) -> None:
        for candidate_block_id, thread_axis in thread_axes.items():
            if (
                _cute_block_thread_extent(loop_states, candidate_block_id, thread_axis)
                == 1
            ):
                # The block spans one thread along the axis (a slice walked
                # entirely by its per-thread lane loop, recorded on the grid
                # state as well as on its own): the axis's threads are
                # another block's elements, and that block decides whether
                # the atomic varies along them, so it neither claims nor
                # decides the axis.  The lane loop is the lane placement's
                # business (``_cute_uniform_lane_vars``).
                continue
            active_thread_axes.add(thread_axis)
            if indexed_block_ids is None or fx_graph is None:
                # Without a known coverage there is no reliable mapping from
                # "tile axis the atomic varies along" to a thread axis, so
                # skip the active-axis mechanism. Ghost-axis predicates
                # below still fire.
                continue
            resolved = env.resolve_codegen_block_id(
                candidate_block_id, state.codegen, fx_graph
            )
            if resolved in indexed_block_ids:
                indexed_thread_axes.add(thread_axis)
                continue
            leader_axes.add(thread_axis)

    for loop_state in loop_states:
        collect(loop_state.block_thread_axes)
    # A full slice indexing a sibling's axis
    # (``CutePersistentReductionEmitter.plan_axis_partner``) spreads its
    # elements over the threads of it (one per thread, or one per synthetic
    # lane of each) beside the sibling's own, the two never meeting in a
    # value: an atomic indexing either block varies along the axis, whatever
    # it does with the other.
    for loop_state in loop_states:
        strategy = loop_state.strategy
        if (
            isinstance(strategy, PersistentReductionStrategy)
            and strategy._cute_axis_partner is not None
            and loop_state.block_thread_axes.get(strategy.block_index)
            in indexed_thread_axes
        ):
            leader_axes.discard(loop_state.block_thread_axes[strategy.block_index])
    # An axis that holds a block the atomic indexes and a block it does not
    # is both: the leader guard would leave the atomic to the first thread of
    # a row that it varies along, and the elements of the row's other threads
    # would never be added to.  Another root loop's row of another width is
    # such a block (root loops share the launch, and ``codegen_grid`` lays
    # every root's rows out before any body).
    if leader_axes & indexed_thread_axes:
        raise exc.BackendUnsupported(
            "cute",
            "an atomic along a row whose thread axis the row of another loop "
            "shares: only the first thread of that axis would issue it, and "
            "the elements of the row's other threads would be left out. Give "
            "the two rows one width, or move the loop into a kernel of its own",
        )

    # Ghost-axis leaders: any CTA-resident thread axis (size > 1) that
    # no active loop currently owns: one whose loop has finished, one whose
    # loop is entered later in the body or belongs to another root loop
    # sharing the launch, and a free ``hl.arange`` dim's.  An atomic ahead of
    # a row reduction in its tile body otherwise ran on every thread of the
    # reduction's axis.
    for axis, size in state.codegen.launch_thread_axis_sizes().items():
        if size > 1 and axis not in active_thread_axes:
            leader_axes.add(axis)
    # A launch axis sized by a kernel argument has no size here (its block is
    # recorded without one, ``ThreadAxisTracker.record_symbolic_axis``), yet
    # its threads are as resident as a static ghost axis's: with its loop
    # exited or not yet entered, the atomic still runs on the axis's leader.
    # Exact at every value of the argument; an axis the body never reads
    # keeps one thread, where the guard holds.
    for axis in state.device_function.tile_strategy.symbolic_thread_axes():
        if axis not in active_thread_axes:
            leader_axes.add(axis)
    setattr(
        atomic_expr,
        HELION_ATOMIC_THREAD_AXES_ATTR,
        frozenset(active_thread_axes | leader_axes),
    )
    setattr(
        atomic_expr,
        HELION_ATOMIC_INDEXED_AXES_ATTR,
        frozenset(indexed_thread_axes - leader_axes),
    )
    return leader_axes


def _cute_loop_states(state: CodegenState) -> list[DeviceLoopOrGridState]:
    """The grid state and every active device loop state, each once."""
    states: list[DeviceLoopOrGridState] = []
    grid_state = state.codegen.current_grid_state
    if grid_state is not None:
        states.append(grid_state)
    for loops in state.codegen.active_device_loops.values():
        for loop_state in loops:
            if not any(loop_state is seen for seen in states):
                states.append(loop_state)
    return states


def _cute_block_thread_extent(
    loop_states: list[DeviceLoopOrGridState], block_id: int, thread_axis: int
) -> int | None:
    """The threads ``block_id`` spans along ``thread_axis``, or None when no
    state records a size for the axis.

    A state's ``thread_axis_sizes`` is the widest block on the axis among
    those it records: a persistent reduction records its block on the grid
    state too, where the axis may belong to a tile block, so the smallest
    size any state recording the block gives is the block's own.
    """
    sizes = [
        size
        for loop_state in loop_states
        if loop_state.block_thread_axes.get(block_id) == thread_axis
        and (size := loop_state.thread_axis_sizes.get(thread_axis)) is not None
    ]
    return min(sizes, default=None)


def _cute_refuse_packed_leader(state: CodegenState, leader_axes: set[int]) -> None:
    """Refuse an atomic that a leader of the packed grid axis would issue.

    The threads of that axis hold tiles of their own
    (``cute_tiles_per_block``, ``tile_packing.packed_pid``), so a leader's
    guard on it issues the atomic for the first tile of each CTA and drops
    it for the others: ``hl.atomic_add(count, [0], 1)`` in a loop over rows
    packed two a CTA would add once where two rows each owe one.  Called
    with the final leader axes of a site, wherever they came from.
    """
    packed = packed_pid(state.device_function)
    if packed is not None and packed.pack_axis in leader_axes:
        raise exc.BackendUnsupported(
            "cute",
            "an atomic that does not vary along the grid tile with "
            "cute_tiles_per_block above 1: only the first tile of each block "
            "would issue it",
        )


def _cute_leader_predicate(axes: set[int]) -> str | None:
    if not axes:
        return None
    return " and ".join(
        f"(cute.arch.thread_idx()[{axis}] == 0)" for axis in sorted(axes)
    )


_LATER_AXIS_ATOMIC_RESULT = (
    "an atomic whose result is used, ahead of an hl.arange dim that claims its "
    "thread axis after it, is not lowered: only the axis's first thread may "
    "issue the atomic, and its result would not reach the others; move the "
    "hl.arange ahead of the atomic"
)


def guard_atomics_on_later_thread_axes(
    body: list[ast.stmt], fn: DeviceFunction
) -> None:
    """Issue each atomic on the leader of the launch axes claimed after it.

    ``_cute_unindexed_leader_axes`` decides an atomic's leaders against the
    launch as far as codegen has claimed it at the atomic, and records the
    axes it decided on the call (``HELION_ATOMIC_THREAD_AXES_ATTR``).  A free
    ``hl.arange`` dim claims its thread axis when codegen reaches it
    (``synthetic_axes.allocate_arange_coord``), so an atomic emitted ahead of
    one ran on every thread of its axis: ``hl.atomic_add(out, [tile],
    x[tile])`` before ``res[tile, idx] = y[tile, idx] * 2`` with ``idx =
    hl.arange(128)`` added each element 128 times.  The atomic does not vary
    along such an axis: its index and value were generated before the axis
    existed, and an atomic indexed by an ``hl.arange`` walks the entries on
    one thread.  With the launch final, each atomic statement runs on the
    leader of every launch axis it did not decide; an atomic whose result is
    used declines, as the leader's result would not reach the other threads.
    """
    codegen = fn.codegen
    launch = {
        axis for axis, size in codegen.launch_thread_axis_sizes().items() if size > 1
    }
    for dims in (codegen.referenced_thread_block_dims, codegen.root_thread_block_dims):
        launch.update(axis for axis, size in enumerate(dims) if size > 1)
    if launch:
        _guard_on_later_axes(body, frozenset(launch))


def _later_axes(node: ast.AST, launch: frozenset[int]) -> frozenset[int]:
    """The launch axes claimed after an atomic call, none for other nodes."""
    decided = getattr(node, HELION_ATOMIC_THREAD_AXES_ATTR, None)
    return frozenset() if decided is None else launch - decided


def _guard_on_later_axes(statements: list[ast.stmt], launch: frozenset[int]) -> None:
    for index, statement in enumerate(statements):
        if (
            isinstance(statement, ast.If)
            and not statement.orelse
            and len(statement.body) == 1
            and isinstance(statement.body[0], ast.Expr)
            and (later := _later_axes(statement.body[0].value, launch))
        ):
            # The atomic's own guard: its leaders join the guard's test.
            statement.test = ast.BoolOp(
                op=ast.And(),
                values=[*_conjuncts(statement.test), *_conjuncts(_leader_test(later))],
            )
            ast.fix_missing_locations(statement)
            continue
        for nested in _nested_statement_lists(statement):
            _guard_on_later_axes(nested, launch)
        if isinstance(statement, ast.Expr) and (
            later := _later_axes(statement.value, launch)
        ):
            statements[index] = ast.fix_missing_locations(
                ast.copy_location(
                    ast.If(test=_leader_test(later), body=[statement], orelse=[]),
                    statement,
                )
            )
            continue
        if any(_later_axes(node, launch) for node in own_nodes(statement)):
            raise exc.BackendUnsupported("cute", _LATER_AXIS_ATOMIC_RESULT)


def _leader_test(axes: frozenset[int]) -> ast.expr:
    predicate = _cute_leader_predicate(set(axes))
    assert predicate is not None
    test = expr_from_string(predicate)
    assert isinstance(test, ast.expr)
    return test


def _conjuncts(test: ast.expr) -> list[ast.expr]:
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return list(test.values)
    return [test]


def _nested_statement_lists(statement: ast.stmt) -> Iterator[list[ast.stmt]]:
    for field in _STATEMENT_LIST_FIELDS:
        nested = getattr(statement, field, None)
        if not isinstance(nested, list):
            continue
        if field in ("handlers", "cases"):
            for clause in nested:
                yield clause.body
        elif nested:
            yield nested


def _cute_uniform_lane_vars(
    state: CodegenState, indexed_block_ids: set[int] | None
) -> frozenset[str]:
    """The lane loops (by lane variable) along whose tile axes the atomic is uniform.

    The leader thread of an uncovered axis issues the atomic, but a lane loop
    walks that thread through several elements of the axis, and the generated
    statement may still depend on the loop: a partial tile's mask guards a
    tensor value's load, or the loop structure nests the atomic's own loop
    inside it.  Recorded on the atomic call for the lane-loop distribution of
    the grid body and the full-nest check of an enclosing device loop's body
    (``cute/lane_loops/placement.py``), which pin the atomic to the loop's
    first lane, where the thread holds the tile's first element along the
    axis under every lane layout (its last one, in or out of range, when a
    reverse scan runs the loop backwards), instead of repeating it once per
    iteration.
    Empty when the coverage is unknown: the atomic then runs on every thread
    under every mask, as it always has.

    An atomic whose value is the per-K-lane partial sum of a lane-split
    scalar matmul (``cute/matmul_fallback.py``) varies along that K lane
    loop although its index does not cover the K block: each lane adds its
    own partial, and the loop is left out
    (``CuteDeviceFunctionState.per_lane_atomic_lane_vars``).
    """
    if indexed_block_ids is None:
        return frozenset()
    per_lane_vars = _cute_per_lane_atomic_lane_vars(state)
    return frozenset(
        lane_var
        for lane_var, block_ids in _cute_lane_loop_blocks(state).items()
        if lane_var not in per_lane_vars and not block_ids & indexed_block_ids
    )


def _cute_added_value_lane_vars(state: CodegenState) -> frozenset[str]:
    """The lane loops (by lane variable) whose tile axis the update value of
    an ``hl.atomic_add`` spans (``_cute_atomic_value_tile_blocks``); none
    for any other atomic.

    The program adds the value once for every element of such an axis, so
    the add runs in every lane of the loop.  Recorded on the atomic call for
    the reduction hoist (``cute/hoist_warp_reduce.py``), which refuses such
    an add where a reduction left in the loop gives it one lane's partial
    for the tile's value, and where the hoisted reductions would leave it to
    run once for all lanes.  A value that does not span the axis is not
    recorded: the partial sum of a lane-split scalar matmul
    (``_cute_per_lane_atomic_lane_vars``) is added once a K lane, and the
    lanes' sums add up to the contraction.
    """
    if state.fx_node is None or state.fx_node.target is not atomic_add:
        return frozenset()
    value_blocks = _cute_atomic_value_tile_blocks(state)
    return frozenset(
        lane_var
        for lane_var, block_ids in _cute_lane_loop_blocks(state).items()
        if block_ids & value_blocks
    )


def _cute_lane_loop_blocks(state: CodegenState) -> dict[str, set[int]]:
    """The lane loops around the statement being generated, by lane variable,
    each with the resolved ids of the tile axes it walks."""
    from ..compile_environment import CompileEnvironment
    from ..tile_strategy import DeviceLoopState

    lane_loop_block_ids: dict[str, frozenset[int]] = {}
    grid_state = state.codegen.current_grid_state
    if grid_state is not None:
        lane_loop_block_ids.update(grid_state.lane_loop_block_ids)
    for loops in state.codegen.active_device_loops.values():
        for loop_state in loops:
            if isinstance(loop_state, DeviceLoopState):
                lane_loop_block_ids.update(loop_state.lane_loop_block_ids)
    env = CompileEnvironment.current()
    fx_graph = state.fx_node.graph if state.fx_node is not None else None
    return {
        lane_var: {
            env.resolve_codegen_block_id(block_id, state.codegen, fx_graph)
            for block_id in block_ids
            if block_id >= 0
        }
        for lane_var, block_ids in lane_loop_block_ids.items()
    }


def _cute_per_lane_atomic_lane_vars(state: CodegenState) -> set[str]:
    """The K lane loops whose per-lane matmul partials this atomic adds."""
    if state.fx_node is None:
        return set()
    return state.device_function.cute_state.lanes.per_lane_atomic_lane_vars.get(
        state.fx_node, set()
    )


def _cute_active_mask_predicate(
    state: CodegenState, indexed_block_ids: set[int] | None = None
) -> str | None:
    """The tile masks the atomic is subject to.

    With a known coverage only the covered axes' masks apply: the atomic
    runs on the leader thread of every other axis, whose element is the
    tile's first along that axis and always in range, and a mask of an
    uncovered lane-looped axis would tie the atomic to that loop.  The pin
    to the first lane of a loop that a reverse scan runs backwards relies
    on that: the lane is the tile's last, out of range in a partial tile,
    and the atomic is issued there under the covered axes' masks alone.
    """
    from ..compile_environment import CompileEnvironment

    env = CompileEnvironment.current()
    fx_graph = state.fx_node.graph if state.fx_node is not None else None

    def covered(block_id: int) -> bool:
        return (
            indexed_block_ids is None
            or env.resolve_codegen_block_id(block_id, state.codegen, fx_graph)
            in indexed_block_ids
        )

    masks: list[str] = []
    seen_blocks: set[int] = set()

    for block_id, loops in state.codegen.active_device_loops.items():
        if block_id in seen_blocks or not loops:
            continue
        seen_blocks.add(block_id)
        if not covered(block_id):
            continue
        mask_var = loops[-1].strategy.mask_var(block_id)
        if mask_var is not None:
            masks.append(f"({mask_var})")

    grid_state = state.codegen.current_grid_state
    if grid_state is not None:
        for block_id in grid_state.block_ids:
            if block_id in seen_blocks:
                continue
            seen_blocks.add(block_id)
            if not covered(block_id):
                continue
            mask_var = grid_state.strategy.mask_var(block_id)
            if mask_var is not None:
                masks.append(f"({mask_var})")

    if not masks:
        return None
    return " and ".join(masks)


def _resolve_tensor_index_iota_node(
    state: CodegenState, index_node: torch.fx.Node
) -> torch.fx.Node | None:
    from ..device_ir import NodeArgsGraphInfo

    current = index_node
    visited: set[torch.fx.Node] = set()
    while True:
        if current in visited:
            return None
        visited.add(current)
        if current.target is torch.ops.prims.iota.default:
            if all(
                range_is_exact_in(current, node.meta["val"].dtype) for node in visited
            ):
                return current
            return None
        if current.op == "call_function" and (
            current.target is _tracing_ops._phi or current.target in ATOMIC_RANGE_COPIES
        ):
            arg = current.args[0] if current.args else None
            if not isinstance(arg, torch.fx.Node):
                return None
            current = arg
            continue
        if current.op != "placeholder":
            return None
        graph_infos = [
            graph_info
            for graph_info in state.codegen.codegen_graphs
            if graph_info.graph is current.graph
        ]
        if len(graph_infos) != 1:
            return None
        graph_info = graph_infos[0]
        if not isinstance(graph_info, NodeArgsGraphInfo):
            return None
        outer_node = graph_info.placeholder_to_outer_arg(current)
        if not isinstance(outer_node, torch.fx.Node):
            return None
        current = outer_node


_DERIVED_ARANGE_INDEX = (
    "an atomic index computed from hl.arange (arithmetic on it, a gather by "
    "it, or a second index component beside it) is not lowered unless every "
    "hl.arange spans an active reduction axis: the per-thread form would "
    "repeat the atomic across the tile; index with the bare "
    "hl.arange(start, end, step)"
)
_USED_ARANGE_ATOMIC_RESULT = (
    "an atomic indexed by hl.arange whose result is used is not lowered: the "
    "leader-thread loop issues one atomic per entry and carries no per-thread "
    "result; drop the result or index the atomic with a tile"
)
_SYMBOLIC_ARANGE_INDEX = (
    "an atomic indexed by an hl.arange with a symbolic length, start or step is "
    "not lowered: the leader-thread loop needs static entries and the per-thread "
    "form would repeat the atomic across the tile; use literal arange bounds"
)
_IOTA_TARGETS = frozenset(
    {
        torch.ops.prims.iota.default,
        torch.ops.aten.arange.default,
        torch.ops.aten.arange.start,
        torch.ops.aten.arange.start_step,
    }
)


def _derived_iota_nodes(
    state: CodegenState, node: torch.fx.Node
) -> tuple[list[torch.fx.Node], bool]:
    """Every ``hl.arange`` (iota) node feeding ``node``, and whether an
    unresolved non-root placeholder was encountered along the way.

    Walks the inputs in this graph and, through a placeholder, the enclosing
    graph's argument, as :func:`_resolve_tensor_index_iota_node` does for the
    bare chain.
    """
    from ..device_ir import NodeArgsGraphInfo
    from ..device_ir import RootGraphInfo

    pending = [node]
    seen: set[torch.fx.Node] = set()
    iotas: list[torch.fx.Node] = []
    unresolved_placeholder = False
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        if current.target in _IOTA_TARGETS:
            iotas.append(current)
            continue
        if current.op == "placeholder":
            graph_infos = [
                graph_info
                for graph_info in state.codegen.codegen_graphs
                if graph_info.graph is current.graph
            ]
            if len(graph_infos) == 1 and isinstance(graph_infos[0], RootGraphInfo):
                continue
            if len(graph_infos) == 1 and isinstance(graph_infos[0], NodeArgsGraphInfo):
                outer = graph_infos[0].placeholder_to_outer_arg(current)
                if isinstance(outer, torch.fx.Node):
                    pending.append(outer)
                continue
            unresolved_placeholder = True
            continue
        pending.extend(current.all_input_nodes)
    return iotas, unresolved_placeholder


def _active_reduction_axis_of_iota(
    state: CodegenState, node: torch.fx.Node
) -> int | None:
    """The active reduction axis a bare ``hl.arange`` index spans, if any.

    Such a range is allocated its own reduction axis, and every thread holds
    its coordinate along that axis: the index addresses one element per
    thread, as the slice it spans does (``hl.arange(0, k)`` is ``[:k]``), and
    the atomic varies along that axis rather than repeating across it.
    """
    from ..compile_environment import CompileEnvironment
    from .emitters.memory_access import _cute_active_index_var

    if node.target is not torch.ops.prims.iota.default or state.fx_node is None:
        return None
    iota_val = node.meta.get("val")
    if not isinstance(iota_val, torch.Tensor) or iota_val.ndim != 1:
        return None
    env = CompileEnvironment.current()
    block_id = env.resolve_block_id(iota_val.shape[0])
    if block_id is None or not env.block_sizes[block_id].reduction:
        return None
    block_id = env.resolve_codegen_block_id(
        block_id, state.codegen, state.fx_node.graph
    )
    if _cute_active_index_var(state, block_id) is None:
        return None
    return block_id


def _active_reduction_axes_of_derived_iotas(
    state: CodegenState,
    iotas: list[torch.fx.Node],
    unresolved_placeholder: bool,
    tensor_index: torch.Tensor | None = None,
) -> set[int] | None:
    """Resolved active reduction axes of every ``hl.arange`` in ``iotas``.

    Returns ``None`` when ``iotas`` is empty, when an unresolved non-root
    placeholder was seen, when any reachable iota does not span an active
    reduction axis (:func:`_active_reduction_axis_of_iota`), or when any
    spanned reduction axis appears more than once in ``tensor_index.shape``
    (for example, broadcasting ``hl.arange(rdim)`` onto two dimensions).  When
    every reachable iota spans an active reduction axis present at most once in
    the index tensor, each thread already holds its coordinate along those
    axes, so the per-thread atomic form addresses one element per active lane
    rather than repeating across an unrelated tile.
    """
    from ..compile_environment import CompileEnvironment

    if not iotas or unresolved_placeholder:
        return None
    axes: set[int] = set()
    for iota in iotas:
        block_id = _active_reduction_axis_of_iota(state, iota)
        if block_id is None:
            return None
        axes.add(block_id)
    if tensor_index is not None and state.fx_node is not None:
        env = CompileEnvironment.current()
        axis_counts: dict[int, int] = {}
        for size in tensor_index.shape:
            dim_block_id = env.resolve_block_id(size)
            if dim_block_id is None:
                continue
            dim_block_id = env.resolve_codegen_block_id(
                dim_block_id, state.codegen, state.fx_node.graph
            )
            if dim_block_id in axes:
                axis_counts[dim_block_id] = axis_counts.get(dim_block_id, 0) + 1
                if axis_counts[dim_block_id] > 1:
                    return None
    return axes


def _codegen_tensor_index_common_cute(
    cute_func: str,
    state: CodegenState,
    target: torch.Tensor,
    index: list[object],
    sem: ast.AST,
    value_exprs: list[ast.AST],
    keyword_names: list[str],
    callee: str,
    *,
    extra_predicates: list[str] | None = None,
) -> ast.AST | None:
    from ..compile_environment import CompileEnvironment
    from .emitters.memory_access import _cute_active_index_var

    fx_node = state.fx_node
    if fx_node is None or len(fx_node.args) < 2:
        return None
    fx_index = fx_node.args[1]
    if not isinstance(fx_index, (list, tuple)):
        return None
    if len(index) != 1 or len(fx_index) != 1:
        # A second component beside an arange keeps the generic per-thread
        # form from here, whose iota is the matcher's per-thread fold: not a
        # lowering of the tile-uniform index, unless every arange feeding a
        # component spans an active reduction axis disjoint from other
        # components' axes (``_active_reduction_axes_of_derived_iotas``).
        axis_blocks: set[int] = set()
        for component_val, component in zip(index, fx_index, strict=False):
            if not isinstance(component, torch.fx.Node):
                continue
            iotas, unresolved = _derived_iota_nodes(state, component)
            if not iotas:
                continue
            component_tensor = (
                component_val if isinstance(component_val, torch.Tensor) else None
            )
            component_blocks = _active_reduction_axes_of_derived_iotas(
                state, iotas, unresolved, component_tensor
            )
            if component_blocks is None or not component_blocks.isdisjoint(axis_blocks):
                raise exc.BackendUnsupported("cute", _DERIVED_ARANGE_INDEX)
            axis_blocks |= component_blocks
        return None
    tensor_index = index[0] if isinstance(index[0], torch.Tensor) else None
    index_node = fx_index[0]
    if not isinstance(index_node, torch.fx.Node):
        return None
    iota_node = _resolve_tensor_index_iota_node(state, index_node)
    if iota_node is None:
        iotas, unresolved = _derived_iota_nodes(state, index_node)
        if iotas:
            if (
                _active_reduction_axes_of_derived_iotas(
                    state, iotas, unresolved, tensor_index
                )
                is None
            ):
                raise exc.BackendUnsupported("cute", _DERIVED_ARANGE_INDEX)
        return None
    iota_val = iota_node.meta.get("val")
    if isinstance(iota_val, torch.Tensor) and iota_val.ndim == 1:
        tensor_index = iota_val
    if tensor_index is None or tensor_index.ndim != 1:
        return None
    iota_start = iota_node.kwargs.get("start", 0)
    iota_step = iota_node.kwargs.get("step", 1)
    if iota_step != 1 or not isinstance(iota_start, int):
        return _codegen_tensor_index_loop_common_cute(
            cute_func,
            state,
            target,
            tensor_index,
            index_node,
            sem,
            value_exprs,
            keyword_names,
            callee,
        )

    env = CompileEnvironment.current()
    block_id = env.resolve_block_id(tensor_index.shape[0])
    if block_id is None:
        return _codegen_tensor_index_loop_common_cute(
            cute_func,
            state,
            target,
            tensor_index,
            index_node,
            sem,
            value_exprs,
            keyword_names,
            callee,
        )
    block_id = env.resolve_codegen_block_id(block_id, state.codegen, fx_node.graph)
    if (index_var := _cute_active_index_var(state, block_id)) is None:
        return _codegen_tensor_index_loop_common_cute(
            cute_func,
            state,
            target,
            tensor_index,
            index_node,
            sem,
            value_exprs,
            keyword_names,
            callee,
        )

    tensor_name = state.device_function.tensor_arg(target).name
    resolved_kwargs = _resolve_cute_atomic_kwargs(cute_func, keyword_names)
    values_section = ", ".join(
        f"{actual}={{{intent}}}"
        for intent, actual in zip(keyword_names, resolved_kwargs, strict=True)
    )
    placeholders = dict(zip(keyword_names, value_exprs, strict=True))
    pointer = cute_coord_pointer_expr(
        tensor_name, [f"cutlass.Int32({iota_start}) + {index_var}"]
    )
    atomic_expr = expr_from_string(
        f"{callee}({pointer}, {values_section}, sem={{sem}})",
        sem=sem,
        **placeholders,
    )
    target_dtype = env.backend.dtype_str(target.dtype)
    site_predicates = [
        predicate
        for predicate in (
            _cute_tensor_index_leader_predicate(state, tensor_index),
            *(extra_predicates or []),
        )
        if predicate is not None
    ]
    return _guard_cute_atomic_expr(
        state,
        index,
        target_dtype,
        atomic_expr,
        extra_predicates=site_predicates,
        indexed_block_ids=_cute_atomic_indexed_blocks(state, index),
    )


def _codegen_tensor_index_loop_common_cute(
    cute_func: str,
    state: CodegenState,
    target: torch.Tensor,
    tensor_index: torch.Tensor,
    index_node: torch.fx.Node,
    sem: ast.AST,
    value_exprs: list[ast.AST],
    keyword_names: list[str],
    callee: str,
) -> ast.AST | None:
    from ..ast_extension import statement_from_string

    iota_node = _resolve_tensor_index_iota_node(state, index_node)
    if iota_node is None:
        return None
    # The index is an hl.arange from here on and the leader loop below is its
    # only lowering: a shape the loop cannot take declines instead of falling
    # through to the per-thread form, which repeats the atomic across the tile.
    fx_node = state.fx_node
    if fx_node is None or len(fx_node.users) > 0:
        raise exc.BackendUnsupported("cute", _USED_ARANGE_ATOMIC_RESULT)
    if tensor_index.ndim != 1:
        raise exc.BackendUnsupported("cute", _DERIVED_ARANGE_INDEX)
    extent = tensor_index.shape[0]
    start = iota_node.kwargs.get("start", 0)
    step = iota_node.kwargs.get("step", 1)
    if not all(isinstance(value, int) for value in (extent, start, step)):
        raise exc.BackendUnsupported("cute", _SYMBOLIC_ARANGE_INDEX)

    # The index is the same ``extent`` entries on every thread, so the loop
    # below is the tile program: one thread of the tile walks the entries
    # (``hl.arange(k)`` as an index).  The iota matcher's per-thread
    # coordinate (``indices_0 // 8`` for ``hl.arange(4)`` under a 32-row tile)
    # is not a lowering of it: every row thread would add, 8 per entry per
    # tile, and a partial tile past the buffer.
    from ..compile_environment import CompileEnvironment

    env = CompileEnvironment.current()
    host_function = HostFunction.current()
    indexed_values: list[ast.AST] = []
    value_arg_offset = 2
    for value_expr, _keyword_name in zip(value_exprs, keyword_names, strict=True):
        value_proxy = state.proxy_arg(value_arg_offset)
        value_arg_offset += 1
        if isinstance(value_proxy, torch.Tensor) and value_proxy.ndim == 1:
            # A host tensor is read per entry (or once, when it has one entry:
            # torch broadcasts it); a register tensor's elements live one per
            # thread and have no per-entry element here.
            if value_proxy not in host_function.tensor_to_origin:
                raise exc.BackendUnsupported(
                    "cute",
                    "an atomic indexed by hl.arange with a device tensor value: the "
                    "index is the same on every thread while the value's elements "
                    "live one per thread",
                )
            length = value_proxy.shape[0]
            if isinstance(length, int) and length == 1:
                entry = "0"
            elif (isinstance(length, int) and length == extent) or (
                isinstance(length, torch.SymInt) and env.known_equal(length, extent)
            ):
                entry = "_tensor_index_i"
            elif isinstance(length, torch.SymInt):
                # A dynamic length (every size is one under
                # ``static_shapes=False``) is read per entry, or once when the
                # call passes one entry: the select is a real branch in the
                # DSL, so the one-entry value is never read past its end.
                size_expr = state.device_function.tensor_size(value_proxy, 0).name
                entry = f"(_tensor_index_i if {size_expr} > 1 else 0)"
            else:
                raise exc.BackendUnsupported(
                    "cute",
                    f"an atomic indexed by hl.arange of {extent} entries with a "
                    f"value of length {length}: the value is read per entry, or "
                    "once when it has one",
                )
            tensor_arg = state.device_function.tensor_arg(value_proxy)
            # The element as a value of its dtype (the raw read of an unsigned
            # tensor is a signed one), then converted to the target's dtype,
            # as the operand of every other atomic is and as the reference
            # converts it: the DSL picks the signed or the unsigned
            # instruction of an atomic maximum or minimum by the operand's
            # type.
            read = cute_unsigned_read(f"{tensor_arg.name}[{entry}]", value_proxy.dtype)
            if value_proxy.dtype != target.dtype:
                read = cute_cast_text(
                    read, env.backend.dtype_str(target.dtype), value_proxy.dtype
                )
            indexed_values.append(expr_from_string(read))
            continue
        # A scalar (a Python or symbolic number) or a 0-d tensor is the one
        # value of every entry.
        if not (
            extent == 1
            or isinstance(
                value_proxy,
                (bool, int, float, torch.SymInt, torch.SymFloat, torch.SymBool),
            )
            or (isinstance(value_proxy, torch.Tensor) and value_proxy.ndim == 0)
        ):
            raise exc.BackendUnsupported(
                "cute",
                "an atomic indexed by hl.arange with a value of rank "
                f"{getattr(value_proxy, 'ndim', type(value_proxy).__name__)}: one "
                "value per entry or one for all is lowered",
            )
        indexed_values.append(value_expr)

    index_expr = expr_from_string(
        f"cutlass.Int32({start}) + cutlass.Int32({step}) * cutlass.Int32(_tensor_index_i)"
    )

    tensor_name = state.device_function.tensor_arg(target).name
    resolved_kwargs = _resolve_cute_atomic_kwargs(cute_func, keyword_names)
    values_section = ", ".join(
        f"{actual}={{{intent}}}"
        for intent, actual in zip(keyword_names, resolved_kwargs, strict=True)
    )
    placeholders = dict(zip(keyword_names, indexed_values, strict=True))
    # ``{index}``, the placeholder below, is the coordinate.
    pointer = cute_coord_pointer_expr(tensor_name, ["{index}"])
    atomic_expr = expr_from_string(
        f"{callee}({pointer}, {values_section}, sem={{sem}})",
        index=index_expr,
        sem=sem,
        **placeholders,
    )
    assert isinstance(atomic_expr, ast.expr)
    # The tile-uniform index covers no tile axis; the value's tile axes (a
    # host tensor has none) are the only ones the atomic varies along, so the
    # leader of every other launch axis issues the loop: the active ones, the
    # ghosts of exited loops and the argument-sized axes alike
    # (``_cute_unindexed_leader_axes``), pinned to the first lane of the
    # lane loops it does not vary along (``_cute_uniform_lane_vars``).
    covered_block_ids = _cute_atomic_value_tile_blocks(state)
    setattr(
        atomic_expr,
        HELION_ATOMIC_UNIFORM_LANES_ATTR,
        _cute_uniform_lane_vars(state, covered_block_ids),
    )
    setattr(
        atomic_expr,
        HELION_ATOMIC_ADD_VALUE_LANES_ATTR,
        _cute_added_value_lane_vars(state),
    )
    leader_axes = _cute_unindexed_leader_axes(state, covered_block_ids, atomic_expr)
    _cute_refuse_packed_leader(state, leader_axes)
    predicate_terms = [
        predicate
        for predicate in (
            _cute_active_mask_predicate(state, covered_block_ids),
            _cute_leader_predicate(leader_axes),
        )
        if predicate is not None
    ]
    predicate_expr = (
        ast.parse(" and ".join(predicate_terms), mode="eval").body
        if predicate_terms
        else None
    )
    inner = (
        ast.fix_missing_locations(
            ast.If(
                test=predicate_expr,
                body=[ast.Expr(value=atomic_expr)],
                orelse=[],
            )
        )
        if predicate_expr is not None
        else ast.Expr(value=atomic_expr)
    )
    loop = statement_from_string(f"for _tensor_index_i in range({extent}):\n    pass")
    assert isinstance(loop, ast.For)
    loop.body = [inner]
    state.codegen.add_statement(loop)
    return ast.Constant(value=None)


# The read-modify-write ops of ``hl.atomic_*`` on the CuTe backend: the
# ``cute.arch`` function, the positions of the value operands in the call's
# AST arguments (``target, index, *values, sem``) and the keyword names
# ``_resolve_cute_atomic_kwargs`` maps onto the live ``cute.arch`` signature.
_ATOMIC_RMW_FORMS: tuple[
    tuple[Callable[..., object], str, tuple[int, ...], tuple[str, ...]], ...
] = (
    (atomic_add, "atomic_add", (2,), ("val",)),
    (atomic_xchg, "atomic_exch", (2,), ("val",)),
    (atomic_and, "atomic_and", (2,), ("val",)),
    (atomic_or, "atomic_or", (2,), ("val",)),
    (atomic_xor, "atomic_xor", (2,), ("val",)),
    (atomic_max, "atomic_max", (2,), ("val",)),
    (atomic_min, "atomic_min", (2,), ("val",)),
    (atomic_cas, "atomic_cas", (2, 3), ("cmp", "val")),
)


def _atomic_value(state: CodegenState, position: int) -> object:
    """The value of an atomic at ``position``.  One rounding of float
    scalars for a float tensor is the float rounding, with no Int64 in
    between: a whole float from 2**63 is itself
    (``DeviceFunction.float_rounding_expr``)."""
    target = state.proxy_arg(0)
    if isinstance(target, torch.Tensor) and target.dtype.is_floating_point:
        text = state.device_function.float_rounding_expr(
            state.proxy_arg(position), state.ast_args[position]
        )
        if text is not None:
            return expr_from_string(text)
    return state.ast_args[position]


# The ``hl.atomic_*`` name of each ``cute.arch`` function, for messages.
_CUTE_ATOMIC_NAMES = {
    cute_func: operation.__name__ for operation, cute_func, *_ in _ATOMIC_RMW_FORMS
}


def _atomic_rmw_codegen(
    cute_func: str,
    value_positions: tuple[int, ...],
    keyword_names: tuple[str, ...],
) -> Callable[[CodegenState], ast.AST]:
    def codegen(state: CodegenState) -> ast.AST:
        if cute_func == "atomic_add":
            from .memory_ops import _try_codegen_tcgen05_row_reduction

            if (row_reduction := _try_codegen_tcgen05_row_reduction(state)) is not None:
                return row_reduction
        return _codegen_common_cute(
            cute_func,
            state,
            value_exprs=_to_ast_values(
                [_atomic_value(state, position) for position in value_positions]
            ),
            keyword_names=list(keyword_names),
        )

    return codegen


def _register_atomic_rmw_forms() -> None:
    for op, cute_func, value_positions, keyword_names in _ATOMIC_RMW_FORMS:
        _decorators.codegen(op, "cute")(
            _atomic_rmw_codegen(cute_func, value_positions, keyword_names)
        )


_register_atomic_rmw_forms()
