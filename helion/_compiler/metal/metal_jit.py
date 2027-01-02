"""@metal_jit — decorator that JIT-compiles a Python function to an MSL kernel.

Helion's codegen produces a Python function decorated with ``@metal_jit``.
The function body is Python-syntax Metal — valid Python AST that maps to
MSL C++.  Expressions come from Inductor's MetalOverrides, parsed by
``msl_expr`` (``metal.precise.sin``, ``c10.metal.max``,
``static_cast(float, x)``),
pointer ops from PointerIndexingStrategy (``tl.load``, ``tl.store``),
and thread indices from MetalBackend (``tgid[0]``, ``tid[0]``).

The decorator infers all metadata at runtime from the actual call arguments:
- **Tensor dtypes** → from ``arg.dtype`` (mapped via ``DTYPE_TO_METAL``)
- **Runtime scalars** → bound by value, an int as ``constant long&`` and a
  float as ``constant float&``, at the positions the launcher names; 0-dim
  tensors are read from their buffer
- **Block sizes** → read from module-level globals (``_BLOCK_SIZE_0 = 256``)

When the launcher calls ``metal_kernel.launch(...)`` with a signature it has
not seen, the kernel:
1. Parses the function source to recover the Python AST
2. Infers the MSL kernel signature from the actual args
3. Reads block sizes from the function's module globals
4. Translates the AST body to MSL C++ via the walker
5. Compiles via ``torch.mps.compile_shader``
6. Keeps the kernel function and the positions of its dispatched arguments,
   so a repeat launch is a lookup and a dispatch

``metal_kernel.capture(...)`` takes the same launch and runs steps 1 to 4
only: it returns the launch's MSL, grid and arguments
(:class:`~helion._compiler.metal.export.MetalLaunch`) without compiling or
dispatching anything.
"""

from __future__ import annotations

import ast
from collections import Counter
import contextlib
import contextvars
import dataclasses
import functools
import inspect
import itertools
from itertools import starmap
import math
import textwrap
import types
from typing import TYPE_CHECKING
from typing import cast
from typing import overload

import torch

from ... import exc
from ..runtime_tensor_guards import mps_allocator_owns
from ._constants import DTYPE_TO_METAL
from ._constants import FAST_MATH_GLOBAL
from ._constants import FLAT_TID
from ._constants import INDEX_32_GLOBAL
from ._constants import MAX_DIRECT_BUFFER_SLOTS
from ._constants import MAX_THREADGROUP_MEMORY_BYTES
from ._constants import NO_FP_CONTRACTION_GLOBAL
from ._constants import SIMD_WIDTH
from .buffer_overlap import _byte_bounds
from .buffer_overlap import lane_arg_relations
from .c10_helpers import c10_source
from .deferred_reduction import _assigned
from .deferred_reduction import _exposed
from .deferred_reduction import _reads
from .deferred_reduction import compensate_private_sums
from .deferred_reduction import defer_group_reductions
from .exact_bf16 import convert_exact_bf16_casts
from .exact_int_bf16 import integer_buffer_ranges
from .exact_int_bf16 import widen_exact_int_bf16
from .export import MetalArgument
from .export import MetalLaunch
from .fma_fusion import fuse_multiply_adds
from .fragment_mma import FRAGMENT_LOWERING
from .fragment_mma import LANE
from .fragment_mma import LANE_PREAMBLE
from .fragment_mma import PACKED_READ_PREAMBLE
from .fragment_mma import SHARE_PHASE
from .fragment_mma import SHARE_PREFIX
from .fragment_mma import TILE_COPY
from .fragment_mma import TILE_PREFIX
from .fragment_mma import is_fragment_acc
from .lane_fold import BF16_TRUNC
from .lane_fold import BF16_TRUNC_PREAMBLE
from .lane_fold import INSIDE_SLICE_GLOBAL
from .lane_fold import MASKED_LOAD
from .lane_fold import MSL_SCALAR_BYTES
from .lane_fold import is_lane_loop
from .lane_fold import jam_lanes_into_loops
from .lane_fold import names_in
from .lane_fold import pointer_base
from .lane_fold import tl_load
from .lane_fold import tl_store
from .lane_fold import unroll_lane_folds
from .lane_fold import widen_bfloat_lane_arrays
from .lane_index_fold import fold_lane_loops
from .lane_reduction import ALIAS_CHECKS_PREFIX
from .lane_reduction import INDEPENDENT_BUFFERS_PREFIX
from .lane_vectors import RUN_LOAD_AT
from .lane_vectors import RUN_LOADS
from .lane_vectors import RUN_PREAMBLE
from .lane_vectors import RUN_STORE
from .lane_vectors import VECTOR_ALIGNED
from .lane_vectors import VECTOR_LANES
from .lane_vectors import VECTOR_LOADS
from .lane_vectors import VECTOR_PREAMBLE
from .lane_vectors import VECTOR_STORE
from .lane_vectors import run_buffer
from .lane_vectors import vector_lane_accesses
from .lane_vectors import vector_straight_runs
from .loop_counter import COUNTER_STOPS_PREFIX
from .loop_counter import SMALL_STOP
from .masked_branch import branch_masked_steps
from .metal_launcher import check_grid
from .mpp_lines import EXCHANGE_BYTES_GLOBAL
from .mpp_lines import LINE_EXCHANGE
from .mpp_lines import defer_line_sums
from .mpp_lines import read_globals as read_line_globals
from .mpp_matmul import ACC
from .mpp_matmul import INVARIANT_VIEWS_GLOBAL
from .mpp_matmul import MARKER_PREFIX
from .mpp_matmul import REG_RUN
from .mpp_matmul import RUN
from .mpp_matmul import RUNTIME_STRIDES_GLOBAL
from .mpp_matmul import SLOT_TYPE_GLOBAL_PREFIX
from .mpp_matmul import call_name
from .mpp_matmul import run_operand
from .mpp_matmul import run_spaces
from .mpp_matmul import stride_hint
from .mpp_registers import GRID_TILE
from .mpp_registers import LANE as REGISTER_LANE
from .mpp_registers import REGISTER_LOWERING
from .mpp_registers import grid_tiles
from .mpp_support import mpp_preamble
from .msl_ast_walker import BF16_MASKED_LOAD_PREAMBLE
from .msl_ast_walker import MASKED_LOAD_PREAMBLE
from .msl_ast_walker import EmitState
from .msl_ast_walker import _emit_stmts
from .msl_ast_walker import index_quotients
from .msl_ast_walker import read_only_buffers
from .msl_ast_walker import select_masked_loads
from .msl_expr import PHILOX_UNIFORM
from .msl_expr import _is_cast
from .msl_expr import is_atomic_add
from .msl_phases import PHASE_ACCESS_GLOBAL
from .msl_phases import PHASE_PREAMBLE
from .msl_phases import PHASE_STATE_GLOBAL
from .msl_phases import REPEATED_READS_GLOBAL
from .msl_phases import SITE_DIMS_GLOBAL
from .msl_phases import coherent_alias_types
from .msl_phases import coherent_buffers
from .msl_phases import coherent_param_prologue
from .msl_phases import uses_phases
from .msl_phases import vector_coherent_loads
from .msl_reduction import COMPENSATED_SUM
from .msl_reduction import GROUP_PATHS
from .msl_reduction import REDUCTION_NAMESPACE
from .msl_reduction import REDUCTION_PREAMBLE
from .msl_reduction import SINGLE_SCOPE_COMPENSATED_SUM
from .msl_reduction import SUPPORTED_REDUCTIONS
from .msl_reduction import UNIFORM_PREAMBLE
from .msl_reduction import compensated_reduction_preamble
from .multi_root import is_marker_call
from .online_softmax import ONLINE_SOFTMAX_GLOBAL
from .online_softmax import defer_online_softmax
from .online_softmax import fuse_online_softmax
from .operand_elements import SIMDGROUP
from .operand_elements import SPLIT_BUFFER
from .operand_elements import kernel_constants
from .random_ops import PHILOX_UNIFORM_PREAMBLE
from .reduction import LAUNCH_DIM_VARS
from .reduction import RED_SITE_GLOBAL_PREFIX
from .reduction import TG_BUFFER_GLOBAL_PREFIX
from .reduction import group_path
from .reduction import group_scratch_slots
from .slice_epilogue import distribute_slice_epilogue
from .staged_stores import STAGE_FLUSH
from .staged_stores import STAGE_HELPERS
from .staged_stores import STAGE_PREAMBLE
from .staged_stores import stage_lane_stores
from .strict_row_scan import CountedPair
from .strict_row_scan import canonical_tail_max_load
from .strict_row_scan import match_counted_pair
from .ticketed_phases import serialize_tiles
from .tile_completion import TILE_COMPLETION_GLOBAL
from .tile_sharing import share_tiles
from .tile_stash import TILE_STASH_GLOBAL
from .tile_stash import element_bytes as stash_element_bytes
from .tile_stash import stash_tile_loads
from .topk import TOPK_PREAMBLE
from .topk import TOPK_SITE_GLOBAL_PREFIX
from .topk import Layout as TopkLayout
from .topk import Site as TopkSite
from .topk import check_scratch as check_topk_scratch
from .topk import layout as topk_layout
from .topk import site_msl
from .topk import site_scratch_slots as topk_scratch_slots

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence
    from typing import TypeAlias

    #: A launch plan: the kernel function, the positions of the arguments it
    #: binds and the MSL it was compiled from.
    LaunchPlan: TypeAlias = tuple[Callable[..., object], tuple[int, ...], str]

#: The MSL type each runtime scalar's Python type binds as.  torch binds a
#: Python int as 8 bytes and a float as 4.
_RUNTIME_SCALAR_TYPES: dict[type, str] = {int: "long", float: "float"}
_NO_SCALARS: Mapping[str, str] = types.MappingProxyType({})
_NOTHING_APART: Mapping[str, frozenset[str]] = types.MappingProxyType({})

#: The arguments each shader dispatch binds, one list per launch, while
#: :func:`recording_dispatches` is active.
_DISPATCHES: contextvars.ContextVar[list[list[object]] | None] = contextvars.ContextVar(
    "helion_metal_dispatches", default=None
)


@contextlib.contextmanager
def recording_dispatches() -> Iterator[list[list[object]]]:
    """Record the arguments every ``@metal_jit`` launch binds while active: the
    autotuner's timer proves from them which kernel queued before a call the
    call's shaders run after (``autotune._Session``)."""
    seen: list[list[object]] = []
    token = _DISPATCHES.set(seen)
    try:
        yield seen
    finally:
        _DISPATCHES.reset(token)


@overload
def metal_jit(fn: Callable[..., object], /) -> _MetalKernel: ...


@overload
def metal_jit(
    *, metadata: dict[str, object]
) -> Callable[[Callable[..., object]], _MetalKernel]: ...


def metal_jit(
    fn: Callable[..., object] | None = None,
    /,
    *,
    metadata: dict[str, object] | None = None,
) -> _MetalKernel | Callable[[Callable[..., object]], _MetalKernel]:
    """JIT-compile a Python function to MSL with its own wrapper metadata."""
    if fn is not None:
        return _MetalKernel(fn)
    return functools.partial(_MetalKernel, metadata=metadata)


class _MetalKernel:
    """Wrapped Metal kernel that translates Python AST to MSL on first call."""

    def __init__(
        self, fn: Callable[..., object], *, metadata: dict[str, object] | None = None
    ) -> None:
        self._fn = fn
        self._metadata = fn.__globals__ if metadata is None else metadata
        self._name = fn.__name__
        self.msl_source: str | None = None
        #: The plan of each launch signature, by its key.
        self._plans: dict[tuple[object, ...], LaunchPlan] = {}
        self._keys_overlaps: bool | None = None
        #: Whether a shader of the kernel has moved straight-line runs
        #: (``MSLKernel.straight_runs``): its plans key on the facts the runs
        #: rest on from then on (:meth:`_run_facts`), the first one too.
        self._keys_runs = False
        self._keys_masked = False
        self._keys_tiles: bool | None = None
        #: The threadgroup's ``(x, y, z)`` layout where the launch dispatches
        #: its threads as one row (:meth:`lay_out`), else None.
        self._layout: tuple[int, int, int] | None = None
        #: The persistent counters of a per-tile phased launch, by device
        #: and MPS stream (``metal_launcher.tile_counters``).
        self.tile_counters: dict[tuple[str, int | None], torch.Tensor] = {}
        #: The last launch's grid, threadgroup and threads: a repeat launch
        #: of one grid skips its check and arithmetic.
        self._dims: (
            tuple[tuple[int, ...], tuple[int, int, int], tuple[int, int, int]] | None
        ) = None

    @property
    def fn_globals(self) -> dict[str, object]:
        """The module's globals, including late-bound launcher diagnostics."""
        return self._fn.__globals__

    def capture(
        self,
        grid: tuple[int, ...],
        block_dims: tuple[int, int, int],
        args: tuple[object, ...],
        by_value: tuple[int, ...],
    ) -> MetalLaunch:
        """Describe the launch as data, without compiling or dispatching it.

        Native grid and binding limits are checked at launch, not here: an
        exporter binds the launch its own way and checks its own limits
        (``MetalLaunch.to_mlx`` binds no runtime scalar, but binds the input
        shapes that sizes read at run time come from).
        """
        gx, gy, gz = (*grid, 1, 1)[:3]
        _check_runtime_scalars(args, by_value)
        msl = self._msl(args, by_value, block_dims)
        names = self._param_names
        written, read = _buffer_access(self._fn_def().body, names)
        shared = {i for group in _shared_storage(args) for i in group}
        params = {p.name: p for p in msl.params}
        # A phased launch's ticket counters are written, through atomics,
        # and their contents read only as the zeros each call starts from.
        counters = self._metadata.get(PHASE_STATE_GLOBAL)
        # The phases that read and that store to each of its tensor arguments.
        access = cast(
            "dict[str, tuple[tuple[int, ...], tuple[int, ...]]]",
            self._metadata.get(PHASE_ACCESS_GLOBAL, {}),
        )
        # A per-tile launch's counters are the kernel's own, kept for its
        # later launches (``metal_launcher.tile_counters``): a capture gets
        # zeros of its own, which nothing it does can carry back.
        args = tuple(
            torch.zeros_like(arg)
            if name == counters and isinstance(arg, torch.Tensor)
            else arg
            for name, arg in zip(names, args, strict=True)
        )
        return MetalLaunch(
            name=self._name,
            source=msl.render(),
            grid=(gx, gy, gz),
            threadgroup=block_dims,
            arguments=tuple(
                MetalArgument(
                    name=name,
                    value=arg,
                    binding=(
                        "baked"
                        if name not in params
                        else "scalar"
                        if params[name].by_value
                        else "buffer"
                    ),
                    written=name in written or name == counters,
                    read=name in read and name != counters,
                    shares_storage=i in shared,
                    counters=name == counters,
                    handed_on=_handed_on(*access.get(name, ((), ()))),
                )
                for i, (name, arg) in enumerate(zip(names, args, strict=True))
            ),
            msl=msl,
        )

    def launch(
        self,
        grid: tuple[int, ...],
        block_dims: tuple[int, int, int],
        args: tuple[object, ...],
        by_value: tuple[int, ...],
    ) -> None:
        """Dispatch ``grid`` threadgroups of ``block_dims`` threads on ``args``.

        ``by_value`` holds the positions of the runtime scalars.
        """
        dims = self._dims
        if dims is not None and dims[0] == grid and dims[1] == block_dims:
            threads = dims[2]
        else:
            gx, gy, gz = _grid_dims(grid)
            bx, by, bz = block_dims
            threads = (gx * bx, gy * by, gz * bz)
            # One tuple, so that a concurrent launch reads a whole entry.
            self._dims = (grid, block_dims, threads)
        keys_runs = self._keys_runs
        keys_masked = self._keys_masked
        key = self._launch_key(block_dims, args, by_value, keys_runs=keys_runs)
        plan = self._plans.get(key)
        if plan is None:
            plan = self._plan(block_dims, args, by_value)
            if self._keys_runs != keys_runs or self._keys_masked != keys_masked:
                # The first shader that needs extra facts is itself stored
                # under those facts. Both flags only ever turn on.
                key = self._launch_key(
                    block_dims, args, by_value, keys_runs=self._keys_runs
                )
            self._plans[key] = plan
        fn, dispatched, _ = plan
        # The dispatched positions ascend, so as many as there are arguments
        # are all of them.
        bound = args if len(dispatched) == len(args) else [args[i] for i in dispatched]
        if (seen := _DISPATCHES.get()) is not None:
            seen.append(list(bound))
        fn(*bound, threads=threads, group_size=block_dims)

    def _launch_key(
        self,
        block_dims: tuple[int, int, int],
        args: tuple[object, ...],
        by_value: tuple[int, ...],
        *,
        keys_runs: bool,
    ) -> tuple[object, ...]:
        """The key of a launch's plan: :meth:`_plan_key`, then the facts of
        the arguments that this kernel's shader also depends on, from
        :func:`_launch_facts` where it covers the call and from the walks of
        the arguments otherwise; ``keys_runs`` adds the facts of shaders
        with straight-line runs (:meth:`_run_facts`)."""
        relations = self._plan_keys_relations or self._keys_masked
        atomic = self._has_atomic_add
        owned = relations or atomic or keys_runs
        overlaps = self._overlaps_matter()
        facts = _launch_facts(args, by_value, owned=owned)
        if facts is None:
            key = self._plan_key(block_dims, args, by_value, overlaps)
            overlapping = None
        else:
            entries, shared = facts
            # Byte ranges only for a key that reads them.
            overlapping = (
                _overlapping(args, shared) if shared and (overlaps or owned) else ()
            )
            key = (block_dims, *entries, shared, overlapping if overlaps else ())
        if relations:
            # On buffers PyTorch's allocator owns, the pairs that may overlap
            # are the intersecting views of one buffer, each proven.
            key = (
                *key,
                lane_arg_relations(args)
                if overlapping is None
                else tuple((i, j, True) for i, j in overlapping),
            )
        if atomic:
            # The atomic alias check runs when a plan is made: a plan cached
            # for disjoint arguments must not serve overlapping ones.
            key = (*key, _atomic_overlaps(args) if overlapping is None else overlapping)
        if self._may_replay_visible_max:
            # Binding a constant address-space pointer at a nonzero buffer
            # offset imposes extra API alignment constraints. Only specialize
            # base pointers; a warmed shader must not survive a view rebind.
            key = (*key, tuple(_constant_base(arg) for arg in args))
        if self._completes_tiles():
            key = (*key, tuple(_overlaps_itself(arg) for arg in args))
        if self._keys_spans:
            key = (*key, _spans_fit(args))
        if self._wide_lane_loads:
            key = (*key, self._narrow_loads(args))
        if by_value and self._counter_stops:
            key = (*key, self._small_stops(args, by_value))
        # Straight-line runs move accesses only between buffers apart and read
        # vectors only of buffers wide enough (``_generate_msl_kernel``).
        if keys_runs:
            if overlapping is None:
                key = (*key, *self._run_facts(args))
            else:
                names = self._param_names
                key = (
                    *key,
                    frozenset(names[i] for pair in overlapping for i in pair),
                    _wide(names, args),
                )
        return key

    @functools.cached_property
    def _wide_lane_loads(self) -> tuple[int, ...]:
        """Only check storage sizes for loads using wide lane coordinates.

        A device loop can add each lane to its origin in ulong and convert
        back to long for the mask. This is a profitability filter, not the
        proof that the address fits.
        """
        fn = self._fn_def()
        wide = {
            target.id
            for stmt in ast.walk(fn)
            if isinstance(stmt, ast.Assign)
            and _is_cast(stmt.value, "long")
            and any(
                isinstance(n, ast.Call) and _is_cast(n, "ulong")
                for n in ast.walk(stmt.value)
            )
            for target in stmt.targets
            if isinstance(target, ast.Name)
        }
        if not wide:
            return ()
        buffers = read_only_buffers(fn.body, frozenset(self._param_names))
        loads = {
            pointer_base(load.args[0])
            for node in ast.walk(fn)
            if (load := tl_load(node)) is not None
            and any(
                isinstance(n, ast.Name) and n.id in wide for n in ast.walk(load.args[0])
            )
        }
        return tuple(
            i
            for i, name in enumerate(self._param_names)
            if name in buffers and name in loads
        )

    def _narrow_loads(self, args: tuple[object, ...]) -> frozenset[str]:
        """Native launches only. A valid load from the start of a storage
        of at most 2**32 elements has a nonnegative offset that fits uint.
        Count storage, not numel: a small strided view can span more.
        """
        return frozenset(
            self._param_names[i]
            for i in self._wide_lane_loads
            if (type(arg := args[i]) is _TENSOR or type(arg) is _PARAMETER)
            and _constant_base(arg)
            and _extent(arg) <= 2**32
        )

    @functools.cached_property
    def _counter_stops(self) -> tuple[int, ...]:
        return cast(
            "tuple[int, ...]",
            self._metadata.get(f"{COUNTER_STOPS_PREFIX}{self._name}", ()),
        )

    def _small_stops(
        self, args: tuple[object, ...], by_value: tuple[int, ...]
    ) -> tuple[int, ...]:
        """Only native launches can guard a scalar stop. Captures can be
        exported with different runtime sizes and keep the general loop."""
        return tuple(
            i
            for i in self._counter_stops
            if i in by_value
            and type(value := args[i]) is int
            and 0 <= value <= SMALL_STOP
        )

    @functools.cached_property
    def _lane_alias_checks(self) -> tuple[tuple[str, str, bool], ...]:
        """The pairs the launch checks (``lane_reduction.record_alias_checks``)."""
        return cast(
            "tuple[tuple[str, str, bool], ...]",
            self._metadata.get(f"{ALIAS_CHECKS_PREFIX}{self._name}", ()),
        )

    def _run_facts(self, args: tuple[object, ...]) -> tuple[object, ...]:
        """The plan key's entries for a kernel whose shaders move straight-line
        runs (``_keys_runs``): which arguments may overlap and which hold a
        vector."""
        names = self._param_names
        return _possible_overlaps(names, args), _wide(names, args)

    @functools.cached_property
    def _has_atomic_add(self) -> bool:
        return any(is_atomic_add(node) for node in ast.walk(self._fn_def()))

    @functools.cached_property
    def _keys_spans(self) -> bool:
        """Whether the shader depends on whether the tensors' spans fit 32
        bits (:func:`_spans_fit`): a kernel indexed in 32 bits whose stepped
        form offsets its views in 32 bits where they do."""
        return self._metadata.get(INDEX_32_GLOBAL) is True and _stepped_runs(
            self._fn_def().body
        )

    @functools.cached_property
    def _has_lane_loops(self) -> bool:
        """Whether the body has lane loops: their vector runs store into, and
        read lanes at a safe index of, only buffers the call proves apart
        (``lane_vectors``)."""
        return any(
            isinstance(loop, ast.For) and is_lane_loop(loop)
            for loop in ast.walk(self._fn_def())
        )

    @functools.cached_property
    def _plan_keys_relations(self) -> bool:
        """Whether a launch plan keys on which buffers the call proves apart
        (``buffer_overlap.lane_arg_relations``), so the shader may depend on
        them. Scalar masked loads that need the same facts add them from
        the first such shader on (``_keys_masked``). A kernel that
        keeps a masked load's slice positions (``INSIDE_SLICE_GLOBAL``)
        keys on them too: a masked-off lane reads along its slice, not
        only at element 0."""
        return (
            self._keys_lane_relations
            or self._may_replay_visible_max
            or self._has_lane_loops
            or bool(_read_inside_slices(self._metadata))
            # The tile stash keeps a tensor's loads only where the call
            # proves it apart (``tile_stash``).
            or self._metadata.get(TILE_STASH_GLOBAL) is True
        )

    @functools.cached_property
    def _keys_lane_relations(self) -> bool:
        """Whether the shader depends on which buffers the call proves apart
        (``buffer_overlap.lane_arg_relations``): it checks pairs at launch,
        or may hand a slice epilogue's positions to thread owners
        (:func:`distribute_slice_epilogue`, only on a ``slice_lane_`` loop)."""
        return bool(self._lane_alias_checks) or any(
            isinstance(node, ast.For)
            and isinstance(node.target, ast.Name)
            and node.target.id.startswith("slice_lane_")
            for node in ast.walk(self._fn_def())
        )

    @functools.cached_property
    def _may_replay_visible_max(self) -> bool:
        # Replays specialize on the same conservative overlap relation as
        # lane checks, including unclassified distinct MTLBuffer handles.
        return (
            self._overlaps_matter()
            and self._metadata.get(FAST_MATH_GLOBAL) is not True
            and any(
                isinstance(node, ast.Call)
                and ast.unparse(node.func) == f"{REDUCTION_NAMESPACE}.group_max"
                for stmt in self._fn_def().body
                if isinstance(stmt, ast.For)
                for node in ast.walk(stmt)
            )
        )

    def _overlaps_matter(self) -> bool:
        """Whether legacy repeated-update checks use storage-relative overlap."""
        if self._keys_overlaps is None:
            self._keys_overlaps = REPEATED_READS_GLOBAL in self._metadata
        return self._keys_overlaps

    def _completes_tiles(self) -> bool:
        """Whether the kernel's barrier completes per tile
        (``TILE_COMPLETION_GLOBAL``): its shader then depends on whether an
        argument's view overlaps itself too (:func:`_shares_tile_buffers`)."""
        if self._keys_tiles is None:
            self._keys_tiles = TILE_COMPLETION_GLOBAL in self._metadata
        return self._keys_tiles

    def lay_out(self, layout: tuple[int, int, int] | None) -> None:
        """Record that each launch dispatches the threadgroup's threads as
        one row, which the kernel lays out as ``layout``
        (``search_surface.METAL_FLAT_THREADGROUP``; the launcher's
        ``_thread_layout``), or, None, as the launch's own threadgroup.  A
        kernel's config fixes it, so it never changes once a plan exists."""
        if layout != self._layout:
            assert not self._plans, (self._layout, layout)
            self._layout = layout

    @staticmethod
    def _plan_key(
        block_dims: tuple[int, int, int],
        args: tuple[object, ...],
        by_value: tuple[int, ...],
        overlaps: bool = True,
    ) -> tuple[object, ...]:
        """Everything the compiled shader depends on besides the body: block
        dims, tensor dtypes, ranks, emptiness, which tensors share storage
        and, where the shader depends on it (``overlaps``,
        :meth:`_overlaps_matter`), which of them overlap in memory (the
        call-time refusal of an in-place update through two names,
        :func:`_reject_aliased_updates`, runs when a plan is made), and baked
        non-tensor values.  Runtime scalars contribute only their type: they
        bind by value (:data:`_RUNTIME_SCALAR_TYPES`) instead of being baked
        into the shader, so a new value reuses the compiled kernel."""
        shared = _shared_storage(args)
        return (
            block_dims,
            *[
                (arg.dtype, arg.ndim, arg.numel() > 0)
                if isinstance(arg, torch.Tensor)
                else type(arg)
                if i in by_value
                else (type(arg), arg)
                for i, arg in enumerate(args)
            ],
            shared,
            _overlapping(args, shared) if overlaps else (),
        )

    def _plan(
        self,
        block_dims: tuple[int, int, int],
        args: tuple[object, ...],
        by_value: tuple[int, ...],
    ) -> LaunchPlan:
        """Compile the kernel for a new launch signature.

        Returns the kernel function, the positions of the arguments it
        binds (tensors as buffers and runtime scalars by value, in launch
        order, which is the order ``_generate_msl_kernel`` numbers their
        slots in) and the MSL it was compiled from.
        """
        _check_runtime_scalars(args, by_value)
        lib, source = self._compile(args, by_value, block_dims)
        try:
            fn = getattr(lib, self._name)
        except RuntimeError:
            # Building the pipeline runs Apple's shader compiler, which can
            # fail on a compensated sum's pair combine (an XPC failure on an
            # M4 Pro): launch the render without the pair, as when the pair
            # cannot be planned.  Nothing else is retried: a render without
            # the pair would be the same shader, and a library that does not
            # build (``_compile``) is an error in the MSL itself.
            if f"{REDUCTION_NAMESPACE}::{COMPENSATED_SUM}" not in source:
                raise
            lib, source = self._compile(
                args, by_value, block_dims, compensate_sums=False
            )
            fn = getattr(lib, self._name)
        dispatched = tuple(
            i
            for i, arg in enumerate(args)
            if i in by_value or isinstance(arg, torch.Tensor)
        )
        return fn, dispatched, source

    def _compile(
        self,
        args: tuple[object, ...],
        by_value: tuple[int, ...],
        block_dims: tuple[int, int, int],
        *,
        compensate_sums: bool = True,
    ) -> tuple[object, str]:
        """Translate the function body to MSL for ``args`` and compile it.

        Returns the library and its source, which this launch reads rather
        than ``msl_source``: another launch's plan may replace that."""
        msl = self._msl(
            args,
            by_value,
            block_dims,
            compensate_sums=compensate_sums,
            narrow_loads=self._narrow_loads(args),
            small_stops=frozenset(
                self._param_names[i] for i in self._small_stops(args, by_value)
            ),
        )
        # Exports such as MLX bind no runtime scalar; only enforce the full
        # binding count for a native launch.
        if len(msl.params) > MAX_DIRECT_BUFFER_SLOTS:
            raise exc.BackendUnsupported(
                "metal",
                f"kernel {msl.name!r} requires {len(msl.params)} direct buffer "
                f"slots, but Metal has {MAX_DIRECT_BUFFER_SLOTS} "
                f"(indices 0-{MAX_DIRECT_BUFFER_SLOTS - 1}); "
                "split this kernel into smaller launches",
            )
        if msl.straight_runs:
            # Only ever set: a concurrent compile without runs can't clear it.
            self._keys_runs = True
        if msl.checks_masked and not self._plan_keys_relations:
            self._keys_masked = True
        source = msl.render()
        self.msl_source = source
        return torch.mps.compile_shader(source), source  # type: ignore[attr-defined]

    def _msl(
        self,
        args: tuple[object, ...],
        by_value: tuple[int, ...],
        block_dims: tuple[int, int, int],
        *,
        compensate_sums: bool = True,
        small_stops: frozenset[str] = frozenset(),
        narrow_loads: frozenset[str] = frozenset(),
    ) -> MSLKernel:
        """Translate the function body to MSL for ``args``; without
        ``compensate_sums``, without the (high, low) pair carries and their
        collectives (a proved row scan's exp-sum keeps its Kahan carry)."""
        param_names = self._param_names
        apart: dict[str, frozenset[str]] = {}
        repeated: set[frozenset[str]] = set()
        if self._keys_lane_relations:
            # The relation binding and the plan key use: a pair the call
            # proves apart is absent, one whose bytes overlap maps to True,
            # one it can't tell apart (MPS storage the allocator does not
            # vouch for) to False.
            relations = {
                frozenset((param_names[i], param_names[j])): proven
                for i, j, proven in lane_arg_relations(args)
            }
            for written, other, strict in self._lane_alias_checks:
                proven = relations.get(frozenset((written, other)))
                if proven:
                    raise exc.BackendUnsupported(
                        "metal",
                        f"{written} overlaps {other} in memory, which this "
                        "shader's schedule needs apart; pass disjoint tensors",
                    )
                if proven is not None and strict:
                    raise exc.BackendUnsupported(
                        "metal",
                        f"{written} may share memory with {other}, which this "
                        "shader's schedule needs apart: "
                        + (
                            "their MPS storage is not one PyTorch's allocator "
                            "owns; pass tensors PyTorch allocated"
                            if getattr(torch._C, "_mps_host_alias_storage", None)
                            is not None
                            else "this Torch has no check of which MPS storage "
                            "PyTorch's allocator owns"
                        ),
                    )
                if proven is False:
                    # A repeated store loop on unclassified buffers. Restore
                    # statement order across its lanes wherever LaneJam can.
                    repeated.add(frozenset((written, other)))
            tensors = [
                name
                for name, arg in zip(param_names, args, strict=True)
                if isinstance(arg, torch.Tensor)
            ]
            apart = {
                name: frozenset(
                    other
                    for other in tensors
                    if other != name and frozenset((name, other)) not in relations
                )
                for name in tensors
            }

        def render(*, compensate_sums: bool) -> MSLKernel:
            return _generate_msl_kernel(
                kernel_name=self._name,
                body_stmts=self._fn_def().body,
                param_names=param_names,
                args=args,
                fn_globals=self._metadata,
                required_threads_per_threadgroup=block_dims,
                by_value={
                    param_names[i]: _RUNTIME_SCALAR_TYPES[type(args[i])]
                    for i in by_value
                },
                apart=apart,
                repeated=frozenset(repeated),
                small_stops=small_stops,
                narrow_loads=narrow_loads,
                compensate_sums=compensate_sums,
                layout=self._layout,
            )

        if not compensate_sums:
            return render(compensate_sums=False)
        try:
            return render(compensate_sums=True)
        except _PairOptimizationUnavailable:
            # Retry the same launch from a fresh AST, preserving its scalar
            # schedule (including any old strided-to-masked budget choice).
            return render(compensate_sums=False)

    def _fn_def(self) -> ast.FunctionDef:
        """The function's AST, parsed again on each call: the translation
        rewrites the statements it is given."""
        return next(
            node
            for node in ast.walk(ast.parse(self._source))
            if isinstance(node, ast.FunctionDef)
        )

    @functools.cached_property
    def _source(self) -> str:
        return textwrap.dedent(inspect.getsource(self._fn))

    @functools.cached_property
    def _param_names(self) -> list[str]:
        return [a.arg for a in self._fn_def().args.args]


def _grid_dims(grid: tuple[int, ...]) -> tuple[int, int, int]:
    """``grid`` as three threadgroup counts, refusing an x count of
    more than ``metal_launcher.MAX_GRID_X`` (``check_grid``)."""
    gx, gy, gz = (*grid, 1, 1)[:3]
    check_grid(gx)
    return gx, gy, gz


def _check_runtime_scalars(args: tuple[object, ...], by_value: tuple[int, ...]) -> None:
    for i in by_value:
        if type(args[i]) not in _RUNTIME_SCALAR_TYPES:
            raise exc.BackendUnsupported(
                "metal",
                f"runtime scalar argument {i} is a {type(args[i]).__name__}; "
                "Metal binds runtime scalars as int or float",
            )


def _buffer_access(
    body_stmts: list[ast.stmt], param_names: list[str]
) -> tuple[set[str], set[str]]:
    """The parameters the body writes and the ones it reads.  A buffer is
    written through the base pointer of a ``tl.store(buf + offset, ...)``,
    of a run's vector store (``lane_vectors``) or of a staged flush
    (``staged_stores``), the ways the generated
    code writes one (``msl_ast_walker``) but for a phased launch's ticket
    counters, which its atomics update (:meth:`_MetalKernel.capture` marks
    those); a run's alignment check names it without an access, and any
    other use of its name reads it.  An atomic add reads and writes its
    buffer."""
    params = set(param_names)
    stores: Counter[str] = Counter()
    unread: Counter[str] = Counter()
    named: Counter[str] = Counter()
    atomics: set[str] = set()
    for node in ast.walk(ast.Module(body=body_stmts, type_ignores=[])):
        if isinstance(node, ast.Name) and node.id in params:
            named[node.id] += 1
        elif (store := tl_store(node)) is not None:
            if (base := pointer_base(store.args[0])) in params:
                assert base is not None
                stores[base] += 1
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in (VECTOR_STORE, RUN_STORE, STAGE_FLUSH, VECTOR_ALIGNED)
            and isinstance(base := run_buffer(node.args[0]), ast.Name)
            and base.id in params
        ):
            (unread if node.func.id == VECTOR_ALIGNED else stores)[base.id] += 1
        elif is_atomic_add(node):
            if (base := pointer_base(node.args[0])) in params:
                assert base is not None
                atomics.add(base)
    return set(stores) | atomics, {
        name for name in named if named[name] > stores[name] + unread[name]
    }


@dataclasses.dataclass(frozen=True)
class MSLParam:
    """A bound kernel parameter: a buffer (``device half* x``) or a runtime
    scalar bound by value (``constant long& n``)."""

    space: str
    type: str
    name: str
    by_value: bool

    def decl(self) -> str:
        return f"{self.space} {self.type}{'&' if self.by_value else '*'} {self.name}"

    def baked(self, value: object) -> str:
        """A by-value scalar's declaration with ``value`` baked in, for a
        runtime that binds buffers only."""
        assert self.by_value
        literal = (
            _float_literal(float(value))  # type: ignore[arg-type]
            if self.type == "float"
            else str(int(value))  # type: ignore[call-overload]
        )
        return f"const {self.type} {self.name} = {literal};"


@dataclasses.dataclass(frozen=True)
class MSLKernel:
    """One kernel's MSL, in the parts that its renderings arrange: the
    ``kernel void`` torch compiles (:meth:`render`), and the forms other
    runtimes take (``export.py``)."""

    name: str
    #: File scope: includes and helpers, then the ``constant`` tables.
    preamble: tuple[str, ...]
    tables: tuple[str, ...]
    #: The bound parameters, in buffer-slot order, then the position
    #: attributes: ``(type, name, attribute)``.
    params: tuple[MSLParam, ...]
    attributes: tuple[tuple[str, str, str], ...]
    #: ``[[required_threads_per_threadgroup]]``, when the launch fixes it.
    threads: tuple[int, int, int] | None
    #: Kernel scope, each line indented by 4: the host values the launch
    #: bakes into the source, ``(name, declaration)``; the other
    #: declarations before the body (block sizes, launch dims, reduction
    #: sites); then the threadgroup arrays ``(type, name, slots)``, then the
    #: body.
    constexprs: tuple[tuple[str, str], ...]
    prologue: tuple[str, ...]
    scratch: tuple[tuple[str, str, int], ...]
    body: tuple[str, ...]
    #: The buffers the body reads through a ``device`` pointer
    #: (``EmitState.device_views``), which a runtime that binds small inputs
    #: in ``constant`` memory, as MLX does, cannot run.
    device_views: frozenset[str]
    #: The threadgroup arrays the body stores four elements at a time
    #: (``EmitState.vector_tiles``) or reads 8 bytes at a time (a staged
    #: store's tile, ``staged_stores``), declared aligned to 16 bytes.
    aligned: frozenset[str] = frozenset()
    #: The buffers a straight-line run reads a vector of at element 0 where
    #: its mask doesn't hold (``lane_vectors.RUN_LOAD_AT``): each holds that
    #: many elements at every size the kernel runs at.
    vector_reads: frozenset[str] = frozenset()
    #: Whether the body moves straight-line runs or stages byte stores, which
    #: rest on the arguments' overlaps and sizes (``_MetalKernel._keys_runs``).
    straight_runs: bool = False
    #: Whether selecting a scalar masked load depends on launch-time aliasing.
    checks_masked: bool = False
    #: The baked integer arguments the vector passes read the values of,
    #: each with the modulus its value keeps at every size the kernel runs
    #: at: 0 where a step of a moved access, or of another access of a moved
    #: run's base, is the value; four where a moved run's alignment reads it
    #: (``lane_vectors``). An export guards them.
    baked_reads: tuple[tuple[str, int], ...] = ()

    def scratch_decl(self, t: str, n: str, slots: int) -> str:
        """The declaration of the threadgroup array ``n``."""
        align = " __attribute__((aligned(16)))" if n in self.aligned else ""
        return f"threadgroup {t} {n}[{slots}]{align};"

    def render(self) -> str:
        """Render the ``kernel void``, without checking native dispatch limits."""
        sig = ",\n    ".join(
            [
                *(f"{p.decl()} [[buffer({i})]]" for i, p in enumerate(self.params)),
                *(f"{t} {n} [[{a}]]" for t, n, a in self.attributes),
            ]
        )
        threads = ""
        if self.threads is not None:
            tx, ty, tz = self.threads
            threads = f"[[required_threads_per_threadgroup({tx}, {ty}, {tz})]] "
        return "\n".join(
            [
                *self.preamble,
                *self.tables,
                f"{threads}kernel void {self.name}(\n    {sig}\n) {{",
                *(line for _, line in self.constexprs),
                *self.prologue,
                *(
                    f"    {self.scratch_decl(t, n, slots)}"
                    for t, n, slots in self.scratch
                ),
                *self.body,
                "}",
            ]
        )


def _shared_storage(args: tuple[object, ...]) -> tuple[tuple[int, ...], ...]:
    """The groups of tensor argument positions that share a storage (an
    in-place call passing one tensor twice, or views of one tensor), each of
    two or more.  The grouping, not only who shares, is part of the plan key:
    a phased kernel's coherent buffers depend on it."""
    seen: dict[int, list[int]] = {}
    for i, arg in enumerate(args):
        if isinstance(arg, torch.Tensor) and arg.numel() > 0:
            seen.setdefault(arg.untyped_storage().data_ptr(), []).append(i)
    return tuple(sorted(tuple(group) for group in seen.values() if len(group) > 1))


# The classes and layout ``_launch_facts`` compares on every launch.
_TENSOR = torch.Tensor
_PARAMETER = torch.nn.Parameter
_STRIDED = torch.strided


def _launch_facts(
    args: tuple[object, ...], by_value: tuple[int, ...], *, owned: bool
) -> tuple[list[object], tuple[tuple[int, ...], ...]] | None:
    """One pass over a launch's arguments: the arguments' entries of
    :meth:`_MetalKernel._plan_key` and the groups of positions that share a
    storage (:func:`_shared_storage`); None for a call it does not cover,
    which the walks then key.  A launch runs this on every call, so it reads
    each tensor's metadata and storage once and a buffer's owner once.

    It covers calls whose tensor arguments are plain tensors or parameters,
    each nonempty one on a storage at a nonzero address; with ``owned`` (a
    key that also holds :func:`~.buffer_overlap.lane_arg_relations` or what
    it derives from them), strided MPS tensors on buffers PyTorch's
    allocator owns (:func:`mps_allocator_owns`).  Two such buffers are
    apart, so the pairs that may overlap are the intersecting views of one
    buffer (:func:`_overlapping`), each proven
    (``buffer_overlap._owned_buffer_groups``)."""
    entries: list[object] = []
    # The position of the first tensor on each storage, and the positions
    # of the tensors on a storage an earlier one is on, by that first one.
    first: dict[int, int] = {}
    shared: dict[int, list[int]] | None = None
    for i, arg in enumerate(args):
        if isinstance(arg, _TENSOR):
            cls = type(arg)
            if cls is not _TENSOR and cls is not _PARAMETER:
                return None
            nonempty = arg.numel() > 0
            entries.append((arg.dtype, arg.ndim, nonempty))
            if not nonempty:
                continue
            if owned and not (arg.is_mps and arg.layout == _STRIDED):
                return None
            storage = arg.untyped_storage()
            ptr = storage.data_ptr()
            j = first.get(ptr)
            if j is not None:
                if shared is None:
                    shared = {}
                shared.setdefault(j, [j]).append(i)
                continue
            if not ptr or (owned and not mps_allocator_owns(storage)):
                return None
            first[ptr] = i
        elif i in by_value:
            entries.append(type(arg))
        else:
            entries.append((type(arg), arg))
    if shared is None:
        return entries, ()
    return entries, tuple(sorted(tuple(group) for group in shared.values()))


def _overlapping(
    args: tuple[object, ...], shared: tuple[tuple[int, ...], ...] | None = None
) -> tuple[tuple[int, int], ...]:
    """The pairs of tensor argument positions whose elements' byte ranges in
    one storage intersect (:func:`_byte_span`), among the groups that share
    a storage (``shared``, :func:`_shared_storage` of ``args`` by default)."""
    spans = {
        i: _byte_span(arg)
        for group in (_shared_storage(args) if shared is None else shared)
        for i in group
        if isinstance(arg := args[i], torch.Tensor)
    }
    return tuple(
        (i, j)
        for i, j in itertools.combinations(sorted(spans), 2)
        if _overlap(spans[i], spans[j])
    )


def _overlap(a: tuple[int, int, int], b: tuple[int, int, int]) -> bool:
    return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]


def _possible_overlaps(
    param_names: Sequence[str], args: tuple[object, ...]
) -> frozenset[str]:
    """The tensor parameters that may share memory with another argument
    without sharing its storage: the pairs :func:`_atomic_overlaps` takes,
    and also the pairs :func:`lane_arg_relations` cannot prove apart where
    torch can't check which MPS buffers its allocator owns, which that
    function counts as disjoint.  A straight-line run moves no access across
    theirs (``lane_vectors.vector_straight_runs``), nor does a staged store
    (``staged_stores``): on such a Torch, neither applies across two MPS
    buffers."""
    pairs = {(i, j) for i, j, _ in lane_arg_relations(args)} | set(_overlapping(args))
    return frozenset(param_names[i] for pair in pairs for i in pair)


def _wide(param_names: Sequence[str], args: tuple[object, ...]) -> frozenset[str]:
    """The tensor parameters with a vector's elements, which their storage
    holds from their first: a straight-line run reads a vector of one at
    element 0 where its mask doesn't hold (``lane_vectors.RUN_LOAD_AT``),
    and an export's runtime keeps it that size (``MSLKernel.vector_reads``)."""
    return frozenset(
        name
        for name, arg in zip(param_names, args, strict=True)
        if isinstance(arg, torch.Tensor)
        and min(arg.numel(), _extent(arg)) >= VECTOR_LANES
    )


def _extent(arg: torch.Tensor) -> int:
    """The elements of *arg*'s storage from its first on."""
    nbytes = arg.untyped_storage().nbytes()
    return int(nbytes) // arg.element_size() - int(arg.storage_offset())


def _atomic_overlaps(args: tuple[object, ...]) -> tuple[tuple[int, int], ...]:
    """The pairs of tensor argument positions that an atomic target must not
    share with an ordinary access: pairs whose bytes intersect, by address on
    the host (distinct ``torch.frombuffer`` storages can wrap one allocation)
    and within one storage elsewhere (:func:`_overlapping`), and pairs that
    :func:`lane_arg_relations` cannot prove apart where torch can check which
    MPS buffers its allocator owns (a foreign DLPack buffer).  Without that
    check (supported Torch such as 2.9 has no ``_mps_host_alias_storage``)
    no two MPS buffers are proven apart, and distinct ones count as
    disjoint: refusing them would refuse nearly every scatter."""
    ownership = getattr(torch._C, "_mps_host_alias_storage", None) is not None
    pairs = {(i, j) for i, j, proven in lane_arg_relations(args) if proven or ownership}
    return tuple(sorted({*pairs, *_overlapping(args)}))


class _DropTritonHints(ast.NodeTransformer):
    """Replace Triton's value hints, ``tl.max_contiguous(x, ...)`` and
    ``tl.multiple_of(x, ...)``, with ``x``.  The shared indexing code wraps
    load offsets in ``tl.max_contiguous`` for Triton's vectorizer; the hints
    don't change the value, and MSL has no counterpart."""

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr in ("max_contiguous", "multiple_of")
            and isinstance(func.value, ast.Name)
            and func.value.id == "tl"
        ):
            return node.args[0]
        return node


class _PairOptimizationUnavailable(exc.BackendUnsupported):
    """An optional compensated render cannot preserve collective participation or fit scratch."""


def _spans_fit(args: tuple[object, ...]) -> bool:
    """Whether every tensor argument's elements lie within 2**31 of its
    base: the offsets of a kernel indexed in 32 bits then fit wherever its
    strides lead, not only within its ``numel``, which is what the kernel's
    index width checks.  The launch keys on it where the shader depends on
    it (``_MetalKernel._keys_spans``)."""
    for arg in args:
        if isinstance(arg, torch.Tensor) and arg.numel():
            span = sum(
                (size - 1) * abs(stride)
                for size, stride in zip(arg.size(), arg.stride(), strict=True)
            )
            if span > torch.iinfo(torch.int32).max:
                return False
    return True


def _generate_msl_kernel(
    kernel_name: str,
    body_stmts: list[ast.stmt],
    param_names: list[str],
    args: tuple[object, ...],
    fn_globals: dict[str, object],
    required_threads_per_threadgroup: tuple[int, int, int] | None = None,
    by_value: Mapping[str, str] = _NO_SCALARS,
    apart: Mapping[str, frozenset[str]] = _NOTHING_APART,
    *,
    repeated: frozenset[frozenset[str]] = frozenset(),
    small_stops: frozenset[str] = frozenset(),
    narrow_loads: frozenset[str] = frozenset(),
    compensate_sums: bool = True,
    layout: tuple[int, int, int] | None = None,
) -> MSLKernel:
    """Generate a kernel's MSL from Python AST body and actual args.

    Infers Metal dtypes and scalar vs tensor distinction directly from
    the args, apart from the ``by_value`` parameters: runtime scalars, each
    mapped to the MSL type it binds as.  Reads block sizes from fn_globals.
    ``apart`` maps each tensor parameter to those the call's buffers prove
    apart from it (:meth:`_MetalKernel._msl`). ``repeated`` holds the pairs
    that a repeated store loop needs apart but the launch cannot classify.
    """
    from .lane_fold import BF16_CAST
    from .lane_fold import round_bf16_scalar_casts
    from .mpp_matmul import BF16_CAST_PREAMBLE
    from .mpp_matmul import MATERIALIZED_DOTS_PREFIX
    from .mpp_matmul import ROUND
    from .mpp_matmul import ROUND_PREAMBLE
    from .mpp_matmul import elementize
    from .mpp_matmul import names_read

    # A flat threadgroup dispatches the layout's threads as one row: every
    # analysis below reads the layout, and only the kernel's attribute and
    # the threads' positions read the row.
    dispatched = required_threads_per_threadgroup
    flat = layout is not None
    if layout is not None:
        assert dispatched == (math.prod(layout), 1, 1), (dispatched, layout)
        required_threads_per_threadgroup = layout
    tensor_dtypes = {
        name: arg.dtype
        for name, arg in zip(param_names, args, strict=True)
        if isinstance(arg, torch.Tensor)
    }
    for dtype in tensor_dtypes.values():
        if dtype not in DTYPE_TO_METAL:
            raise ValueError(f"Unsupported Metal dtype: {dtype}")
    atomic_targets: Counter[str] = Counter()
    for stmt in body_stmts:
        for node in ast.walk(stmt):
            if is_atomic_add(node):
                target = pointer_base(node.args[0])
                if target is None or tensor_dtypes.get(target) != torch.float32:
                    raise exc.BackendUnsupported(
                        "metal", "hl.atomic_add requires a float32 buffer"
                    )
                atomic_targets[target] += 1
    if atomic_targets:
        mpp, fragments, registers = _matmul_kinds(body_stmts)
        if (
            fragments
            or registers
            or (
                mpp
                and fn_globals.get(f"{MATERIALIZED_DOTS_PREFIX}{kernel_name}")
                is not True
            )
        ):
            raise exc.BackendUnsupported(
                "metal", "hl.atomic_add beside a cooperative matmul"
            )
        # A materialized-dot plan's atomic still runs in Scalar, with the
        # usual writer election. Its target must not alias any ordinary
        # access, including a device view named by an MPP run.
        # This lowering does not order ordinary accesses against atomic RMWs.
        # Resolve through real launch storage, not just formal parameter names.
        nodes = ast.walk(ast.Module(body=body_stmts, type_ignores=[]))
        mentions: Counter[str] = Counter()
        for node in nodes:
            if isinstance(node, ast.Name) and node.id in tensor_dtypes:
                mentions[node.id] += 1
            elif (access := tl_load(node) or tl_store(node)) is not None:
                if pointer_base(access.args[0]) is None:
                    raise exc.BackendUnsupported(
                        "metal", "hl.atomic_add beside an unknown pointer"
                    )
        # Each atomic's base-pointer mention is its own RMW. Every other use
        # is ordinary memory, including direct scalar tensor reads (idx[0]).
        ordinary = {name for name, n in mentions.items() if n > atomic_targets[name]}
        if atomic_targets.keys() & ordinary or any(
            (names := {param_names[i], param_names[j]}) & atomic_targets.keys()
            and names & ordinary
            for i, j in _atomic_overlaps(args)
        ):
            raise exc.BackendUnsupported(
                "metal", "hl.atomic_add target aliases an ordinary memory access"
            )
    hints = _DropTritonHints()
    body_stmts = [hints.visit(s) for s in body_stmts]
    # Codegen's names, before any pass copies a statement (elementize's
    # element jam among them): a name the kernel itself gave that ends like
    # a lane copy's is never taken for one by select_masked_loads.
    codegen_names = names_in(body_stmts)
    # The non-tensor arguments are baked in (``scalar_preamble``): a
    # reduction loop's step among them, and a dynamic-shape kernel's strides,
    # whose values the vector passes read too.
    baked = {
        name: arg
        for name, arg in zip(param_names, args, strict=True)
        if type(arg) is int and name not in by_value
    }
    body_stmts = fuse_online_softmax(
        body_stmts,
        param_names,
        baked,
        requested=bool(fn_globals.get(ONLINE_SOFTMAX_GLOBAL)),
        element_bytes={name: d.itemsize for name, d in tensor_dtypes.items()},
    )
    # Row folds and the max/min helper depend on the kernel's fast_math setting.
    fast_math = fn_globals.get(FAST_MATH_GLOBAL) is True

    complete_replay_scan = False
    counted_pair: CountedPair | None = None
    readonly_sibling = False
    compensated_loops: set[ast.For] = set()

    # Only a max whose zero sign a consumer may observe asks for this proof,
    # and with it for the counted scans, the Kahan denominator and the
    # constant binding. A max seen only through its exponents moves without
    # a replay, and its scans keep their loops and the generic pair.
    def can_replay(
        loop: ast.For, call: ast.Call, carry: str, stmts: list[ast.stmt]
    ) -> bool:
        nonlocal complete_replay_scan, counted_pair, readonly_sibling
        proved = _can_replay_visible_max(
            loop,
            call,
            carry,
            stmts,
            param_names,
            args,
            fn_globals,
            required_threads_per_threadgroup,
            baked,
        )
        if proved and required_threads_per_threadgroup is not None:
            launch = required_threads_per_threadgroup
            width = launch[0]
            complete = _complete_group_scan(loop, width, fn_globals, baked)
            ragged = not complete and _complete_group_scan(
                loop, width, fn_globals, baked, ragged=True
            )
            if complete or ragged:
                complete_replay_scan |= complete
                if counted_pair is None:
                    counted_pair = match_counted_pair(
                        stmts,
                        loop,
                        carry,
                        width,
                        lambda sibling: _complete_group_scan(
                            sibling, width, fn_globals, baked, ragged=ragged
                        ),
                        lambda collective: _registered_whole_group(
                            collective, launch, fn_globals
                        ),
                        ragged=ragged,
                        float_buffers=frozenset(
                            name
                            for name, dtype in tensor_dtypes.items()
                            if dtype == torch.float32
                        ),
                    )
                    if counted_pair is not None:
                        masked_loads = frozenset(
                            load
                            for load in (
                                counted_pair.maximum.masked_load,
                                counted_pair.denominator.masked_load,
                            )
                            if load is not None
                        )
                        readonly_sibling = counted_pair.source in _constant_scan_inputs(
                            stmts,
                            param_names,
                            args,
                            fn_globals,
                            masked_loads=masked_loads,
                        )
                        if readonly_sibling and counted_pair.observed_max is not None:
                            # The observed output must be write-only even through
                            # other parameter names. Use the same conservative
                            # relation already present in the replay shader key.
                            dst = param_names.index(counted_pair.observed_max.buffer)
                            readonly_sibling = not any(
                                dst in (i, j) for i, j, _ in lane_arg_relations(args)
                            )
        return proved

    def nominate_denominator(loop: ast.For, collective: ast.Call) -> bool:
        return (
            readonly_sibling
            and counted_pair is not None
            and loop is counted_pair.denominator_loop
            and collective is counted_pair.denominator_collective
        )

    # The loops' bounds the tile passes may count on: literals and the block
    # sizes, which the module's globals carry; never a baked size, which an
    # export may set at run time (``MetalLaunch.to_mlx``).
    bound_constants = {
        name: value
        for name, value in fn_globals.items()
        if name.startswith("_BLOCK_SIZE_") and type(value) is int
    }
    body_stmts = defer_online_softmax(
        body_stmts,
        param_names,
        {name: DTYPE_TO_METAL[dtype] for name, dtype in tensor_dtypes.items()},
        bound_constants,
    )
    body_stmts = defer_group_reductions(
        body_stmts,
        param_names,
        fast_math=fast_math,
        can_replay_visible_max=can_replay,
        compensate_positive_sum=nominate_denominator,
        compensated_loops=compensated_loops,
        float_buffers=frozenset(
            name for name, dtype in tensor_dtypes.items() if dtype == torch.float32
        ),
        compensate_sums=compensate_sums,
    )
    # Private sums are compensated where group sums are: not under fast math,
    # nor in the plain render (``compensate_sums`` false) that ``_plan``
    # launches when Apple's shader compiler refuses the compensated one.  A
    # cooperative (MPP) matmul's lanes follow the MPP lane distribution,
    # whose runs the extra per-lane statements would change: its sums stay
    # as they were.
    if (
        compensate_sums
        and not fast_math
        and not any(
            is_marker_call(node) for stmt in body_stmts for node in ast.walk(stmt)
        )
    ):
        body_stmts = compensate_private_sums(
            body_stmts,
            param_names,
            frozenset(
                name
                for name, dtype in tensor_dtypes.items()
                if dtype in (torch.bfloat16, torch.float16)
            ),
        )
    # The deferral output retains the original For objects. Consume its
    # emission facts here, before later AST transforms can clone them. The
    # input's direct-load/disjoint proof was checked on the nominated pair.
    if readonly_sibling and counted_pair is not None:
        counted_pair.lower(body_stmts, compensated_loops)
    # A later loop over a tile loop's tiles reads that loop's loads from
    # registers where the config asks (``tile_stash``): of a tensor that
    # shares no storage and that the call proves apart from every other
    # argument, both of which the plan keys on (``_plan_key``,
    # ``_plan_keys_relations``).
    if fn_globals.get(TILE_STASH_GLOBAL) is True:
        stash_shared = {i for group in _shared_storage(args) for i in group}
        stash_overlaps = _possible_overlaps(param_names, args)
        body_stmts, _ = stash_tile_loads(
            body_stmts,
            constants=bound_constants,
            stashable=frozenset(
                name
                for i, (name, arg) in enumerate(zip(param_names, args, strict=True))
                if isinstance(arg, torch.Tensor)
                and i not in stash_shared
                and name not in stash_overlaps
            ),
            element_types={
                name: (DTYPE_TO_METAL[dtype], stash_element_bytes(dtype))
                for name, dtype in tensor_dtypes.items()
            },
            taken={*param_names, *fn_globals, *LAUNCH_DIM_VARS},
        )
    # The threads each SIMD group lays the tiles out over when SIMD groups
    # split the fragment or register runs' K loops (``fragment_mma``,
    # ``mpp_registers``) or the fragment grids' rows: the launch stacks one
    # such layout per SIMD group along z.
    split = _k_split(body_stmts)
    grid = _grid_runs(body_stmts)
    # Each SIMD group's op of the stepped form gathers its left input by lane
    # (``msl_ast_walker._StepGather``) over its SIMD group's rows, which reads
    # the lane and SIMD group attributes the kernel's signature then declares.
    stepped = _stepped_runs(body_stmts)
    row_split, row_base, nax = _fragment_row_split(body_stmts)
    assert split == 1 or row_split == 1, (split, row_split)
    simdgroups = split * row_split
    layout = required_threads_per_threadgroup
    if layout is not None and simdgroups > 1:
        tx, ty, tz = layout
        assert tz % simdgroups == 0, (layout, simdgroups)
        layout = (tx, ty, tz // simdgroups)
    # The kernel's names, which the lane passes' copies keep apart from: a
    # copy ``n__lane<l>`` would otherwise overwrite a local spelled so.
    taken = {*names_in(body_stmts), *param_names, *fn_globals, *LAUNCH_DIM_VARS}
    body_stmts = elementize(
        body_stmts,
        tensor_dtypes,
        frozenset(
            k[len(TG_BUFFER_GLOBAL_PREFIX) :]
            for k in fn_globals
            if k.startswith(TG_BUFFER_GLOBAL_PREFIX)
        ),
        layout,
        FRAGMENT_LOWERING,
        REGISTER_LOWERING,
        _runtime_strides(fn_globals),
        taken,
    )
    topk_inits = frozenset(
        f"{fn_globals[name][0]}_init"  # type: ignore[index]
        for name in fn_globals
        if name.startswith(TOPK_SITE_GLOBAL_PREFIX)
    )
    body_stmts = widen_bfloat_lane_arrays(
        jam_lanes_into_loops(
            unroll_lane_folds(body_stmts, names_read, taken),
            selections=topk_inits,
            taken=taken,
            repeated=repeated,
            constants=bound_constants,
        )
    )
    # The lane loops' index arithmetic, over what their positions are known
    # to be (``lane_index_fold``), with the literals and block sizes as
    # constants: never a baked size, which an export may set at run time.
    body_stmts = fold_lane_loops(
        body_stmts,
        {
            **{
                name: value
                for name, value in kernel_constants(body_stmts).items()
                if type(value) is int
            },
            **bound_constants,
        },
        required_threads_per_threadgroup,
    )
    lane_copies = frozenset(names_in(body_stmts) - codegen_names)
    body_stmts = round_bf16_scalar_casts(
        body_stmts,
        frozenset(by_value),
        frozenset(
            name
            for name, arg in zip(param_names, args, strict=True)
            if isinstance(arg, torch.Tensor) and arg.ndim == 0
        ),
    )
    if simdgroups == 1 and not uses_phases(body_stmts):
        body_stmts = distribute_slice_epilogue(body_stmts, layout, apart)
    msl_parts: list[str] = [
        *(
            ["#pragma clang fp contract(off)"]
            if fn_globals.get(NO_FP_CONTRACTION_GLOBAL) is True
            else []
        ),
        "#include <metal_stdlib>",
        # The c10 helpers the kernel uses, once the rest is known
        # (``c10_helpers``).
        "",
        "using namespace metal;",
    ]
    # The placeholder's index: the pragma, when present, comes first.
    c10_at = msl_parts.index("")
    reduction_at = preamble_at = None
    referenced = names_in(body_stmts)
    if PHILOX_UNIFORM in referenced:
        msl_parts.append(PHILOX_UNIFORM_PREAMBLE)
    reduction_sites = _reduction_sites(fn_globals, referenced, layout)
    body_stmts = _settle_uniform_sites(
        body_stmts, reduction_sites, _uniform_sites(fn_globals), fn_globals, layout
    )
    topk_sites = _topk_sites(fn_globals, referenced, layout)
    _check_selections_run_once(body_stmts, topk_inits)
    body_stmts, threadgroup_buffers = _threadgroup_buffers(
        body_stmts,
        fn_globals,
        referenced,
        reduction_sites,
        layout,
        topk_sites,
        reserved=cast("int", fn_globals.get(EXCHANGE_BYTES_GLOBAL, 0)),
        names_reserved=param_names,
    )
    tensor_types = {n: DTYPE_TO_METAL[d] for n, d in tensor_dtypes.items()}
    body_stmts = defer_line_sums(body_stmts)
    # ``fp_contraction`` off: no separately written multiply and add fuses.
    no_contraction = fn_globals.get(NO_FP_CONTRACTION_GLOBAL) is True
    body_stmts = (
        body_stmts
        if no_contraction
        else fuse_multiply_adds(
            body_stmts,
            {
                **tensor_types,
                **{n: dtype for n, dtype, _ in threadgroup_buffers},
                **by_value,
                **{
                    n: "float" if type(a) is float else "int"
                    for n, a in zip(param_names, args, strict=True)
                    if n not in by_value and type(a) in (int, float)
                },
            },
        )
    )
    shared = {i for group in _shared_storage(args) for i in group}
    # A vector run loads before it stores, so a buffer it stores is apart from
    # every other argument: it shares no storage, and the call proves a
    # distinct storage apart (a foreign MPS buffer may cover the same bytes,
    # and without torch's ownership check no MPS pair is proven apart).
    relations = lane_arg_relations(args)
    may_overlap = {k for i, j, _ in relations for k in (i, j)}
    unshared = frozenset(
        name
        for i, (name, arg) in enumerate(zip(param_names, args, strict=True))
        if isinstance(arg, torch.Tensor) and i not in shared and i not in may_overlap
    )
    # The buffers with an element 0 that no other parameter shares storage
    # with: those the kernel only loads load at a safe index.
    loadable = frozenset(
        name
        for i, (name, arg) in enumerate(zip(param_names, args, strict=True))
        if isinstance(arg, torch.Tensor) and arg.numel() > 0 and i not in shared
    )
    # The other SIMD groups of a split kernel don't store, and a phase's
    # coherent buffers take their own loads and stores
    # (``msl_phases.vector_coherent_loads``).
    vectors = simdgroups == 1 and not uses_phases(body_stmts)
    # A run that can't move together reads a read-only buffer's lanes at a
    # safe index, element 0; a buffer the call can't prove apart may meanwhile
    # be written through another storage, so its lanes load under their masks
    # instead.
    read_only = read_only_buffers(
        body_stmts, loadable - {param_names[k] for k in may_overlap}
    )
    reserved = {*param_names, *fn_globals, *LAUNCH_DIM_VARS}
    overlaps = _possible_overlaps(param_names, args)
    # The baked integers the vector passes' moved accesses rest on, with the
    # modulus each must keep (``MSLKernel.baked_reads``).
    baked_reads: dict[str, int] = {}
    if vectors:
        body_stmts = vector_lane_accesses(
            body_stmts,
            tensor_types,
            unshared,
            read_only,
            reserved=reserved,
            constants=baked,
            reads=baked_reads,
        )
    body_stmts = branch_masked_steps(body_stmts)
    if vectors:
        # After the masked steps' branches, which a version would hide from
        # each other (``vector_straight_runs``), and before the masked loads'
        # selects, which take the runs' loads apart.
        body_stmts = vector_straight_runs(
            body_stmts,
            tensor_types,
            unshared - overlaps,
            # A masked-off thread reads elements another may write through
            # an argument that shares the bytes but not the storage.
            read_only - overlaps,
            _wide(param_names, args),
            reserved=reserved,
            constants=baked,
            reads=baked_reads,
        )
    # A masked-off lane of a selected load reads element 0
    # (``select_masked_loads``), which another thread may meanwhile write
    # through another storage. Only pairs the wrapper cannot already
    # prove apart need a launch check, and only if a load can select.
    independent = set(
        cast(
            "tuple[str, ...]",
            fn_globals.get(f"{INDEPENDENT_BUFFERS_PREFIX}{kernel_name}", ()),
        )
    )
    written = _buffer_access(body_stmts, param_names)[0] - independent
    blocked = {
        param_names[k]
        for i, j, _ in relations
        if param_names[i] in written or param_names[j] in written
        for k in (i, j)
    } - independent
    body_stmts, checked = select_masked_loads(
        body_stmts,
        loadable,
        blocked=blocked,
        uniform=frozenset({*param_names, *fn_globals, *LAUNCH_DIM_VARS}),
        inside_slices=_read_inside_slices(fn_globals),
        lane_copies=lane_copies,
        narrow_loads=narrow_loads,
    )
    planned_bytes = sum(MSL_SCALAR_BYTES[d] * n for _, d, n in threadgroup_buffers)
    stage_tile = None
    if vectors and layout is not None and not any(_matmul_kinds(body_stmts)):
        # Byte stores a SIMD group makes a row at a time (``staged_stores``),
        # in the threadgroup memory the planned buffers leave.
        body_stmts, stage_tile = stage_lane_stores(
            body_stmts,
            tensor_types,
            unshared - overlaps,
            layout,
            MAX_THREADGROUP_MEMORY_BYTES
            - planned_bytes
            - cast("int", fn_globals.get(EXCHANGE_BYTES_GLOBAL, 0)),
            reserved=reserved,
        )
    # A float widening of a bfloat conversion of an integer bfloat holds
    # reads the integer's float (int4_gemm's codes).
    body_stmts = widen_exact_int_bf16(body_stmts, integer_buffer_ranges(tensor_dtypes))
    # A conversion that would round a bfloat value to itself takes the value:
    # after the masked loads' selects, which keep a bfloat element's bits.
    body_stmts = convert_exact_bf16_casts(
        body_stmts,
        frozenset(
            name for name, dtype in tensor_dtypes.items() if dtype == torch.bfloat16
        ),
        frozenset(name for name, dtype in tensor_dtypes.items() if dtype == torch.bool),
    )
    uses_reductions = _uses_reductions(body_stmts)
    # Each SIMD group that splits the K loops or rows runs the kernel's other
    # code too, as the only one would, so codegen refuses kernels with
    # reductions or staged tiles (``operand_elements.split_refusal``,
    # ``fragment_mma.row_split_refusal``): their threadgroup memory would take writes
    # from all of them.
    # The fragment runs' tiles take every thread's copy and barriers
    # (``fragment_mma.emit_tile_copies``), and a shared rhs's tile each SIMD
    # group's share of the writes between barriers
    # (``fragment_mma._share_writes``).
    assert simdgroups == 1 or not (
        uses_reductions
        or any(
            not n.startswith((TILE_PREFIX, SHARE_PREFIX))
            for n, _, _ in threadgroup_buffers
        )
    )
    pair_helpers = {
        call.func.attr
        for call in _compensated_sum_calls(body_stmts)
        if isinstance(call.func, ast.Attribute)
    }
    if uses_reductions:
        reduction_at, preamble_at = len(msl_parts), len(msl_parts) + 2
        preamble_text = (
            compensated_reduction_preamble(pair_helpers)
            if pair_helpers
            else REDUCTION_PREAMBLE
        )
        if _uses_uniform_reductions(body_stmts):
            preamble_text = f"{preamble_text}\n\n{UNIFORM_PREAMBLE}"
        msl_parts.extend(("", "", preamble_text))
    if topk_sites:
        msl_parts.append(TOPK_PREAMBLE)
        msl_parts.extend(starmap(site_msl, topk_sites.values()))
    uses_mpp, uses_fragments, uses_registers = _matmul_kinds(body_stmts)
    if uses_fragments:
        msl_parts.append("#include <metal_simdgroup_matrix>")
    # The M5's fragment atom is MPP's ``matmul2d`` (``fragment_mma``).
    if uses_mpp or nax:
        _raise_if_mpp_unsupported_device()
        msl_parts.extend(mpp_preamble())
    phase_aliases: list[str] = []
    coherent: set[str] = set()
    if REPEATED_READS_GLOBAL in fn_globals:
        _reject_aliased_updates(
            fn_globals[REPEATED_READS_GLOBAL],  # type: ignore[arg-type]
            {
                name: _byte_span(arg)
                for name, arg in zip(param_names, args, strict=True)
                if isinstance(arg, torch.Tensor) and arg.numel() > 0
            },
        )
    if INVARIANT_VIEWS_GLOBAL in fn_globals:
        _reject_aliased_invariant_views(
            fn_globals[INVARIANT_VIEWS_GLOBAL],  # type: ignore[arg-type]
            _buffer_access(body_stmts, param_names)[0],
            {
                name: arg.untyped_storage().data_ptr()
                for name, arg in zip(param_names, args, strict=True)
                if isinstance(arg, torch.Tensor) and arg.numel() > 0
            },
        )
    if uses_phases(body_stmts):
        msl_parts.append(PHASE_PREAMBLE)
        storages = {
            name: arg.untyped_storage().data_ptr()
            for name, arg in zip(param_names, args, strict=True)
            if isinstance(arg, torch.Tensor) and arg.numel() > 0
        }
        coherent = coherent_buffers(
            fn_globals[PHASE_ACCESS_GLOBAL],  # type: ignore[arg-type]
            storages,
        )
        _reject_coherent_views(body_stmts, coherent)
        tiles = fn_globals.get(TILE_COMPLETION_GLOBAL)
        if isinstance(tiles, dict) and _shares_tile_buffers(
            tiles["kept_apart"],
            storages,
            {
                name
                for name, arg in zip(param_names, args, strict=True)
                if _overlaps_itself(arg)
            },
        ):
            body_stmts = serialize_tiles(body_stmts, tiles)
        metal_dtypes = {
            name: DTYPE_TO_METAL[dtype] for name, dtype in tensor_dtypes.items()
        }
        body_stmts, phase_aliases = coherent_param_prologue(
            body_stmts, coherent, metal_dtypes, param_names
        )
        body_stmts = vector_coherent_loads(
            body_stmts, coherent_alias_types(phase_aliases), fn_globals, param_names
        )
    # A register run writes its bfloat operands' elements through BF16_CAST
    # (``msl_ast_walker``'s put).
    if ROUND in referenced or BF16_CAST in referenced or uses_registers:
        msl_parts.append(ROUND_PREAMBLE)
    if BF16_CAST in referenced or uses_registers:
        msl_parts.append(BF16_CAST_PREAMBLE)
    if BF16_TRUNC in referenced:
        msl_parts.append(BF16_TRUNC_PREAMBLE)
    if any(
        isinstance(node, ast.Name) and node.id == MASKED_LOAD
        for stmt in body_stmts
        for node in ast.walk(stmt)
    ):
        msl_parts.append(MASKED_LOAD_PREAMBLE)
        if torch.bfloat16 in tensor_dtypes.values():
            msl_parts.append(BF16_MASKED_LOAD_PREAMBLE)
    helpers = {
        node.id
        for stmt in body_stmts
        for node in ast.walk(stmt)
        if isinstance(node, ast.Name)
        and node.id
        in (*VECTOR_LOADS, VECTOR_STORE, *RUN_LOADS, RUN_STORE, *STAGE_HELPERS)
    }
    if helpers - STAGE_HELPERS:
        # A straight-line run's version tests alignment with the lane runs'
        # helper.
        msl_parts.append(VECTOR_PREAMBLE)
    if helpers & {*RUN_LOADS, RUN_STORE}:
        msl_parts.append(RUN_PREAMBLE)
    if helpers & STAGE_HELPERS:
        msl_parts.append(STAGE_PREAMBLE)
    msl_parts.append("")

    params: list[MSLParam] = []
    constexprs: list[tuple[str, str]] = []
    constant_inputs = (
        _constant_scan_inputs(body_stmts, param_names, args, fn_globals)
        if complete_replay_scan
        else frozenset()
    )
    for name, arg in zip(param_names, args, strict=True):
        if name in by_value:
            params.append(MSLParam("constant", by_value[name], name, by_value=True))
            continue
        if not isinstance(arg, torch.Tensor):
            # A host-side constexpr the launcher passes positionally (e.g. a
            # rolled reduction's ``_REDUCTION_BLOCK_*``).  The launcher binds
            # only tensors and runtime scalars, so bake the value into the
            # shader.  The launch plan keys on these values, so a different
            # one recompiles rather than reusing a stale shader.
            constexprs.append((name, f"    {_constexpr_decl(name, arg)}"))
            continue
        # A 0-dim tensor too: its loads index element 0, so a later phase
        # reads what an earlier one wrote.
        space = "constant" if name in constant_inputs else "device"
        params.append(MSLParam(space, DTYPE_TO_METAL[arg.dtype], name, by_value=False))

    # An MPP plan's line layouts (``mpp_lines``); its line code reads the
    # lane and SIMD group indices.
    mpp_line_layouts, mpp_line_rows = read_line_globals(fn_globals)
    attributes = [("uint3", "tgid", "threadgroup_position_in_grid")]
    if simdgroups == 1 and not flat:
        attributes.append(("uint3", "tid", "thread_position_in_threadgroup"))
    elif simdgroups == 1:
        attributes.append(("uint", FLAT_TID, "thread_index_in_threadgroup"))
    if uses_fragments:
        attributes.append(("uint", LANE, "thread_index_in_simdgroup"))
    if uses_registers or mpp_line_layouts or stepped:
        attributes.append(("uint", REGISTER_LANE, "thread_index_in_simdgroup"))
    if simdgroups > 1 or grid or mpp_line_layouts or stepped:
        # The same integer type as the other position attributes.
        attributes.append(("uint", SIMDGROUP, "simdgroup_index_in_threadgroup"))
    preamble = msl_parts
    prologue: list[str] = [f"    {line}" for line in phase_aliases]

    # Declare _BLOCK_SIZE_* constants from module globals
    block_sizes = {
        name: int(val)
        for name, val in fn_globals.items()
        if name.startswith("_BLOCK_SIZE_") and isinstance(val, int)
    }
    for name in sorted(block_sizes):
        prologue.append(f"    constexpr int {name} = {block_sizes[name]};")
    if layout is not None:
        for name, size in zip(LAUNCH_DIM_VARS, layout, strict=True):
            prologue.append(f"    constexpr uint {name} = {size};")
    for site, (path, _) in sorted(reduction_sites.items()):
        prologue.append(f"    constexpr uint {site} = {GROUP_PATHS.index(path)};")
    if uses_fragments:
        prologue.extend(f"    {line}" for line in LANE_PREAMBLE)
    if any(n.startswith(SHARE_PREFIX) for n, _, _ in threadgroup_buffers):
        # The shared tile a shared rhs's run takes (``fragment_mma._share_at``).
        prologue.append(f"    ushort {SHARE_PHASE} = 0;")
    if simdgroups == 1 and flat:
        # The row's threads in the layout's order: x fastest, as the layout's
        # own launch numbers them.
        assert required_threads_per_threadgroup is not None
        tx, ty, _ = required_threads_per_threadgroup
        prologue.append(
            f"    const uint3 tid = uint3({FLAT_TID} % {tx}, ({FLAT_TID} / {tx}) "
            f"% {ty}, {FLAT_TID} / {tx * ty});"
        )
    if simdgroups > 1:
        # Each SIMD group's lanes take the layout's threads, in launch order.
        assert layout is not None
        tx, ty, _ = layout
        lane = LANE if uses_fragments else REGISTER_LANE
        prologue.append(
            f"    const uint3 tid = uint3({lane} % {tx}, ({lane} / {tx}) % {ty}, "
            f"{lane} / {tx * ty});"
        )

    # ``threadgroup`` variables are only legal at kernel scope, but a reduction
    # can be emitted from inside a loop body, so their declarations are hoisted
    # to the kernel's scratch from the generated ``_METAL_TG_BUF_*`` module
    # globals.
    scratch = [(dtype, name, slots) for name, dtype, slots in threadgroup_buffers]
    if stage_tile is not None:
        scratch.append(stage_tile)

    # The stepped form's kernels only: over the 4-bit view form's W4A8 GEMMs
    # the 32-bit quotient ran 0.99-1.05x as fast on the M5 Max, but 0.92x on
    # MG1.5's qkv projection at 32 rows (a split-K GEMM).
    index32 = fn_globals.get(INDEX_32_GLOBAL) is True and stepped and _spans_fit(args)
    state = EmitState(
        declared={
            *block_sizes,
            *LAUNCH_DIM_VARS,
            *reduction_sites,
            *(name for name, _, _ in threadgroup_buffers),
        },
        constants=(
            kernel_constants(body_stmts) if uses_fragments or uses_registers else {}
        ),
        split=split,
        row_base=row_base,
        row_split=row_split,
        nax=nax,
        slot_types={
            name[len(SLOT_TYPE_GLOBAL_PREFIX) :]: cast("str", kind)
            for name, kind in fn_globals.items()
            if name.startswith(SLOT_TYPE_GLOBAL_PREFIX)
        },
        # Register operands' layouts are probed where the kernel runs
        # (``coop_layout``).
        on_gpu=any(
            isinstance(arg, torch.Tensor) and arg.device.type == "mps" for arg in args
        ),
        tensor_types=tensor_types,
        coherent=frozenset(coherent),
        threads=(
            None
            if required_threads_per_threadgroup is None
            else math.prod(required_threads_per_threadgroup)
        ),
        mpp_lines=mpp_line_layouts,
        mpp_rows=mpp_line_rows,
        fast_folds=fast_math,
        quotients=index_quotients(body_stmts) if index32 else {},
        index32=index32,
        block_sizes={
            **block_sizes,
            **{
                k: v
                for k, v in baked.items()
                if k == "_NUM_SM" or k.startswith("_REDUCTION_BLOCK_")
            },
        },
        baked_ints=frozenset(baked),
        small_stops=small_stops,
        taken=frozenset(param_names)
        | {
            node.id
            for node in ast.walk(ast.Module(body=body_stmts, type_ignores=[]))
            if isinstance(node, ast.Name)
        },
    )

    body: list[str] = []
    _emit_stmts(body_stmts, body, indent=4, state=state)
    # The grid runs' tiles and the line reductions' exchanges share the
    # threadgroup memory with the planned buffers; the tiles' leading
    # dimensions and the lane bases of the register operands' layouts open
    # the body.
    planned = planned_bytes + MSL_SCALAR_BYTES["float"] * state.line_exchange
    if stage_tile is not None:
        planned += stage_tile[2]
    tiles, lds, used = grid_tiles(state.grid_runs, planned)
    if (tiles or state.line_exchange) and used > MAX_THREADGROUP_MEMORY_BYTES:
        users = "MPP staging and grid runs' tiles"
        if state.line_exchange:
            users = "MPP staging, grid runs' tiles and row exchanges"
        error = _PairOptimizationUnavailable if pair_helpers else exc.BackendUnsupported
        raise error(
            "metal",
            f"{users} need {used} bytes of threadgroup memory "
            f"(max {MAX_THREADGROUP_MEMORY_BYTES})"
            + stride_hint(_runtime_strides(fn_globals)),
        )
    if state.line_exchange:
        scratch.append(("float", LINE_EXCHANGE, state.line_exchange))
    scratch += [(t, f"{GRID_TILE}_{t}", n) for t, n in tiles.items()]
    decls = [
        *(f"constexpr int _mst{gid}_ld = {ld};" for gid, ld in lds.items()),
        *state.lane_decls,
    ]
    body[:0] = [f"    {line}" for line in decls]
    if state.split_slots:
        # ``fragment_mma._split`` and ``mpp_registers.register_split`` kept
        # it within the threadgroup memory.
        assert (
            state.split_slots * MSL_SCALAR_BYTES["float"]
            <= MAX_THREADGROUP_MEMORY_BYTES
        )
        scratch.append(("float", SPLIT_BUFFER, state.split_slots))
    # A vector store's alignment comes from its tile's declaration.
    assert state.vector_tiles <= {n for _, n, _ in scratch}, state.vector_tiles
    slots = (c10_at, reduction_at, preamble_at)
    if state.packed_reads:
        # Before the blank line that ends the preamble.
        assert preamble[-1] == "", preamble[-1]
        preamble.insert(len(preamble) - 1, PACKED_READ_PREAMBLE)
    kernel = MSLKernel(
        name=kernel_name,
        preamble=tuple(p for i, p in enumerate(preamble) if i not in slots),
        tables=tuple(
            f"constant {ctype} {name}[{len(entries)}] = {{{', '.join(entries)}}};"
            for (ctype, entries), name in state.tables.items()
        ),
        params=tuple(params),
        attributes=tuple(attributes),
        threads=dispatched,
        constexprs=tuple(constexprs),
        prologue=tuple(prologue),
        scratch=tuple(scratch),
        body=tuple(body),
        device_views=frozenset(state.device_views),
        aligned=frozenset(state.vector_tiles)
        | (frozenset() if stage_tile is None else frozenset({stage_tile[1]})),
        straight_runs=bool(helpers & {*RUN_LOADS, RUN_STORE, *STAGE_HELPERS}),
        checks_masked=bool(written and checked - independent),
        baked_reads=tuple(sorted(baked_reads.items())),
        vector_reads=frozenset(
            node.args[0].id
            for stmt in body_stmts
            for node in ast.walk(stmt)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == RUN_LOAD_AT
            and isinstance(node.args[0], ast.Name)
        ),
    )
    c10_lines, reduction_lines = c10_source(kernel.render(), uses_reductions, fast_math)
    filled: list[str | None] = [*preamble]
    filled[c10_at] = "\n".join(c10_lines) if c10_lines else None
    if reduction_at is not None:
        filled[reduction_at] = "\n".join(reduction_lines) if reduction_lines else None
    return dataclasses.replace(
        kernel, preamble=tuple(p for p in filled if p is not None)
    )


def _constexpr_decl(name: str, value: object) -> str:
    """MSL declaration for a non-tensor kernel argument."""
    if isinstance(value, bool):
        return f"constexpr bool {name} = {'true' if value else 'false'};"
    if isinstance(value, int):
        if not -(2**31) <= value < 2**31:
            raise exc.BackendUnsupported(
                "metal", f"kernel argument {name} = {value} does not fit an int"
            )
        return f"constexpr int {name} = {value};"
    if isinstance(value, float):
        return f"constexpr float {name} = {_float_literal(value)};"
    raise exc.BackendUnsupported("metal", f"kernel argument type: {type(value)}")


def _float_literal(value: float) -> str:
    """``value`` as an MSL float: ``repr`` but for infinities and NaN, which
    MSL spells with macros."""
    if value != value:
        return "NAN"
    if value in (float("inf"), float("-inf")):
        return "INFINITY" if value > 0 else "-INFINITY"
    return repr(value)


def _shares_tile_buffers(
    kept_apart: list[str], storages: dict[str, int], self_overlapping: set[str]
) -> bool:
    """Whether a call breaks what a per-tile phased launch proved
    (``tile_completion.py``) about the allocations codegen was bound with:
    an argument either phase writes shares its storage with another
    argument, or its view overlaps itself.  Through such a view a group's
    phase 1 could meet another group's phase 0."""
    return any(
        name in self_overlapping
        or (
            name in storages
            and any(
                other != name and storage == storages[name]
                for other, storage in storages.items()
            )
        )
        for name in kept_apart
    )


def _overlaps_itself(arg: object) -> bool:
    """Whether two indices of tensor ``arg`` may name one element: unless
    its dims of size above 1, by increasing stride, each step past the
    span of the ones before."""
    if not isinstance(arg, torch.Tensor):
        return False
    span = 1
    for stride, size in sorted(
        (abs(st), sz) for st, sz in zip(arg.stride(), arg.shape, strict=True) if sz > 1
    ):
        if stride < span:
            return True
        span = stride * size
    return False


def _handed_on(reads: tuple[int, ...], writes: tuple[int, ...]) -> bool:
    """Whether a phase writes a buffer before any phase reads it
    (``MetalArgument.handed_on``): ``reads`` and ``writes`` are the phases
    that read it and that store to it (``PHASE_ACCESS_GLOBAL``)."""
    return bool(reads and writes) and min(writes) < min(reads)


def _reject_coherent_views(body_stmts: list[ast.stmt], coherent: set[str]) -> None:
    """Refuse a matmul's view in place of a buffer that phases hand on.
    Codegen stages every MPP operand of a buffer it sees an earlier phase
    write and keeps tile stores off a tensor anything else accesses
    (``mpp_matmul._order_memory``), but it sees only how the arguments it was
    bound with share storage: a call whose arguments share a storage that
    codegen took as two buffers can make a viewed buffer coherent.  An MPP
    tensor view can't read or write through a coherent pointer (a run's
    unstaged operand, a register run's operand, a tile store), and a
    fragment tile copy would cast the coherence away."""
    for node in ast.walk(ast.Module(body=body_stmts, type_ignores=[])):
        if not isinstance(node, ast.Call):
            continue
        name = call_name(node)
        if name == RUN:
            for i, staged in enumerate(run_spaces(node)):
                viewed = names_in([ast.Expr(run_operand(node, i)[0])]) & coherent
                if viewed and not staged:
                    raise exc.BackendUnsupported(
                        "metal",
                        f"an MPP matmul operand viewed in place in {min(viewed)}, "
                        "which shares its storage with a buffer an earlier "
                        "hl.barrier() phase writes; pass a separate tensor",
                    )
            continue
        if name in (REG_RUN, TILE_COPY):
            viewed = names_in([ast.Expr(node)]) & coherent
        elif tl_store(node) and any(k.arg == "tile" for k in node.keywords):
            viewed = {pointer_base(node.args[0]) or ""} & coherent
        else:
            continue
        if viewed:
            raise exc.BackendUnsupported(
                "metal",
                f"a matmul's view in place of {min(viewed)} (a register run's "
                "operand, a fragment tile copy or a tile store), which shares "
                "its storage with a buffer an earlier hl.barrier() phase "
                "writes; pass a separate tensor",
            )


# Calls with known effects in the small normal form that can replay a max.
_MAX_REPLAY_CALLS = frozenset(
    {
        "tl.range",
        "tl.load",
        "tl.store",
        "static_cast",
        "decltype",
        "c10.metal.max",
        "metal.precise.exp",
        "metal.precise.log",
        f"{REDUCTION_NAMESPACE}.group_max",
        f"{REDUCTION_NAMESPACE}.group_sum",
        *DTYPE_TO_METAL.values(),
    }
)


def _static_scan_stride(
    step: ast.expr, fn_globals: Mapping[str, object], baked: Mapping[str, int]
) -> int | None:
    if isinstance(step, ast.Name):
        stride = baked.get(step.id)
        if stride is None and step.id.startswith("_BLOCK_SIZE_"):
            stride = fn_globals.get(step.id)
    else:
        stride = step.value if isinstance(step, ast.Constant) else None
    return stride if type(stride) is int else None


def _complete_group_scan(
    loop: ast.For,
    width: int,
    fn_globals: Mapping[str, object],
    baked: Mapping[str, int],
    *,
    ragged: bool = False,
) -> bool:
    """A plain complete threadgroup-width tile per trip, or one masked tail."""
    if (
        loop.orelse
        or not isinstance(loop.target, ast.Name)
        or not isinstance(loop.iter, ast.Call)
        or ast.unparse(loop.iter.func) != "tl.range"
        or len(loop.iter.args) != 3
        or loop.iter.keywords
        or width <= 0
    ):
        return False
    start, end, step = loop.iter.args
    return (
        isinstance(start, ast.Constant)
        and start.value == 0
        and isinstance(end, ast.Constant)
        and type(end.value) is int
        and end.value > 0
        and _static_scan_stride(step, fn_globals, baked) == width
        and end.value <= 2**31 - 1 - width
        and (
            (end.value > width and end.value % width != 0)
            if ragged
            else end.value % width == 0
        )
    )


def _constant_base(arg: object) -> bool:
    if not isinstance(arg, torch.Tensor) or arg.layout != torch.strided:
        return False
    offset = arg.storage_offset()
    return type(offset) is int and offset == 0


def _constant_scan_inputs(
    stmts: list[ast.stmt],
    names: list[str],
    args: tuple[object, ...],
    fn_globals: Mapping[str, object],
    *,
    masked_loads: frozenset[ast.Call] = frozenset(),
) -> frozenset[str]:
    """Bind plain, read-only scan buffers in the constant address space.

    Strict replay has already proved the kernel's effects. Check the final
    AST as well: every external buffer reference must be a direct base of an
    ordinary load/store. In particular, a guarded load helper, a view, or a
    pointer escaping to a ``device``-typed helper does not match. Check the
    launch's conservative overlap fact, which is already in the replay
    shader key, against every writer (including writes after the scan).
    """
    buffers = {
        name: i
        for i, (name, arg) in enumerate(zip(names, args, strict=True))
        if isinstance(arg, torch.Tensor) and arg.numel() > 0
    }
    root = ast.Module(stmts, [])
    uses: set[ast.Name] = set()
    reads: set[str] = set()
    writes: set[str] = set()
    for node in ast.walk(root):
        load, store = tl_load(node), tl_store(node)
        op = load or store
        if op is None:
            continue
        arity = 2 if load is not None else 3
        if op not in masked_loads and (
            len(op.args) != arity
            or op.keywords
            or not (
                isinstance(mask := op.args[-1], ast.Constant) and mask.value is None
            )
        ):
            return frozenset()
        base = op.args[0]
        while isinstance(base, ast.BinOp) and isinstance(base.op, ast.Add):
            base = base.left
        if not isinstance(base, ast.Name) or base.id not in buffers:
            return frozenset()
        uses.add(base)
        (reads if load is not None else writes).add(base.id)
    if not (reads and writes) or any(
        isinstance(n, ast.Name) and n.id in buffers and n not in uses
        for n in ast.walk(root)
    ):
        return frozenset()
    guards = cast(
        "dict[str, tuple[str, ...]]", fn_globals.get(REPEATED_READS_GLOBAL, {})
    )
    overlap = {frozenset((i, j)) for i, j, _ in lane_arg_relations(args)}
    return frozenset(
        src
        for src in reads - writes
        if _constant_base(args[buffers[src]])
        and all(
            src in guards.get(dst, ())
            and frozenset((buffers[src], buffers[dst])) not in overlap
            for dst in writes
        )
    )


def _registered_whole_group(
    collective: ast.Call,
    launch: tuple[int, int, int],
    fn_globals: Mapping[str, object],
) -> bool:
    x, y, z = launch
    if (
        len(collective.args) != 9
        or collective.keywords
        or y != 1
        or z != 1
        or x < 32
        or x & (x - 1)
    ):
        return False
    site, scratch = collective.args[:2]
    return (
        isinstance(site, ast.Name)
        and isinstance(scratch, ast.Name)
        # An ordinary collective over axis 0, not a uniform-run one.
        and fn_globals.get(RED_SITE_GLOBAL_PREFIX + site.id) == (site.id, 0, False)
        and fn_globals.get(TG_BUFFER_GLOBAL_PREFIX + scratch.id)
        == (scratch.id, "float", site.id)
        and [ast.unparse(n) for n in collective.args[3:]]
        == ["tid", "0", str(x), *LAUNCH_DIM_VARS]
    )


def _can_replay_visible_max(
    loop: ast.For,
    collective: ast.Call,
    carry: str,
    stmts: list[ast.stmt],
    names: list[str],
    args: tuple[object, ...],
    fn_globals: dict[str, object],
    launch: tuple[int, int, int] | None,
    baked: Mapping[str, int],
) -> bool:
    """A uniform strict replay of a closed, read-only max loop.

    Both its group result and its replay must reach the entire physical
    threadgroup. The replay may reload bytes only when the existing
    overlap-aware launch guard protects them from every write. Unknown
    effects (including phase/atomic work) never get this specialization.
    """
    if (
        launch is None
        or PHASE_STATE_GLOBAL in fn_globals
        or not _registered_whole_group(collective, launch, fn_globals)
    ):
        return False
    site, scratch = collective.args[:2]
    assert isinstance(site, ast.Name) and isinstance(scratch, ast.Name)
    range_call = loop.iter
    if (
        loop.orelse
        or not isinstance(loop.target, ast.Name)
        or not isinstance(range_call, ast.Call)
        or ast.unparse(range_call.func) != "tl.range"
        or len(range_call.args) != 3
        or range_call.keywords
    ):
        return False
    start, end, step = range_call.args
    if (
        not isinstance(start, ast.Constant)
        or type(start.value) is not int
        or not isinstance(end, ast.Constant)
        or type(end.value) is not int
    ):
        return False
    stride = _static_scan_stride(step, fn_globals, baked)
    if (
        stride is None
        or stride <= 0
        or not (0 <= start.value < end.value <= 2**31 - 1 - stride)
    ):
        return False
    tail_load = (
        canonical_tail_max_load(loop, collective, step, end.value)
        if start.value == 0 and stride == launch[0] and end.value % stride
        else None
    )
    root = ast.Module(stmts, [])
    fixed = {site.id, scratch.id, "tid", *LAUNCH_DIM_VARS, *_reads(range_call)} - {"tl"}
    bound_names = _assigned(stmts)
    if fixed & bound_names:
        return False
    # Besides the identified reduction carry, nothing the replay writes can
    # affect an earlier trip's input or be read outside the replayed loop.
    locals_ = _assigned(loop.body) - {carry}
    inside = set(ast.walk(loop))
    if locals_ & _exposed(loop.body) or any(
        isinstance(n, ast.Name) and n.id in locals_ and n not in inside
        for n in ast.walk(root)
    ):
        return False
    if not all(isinstance(s, ast.Assign) for s in loop.body):
        return False
    writes: set[str] = set()
    reads: set[str] = set()
    for n in ast.walk(root):
        if isinstance(n, ast.stmt) and not isinstance(
            n, (ast.Assign, ast.For, ast.Expr)
        ):
            return False
        if isinstance(n, ast.Assign) and (
            len(n.targets) != 1 or not isinstance(n.targets[0], ast.Name)
        ):
            return False
        if not isinstance(n, ast.Call):
            continue
        fn = ast.unparse(n.func)
        if fn not in _MAX_REPLAY_CALLS:
            return False
        if n in inside:
            if fn.startswith(f"{REDUCTION_NAMESPACE}.") and n is not collective:
                return False
            if tl_store(n) is not None:
                return False
            if tl_load(n) is not None:
                if n is not tail_load and (
                    len(n.args) != 2 or n.keywords or ast.unparse(n.args[1]) != "None"
                ):
                    return False
                src = pointer_base(n.args[0])
                if src is None:
                    return False
                reads.add(src)
        if tl_store(n) is not None:
            if len(n.args) != 3 or n.keywords or ast.unparse(n.args[2]) != "None":
                return False
            dst = pointer_base(n.args[0])
            if dst is None:
                return False
            writes.add(dst)
    buffers = {
        name: i
        for i, (name, t) in enumerate(zip(names, args, strict=True))
        if isinstance(t, torch.Tensor) and t.numel() > 0
    }
    guards = cast(
        "dict[str, tuple[str, ...]]", fn_globals.get(REPEATED_READS_GLOBAL, {})
    )
    if (
        not (reads and writes)
        or reads & writes
        or (reads | writes) & bound_names
        or not (reads | writes) <= buffers.keys()
    ):
        return False
    overlapping = {frozenset((i, j)) for i, j, _ in lane_arg_relations(args)}
    return all(
        src in guards.get(dst, ())
        and frozenset((buffers[src], buffers[dst])) not in overlapping
        for dst in writes
        for src in reads
    )


def _byte_span(t: torch.Tensor) -> tuple[int, int, int]:
    """The storage of a non-empty ``t`` and the byte range in it its
    elements lie in, first byte to one past the last: the range
    ``buffer_overlap`` compares views of one buffer by."""
    first, end = _byte_bounds(t)
    return t.untyped_storage().data_ptr(), first, end


def _reject_aliased_invariant_views(
    views: tuple[str, ...], written: set[str], storages: dict[str, int]
) -> None:
    """Refuse a call where a tensor whose load before its loop MPP ops read
    at the op (``views``, ``mpp_matmul.INVARIANT_VIEWS_GLOBAL``) shares its
    storage with another argument the kernel writes (``written``, from
    :func:`_buffer_access`, which counts an MPP tile store's ``tl.store``):
    the ops would read what the writes leave, where the load before the
    loop read the tensor once.  Codegen stages the view of a tensor it sees
    written (``mpp_matmul._order_memory``), but it tells tensors apart by
    name, and two arguments can share a storage only at the call.  Views of
    one buffer that the kernel only reads (a fused QKV projection's q, k
    and v) keep the view.  The plan key holds which arguments share a
    storage (:func:`_shared_storage`), so a call that shares one where an
    earlier one didn't makes a new plan, and this check runs."""
    for name in views:
        if name not in storages:
            continue
        shared = sorted(
            other
            for other in written
            if other != name and storages.get(other) == storages[name]
        )
        if shared:
            raise exc.BackendUnsupported(
                "metal",
                f"an MPP matmul operand that reads {name}, loaded before its "
                f"loop, at the op, while {shared[0]}, which shares its "
                "storage, is written; pass a separate tensor",
            )


def _reject_aliased_updates(
    repeated_reads: dict[str, tuple[str, ...]],
    spans: dict[str, tuple[int, int, int]],
) -> None:
    """Refuse a call where a tensor that the stores several threads of a
    root repeat write shares a storage with one those stores load
    (``repeated_reads``), the byte ranges their elements lie in intersecting
    (``spans``, from :func:`_byte_span`): at this call they may make an
    in-place update, which each of those threads would apply again.  Views
    whose ranges interleave without sharing an element (``buf[0::2]`` and
    ``buf[1::2]``) are refused too.  Codegen makes such an update through
    one argument land once (``multi_root.write_updates_once``), or refuses
    it in a phased launch, but it tells tensors apart by name, and two
    arguments can share memory only at the call.  The plan key holds the
    overlapping pairs (:func:`_overlapping`), so a call that overlaps where
    an earlier one didn't makes a new plan, and this check runs."""
    for target, loaded in repeated_reads.items():
        if target not in spans:
            continue
        shared = [
            name
            for name in loaded
            if name in spans and _overlap(spans[name], spans[target])
        ]
        if shared:
            raise exc.BackendUnsupported(
                "metal",
                f"{target} overlaps {shared[0]} in memory, which stores that "
                f"several threads of a root repeat, or the tests they run under, "
                f"load while writing {target}: an in-place update each of those "
                "threads would apply, or one their tests would read as it "
                "changes; pass separate tensors",
            )


def _matmul_kinds(body_stmts: list[ast.stmt]) -> tuple[bool, bool, bool]:
    """Whether the body needs MPP's ``matmul2d``, whether it has fragment
    groups (``fragment_mma``), each of which declares its accumulator with a
    ``fragment`` keyword, and whether it has register runs
    (``mpp_registers``).  The planner lowers all of a kernel's groups one
    way, so MPP markers with no fragment group are ``matmul2d``'s."""
    markers = fragments = registers = False
    for node in ast.walk(ast.Module(body=body_stmts, type_ignores=[])):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id.startswith(MARKER_PREFIX):
            markers = True
            fragments |= func.id == ACC and is_fragment_acc(node)
            registers |= func.id == REG_RUN
    return markers and not fragments, fragments, registers


def _grid_runs(body_stmts: list[ast.stmt]) -> bool:
    """Whether the body has register runs whose SIMD groups split the tile
    (``mpp_registers._grid_run``), the ``grid`` keyword of their ``RUN``
    calls, as the body reads before elementize."""
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == RUN
        and any(k.arg == "grid" for k in node.keywords)
        for node in ast.walk(ast.Module(body=body_stmts, type_ignores=[]))
    )


def _stepped_runs(body_stmts: list[ast.stmt]) -> bool:
    """Whether the body has MPP runs of the stepped form
    (``mpp_matmul.steps_nibbles``): form 3 of their ``nibbles`` keyword."""
    for node in ast.walk(ast.Module(body=body_stmts, type_ignores=[])):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == RUN
        ):
            continue
        for k in node.keywords:
            if (
                k.arg == "nibbles"
                and isinstance(k.value, ast.List)
                and ast.literal_eval(k.value.elts[3]) == 3
            ):
                return True
    return False


def _k_split(body_stmts: list[ast.stmt]) -> int:
    """The SIMD groups that split the body's K loops, 1 when one SIMD group
    runs them: the ``split`` of each fragment run (``fragment_mma``) and the
    ``k_split`` of each register run (``mpp_registers``), both keywords of
    the run's ``RUN`` call, as the body reads before elementize."""
    splits = set()
    for node in ast.walk(ast.Module(body=body_stmts, type_ignores=[])):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id != RUN:
                continue
            for keyword in node.keywords:
                if keyword.arg in ("split", "k_split"):
                    split = ast.literal_eval(keyword.value)
                    splits.add(1 if split is None else split[1])
    assert len(splits) <= 1, splits
    return splits.pop() if splits else 1


def _fragment_row_split(body_stmts: list[ast.stmt]) -> tuple[int, str, bool]:
    """The SIMD groups that split the fragment grids' rows (each fragment
    accumulator's ``fragment=(rows, cols, transposed, split, nax)``;
    ``fragment_mma``), 1 when one SIMD group holds them, the first grid
    row of a SIMD group's share (``EmitState.row_base``): every statement
    that names a row, from the kernel's first, starts there, a line's seed
    before any accumulator too; and whether the runs take the M5's 16x16
    atom (``fragment_mma.FragmentAtom``), which a plan decides for all of
    them."""
    grids = set()
    for node in ast.walk(ast.Module(body=body_stmts, type_ignores=[])):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == ACC:
                for keyword in node.keywords:
                    if keyword.arg == "fragment":
                        grids.add(ast.literal_eval(keyword.value))
    splits = {grid[3] for grid in grids}
    atoms = {grid[4] for grid in grids}
    assert len(splits) <= 1 and len(atoms) <= 1, (splits, atoms)
    split = splits.pop() if splits else 1
    nax = bool(atoms.pop()) if atoms else False
    if split == 1:
        return 1, "", nax
    # ``row_split_refusal``: every fragment group's rows lie over one
    # block, in one grid.
    (rows,) = {grid[0] for grid in grids}
    return split, f" + {SIMDGROUP} * {8 * rows}", nax


def _read_inside_slices(
    fn_globals: dict[str, object],
) -> dict[str, frozenset[str]]:
    """Each buffer's full ``:`` slices that no mask bounds, from the module
    globals ``memory_ops`` records (``INSIDE_SLICE_GLOBAL``)."""
    inside: dict[str, set[str]] = {}
    for name, value in fn_globals.items():
        # The host function of a kernel named with the prefix is a global
        # too; only the recorded ``(buffer, index)`` pairs are slices.
        if name.startswith(INSIDE_SLICE_GLOBAL) and isinstance(value, tuple):
            buffer, index = cast("tuple[str, str]", value)
            inside.setdefault(buffer, set()).add(index)
    return {buffer: frozenset(indices) for buffer, indices in inside.items()}


def _uses_reductions(body_stmts: list[ast.stmt]) -> bool:
    """Return True if the body calls into the ``helion_red`` MSL namespace.

    Every reduction the Metal backend emits is routed through that namespace
    (see ``metal/msl_reduction.py``), so this one check decides whether the
    kernel needs the reduction preamble and the SIMD-group index parameter.
    """
    for node in ast.walk(ast.Module(body=body_stmts, type_ignores=[])):
        if isinstance(node, ast.Name) and node.id == REDUCTION_NAMESPACE:
            return True
    return False


def _settle_uniform_sites(
    body_stmts: list[ast.stmt],
    reduction_sites: dict[str, tuple[str, int]],
    uniform_sites: frozenset[str],
    fn_globals: dict[str, object],
    threads_per_threadgroup: tuple[int, int, int] | None,
) -> list[ast.stmt]:
    """Call ``group_uniform_*`` at each site whose operand is the same along
    the axes below its own (``uniform_sites``) where that collective folds
    runs across SIMD groups: the strided path over more lanes than one SIMD
    group.  Every other site keeps its ``group_*``, the same reduction: no
    runs on the other paths, and within one SIMD group the strided
    butterfly folds one copy per run already.  Runs after the passes that
    match ``group_*`` by name (``defer_group_sums``,
    ``fuse_online_softmax``): a site they move or rewrite keeps its operand's
    uniformity, so they see the code they did before."""

    def keeps(site: str) -> bool:
        if site not in uniform_sites or site not in reduction_sites:
            return False
        path, axis = reduction_sites[site]
        if path != "strided":
            return False
        assert threads_per_threadgroup is not None
        dims = _site_dims(fn_globals, site, threads_per_threadgroup)
        return dims[axis] * math.prod(dims[:axis]) > SIMD_WIDTH

    class Settle(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.AST:
            self.generic_visit(node)
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == REDUCTION_NAMESPACE
                and func.attr.removeprefix("group_") in SUPPORTED_REDUCTIONS
                and node.args
                and isinstance(site := node.args[0], ast.Name)
                and keeps(site.id)
            ):
                func.attr = "group_uniform_" + func.attr.removeprefix("group_")
            return node

    if not uniform_sites:
        return body_stmts
    return [Settle().visit(stmt) for stmt in body_stmts]


def _uses_uniform_reductions(body_stmts: list[ast.stmt]) -> bool:
    """Whether the body calls a ``helion_red::group_uniform_*`` collective
    (``_settle_uniform_sites``), whose helpers ``UNIFORM_PREAMBLE`` adds to
    the preamble."""
    return any(
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == REDUCTION_NAMESPACE
        and node.attr.startswith("group_uniform_")
        for node in ast.walk(ast.Module(body=body_stmts, type_ignores=[]))
    )


def _site_dims(
    fn_globals: dict[str, object], site: str, launch: tuple[int, int, int]
) -> tuple[int, int, int]:
    """The thread layout a reduction or top-k site's collective runs over:
    its root's in a phased launch whose roots lay their threads out
    differently (``ticketed_phases.relayout_roots``), else the launch's."""
    per_site = fn_globals.get(SITE_DIMS_GLOBAL, {})
    assert isinstance(per_site, dict)
    return tuple(per_site.get(site, launch))  # type: ignore[return-value]


def _reduction_sites(
    fn_globals: dict[str, object],
    referenced: set[str],
    threads_per_threadgroup: tuple[int, int, int] | None,
) -> dict[str, tuple[str, int]]:
    """Pick each group reduction site's path: ``{site: (path, axis)}``.

    Sites are written by ``metal/reduction.py::_group_site`` as generated
    module-level globals.  The path depends on the launch's threadgroup size,
    which is only final once the whole body is emitted, so it is chosen here
    rather than at codegen.
    """
    sites: dict[str, tuple[str, int]] = {}
    for name in sorted(fn_globals):
        if not name.startswith(RED_SITE_GLOBAL_PREFIX):
            continue
        site, axis, _ = fn_globals[name]  # type: ignore[misc]
        if site not in referenced:
            continue
        assert threads_per_threadgroup is not None
        path = group_path(axis, _site_dims(fn_globals, site, threads_per_threadgroup))
        sites[str(site)] = (path, int(axis))
    return sites


def _uniform_sites(fn_globals: dict[str, object]) -> frozenset[str]:
    """The group reduction sites whose operand is the same along the axes
    below the reduced one (``reduction.uniform_below``)."""
    return frozenset(
        str(value[0])  # type: ignore[index]
        for name, value in fn_globals.items()
        if name.startswith(RED_SITE_GLOBAL_PREFIX) and value[2]  # type: ignore[index]
    )


def _topk_sites(
    fn_globals: dict[str, object],
    referenced: set[str],
    threads_per_threadgroup: tuple[int, int, int] | None,
) -> dict[str, tuple[TopkSite, TopkLayout]]:
    """Each ``torch.topk`` site the body calls and its layout at the launch,
    or at its root's in a re-laid-out phased launch (``_site_dims``;
    ``topk.layout``); written by ``topk.codegen_topk_metal`` as generated
    module-level globals, like the reduction sites."""
    sites: dict[str, tuple[TopkSite, TopkLayout]] = {}
    for name in sorted(fn_globals):
        if not name.startswith(TOPK_SITE_GLOBAL_PREFIX):
            continue
        site_name, axis, span, k, largest, dtype = fn_globals[name]  # type: ignore[misc]
        if f"{site_name}_push" not in referenced:
            continue
        assert threads_per_threadgroup is not None
        site = TopkSite(
            str(site_name),
            int(axis),
            int(span),
            int(k),
            bool(largest),
            getattr(torch, str(dtype)),
        )
        lay = topk_layout(
            site.axis,
            site.span,
            _site_dims(fn_globals, site.name, threads_per_threadgroup),
        )
        check_topk_scratch(site, lay)
        sites[site.name] = (site, lay)
    return sites


def _check_selections_run_once(body: list[ast.stmt], inits: frozenset[str]) -> None:
    """Refuse a body in which a lane jam copied a ``torch.topk`` selection
    per lane (an MPP op's jam around it): the copies would share the site's
    threadgroup scratch, and the reads after them see one copy's results."""
    starts = Counter(
        node.func.id
        for stmt in body
        for node in ast.walk(stmt)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in inits
    )
    if copied := sorted(name for name, count in starts.items() if count > 1):
        raise exc.BackendUnsupported(
            "metal",
            f"a lane loop jammed around an MPP op copies torch.topk's selection "
            f"({copied[0].removesuffix('_init')}) once per lane, and the copies "
            "would share its threadgroup scratch; give the selection's rows "
            "their own threads (smaller tiles, more num_warps)",
        )


def _compensated_sum_calls(body_stmts: list[ast.stmt]) -> list[ast.Call]:
    return [
        node
        for stmt in body_stmts
        for node in ast.walk(stmt)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == REDUCTION_NAMESPACE
        and node.func.attr in (COMPENSATED_SUM, SINGLE_SCOPE_COMPENSATED_SUM)
    ]


def _compensated_scratch(
    body_stmts: list[ast.stmt],
    declared: list[tuple[str, str, int | str]],
    taken: set[str],
    fn_globals: dict[str, object],
    reduction_sites: dict[str, tuple[str, int]],
    layout: tuple[int, int, int] | None,
) -> list[tuple[str, str, int | str]]:
    """Keep the scalar buffer/site, and add independent pair and vote storage."""
    by_name = {name: (dtype, slots) for name, dtype, slots in declared}
    pairs: dict[tuple[str, str], str] = {}
    vote_slots = 1  # The helper takes a pointer even on the SIMD-only path.

    def fresh(name: str) -> str:
        while name in taken:
            name += "_"
        taken.add(name)
        return name

    votes = fresh("_red_compensated_votes")
    phased = uses_phases(body_stmts)
    for call in _compensated_sum_calls(body_stmts):
        site, scratch = call.args[:2]
        assert isinstance(site, ast.Name) and isinstance(scratch, ast.Name)
        assert by_name[scratch.id] == ("float", site.id)
        assert layout is not None
        dims = _site_dims(fn_globals, site.id, layout)
        path, axis = reduction_sites[site.id]
        # The extra whole-group vote may use barriers only with a proven
        # physical layout. For the SIMD-only route the existing collective
        # already stays wholly within one physical SIMD group.
        workgroup_vote = (
            path == "shared_tree" or math.prod(dims[: axis + 1]) > SIMD_WIDTH
        )
        threads = math.prod(layout)
        if dims != layout or (workgroup_vote and (phased or threads % SIMD_WIDTH)):
            raise _PairOptimizationUnavailable(
                "metal", "cannot prove compensated vote participation for this layout"
            )
        if workgroup_vote:
            vote_slots = max(vote_slots, threads // SIMD_WIDTH)
        # A whole-workgroup vote is exact if all threads reduce together.
        # A SIMD vote is exact if the axis fills the SIMD with no interleave.
        single_scope = (
            dims[axis] == threads
            if workgroup_vote
            else dims[axis] == SIMD_WIDTH and math.prod(dims[:axis]) == 1
        )
        if single_scope:
            assert isinstance(call.func, ast.Attribute)
            call.func.attr = SINGLE_SCOPE_COMPENSATED_SUM
        key = site.id, scratch.id
        if key not in pairs:
            pairs[key] = fresh(f"{scratch.id}_pair")
        call.args[1:2] = [
            ast.copy_location(ast.Name(id=pairs[key], ctx=ast.Load()), scratch),
            scratch,
            ast.copy_location(ast.Name(id=votes, ctx=ast.Load()), scratch),
        ]
    return [
        *((name, "float2", site) for (site, _), name in pairs.items()),
        (votes, "uint", vote_slots),
        *declared,
    ]


def _threadgroup_buffers(
    body_stmts: list[ast.stmt],
    fn_globals: dict[str, object],
    referenced: set[str],
    reduction_sites: dict[str, tuple[str, int]],
    threads_per_threadgroup: tuple[int, int, int] | None,
    topk_sites: dict[str, tuple[TopkSite, TopkLayout]],
    reserved: int = 0,
    *,
    names_reserved: Iterable[str] = (),
) -> tuple[list[ast.stmt], list[tuple[str, str, int]]]:
    """Collect ``(name, metal_dtype, slots)`` scratch declarations to hoist,
    with MPP tiles that are never live together sharing one
    (:func:`tile_sharing.share_tiles`, which edits the body in place and
    returns it).

    Written by ``metal/reduction.py::alloc_threadgroup_buffer`` as generated
    module-level globals, the same transport ``_BLOCK_SIZE_*`` uses.  Only
    buffers this kernel body actually references are declared, so a global left
    behind by discarded codegen cannot consume threadgroup memory here.  A
    group reduction's buffer is sized for its site's path; one the path never
    touches still needs a declaration, of one slot.  A ``strided`` site spends
    up to a slot per thread to save a collective per row, so while the scratch
    exceeds the threadgroup memory the largest such site falls back to the
    ``masked`` path (updating ``reduction_sites``), whose slots are one per
    SIMD group.  Kernels whose scratch still exceeds it are unsupported.
    ``reserved`` bytes, the line reductions' exchanges declared at MSL
    emission (``mpp_lines.EXCHANGE_BYTES_GLOBAL``), count against it too.
    """
    declared = _referenced_buffers(
        [
            cast("tuple[str, str, int | str]", fn_globals[name])
            for name in sorted(fn_globals)
            if name.startswith(TG_BUFFER_GLOBAL_PREFIX)
        ],
        referenced,
    )
    body_stmts, declared = share_tiles(body_stmts, declared)

    def slots(buf_slots: int | str) -> int:
        if isinstance(buf_slots, int):
            return buf_slots
        if (site_name := buf_slots.partition(".")[0]) in topk_sites:
            site, lay = topk_sites[site_name]
            return topk_scratch_slots(site, lay, buf_slots.partition(".")[2])
        path, axis = reduction_sites[buf_slots]
        assert threads_per_threadgroup is not None
        dims = _site_dims(fn_globals, buf_slots, threads_per_threadgroup)
        return max(1, group_scratch_slots(path, dims, axis))

    def site_bytes(site: str) -> int:
        return sum(
            MSL_SCALAR_BYTES[dtype] * slots(buf_slots)
            for _, dtype, buf_slots in declared
            if buf_slots == site
        )

    def buffers() -> list[tuple[str, str, int]]:
        return [(name, dtype, slots(buf_slots)) for name, dtype, buf_slots in declared]

    def used() -> int:
        return reserved + sum(MSL_SCALAR_BYTES[dtype] * n for _, dtype, n in buffers())

    strided = sorted(s for s, (path, _) in reduction_sites.items() if path == "strided")
    while used() > MAX_THREADGROUP_MEMORY_BYTES and strided:
        site = max(strided, key=site_bytes)
        strided.remove(site)
        reduction_sites[site] = ("masked", reduction_sites[site][1])
    if used() > MAX_THREADGROUP_MEMORY_BYTES:
        raise exc.BackendUnsupported(
            "metal",
            (
                "reduction scratch, MPP staging and row exchanges"
                if reserved
                else "reduction scratch and MPP staging"
            )
            + f" need {used()} bytes of "
            f"threadgroup memory (max {MAX_THREADGROUP_MEMORY_BYTES})"
            + (
                f", the scratch of {len(topk_sites)} torch.topk selection(s) included"
                if topk_sites
                else ""
            )
            + stride_hint(_runtime_strides(fn_globals)),
        )
    if _compensated_sum_calls(body_stmts):
        # Freeze the budget-resolved scalar paths. Adding pair/vote scratch
        # must not switch the scalar retry from strided to masked.
        declared = _compensated_scratch(
            body_stmts,
            declared,
            referenced | fn_globals.keys() | set(names_reserved),
            fn_globals,
            reduction_sites,
            threads_per_threadgroup,
        )
        if used() > MAX_THREADGROUP_MEMORY_BYTES:
            raise _PairOptimizationUnavailable(
                "metal",
                f"compensated reductions need {used()} bytes of threadgroup memory "
                f"(max {MAX_THREADGROUP_MEMORY_BYTES})",
            )
    return body_stmts, buffers()


def _runtime_strides(
    fn_globals: Mapping[str, object],
) -> dict[str, tuple[int, ...]] | None:
    """The tensors the MPP plan staged because their matrix dims' strides
    are run-time values (``mpp_matmul.RUNTIME_STRIDES_GLOBAL``), or None."""
    return cast(
        "dict[str, tuple[int, ...]] | None", fn_globals.get(RUNTIME_STRIDES_GLOBAL)
    )


def least_threadgroup_buffers(
    body_stmts: list[ast.stmt],
    module_statements: list[ast.stmt],
    drop: Collection[str] = (),
) -> list[tuple[str, str, int]]:
    """The fewest threadgroup buffers :func:`_threadgroup_buffers` can declare
    for a generated kernel, read at codegen from its device body and module
    statements: the buffers the body names, MPP tiles merged as
    :func:`tile_sharing.share_tiles` merges them, and each group reduction's
    buffer at one slot, the least any path takes.  Grid runs' tiles and the
    split buffer, sized at MSL assembly, are left out.  The buffers in
    ``drop`` are left out before the tiles merge: what the kernel would
    declare without them.  The count holds as long as the passes that run
    before :func:`_threadgroup_buffers` (online-softmax fusion, deferred
    sums, element loops, lane passes) drop no buffer's reference and
    shorten no tile's live range."""
    # Unparsed and parsed again: the source the kernel's MSL is read from.
    body = ast.parse(
        ast.unparse(ast.Module(body=list(body_stmts), type_ignores=[]))
    ).body
    entries = [
        entry
        for stmt in module_statements
        if isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(target := stmt.targets[0], ast.Name)
        and target.id.startswith(TG_BUFFER_GLOBAL_PREFIX)
        and (entry := ast.literal_eval(stmt.value))[0] not in drop
    ]
    referenced = {
        node.id
        for stmt in body
        for node in ast.walk(stmt)
        if isinstance(node, ast.Name)
    }
    _, declared = share_tiles(body, _referenced_buffers(entries, referenced))
    return [
        (name, dtype, slots if isinstance(slots, int) else 1)
        for name, dtype, slots in declared
    ]


def check_materialized_dot_body(
    body_stmts: list[ast.stmt],
    module_statements: list[ast.stmt],
    launch: tuple[int, int, int],
    tensor_dtypes: Mapping[str, torch.dtype],
) -> None:
    """Check the alternate plan before it reaches runtime MSL assembly.

    Scalar staging and atomics can require lane jams which the launch's
    layout cannot take. Size scratch after that same expansion and sharing,
    rather than counting the unshared logical tiles (or waiting for launch).
    """
    from .fragment_mma import FRAGMENT_LOWERING
    from .mask_elision import MppHandoffUnavailable
    from .mpp_matmul import elementize
    from .mpp_registers import REGISTER_LOWERING

    body = ast.parse(ast.unparse(ast.Module(body=body_stmts, type_ignores=[]))).body
    buffers = frozenset(
        target.id[len(TG_BUFFER_GLOBAL_PREFIX) :]
        for stmt in module_statements
        if isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(target := stmt.targets[0], ast.Name)
        and target.id.startswith(TG_BUFFER_GLOBAL_PREFIX)
    )
    hints = _DropTritonHints()
    try:
        body = elementize(
            [hints.visit(s) for s in body],
            tensor_dtypes,
            buffers,
            launch,
            FRAGMENT_LOWERING,
            REGISTER_LOWERING,
        )
    except exc.BackendUnsupported as error:
        raise MppHandoffUnavailable(str(error)) from error
    if not assembled_buffers_fit(
        [ast.fix_missing_locations(stmt) for stmt in body], module_statements, launch, 0
    ):
        raise MppHandoffUnavailable(
            "materialized dot handoff exceeds the Metal threadgroup scratch budget"
        )


def assembled_buffers_fit(
    body_stmts: list[ast.stmt],
    module_statements: list[ast.stmt],
    launch: tuple[int, int, int],
    reserved: int,
) -> bool:
    """Whether :func:`_threadgroup_buffers` fits a generated kernel's
    buffers, sized as it sizes them at ``launch`` (each reduction site on
    the path it picks, each ``torch.topk`` site's scratch), beside
    ``reserved`` bytes: read at codegen, as :func:`least_threadgroup_buffers`
    reads them, so that a pass whose line exchanges leave too little can
    retry without them before MSL assembly refuses it.  The tiles of grid
    runs (``mpp_registers.grid_tiles``) are sized only as the body is
    emitted, so a body with any is taken not to fit."""
    if _grid_runs(body_stmts):
        return False
    body = ast.parse(
        ast.unparse(ast.Module(body=list(body_stmts), type_ignores=[]))
    ).body
    prefixes = (
        TG_BUFFER_GLOBAL_PREFIX,
        RED_SITE_GLOBAL_PREFIX,
        TOPK_SITE_GLOBAL_PREFIX,
        SITE_DIMS_GLOBAL,
    )
    fn_globals: dict[str, object] = {
        target.id: ast.literal_eval(stmt.value)
        for stmt in module_statements
        if isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(target := stmt.targets[0], ast.Name)
        and target.id.startswith(prefixes)
    }
    referenced = names_in(body)
    try:
        _threadgroup_buffers(
            body,
            fn_globals,
            referenced,
            _reduction_sites(fn_globals, referenced, launch),
            launch,
            _topk_sites(fn_globals, referenced, launch),
            reserved=reserved,
        )
    except exc.BackendUnsupported:
        return False
    return True


def fragment_tile_bytes(
    body_stmts: list[ast.stmt], module_statements: list[ast.stmt]
) -> int:
    """The bytes of the fragment runs' tiles (``fragment_mma.tile_buffer``)
    a generated kernel declares, read at codegen: a tile's name reaches the
    body only inside its run's marker, which MSL assembly expands, so
    :func:`least_threadgroup_buffers` leaves the tiles out."""
    source = ast.unparse(ast.Module(body=list(body_stmts), type_ignores=[]))
    tiles = {
        name: MSL_SCALAR_BYTES[dtype] * slots
        for stmt in module_statements
        if isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(target := stmt.targets[0], ast.Name)
        and target.id.startswith(TG_BUFFER_GLOBAL_PREFIX + TILE_PREFIX)
        for name, dtype, slots in [ast.literal_eval(stmt.value)]
        if repr(name) in source
    }
    return sum(tiles.values())


def least_threadgroup_bytes(
    body_stmts: list[ast.stmt],
    module_statements: list[ast.stmt],
    drop: Collection[str] = (),
) -> int:
    """The bytes of :func:`least_threadgroup_buffers`."""
    return sum(
        MSL_SCALAR_BYTES[dtype] * slots
        for _, dtype, slots in least_threadgroup_buffers(
            body_stmts, module_statements, drop
        )
    )


def _referenced_buffers(
    entries: Iterable[tuple[str, str, int | str]], referenced: set[str]
) -> list[tuple[str, str, int | str]]:
    """The ``(name, dtype, slots)`` buffer declarations whose names the body
    reads (``referenced``): a global left behind by discarded codegen
    declares nothing."""
    return [
        (str(name), str(dtype), slots)
        for name, dtype, slots in entries
        if name in referenced
    ]


def _raise_if_mpp_unsupported_device() -> None:
    if not torch.backends.mps.is_available():
        return
    device_name = torch._C._mps_get_name()  # type: ignore[attr-defined]
    if "paravirtual" in device_name.lower():
        raise exc.BackendUnsupported(
            "metal",
            "MPP matmul lowering is not supported on Apple paravirtual MPS "
            "devices; use a physical Apple GPU such as a self-hosted M-series "
            "runner",
        )
