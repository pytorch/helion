"""Python AST → MSL C++ statement-level translation functions.

Provides pure functions for converting Python AST nodes to MSL C++ text.
Used by ``metal_jit._generate_msl_kernel`` to translate the body of a
``@metal_jit`` decorated function into MSL source code.

MetalOverrides (reused from Inductor's MPS codegen) emits MSL expression strings;
``msl_expr`` parses them into Python AST (``metal::precise::sin`` →
``metal.precise.sin``, ``static_cast<T>(x)`` → ``static_cast(T, x)``,
``a && b`` → ``a and b``, ...) and this module prints that AST back as MSL.

Handles:
  - Statement-level Python→C++ translation (assignments, if/for, etc.)
  - ``tl.load(ptr + offset, mask, other=0)`` → ``(mask ? *(ptr+offset) : (T)(0))``
    (``select_masked_loads`` first turns a read-only buffer's into
    ``_helion_masked(ptr[mask ? offset : 0], mask, 0)``)
  - ``tl.store(ptr + offset, val, mask)`` → ``if (mask) { *(ptr+offset) = val; }``
  - ``static_cast(T, x)`` → ``static_cast<T>(x)`` (and the other ``TEMPLATE_CALLS``)
  - C++ namespace restoration: ``metal.precise.sin`` → ``metal::precise::sin``
  - Generic function call fallback (main handler for MetalOverrides expressions)
"""

from __future__ import annotations

import ast
from collections import Counter
import contextlib
import copy
import dataclasses
import functools
import re
from typing import TYPE_CHECKING
from typing import Iterator
from typing import cast

from ... import exc
from . import coop_layout
from . import mpp_lines
from ._constants import SIMD_WIDTH
from .coop_layout import DestinationOp
from .coop_layout import same_destination_layout
from .fragment_lines import element_reads
from .fragment_lines import emit_hold_loop
from .fragment_lines import emit_line_loop
from .fragment_lines import emit_line_reduce
from .fragment_mma import BF16_BITS
from .fragment_mma import EarlyLoad
from .fragment_mma import SharePipe
from .fragment_mma import emit_fragment_acc
from .fragment_mma import emit_fragment_hoist
from .fragment_mma import emit_fragment_run
from .fragment_mma import emit_split_combine
from .fragment_mma import emit_tile_copies
from .fragment_mma import fragment_elements
from .fragment_mma import is_fragment_acc
from .fragment_mma import pipeline_tile_copies
from .fragment_mma import prefetch_loads
from .fragment_mma import split_runs
from .fragment_mma import state_atom
from .fragment_mma import tile_copy_groups
from .lane_fold import BF16_CAST
from .lane_fold import INSIDE_LOAD
from .lane_fold import LANE_PUT
from .lane_fold import MASKED_LOAD
from .lane_fold import is_lane_loop
from .lane_fold import load_mask_other
from .lane_fold import tl_load
from .lane_fold import tl_store
from .lane_vectors import RUN_LOADS
from .lane_vectors import VECTOR_ALIGNED
from .lane_vectors import VECTOR_LOADS
from .lane_vectors import is_alignment_version
from .lane_vectors import run_buffer
from .loop_counter import counter_type
from .mpp_matmul import ACC_SEED
from .mpp_matmul import FRAG_HOIST_LOOP
from .mpp_matmul import FRAG_RUN
from .mpp_matmul import HOLD_LOOP
from .mpp_matmul import LINE_ACC
from .mpp_matmul import LINE_RED
from .mpp_matmul import LINES
from .mpp_matmul import NIBBLE_FORMATS
from .mpp_matmul import REG_RUN
from .mpp_registers import emit_register_combine
from .mpp_registers import emit_register_run
from .mpp_registers import grid_origins
from .mpp_registers import operand_lanes
from .mpp_registers import register_atom
from .mpp_registers import register_split_runs
from .msl_expr import DEVICE_BARRIER
from .msl_expr import GLOBAL_SCOPE
from .msl_expr import TEMPLATE_CALLS
from .msl_expr import _cast
from .msl_expr import is_atomic_add
from .msl_phases import PHASE_NAMESPACE
from .msl_reduction import REDUCTION_NAMESPACE
from .operand_elements import SIMDGROUP
from .operand_elements import split_range
from .search_surface import STEP_HALF
from .search_surface import STEP_K
from .tile_stash import UNROLL

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping

    from .affine_fold import Fact
    from .coop_layout import Atom
    from .coop_layout import RowElements
    from .coop_layout import RowLayout
    from .mpp_registers import CoopLanes
    from .operand_elements import ElementBody


@dataclasses.dataclass
class EmitState:
    """Mutable state passed through ``_emit_stmts`` calls.

    Tracks declared variable names (to avoid duplicate ``auto`` declarations).

    Declarations are tracked per C++ block scope.  A rolled reduction emits
    several sibling ``for`` loops that assign the same Helion variable (e.g.
    ``rindex_1``); each needs its own ``auto`` because the previous loop's
    declaration went out of scope at its closing brace.
    """

    declared: set[str] = dataclasses.field(default_factory=set)
    _enclosing: list[set[str]] = dataclasses.field(default_factory=list)
    #: Each MPP cooperative tensor's name, or a reference alias's, to its root.
    coop: dict[str, str] = dataclasses.field(default_factory=dict)
    #: MPP group ids whose runs step K in registers (``_emit_step_run``): their
    #: epilogue stores skip ``_RunStore`` vec4 coalescing, which raises register
    #: pressure on the stepped register-file budget.
    stepped_gids: set[int] = dataclasses.field(default_factory=set)
    #: Each cooperative root's MPP group id and its lhs, rhs and acc element
    #: types.
    coop_group: dict[str, tuple[int, tuple[str, str, str]]] = dataclasses.field(
        default_factory=dict
    )
    #: Each cooperative root's M and N blocks.
    coop_tile: dict[str, tuple[int, int]] = dataclasses.field(default_factory=dict)
    #: Each grid-run cooperative root's ``(sg_m, sg_n)`` SIMD-group grid.
    coop_grid_dims: dict[str, tuple[int, int]] = dataclasses.field(default_factory=dict)
    #: Grid-run roots where some SIMD groups can lie wholly past M's live rows:
    #: maps root to a SIMD-group-uniform MSL condition so idle SIMD groups skip
    #: step/element loops while still participating in threadgroup staging.
    coop_idle_sg: dict[str, str] = dataclasses.field(default_factory=dict)
    #: The cooperative roots whose descriptor rounds a size-1 dim up.
    coop_rounded: set[str] = dataclasses.field(default_factory=set)
    #: The folds' roots (``mpp_matmul._plan_fold``): their update loops read
    #: the product's tensor, of the same group, at the same index.
    coop_fold: set[str] = dataclasses.field(default_factory=set)
    #: Fragment fold roots whose carry holds float32 over an int32 product
    #: (``bits='float'``); kept natively as ``float[]`` on fragment runs.
    coop_fold_float: set[str] = dataclasses.field(default_factory=set)
    #: The roots whose elements hold another type's bits, to that type and
    #: the tensor's own: a float32 fold of an int8 product, in an int32
    #: tensor of the product's op (``mpp_matmul.MppGroup.bits_of``).  Their
    #: element loops read each element as that type and write it back as its
    #: bits.
    coop_bits: dict[str, tuple[str, str]] = dataclasses.field(default_factory=dict)
    #: An int8 op that can round a large carry holds the low 16 bits and
    #: a second cooperative tensor of the same layout holds the high 16.
    coop_hi: dict[str, str] = dataclasses.field(default_factory=dict)
    put_hi: str | None = None
    #: Each MPP root's op M and N, which bound its elements per thread.
    coop_dims: dict[str, tuple[int, int]] = dataclasses.field(default_factory=dict)
    #: Each fragment group's accumulator root to its fragment grid ``(rows,
    #: cols, transposed)`` (``fragment_mma``).
    fragments: dict[str, tuple[int, int, int]] = dataclasses.field(default_factory=dict)
    #: The kernel's names that are constants, which a fragment run folds its
    #: elements' index arithmetic over and tabulates their decodes with
    #: (``operand_elements.kernel_constants``).
    constants: dict[str, int | float] = dataclasses.field(default_factory=dict)
    #: Each ``constant`` table (``tabulate``) by its element type and
    #: entries, to its name; the kernel's source declares them.
    tables: dict[tuple[str, tuple[str, ...]], str] = dataclasses.field(
        default_factory=dict
    )
    #: The fragment accumulators whose runs order their MMAs fragment by
    #: fragment (``fragment_mma``'s ``by_fragment``).
    by_fragment: set[str] = dataclasses.field(default_factory=set)
    #: Each fragment run's K offset, the loads its K loop issues a tile
    #: early, to the registers holding them, the elements built to find
    #: them and the sides whose loads those are (``fragment_mma``'s
    #: ``prefetch_loads``), by the run's loop.
    prefetch: dict[
        ast.For,
        tuple[
            str,
            dict[EarlyLoad, str],
            dict[tuple[int, int, int], ElementBody],
            frozenset[int],
        ],
    ] = dataclasses.field(default_factory=dict)
    #: How many prefetch registers the kernel has named, which keeps their
    #: names unique.
    early_count: int = 0
    #: A fragment run's view sides read a tile early four elements at a
    #: time: each ``(side, step, first element)`` to the register holding
    #: them (``fragment_mma.prefetch_loads``), by the run's loop.
    vector_early: dict[ast.For, dict[tuple[int, int, int], str]] = dataclasses.field(
        default_factory=dict
    )
    #: A fragment run's shared side built a tile ahead
    #: (``fragment_mma.prefetch_loads``), by the run's loop.
    share_pipes: dict[ast.For, SharePipe] = dataclasses.field(default_factory=dict)
    #: The SIMD groups that split each fragment or register run's K loop
    #: (``fragment_mma``, ``mpp_registers``),
    #: the offsets of the split loops being emitted, and the float slots
    #: their combines pass accumulators through.
    split: int = 1
    split_loops: list[str] = dataclasses.field(default_factory=list)
    split_slots: int = 0
    #: The element an element loop's ``_helion_mpp_put`` writes, and the
    #: type it converts the value to first, if any.
    put: str = "*_it"
    put_type: str | None = None
    #: The value and storage types of the element it writes as bits, if it
    #: does (``coop_bits``).
    put_bits: tuple[str, str] | None = None

    #: Each grid run's group to its tile's type, rows and K positions
    #: (``mpp_registers._emit_grid``).
    grid_runs: dict[int, tuple[str, int, int]] = dataclasses.field(default_factory=dict)
    #: The steps of the register runs of the loop being emitted, which share
    #: each of its iterations' code (``mpp_registers.emit_register_run``); 0
    #: outside a loop.
    register_steps: int = 0
    #: Each register group's accumulator root to its op (``mpp_registers``).
    register_atoms: dict[str, Atom] = dataclasses.field(default_factory=dict)
    #: Each accumulator root of a grid run (``mpp_registers._grid_run``) to
    #: the names of its SIMD group's sub-tile's first row and column.
    coop_grid: dict[str, tuple[str, str]] = dataclasses.field(default_factory=dict)
    #: Each fresh accumulator (``mpp_matmul._acc_expr``'s ``fresh``) of an op
    #: in multiply mode, which its run writes, to the fill its elements take
    #: where the run's views are empty (:func:`_emit_coop_run`).
    coop_fresh: dict[str, str] = dataclasses.field(default_factory=dict)
    #: Whether the kernel runs on the GPU here, which the register operands'
    #: layouts are then probed on (``coop_layout``).
    on_gpu: bool = False
    #: The launch's threads per threadgroup, when it fixes them.
    threads: int | None = None
    #: Each cooperative root of an op on device or threadgroup tensors at
    #: the threadgroup's scope (not a register op's) to the op
    #: (:func:`_coop_tile_store`).
    coop_ops: dict[str, DestinationOp] = dataclasses.field(default_factory=dict)
    #: How many cooperative tile stores the kernel has named.
    tile_stores: int = 0
    #: Each tensor argument's MSL element type, which a register run's
    #: packed codes are read as (``bit_windows``).
    tensor_types: dict[str, str] = dataclasses.field(default_factory=dict)
    #: How many windows of packed codes the kernel has named
    #: (``bit_windows``), which keeps their names unique.
    window_count: int = 0
    #: The lane bases of those layouts' elements: each base's values to its
    #: name, the preamble's declarations of them, the facts the fold knows of
    #: them, and each op's operand's elements in terms of them.
    lane_names: dict[tuple[int, ...], str] = dataclasses.field(default_factory=dict)
    lane_decls: list[str] = dataclasses.field(default_factory=list)
    #: The buffers the body reads through a ``device`` pointer: MPP device
    #: tensors' views (``_coop_view``), grid runs' staging reads and packed
    #: code windows (``mpp_registers``), and fragment runs' tile copies
    #: (``fragment_mma._TileCopy``).
    device_views: set[str] = dataclasses.field(default_factory=set)
    #: Whether a fragment run reads a masked view's elements four at a time
    #: (``fragment_mma.PACKED_READ``), whose helper the kernel then declares.
    packed_reads: bool = False
    #: The buffers that ``hl.barrier()`` phases hand on, which the body reads
    #: through their ``coherent(device)`` aliases
    #: (``msl_phases.coherent_param_prologue``).
    coherent: frozenset[str] = frozenset()
    lane_facts: dict[str, Fact] = dataclasses.field(default_factory=dict)
    lanes: dict[tuple[Atom, str, bool], CoopLanes] = dataclasses.field(
        default_factory=dict
    )
    #: Each fragment row value (``fragment_lines``) declared so far, to its
    #: row slots, and a line reduction's partial and combine, which its
    #: ``_helion_mpp_line_acc`` folds an element into.
    lines: dict[str, int] = dataclasses.field(default_factory=dict)
    #: An MPP plan's line layouts (``mpp_lines``): each M block's rows, and
    #: each group's elements by row slot with its block, by gid.
    mpp_lines: dict[int, RowLayout] = dataclasses.field(default_factory=dict)
    mpp_rows: dict[int, tuple[int, RowElements]] = dataclasses.field(
        default_factory=dict
    )
    #: Whether max and min lines fold with MSL's ``max`` and ``min``, with
    #: no NaN tests (the lanes keeping their tie-break): a kernel compiled under
    #: its ``fast_math`` setting (``_constants.FAST_MATH_GLOBAL``).
    fast_folds: bool = False
    #: The float slots the MPP line reductions' exchanges take so far
    #: (``mpp_lines.LINE_EXCHANGE``).
    line_exchange: int = 0
    #: The threadgroup tiles a thread may have written since the last
    #: barrier every thread passed on its way here, or None when that is
    #: unknown (in and after a loop, after an ``if``).  An MPP op none of
    #: whose staged tiles is among them needs no barrier before its run
    #: (:func:`_emit_coop_run`): the last barrier made every write of them
    #: visible.
    tg_written: set[str] | None = dataclasses.field(default_factory=set)
    #: The threadgroup tiles staging writes store four elements at a time
    #: (:func:`_stage_runs`), which their declarations align to 16 bytes.
    vector_tiles: set[str] = dataclasses.field(default_factory=set)

    #: Each register array's (a line's, a held value's) Metal element type,
    #: from its FX node's dtype (``fragment_lines.codegen_slot``); a line's
    #: copy takes its source's when declared.
    slot_types: dict[str, str] = dataclasses.field(default_factory=dict)
    line_acc: tuple[str, str] | None = None
    #: Each held element value (``fragment_lines``), a lane's elements of a
    #: fragment root in registers, to its root.
    held: dict[str, str] = dataclasses.field(default_factory=dict)
    #: ``" + _frag_sg * R"``, the first grid row of this SIMD group's share
    #: when SIMD groups split the fragment rows (``fragment_mma``), else "";
    #: set from the kernel's fragment grids before its first statement.
    row_base: str = ""
    #: The SIMD groups that split them, 1 when one holds them.
    row_split: int = 1
    #: Whether the fragment runs take the M5's 16x16 atom
    #: (``fragment_mma.FragmentAtom``); set from the kernel's fragment grids
    #: with ``row_base``.
    nax: bool = False
    #: The tiles of fragment runs' tile sides whose copies were emitted
    #: (``fragment_mma.tile_copy_groups``).
    tiles_copied: set[str] = dataclasses.field(default_factory=set)
    #: Each pipelined tile (``fragment_mma.pipeline_tile_copies``) of the K
    #: loop being emitted, to the registers its copy writes it from.
    tile_regs: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    #: How many K loops have pipelined each tile's copies so far
    #: (``fragment_mma.pipeline_tile_copies``): sibling loops that share a
    #: tile (``fragment_mma.tile_buffer``) name their registers apart.
    tile_pipes: dict[str, int] = dataclasses.field(default_factory=dict)
    #: Each 4-bit view's tile that a K loop being emitted pipelines
    #: (:func:`_pipeline_nibble_stages`), by tile name: the registers its copy
    #: reads ahead into and the loop that alternates its two tiles.
    nibble_pipes: dict[str, NibblePipe] = dataclasses.field(default_factory=dict)
    #: The quotients a kernel indexed in 32 bits divides in 32 bits
    #: (:func:`index_quotients`): each name to the loop offset it divides and
    #: the divisor.
    quotients: dict[str, tuple[str, int]] = dataclasses.field(default_factory=dict)
    #: Whether the kernel, one with stepped runs, indexes in 32 bits
    #: (``_constants.INDEX_32_GLOBAL``) and every tensor's elements lie
    #: within 2**31 of its base (``metal_jit._spans_fit``): the stepped
    #: form's views then offset their pointers in 32 bits
    #: (:func:`_view_bounds`' ``narrow``).
    index32: bool = False
    #: The kernel's fixed steps, including reduction blocks and the core count.
    block_sizes: dict[str, int] = dataclasses.field(default_factory=dict)
    #: Integer parameters declared int, also when computed by an export.
    baked_ints: frozenset[str] = frozenset()
    #: Direct scalar stops bounded by the native launch key.
    small_stops: frozenset[str] = frozenset()
    #: Whether the range loop being emitted is versioned on its views'
    #: alignment (:func:`_emit_for`): the stepped form's gather and prefetch
    #: then write both versions of their reads (:data:`_PLAIN`).
    versioning: bool = False
    #: Whether the loop being emitted sits in one the walker unrolls whole
    #: (``tile_stash.UNROLL``): every lane loop inside it is unrolled whole
    #: too, so the indices it computes from their targets are constants.
    unroll_whole: bool = False
    #: The kernel's identifiers, its parameters' and its body's
    #: (:meth:`fresh`).
    taken: frozenset[str] = frozenset()
    #: The cooperative tensors whose rows past M's loop end nothing reads
    #: (``_helion_mpp_acc``'s ``rows``, ``mpp_matmul.rows_unobserved``), to
    #: M's tile offset and loop end: the stepped gather loads those rows
    #: unmasked where its view's rows are the tile's (:class:`_StepGather`).
    coop_rows: dict[str, tuple[str, int]] = dataclasses.field(default_factory=dict)

    def coop_element(self, root: str, value: str = "(*_it)", slot: str = "_ei") -> str:
        """Read the full accumulator at a cooperative element slot."""
        if (high := self.coop_hi.get(root)) is not None:
            return f"as_type<int>((uint({high}[{slot}]) << 16) | uint({value}))"
        bits = self.coop_bits.get(root)
        if bits is None:
            return value
        inner = "*_it" if value == "(*_it)" else value
        return f"as_type<{bits[0]}>({inner})"

    def put_element(
        self, dest: str, high: str | None, value: str, slot: str = "_ei"
    ) -> str:
        """Store one slot, evaluating the source before changing either half."""
        if high is None:
            return f"{dest} = {value};"
        tmp = self.fresh("_mpp_bits")
        return (
            f"{{ uint {tmp} = uint({value}); {dest} = int({tmp} & 65535u); "
            f"{high}[{slot}] = int({tmp} >> 16); }}"
        )

    def fresh(self, root: str) -> str:
        """``root``, with an underscore added until none of the kernel's
        identifiers starts with it: the staged and stepped forms name what
        they declare from such roots, so their names can't take one of the
        kernel's own."""
        while any(name.startswith(root) for name in self.taken):
            root += "_"
        return root

    def barrier(self, parts: list[str], pad: str) -> None:
        """Emit a threadgroup barrier at this point of the body, skipping an
        immediately redundant barrier when no memory or control flow intervened."""
        for prev in reversed(parts):
            stripped = prev.strip()
            if not stripped:
                continue
            if stripped == "threadgroup_barrier(mem_flags::mem_threadgroup);":
                self.tg_written = set()
                return
            if stripped.startswith("thread auto& ") and " = _mpp_" in stripped:
                continue
            break
        parts.append(f"{pad}threadgroup_barrier(mem_flags::mem_threadgroup);")
        self.tg_written = set()

    def wrote(self, tile: str) -> None:
        """Record a write to the threadgroup tile ``tile``."""
        if self.tg_written is not None:
            self.tg_written.add(tile)

    def is_declared(self, name: str) -> bool:
        return name in self.declared or any(name in s for s in self._enclosing)

    def declare(self, name: str) -> None:
        self.declared.add(name)

    @contextlib.contextmanager
    def isolated_scope(self) -> Iterator[None]:
        """Enter a C++ block whose every assignment declares a new variable,
        shadowing any outer one (an MPP element loop's re-run statements)."""
        saved = (self.declared, self._enclosing)
        self.declared, self._enclosing = set(), []
        try:
            yield
        finally:
            self.declared, self._enclosing = saved

    @contextlib.contextmanager
    def block_scope(self) -> Iterator[None]:
        """Enter a nested C++ block; declarations made inside do not escape."""
        self._enclosing.append(self.declared)
        self.declared = set()
        try:
            yield
        finally:
            self.declared = self._enclosing.pop()


# ---------------------------------------------------------------------------
# Statement emitter (handles Assign, Expr, If, For, and tl.store calls)
# ---------------------------------------------------------------------------


#: The rounds of ``_combined_atomic_add``: a SIMD group whose lanes add to
#: as many addresses takes one atomic per address.
_COMBINE_ROUNDS = 2


def _combined_atomic_add(
    pad: str, base: str, offset: str, value: str, pred: str | None, root: str
) -> list[str]:
    """An ``hl.atomic_add`` that each SIMD group combines
    (``metal_atomic_combine``).  In each of :data:`_COMBINE_ROUNDS` rounds the
    lanes still to combine take the first one's offset, and those that share
    it sum their values (``-0.0`` adds nothing, a negative zero included);
    then one atomic adds each round's sum at its first lane, and each other
    lane's own value at its own offset.  So a SIMD group's first
    :data:`_COMBINE_ROUNDS` addresses take one add each and every other lane
    adds its own value: a group never adds more often than without the key,
    after the rounds' broadcasts and sums.  A lane the mask turns off
    evaluates neither its offset nor its value.  The block's names start with ``root``, which none of the
    kernel's do (``EmitState.fresh``)."""
    on, at, add, left, issue, amount, mine, total = (
        f"{root}_{name}"
        for name in ("on", "at", "add", "left", "issue", "amount", "mine", "sum")
    )
    inner = pad + "    "
    body = pad + "        "
    lines = [
        f"{pad}{{",
        f"{inner}bool {on} = {pred or 'true'};",
        f"{inner}if ({on}) {{",
        f"{body}int {at} = static_cast<int>({offset});",
        f"{body}float {add} = static_cast<float>({value});",
        f"{body}bool {left} = true;",
        f"{body}bool {issue} = true;",
        f"{body}float {amount} = {add};",
    ]
    for _ in range(_COMBINE_ROUNDS):
        lines += [
            f"{body}if ({left}) {{",
            f"{body}    bool {mine} = {at} == ::metal::simd_broadcast_first({at});",
            f"{body}    float {total} = ::metal::simd_sum({mine} ? {add} : -0.0f);",
            f"{body}    if ({mine}) {{",
            f"{body}        {issue} = ::metal::simd_is_first();",
            f"{body}        {amount} = {total};",
            f"{body}        {left} = false;",
            f"{body}    }}",
            f"{body}}}",
        ]
    return [
        *lines,
        f"{body}if ({issue}) {{",
        (
            f"{body}    ::metal::atomic_fetch_add_explicit("
            f"(device ::metal::atomic<float>*)&{base}[{at}], {amount}, "
            "::metal::memory_order_relaxed);"
        ),
        f"{body}}}",
        f"{inner}}}",
        f"{pad}}}",
    ]


def _emit_tl_store(
    node: ast.Call,
    parts: list[str],
    indent: int,
    subs: dict[str, str] | None = None,
    split: int = 1,
) -> None:
    """Emit MSL for ``tl.store(ptr + offset, val, mask)``.

    Dereferences the pointer expression: ``*(ptr + offset) = val``.
    All three positional args (ptr, val, mask) are always present —
    PointerIndexingStrategy emits them positionally.  When ``split`` SIMD
    groups split the fragment or register runs' K loops, the first writes
    and the others, which run the same code, don't (``fragment_mma``,
    ``mpp_registers``).
    """
    pad = " " * indent
    access = _ptr_access_expr(node.args[0], subs=subs)
    val_expr = _ast_expr_to_msl(node.args[1], subs=subs)
    mask = None
    if len(node.args) >= 3:
        mask_node = node.args[2]
        # None mask = no masking
        if not (isinstance(mask_node, ast.Constant) and mask_node.value is None):
            mask = _ast_expr_to_msl(mask_node, subs=subs)
    if split > 1:
        mask = f"{SIMDGROUP} == 0" + ("" if mask is None else f" && ({mask})")
    if mask is not None:
        parts.extend(
            (
                f"{pad}if ({mask}) {{",
                f"{pad}    {access} = {val_expr};",
                f"{pad}}}",
            )
        )
    else:
        parts.append(f"{pad}{access} = {val_expr};")


#: A staging write's call (``mpp_matmul.STAGE``).
_STAGE_CALL = "_helion_mpp_stage"
#: The tile element types a run of staging writes stores as one vector.
_STAGE_VECTOR_TYPES = frozenset({"half", "float"})


def _stage_runs(stmts: list[ast.stmt]) -> dict[int, list[ast.Call]]:
    """Runs of four staging writes that store four consecutive elements of
    one tile as one ``vec<T, 4>``, by their first statement's index: four
    consecutive statements, each ``_helion_mpp_stage(tile, index, value,
    pred, pinned)`` with one tile, predicate and pinned axes, a value cast to
    the tile's ``half`` or ``float`` (``mpp_matmul._stage_writes``), and
    indices ``base + c + r`` for ``r = 0 .. 3``, where ``c`` is a multiple of
    four and every other term of ``base`` a product with a multiple of four
    (the parts of a word, ``factor * k + r``, at a row of a tile of a
    multiple of four columns): the first element is then 4-aligned in the
    tile, which its declaration aligns to 16 bytes.  A thread's staging
    writes of the parts of one value are such runs (an attention K or V tile
    staged from packed 4-bit words, eight parts a word)."""
    runs: dict[int, list[ast.Call]] = {}
    i = 0
    while i + 4 <= len(stmts):
        calls = [_stage_call(stmts[i + r]) for r in range(4)]
        if all(c is not None for c in calls) and _stage_run(
            cast("list[ast.Call]", calls)
        ):
            runs[i] = cast("list[ast.Call]", calls)
            i += 4
        else:
            i += 1
    return runs


def _stage_call(stmt: ast.stmt) -> ast.Call | None:
    if (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and _is_call_to(stmt.value, _STAGE_CALL)
        and len(stmt.value.args) == 5
    ):
        return stmt.value
    return None


def _stage_run(calls: list[ast.Call]) -> bool:
    """Whether four staging writes form a run (:func:`_stage_runs`)."""
    first = calls[0]
    tile = first.args[0]
    if not isinstance(tile, ast.Name):
        return False
    shared = [ast.dump(a) for a in (tile, first.args[3], first.args[4])]
    types = {_cast_type(c.args[2]) for c in calls}
    if len(types) != 1 or not types <= _STAGE_VECTOR_TYPES:
        return False
    offsets: list[int] = []
    bases: set[tuple[str, ...]] = set()
    for c in calls:
        if [ast.dump(a) for a in (c.args[0], c.args[3], c.args[4])] != shared:
            return False
        terms = _sum_terms(c.args[1])
        if terms is None:
            return False
        const = sum(cast("int", t.value) for t in terms if isinstance(t, ast.Constant))
        rest = [t for t in terms if not isinstance(t, ast.Constant)]
        if not all(_multiple_of(t, 4) for t in rest):
            return False
        offsets.append(const)
        bases.add(tuple(sorted(ast.dump(t) for t in rest)))
    return (
        len(bases) == 1
        and offsets[0] % 4 == 0
        and offsets == [offsets[0] + r for r in range(4)]
    )


def _cast_type(value: ast.expr) -> str | None:
    """``T`` of a value ``static_cast<T>(...)``."""
    if (
        isinstance(value, ast.Call)
        and _is_call_to(value, "static_cast")
        and len(value.args) == 2
        and isinstance(value.args[0], ast.Name)
    ):
        return value.args[0].id
    return None


def _is_range(it: ast.expr) -> bool:
    """Whether a loop's iterator is ``range(...)`` or ``tl.range(...)``, the
    loops :func:`_emit_for` writes with a signed offset."""
    if not isinstance(it, ast.Call):
        return False
    func = it.func
    if isinstance(func, ast.Name):
        return func.id == "range"
    return (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "tl"
        and func.attr == "range"
    )


def index_quotients(stmts: list[ast.stmt]) -> dict[str, tuple[str, int]]:
    """The quotients a kernel indexed in 32 bits divides in 32 bits: names
    assigned once to ``static_cast(long, x) // d``, the 64-bit floor
    division of a range loop's offset ``x`` by a positive literal
    ``d`` (``tk.begin // 256``, a K tile's group), and read only as indices:
    in a load's arguments, a store's address and mask, or an MPP run's
    views.  :func:`_emit_for` keeps these candidates only for ``int`` counters.
    The quotient then fits in 32 bits as ``x`` does, and the indices it
    enters (the per-element group loads of a K tile's fold) can use
    32-bit arithmetic throughout."""
    tree = ast.Module(body=list(stmts), type_ignores=[])
    loops = {
        node.target.id
        for node in ast.walk(tree)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and _is_range(node.iter)
    }
    stores: Counter[str] = Counter(
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    )
    found: dict[str, tuple[str, int]] = {}
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and stores[node.targets[0].id] == 1
        ):
            continue
        value = node.value
        if not (
            isinstance(value, ast.BinOp)
            and isinstance(value.op, ast.FloorDiv)
            and _cast_type(value.left) == "long"
            and isinstance(value.right, ast.Constant)
            and type(value.right.value) is int
            and value.right.value > 0
        ):
            continue
        assert isinstance(value.left, ast.Call)
        x = value.left.args[1]
        if isinstance(x, ast.Name) and x.id in loops and stores[x.id] == 1:
            found[node.targets[0].id] = (x.id, value.right.value)
    outside: set[str] = set()

    def visit(node: ast.AST, index: bool) -> None:
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load) and not index and node.id in found:
                outside.add(node.id)
            return
        if tl_load(node) is not None or _is_call_to(node, "_helion_mpp_run"):
            for child in ast.iter_child_nodes(node):
                visit(child, True)
            return
        store = tl_store(node)
        if store is not None:
            for at, arg in enumerate(store.args):
                visit(arg, index if at == 1 else True)
            for keyword in store.keywords:
                visit(keyword.value, True)
            return
        for child in ast.iter_child_nodes(node):
            visit(child, index)

    if found:
        for stmt in stmts:
            visit(stmt, False)
    return {name: q for name, q in found.items() if name not in outside}


def _sum_terms(expr: ast.expr) -> list[ast.expr] | None:
    """The terms of a sum (through ``+`` only), integer literals among them;
    None for a sum with a non-integer literal."""
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        left, right = _sum_terms(expr.left), _sum_terms(expr.right)
        return None if left is None or right is None else left + right
    if isinstance(expr, ast.Constant) and type(expr.value) is not int:
        return None
    return [expr]


def _multiple_of(term: ast.expr, n: int) -> bool:
    """Whether *term* is evidently a multiple of *n*: a product with a
    literal multiple of *n*, or such a literal."""
    if isinstance(term, ast.Constant):
        return type(term.value) is int and term.value % n == 0
    return (
        isinstance(term, ast.BinOp)
        and isinstance(term.op, ast.Mult)
        and any(
            isinstance(x, ast.Constant) and type(x.value) is int and x.value % n == 0
            for x in (term.left, term.right)
        )
    )


def _emit_stmts(
    stmts: list[ast.stmt],
    parts: list[str],
    indent: int,
    state: EmitState,
    subs: dict[str, str] | None = None,
) -> None:
    """Emit a list of AST statements as MSL lines into *parts*.

    *subs* is an optional substitution dict applied when converting
    expressions to MSL (e.g. ``{"acc": "(*_it)"}`` inside an MPP element
    loop).  It's set by the ``_helion_mpp_elements`` branch of
    :func:`_emit_for` and propagated downward through nested control flow.

    This function does pure text emission.
    """
    pad = " " * indent
    # The fragment runs' tile copies, each group's at its first run.
    copies = tile_copy_groups(stmts) if state.fragments else {}
    runs = _stage_runs(stmts)
    in_run: set[int] = {i + r for i in runs for r in range(1, 4)}
    for index, stmt in enumerate(stmts):
        if index in in_run:
            continue
        if index in runs:
            calls = runs[index]
            tile, idx, _, pred = (
                _ast_expr_to_msl(a, subs=subs) for a in calls[0].args[:4]
            )
            kind = _cast_type(calls[0].args[2])
            values = ", ".join(_ast_expr_to_msl(c.args[2], subs=subs) for c in calls)
            parts.append(
                f"{pad}if ({pred}) {{ *((threadgroup vec<{kind}, 4>*)&{tile}[{idx}]) "
                f"= vec<{kind}, 4>({values}); }}"
            )
            state.wrote(tile)
            state.vector_tiles.add(tile)
            continue
        if index in copies:
            parts.extend(
                emit_tile_copies(
                    copies[index],
                    pad,
                    state,
                    lambda e: _ast_expr_to_msl(e, subs=subs),
                )
            )
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
            value = stmt.value
            if not isinstance(target, ast.Name):
                raise exc.BackendUnsupported(
                    "metal",
                    f"assignment target type: {type(target).__name__}",
                )
            if isinstance(value, ast.Call) and _is_call_to(value, "_helion_mpp_acc"):
                _emit_coop_acc(target.id, value, parts, pad, state)
                continue
            if isinstance(value, ast.Call) and _is_call_to(value, "_helion_mpp_run"):
                _emit_coop_run(target.id, value, parts, pad, state)
                continue
            if isinstance(value, ast.Name) and value.id in state.coop:
                root = state.coop[value.id]
                if state.coop.get(target.id) != root:
                    parts.append(f"{pad}thread auto& {target.id} = {value.id};")
                    state.coop[target.id] = root
                    state.declare(target.id)
                continue
            if isinstance(value, ast.Call) and _is_call_to(value, "_metal_lane_array"):
                element, extent = map(ast.literal_eval, value.args)
                parts.append(f"{pad}{element} {target.id}[{extent}];")
                state.declare(target.id)
                continue
            quotient = state.quotients.get(target.id)
            if quotient is None:
                val_msl = _ast_expr_to_msl(value, subs=subs)
            else:
                offset = _ast_expr_to_msl(ast.Name(quotient[0], ast.Load()), subs=subs)
                val_msl = (
                    f"c10::metal::floor_divide(static_cast<int>({offset}), "
                    f"{quotient[1]})"
                )
            if state.is_declared(target.id):
                parts.append(f"{pad}{target.id} = {val_msl};")
            else:
                parts.append(f"{pad}auto {target.id} = {val_msl};")
                state.declare(target.id)
        elif isinstance(stmt, ast.Expr):
            call = stmt.value
            # tl.store(ptr + offset, val, mask) → if (mask) { *(ptr+offset) = val; }
            if tl_store(call) is not None:
                assert isinstance(call, ast.Call)
                _emit_tl_store(call, parts, indent, subs, state.split)
            elif is_atomic_add(call):
                ptr, value, mask, _axes, _lanes = call.args
                val = _ast_expr_to_msl(value, subs=subs)
                pred = (
                    None
                    if isinstance(mask, ast.Constant) and mask.value is None
                    else _ast_expr_to_msl(mask, subs=subs)
                )
                combine = any(
                    k.arg == "combine"
                    and isinstance(k.value, ast.Constant)
                    and k.value.value
                    for k in call.keywords
                )
                if (
                    combine
                    and isinstance(ptr, ast.BinOp)
                    and isinstance(ptr.op, ast.Add)
                    and isinstance(ptr.left, ast.Name)
                ):
                    offset = _ast_expr_to_msl(ptr.right, subs=subs)
                    parts.extend(
                        _combined_atomic_add(
                            pad, ptr.left.id, offset, val, pred, state.fresh("_cmb")
                        )
                    )
                else:
                    access = _ptr_access_expr(ptr, subs=subs)
                    add = (
                        "::metal::atomic_fetch_add_explicit("
                        f"(device ::metal::atomic<float>*)&{access}, "
                        f"static_cast<float>({val}), ::metal::memory_order_relaxed);"
                    )
                    if pred is None:
                        parts.append(f"{pad}{add}")
                    else:
                        parts.append(f"{pad}if ({pred}) {{ {add} }}")
            elif _is_call_to(call, LANE_PUT):
                assert isinstance(call, ast.Call)
                array, lane, value = (_ast_expr_to_msl(a, subs=subs) for a in call.args)
                parts.append(f"{pad}{array}[{lane}] = {value};")
            elif _is_call_to(call, mpp_lines.LINE_EXCHANGE_CALL):
                assert isinstance(call, ast.Call)
                mpp_lines.emit_line_exchange(call, parts, indent, state)
            elif _is_call_to(call, "_helion_mpp_stage"):
                assert isinstance(call, ast.Call)
                buf, index, value, pred = (
                    _ast_expr_to_msl(a, subs=subs) for a in call.args[:4]
                )
                parts.append(f"{pad}if ({pred}) {{ {buf}[{index}] = {value}; }}")
                state.wrote(buf)
            elif _is_call_to(call, "_helion_mpp_put"):
                # An element loop's write of the updated element (mpp_matmul's
                # _helion_mpp_update).
                assert isinstance(call, ast.Call)
                value = _ast_expr_to_msl(call.args[0], subs=subs)
                if state.put_bits is not None:
                    # An element held as its bits (EmitState.coop_bits).
                    kind, storage = state.put_bits
                    value = f"as_type<{storage}>(static_cast<{kind}>({value}))"
                elif state.put_type == "bfloat":
                    # MSL converts float to bfloat only explicitly, and its
                    # cast flushes bfloat subnormals, which the staged
                    # path's rounding keeps (mpp_matmul.ROUND).
                    value = f"{BF16_CAST}({value})"
                elif state.put_type == BF16_BITS:
                    # A fragment element, already a bfloat, kept as its bits
                    # (fragment_mma.nax_storage).
                    value = f"as_type<ushort>({value})"
                elif state.put_type is not None:
                    value = f"static_cast<{state.put_type}>({value})"
                parts.append(pad + state.put_element(state.put, state.put_hi, value))
            elif _is_call_to(call, LINE_ACC):
                # A line reduction's fold of its element (fragment_lines).
                assert isinstance(call, ast.Call) and state.line_acc is not None
                acc, combine = state.line_acc
                value, *mask = (_ast_expr_to_msl(a, subs=subs) for a in call.args)
                folded = combine.format(a=acc, b=value)
                if mask:
                    folded = f"(({mask[0]}) ? {folded} : {acc})"
                parts.append(f"{pad}{acc} = {folded};")
            elif _is_call_to(call, DEVICE_BARRIER):
                parts.append(f"{pad}threadgroup_barrier(mem_flags::mem_device);")
            elif _is_call_to(call, "_helion_mpp_fence"):
                parts.append(
                    f"{pad}threadgroup_barrier(mem_flags::mem_device | "
                    "mem_flags::mem_threadgroup);"
                )
                state.tg_written = set()
            elif _is_call_to(call, "_helion_mpp_barrier"):
                state.barrier(parts, pad)
            elif _is_call_to(call, "_helion_mpp_materialize"):
                assert isinstance(call, ast.Call)
                _emit_coop_materialize(call, parts, pad, state)
            elif _is_call_to(call, "_helion_mpp_bind"):
                assert isinstance(call, ast.Call)
                name = ast.literal_eval(call.args[0])
                parts.append(f"{pad}auto {name} = {_ast_expr_to_msl(call.args[1])};")
                state.declare(name)
            else:
                parts.append(f"{pad}{_ast_expr_to_msl(call, subs=subs)};")
        elif isinstance(stmt, ast.If):
            test_msl = _ast_expr_to_msl(stmt.test, subs=subs)
            parts.append(f"{pad}if ({test_msl}) {{")
            # Each branch starts from the writes before the ``if``, and from
            # the cooperative aliases declared before it: one a branch
            # declares is out of scope in the other and after the ``if``
            # (an alignment version's two copies each declare their own).
            before = None if state.tg_written is None else set(state.tg_written)
            coop = dict(state.coop)
            with state.block_scope():
                _emit_stmts(stmt.body, parts, indent=indent + 4, state=state, subs=subs)
            if stmt.orelse:
                parts.append(f"{pad}}} else {{")
                state.tg_written = None if before is None else set(before)
                state.coop = dict(coop)
                with state.block_scope():
                    _emit_stmts(
                        stmt.orelse, parts, indent=indent + 4, state=state, subs=subs
                    )
            parts.append(f"{pad}}}")
            state.tg_written = None
            state.coop = coop
        elif isinstance(stmt, ast.For):
            _emit_for(stmt, parts, indent=indent, state=state, subs=subs)
        elif isinstance(stmt, ast.AugAssign):
            target_msl = _ast_expr_to_msl(stmt.target, subs=subs)
            val_msl = _ast_expr_to_msl(stmt.value, subs=subs)
            op_map: dict[type[ast.operator], str] = {
                ast.Add: "+=",
                ast.Sub: "-=",
                ast.Mult: "*=",
                ast.Div: "/=",
            }
            op_str = op_map.get(type(stmt.op))
            if op_str is None:
                raise exc.BackendUnsupported(
                    "metal", f"augmented assign op: {type(stmt.op).__name__}"
                )
            parts.append(f"{pad}{target_msl} {op_str} {val_msl};")
        elif isinstance(stmt, ast.Pass):
            pass
        else:
            raise exc.BackendUnsupported(
                "metal",
                f"AST statement type: {type(stmt).__name__}",
            )


def _idle_sg_cond(
    m0: str,
    block_m: int,
    grid_m: int,
    atom_m: int,
    dead_rows: tuple[str, int] | None,
) -> str | None:
    """SIMD-group-uniform condition keeping active SIMD groups of a grid run,
    or None when every SIMD group can hold live rows.

    A SIMD group whose row origin lies past ``block_m`` (a sub-grid rounded
    tile) or past ``dead_rows``'s static M end ``end`` (when ``end`` leaves at
    least one full ``atom_m`` sub-tile wholly past the last tile's live rows)
    skips its step and element loops while still joining threadgroup staging."""
    tile_m = grid_m * atom_m
    if block_m < tile_m:
        return f"{m0} < {block_m}"
    if dead_rows is not None:
        offset, end = dead_rows
        if end > 0 and 0 < end % tile_m <= (grid_m - 1) * atom_m:
            return f"({offset}) + ({m0}) < {end}"
    return None


def _emit_coop_acc(
    name: str, call: ast.Call, parts: list[str], pad: str, state: EmitState
) -> None:
    """Declare an MPP group's ``matmul2d`` op and its cooperative accumulator,
    filled with the seed value (``mpp_matmul``'s ``_helion_mpp_acc``), or,
    for a fresh accumulator, which its op's run writes, with no fill
    (:func:`_emit_coop_run` fills it where the run's views are empty).

    The op's scope is every SIMD group the launch dispatches, built from the
    launch's own constants; ``check_mpp_launch`` rejects launches that are not
    whole SIMD groups.  A fragment group's accumulator is
    ``fragment_mma``'s.
    """
    if is_fragment_acc(call):
        emit_fragment_acc(name, call, parts, pad, state)
        return
    gid, tm, tn, tk, dtypes, lhs_t, rhs_t, fill = (
        ast.literal_eval(a) for a in call.args[:8]
    )
    lhs_staged, rhs_staged, block_m, block_n = (
        ast.literal_eval(a) for a in call.args[9:ACC_SEED]
    )
    seed = ast.literal_eval(call.args[ACC_SEED])
    sub_tiles = next((k.value for k in call.keywords if k.arg == "grid"), None)
    grid_dims = ast.literal_eval(sub_tiles) if sub_tiles is not None else None
    # A grid run's op covers its sub-tile, and its sub-tiles cover
    # ``(grid_m * tm, grid_n * tn)``; when the block is smaller (partial-M
    # stepped tiles), clip elements past the block.
    covered = (tm, tn) if grid_dims is None else (grid_dims[0] * tm, grid_dims[1] * tn)
    if (block_m, block_n) != covered:
        state.coop_rounded.add(name)
    state.coop_tile[name] = (block_m, block_n)
    state.coop_dims[name] = (tm, tn)
    scope = "(_TG_SIZE_X * _TG_SIZE_Y * _TG_SIZE_Z) / 32"
    flags = f"{str(bool(lhs_t)).lower()}, {str(bool(rhs_t)).lower()}"
    desc = f"_mpp_desc_{gid}"
    # The op's mode (``mpp_matmul._op_mode``), and whether its run writes
    # this tensor, which then takes no fill.
    mode = (
        "multiply"
        if any(k.arg == "multiply" for k in call.keywords)
        else "multiply_accumulate"
    )
    fresh = any(k.arg == "fresh" for k in call.keywords)
    assert not fresh or mode == "multiply"
    dest_op = DestinationOp.of_acc(
        (tm, tn, tk),
        dtypes,
        (bool(lhs_t), bool(rhs_t)),
        (bool(lhs_staged), bool(rhs_staged)),
        mode,
    )
    lhs, rhs, acc_dtype = dest_op.left, dest_op.right, dest_op.acc
    rows_kw = next((k.value for k in call.keywords if k.arg == "rows"), None)
    dead_rows: tuple[str, int] | None = None
    if rows_kw is not None:
        _, _, offset, end = ast.literal_eval(rows_kw)
        dead_rows = (offset, end)
    atom = register_atom(call)
    high = None
    if atom is not None:
        # An op on register operands (``mpp_registers``): one SIMD group's,
        # its destination typed by its cooperative and device inputs.
        state.register_atoms[name] = atom
        if grid_dims is not None:
            origins = grid_origins(state, gid, grid_dims, atom)
            state.coop_grid[name] = origins
            state.coop_grid_dims[name] = grid_dims
            idle = _idle_sg_cond(origins[0], block_m, grid_dims[0], tm, dead_rows)
            if idle is not None:
                state.coop_idle_sg[name] = idle
        parts.extend(
            [
                f"{pad}{atom.op_type()} _mpp_op_{gid};",
                f"{pad}auto {name} = {atom.tensor(f'_mpp_op_{gid}', 'dest')};",
            ]
        )
    else:
        state.coop_ops[name] = dest_op
        destination = f"_mpp_op_{gid}.get_destination_cooperative_tensor<{lhs}, {rhs}, {acc_dtype}>()"
        parts.extend(
            [
                (
                    f"{pad}constexpr auto {desc} = matmul2d_descriptor({tm}, {tn}, "
                    f"{tk}, {flags}, false, "
                    f"matmul2d_descriptor::mode::{mode});"
                ),
                f"{pad}matmul2d<{desc}, execution_simdgroups<{scope}>> _mpp_op_{gid};",
                f"{pad}auto {name} = {destination};",
            ]
        )
        if any(
            k.arg == "split_int" for k in call.keywords
        ) and not coop_layout.exact_int8_accumulation(state.on_gpu):
            high = state.fresh(f"_mpp_hi_{gid}")
            state.coop_hi[name] = high
            parts.append(f"{pad}auto {high} = {destination};")
    bits = next(
        (ast.literal_eval(k.value) for k in call.keywords if k.arg == "bits"), None
    )
    if bits is not None:
        # A float32 carry held in an int32 tensor (``mpp_matmul._plan_fold``):
        # a fold, seeded by a fill, of an op no SIMD groups split.
        assert (bits, acc_dtype, seed, state.split) == ("float", "int", None, 1), (
            bits,
            acc_dtype,
            seed,
            state.split,
        )
        state.coop_bits[name] = (bits, acc_dtype)
    carry = next(
        (ast.literal_eval(k.value) for k in call.keywords if k.arg == "carry"), None
    )
    if carry is not None:
        carry_src = state.coop.get(carry, carry)
        assert (
            atom is None
            and name in state.coop_ops
            and carry_src in state.coop_ops
            and state.coop_ops[name] == state.coop_ops[carry_src]
        ), (name, carry_src)
        value = state.coop_element(carry_src, f"{carry_src}[_e]", "_e")
        parts += [
            f"{pad}#pragma clang loop unroll(full)",
            (
                f"{pad}for (ushort _e = 0; _e < {name}.get_capacity(); _e++) "
                + state.put_element(f"{name}[_e]", high, value, "_e")
            ),
        ]
    elif seed is None:
        value = f"{float(fill)!r}f" if acc_dtype == "float" else repr(int(fill))
        if bits is not None:
            value = f"as_type<{acc_dtype}>({float(fill)!r}f)"
        if float(fill) and state.split > 1:
            # SIMD groups split its K loop (``mpp_registers.register_split``):
            # the others add their tiles to 0.
            value = f"({SIMDGROUP} == 0 ? {value} : 0.0f)"
        if fresh and atom is None:
            # The run writes it, or the fill where its views are empty.
            assert bits is None and not float(fill), (bits, fill)
            state.coop_fresh[name] = value
        else:
            # Indexed by constants only, as its element loops are
            # (:func:`_unrolled_elements`): one loop over its iterator keeps
            # the accumulator out of registers for the whole kernel.
            parts += [
                f"{pad}#pragma clang loop unroll(full)",
                (
                    f"{pad}for (ushort _e = 0; _e < {name}.get_capacity(); _e++) "
                    + state.put_element(f"{name}[_e]", high, value, "_e")
                ),
            ]
    else:
        # The staged seed (``mpp_matmul``'s ``_mpp_coop``): every thread's
        # writes are visible before any element reads them, and every element
        # has read the tile before any thread writes it again, as the next
        # tile of an enclosing loop does. A split accumulator propagates
        # the carry even in rounded slots. Initialize those slots too.
        if high is not None and name in state.coop_rounded:
            parts += [
                f"{pad}#pragma clang loop unroll(full)",
                (
                    f"{pad}for (ushort _e = 0; _e < {name}.get_capacity(); _e++) "
                    f"{{ {name}[_e] = 0; {high}[_e] = 0; }}"
                ),
            ]
        state.barrier(parts, pad)
        parts.extend(
            _unrolled_elements(
                name,
                name,
                pad,
                state,
                lambda ind: [
                    " " * ind
                    + state.put_element(
                        "*_it", high, f"{seed}[_e_m * {block_n} + _e_n]"
                    )
                ],
                clip=True,
            )
        )
        state.barrier(parts, pad)
    state.declare(name)
    state.coop[name] = name
    state.coop_group[name] = (gid, dtypes)
    if any(k.arg == "fold" for k in call.keywords):
        state.coop_fold.add(name)
    if dead_rows is not None:
        state.coop_rows[name] = dead_rows


def _emit_coop_materialize(
    call: ast.Call, parts: list[str], pad: str, state: EmitState
) -> None:
    """Write a cooperative tensor to the row-major threadgroup tile its
    Scalar readers read (``mpp_matmul``'s ``_mpp_mat``).  The barriers order
    the writes after every read of the tile's previous contents and before
    every read of these."""
    coop, buf = (_ast_expr_to_msl(a) for a in call.args[:2])
    cols = ast.literal_eval(call.args[2])
    root = state.coop[coop]
    assert state.coop_tile[root][1] == cols
    element = state.coop_element(root, "*_it")
    state.barrier(parts, pad)
    parts.extend(
        _unrolled_elements(
            coop,
            root,
            pad,
            state,
            lambda ind: [f"{' ' * ind}{buf}[_e_m * {cols} + _e_n] = {element};"],
            clip=True,
        )
    )
    state.barrier(parts, pad)


def _coop_view(
    args: list[ast.expr],
    dtype: str,
    var: str,
    tile_dims: tuple[bool, bool],
    blocks: tuple[int, int],
    outer: list[ast.expr],
    k_dim: int | None = None,
    k_shift: str = "0",
    k_tail: bool = True,
    *,
    views: set[str],
    whole: tuple[bool, bool] = (False, False),
) -> tuple[list[str], list[str], str]:
    """A device view of one tile, from ``tensor, (origin, extent, size,
    stride)`` per dim, and ``(index, size, stride)`` per outer dim, each
    folded into the base pointer in 64 bits and live when ``0 <= index <
    size``.

    Returns the 64-bit declarations, the terms that test the view is live,
    and the handle.  The buffer it views joins ``views``
    (``EmitState.device_views``).  MPP tensor handles index in int32, so the view's origin
    is folded into the base pointer in 64 bits and the handle's extents are
    each dim's live length from there, capped at the tile: ``min(e - o, B)``,
    in ``[1, B]`` once the live test passed.  MPP reads rows ``[0, B)`` of the
    handle and zero-fills past its extents.

    An iota dim (``tile_dims[d]`` false) holds its origin and extent in
    ``long``, the extent clamped to the size, and is live when
    ``origin < extent``.  A tile dim's origin is its loop offset and its
    extent the size, so it is live by construction (offset < loop end <=
    size).

    A register run reads a view one K step at a time
    (``mpp_registers.emit_register_run``): ``k_dim``'s origin moves by
    ``k_shift`` and its block is the step's K, and a step past the dim's
    extent isn't live; with no K tail (``k_tail`` false) every step is.

    A ``whole`` dim (``mpp_matmul.whole_dims``) spans its block at every
    tile, so its extent is the block; with both dims whole the handle's
    extents are static (``extents<int32_t, ...>``), which MPP's run
    specializes on (1-3% of the MG1.5 int8 x int4b GEMM, M5 Max).
    """
    ptr = _ast_expr_to_msl(args[0])
    decls, live, extents, strides, terms = _view_bounds(
        args, var, tile_dims, blocks, outer, k_dim, k_shift, k_tail, views, whole
    )
    if dtype in NIBBLE_FORMATS:
        # Two 4-bit elements to a byte (``mpp_matmul.View.nibbles``): the
        # origin, an even element offset, halves to the byte it starts at.
        base = f"(device uchar*)({ptr}) + (({' + '.join(terms)}) / 2)"
    else:
        base = _typed(f"{ptr} + ({' + '.join(terms)})", "device", dtype)
    # Handle dims are innermost first.
    if strides[1] == "1":
        dims, handle_strides = f"{extents[1]}, {extents[0]}", f"1, {strides[0]}"
    else:
        assert strides[0] == "1", "an MPP view without a unit stride"
        dims, handle_strides = f"{extents[0]}, {extents[1]}", f"1, {strides[1]}"
    shape = (
        f"extents<int32_t, {dims}>"
        if all(whole) and k_shift == "0"
        else "dextents<int32_t, 2>"
    )
    handle = (
        f"auto {var} = tensor<device {dtype}, {shape}, tensor_inline>("
        f"{base}, {shape}({'' if shape.startswith('extents') else dims}), "
        f"metal::array<int32_t, 2>({{{handle_strides}}}));"
    )
    return decls, live, handle


def _view_bounds(
    args: list[ast.expr],
    var: str,
    tile_dims: tuple[bool, bool],
    blocks: tuple[int, int],
    outer: list[ast.expr],
    k_dim: int | None,
    k_shift: str,
    k_tail: bool,
    views: set[str],
    whole: tuple[bool, bool],
    subs: dict[str, str] | None = None,
    narrow: bool = False,
) -> tuple[list[str], list[str], list[str], list[str], list[str]]:
    """A device view's 64-bit (or ``narrow``) declarations, the terms that
    test it is live, each dim's live length from its origin capped at its
    block, each dim's stride, and the terms of its origin's offset
    (:func:`_coop_view`), its names read through ``subs``; the buffer it
    views joins ``views``.

    ``narrow``, where every tensor's elements lie within 2**31 of its base
    (``EmitState.index32``), sums the offset's terms as ``uint``: a live
    view's offset is at most its tensor's span, and twice that for a 4-bit
    view counted in codes, which a ``uint`` holds.  The bounds and the
    tests that the view is live keep 64 bits, as their runtime operands may
    not fit; a view that isn't live may offset its pointer past its tensor,
    where nothing reads it."""
    root = args[0]
    while isinstance(root, ast.BinOp):
        root = root.left
    if isinstance(root, ast.Name):
        views.add(root.id)
    decls: list[str] = []
    live: list[str] = []
    origins: list[str] = []
    extents: list[str] = []
    strides: list[str] = []
    for d in range(2):
        o, e, size, stride = (
            _ast_expr_to_msl(a, subs=subs) for a in args[1 + 4 * d : 5 + 4 * d]
        )
        strides.append(stride)
        if d == k_dim and k_shift != "0":
            o = f"({o}) + {k_shift}"
            if tile_dims[d] and k_tail:
                live.append(f"(long)({o}) < (long)({size})")
        if tile_dims[d]:
            origins.append(f"(long)({o})")
            extents.append(
                str(blocks[d])
                if whole[d]
                else f"(int)metal::min((long)({size}) - (long)({o}), (long){blocks[d]})"
            )
            continue
        ov, ev = f"{var}_o{d}", f"{var}_e{d}"
        # mpp_matmul clamps a literal extent beside a literal size.
        if e == size or (e.lstrip("-").isdigit() and size.isdigit()):
            e = f"(long)({e})"
        else:
            e = f"metal::min((long)({e}), (long)({size}))"
        decls += [f"long {ov} = (long)({o});", f"long {ev} = {e};"]
        live.append(f"{ov} < {ev}")
        origins.append(ov)
        extents.append(f"(int)metal::min({ev} - {ov}, (long){blocks[d]})")
    pairs = [(origins[0], strides[0]), (origins[1], strides[1])]
    for j, entry in enumerate(outer):
        assert isinstance(entry, ast.Tuple)
        idx, size, stride = (_ast_expr_to_msl(a, subs=subs) for a in entry.elts)
        xv = f"{var}_x{j}"
        decls.append(f"long {xv} = (long)({idx});")
        live.append(f"0 <= {xv} && {xv} < (long)({size})")
        pairs.append((xv, stride))
    terms = [
        f"(uint)({o}) * (uint)({st})" if narrow else f"{o} * {st}" for o, st in pairs
    ]
    return decls, live, extents, strides, terms


class _NibbleStage:
    """The copy of a 4-bit view's tile of signed codes into a threadgroup
    tile, as int8 or (not ``expand``) as the packed bytes
    (``mpp_matmul.stages_nibbles``), and the op's handle of that tile.

    The view's dims and bounds are :func:`_coop_view`'s: K at unit stride,
    two codes to a byte, the even code in the low nibble.  The tile holds a
    row per element of the other dim, N, ``pitch`` bytes apart, its codes in
    K order.  The threads of the threadgroup take its 16-byte chunks of 32
    codes, consecutive threads consecutive chunks of a row, so a row's bytes
    are read together.  A thread splits each byte's nibbles into two bytes,
    which ``((c ^ 8) + 0x78) ^ 0x80`` turns into the code's value as int8,
    ``(c ^ 8) - 8`` (four bytes to a word, with no carry between them), and
    stores the 32 values as two 16-byte words; or it stores the 16 bytes as
    they are, which the op reads as MPP's 4-bit type.  A code past a dim's
    live length, or under an outer index outside its dim, is written as 0,
    which adds nothing to the product: a chunk whose codes lie past K's live
    length, or whose address isn't 16-byte aligned, is read a byte at a
    time.

    Form 3 (``mpp_matmul.steps_nibbles``) stores each chunk's 32 values in
    the tile's own K order, the low nibbles' 16 codes (the even K positions)
    and then the high nibbles' (the odd ones), which ``((u & 0x0f) + 0x78) ^
    0x80`` of ``u = c ^ 8`` gives for both at once, three operations per
    four codes; with two tiles (``halves``) a copy writes one half of the K
    tile's chunks of each row, :data:`STEP_HALF` codes, into its own tile."""

    def __init__(
        self,
        args: list[ast.expr],
        var: str,
        tile_dims: tuple[bool, bool],
        blocks: tuple[int, int],
        outer: list[ast.expr],
        pitch: int,
        form: int,
        *,
        views: set[str],
        whole: tuple[bool, bool],
        halves: bool = False,
        threads: int | None = None,
        narrow: bool = False,
        quotients: dict[str, tuple[str, int]] | None = None,
        nx: str = "_nx",
        centered: bool = False,
    ) -> None:
        self.args, self.tile_dims, self.blocks, self.outer = (
            args,
            tile_dims,
            blocks,
            outer,
        )
        self.views, self.whole, self.var = views, whole, var
        self.narrow = narrow
        self.centered = centered
        #: The kernel's 32-bit quotients (``EmitState.quotients``), which the
        #: prefetch computes again at the next tile's offset as the body does.
        self.quotients = quotients or {}
        #: The root of the prefetch's names (``EmitState.fresh``): the next
        #: tile's offset, and the loop's definitions computed again at it.
        self.nx = nx
        #: Whether its reads inside the loop write both versions
        #: (:func:`_both_versions`), set where the loop is versioned.
        self.versioned = False
        _, _, self.extents, self.strides, _ = self._bounds(None)
        self.k = 0 if self.strides[0] == "1" else 1
        assert self.strides[self.k] == "1", "a 4-bit view without a unit stride on K"
        self.codes, self.rows = blocks[self.k], blocks[1 - self.k]
        assert self.codes % 32 == 0 and pitch % 16 == 0
        self.chunks = self.codes // 32
        self.expand, self.permute = form in (1, 3), form == 3
        self.halves = halves
        self.span = STEP_HALF // 32 if halves else self.chunks
        self.total = self.rows * self.span
        # A half's chunks by row where the threads split the rows evenly:
        # each thread takes chunks of one row (:meth:`_half_chunks`), whose
        # reads walk one row's contiguous bytes; otherwise chunks go by index.
        self.per_row = None
        if halves and threads is not None and threads % self.rows == 0:
            per_row = threads // self.rows
            if self.span % per_row == 0:
                self.per_row = per_row
        self.var, self.pitch = var, pitch

    def _bounds(
        self, subs: dict[str, str] | None
    ) -> tuple[list[str], list[str], list[str], list[str], list[str]]:
        return _view_bounds(
            self.args,
            self.var,
            self.tile_dims,
            self.blocks,
            self.outer,
            None,
            "0",
            True,
            self.views,
            self.whole,
            subs,
            self.narrow,
        )

    def declarations(self) -> list[str]:
        """The view's 64-bit declarations at this K tile, which its handle's
        extents read where a dim isn't a tile's (:func:`_view_bounds`)."""
        return self._bounds(None)[0]

    def bounds(self, subs: dict[str, str] | None = None) -> list[str]:
        """The tile's first byte, a row's bytes, whether the view is live,
        K's and N's live lengths and whether 16-byte words can be read, the
        view's names read through ``subs``."""
        v, k = self.var, self.k
        decls, live, extents, strides, terms = self._bounds(subs)
        ptr = _ast_expr_to_msl(self.args[0], subs=subs)
        w, two = ("uint", "2u") if self.narrow else ("long", "2")
        return [
            *decls,
            (
                f"device const uchar* {v}_src = (device const uchar*)({ptr}) + "
                f"(({' + '.join(terms)}) / {two});"
            ),
            f"const {w} {v}_row = ({w})({strides[1 - k]}) / {two};",
            f"const bool {v}_ok = {' && '.join(live) or 'true'};",
            f"const int {v}_k = {extents[k]};",
            f"const int {v}_n = {extents[1 - k]};",
            f"const bool {v}_vec = ((((ulong){v}_src) | (ulong){v}_row) & 15) == 0;",
        ]

    def chunk(self, q: str, half: str | None = None) -> list[str]:
        """Chunk ``q``'s row ``_r`` and chunk ``_c`` in it; of the copy of
        the half ``half`` of the K tile, its chunk ``_cl`` in the half's
        tile."""
        if half is None:
            return [
                f"const uint _r = ({q}) / {self.chunks}u;",
                f"const uint _c = ({q}) - _r * {self.chunks}u;",
            ]
        return [
            f"const uint _r = ({q}) / {self.span}u;",
            f"const uint _cl = ({q}) - _r * {self.span}u;",
            f"const uint _c = _cl + (uint)({half}) * {self.span}u;",
        ]

    def load(self, dst: str) -> list[str]:
        """Read chunk ``(_r, _c)``'s 16 bytes into ``dst``, zeros past the
        view."""
        v = self.var
        at = (
            f"{v}_src + (_r * {v}_row + _c * 16u)"
            if self.narrow
            else f"{v}_src + (long)_r * {v}_row + (long)(_c * 16u)"
        )
        zero = "0x88888888u" if self.centered else "0u"
        if all(self.whole):
            # A whole tile (``mpp_matmul.whole_dims``) has every chunk inside
            # the view, so a chunk whose base isn't 16-byte aligned reads its
            # bytes without a bounds test per byte.
            bytes_ = ", ".join(
                " | ".join(
                    f"((uint)_p[{4 * w + b}] << {8 * b})" if b else f"(uint)_p[{4 * w}]"
                    for b in range(4)
                )
                for w in range(4)
            )
            # A branch, not a select: under a select the compiler issued the
            # byte loads beside every aligned word load, and the copy ran
            # slower on the M5 Max.
            read = [
                f"    if ({v}_vec) {dst} = *(device const uint4*)_p;",
                f"    else {dst} = uint4({bytes_});",
            ]
            if self.versioned:
                read = _both_versions(read, [f"    {dst} = *(device const uint4*)_p;"])
            return [
                f"{dst} = uint4({zero});",
                f"if ({v}_ok) {{",
                f"    device const uchar* _p = {at};",
                *read,
                "}",
            ]
        if self.centered:
            byte_fill = [
                f"            if (_k0 + 2 * _b + 1 >= {v}_k) _v = (_v & 15u) | 0x80u;",
                "            const uint _sh = 8u * (_b % 4);",
                (
                    f"            {dst}[_b / 4] = "
                    f"({dst}[_b / 4] & ~(0xffu << _sh)) | (_v << _sh);"
                ),
            ]
        else:
            byte_fill = [
                f"            if (_k0 + 2 * _b + 1 >= {v}_k) _v &= 15u;",
                f"            {dst}[_b / 4] |= _v << (8 * (_b % 4));",
            ]
        return [
            "const int _k0 = (int)(_c * 32u);",
            f"{dst} = uint4({zero});",
            f"if ({v}_ok && (int)_r < {v}_n && _k0 < {v}_k) {{",
            f"    device const uchar* _p = {at};",
            f"    if ({v}_vec && _k0 + 32 <= {v}_k) {{",
            f"        {dst} = *(device const uint4*)_p;",
            "    } else {",
            "        for (int _b = 0; _b < 16; _b++) {",
            f"            if (_k0 + 2 * _b >= {v}_k) break;",
            "            uint _v = (uint)_p[_b];",
            *byte_fill,
            "        }",
            "    }",
            "}",
        ]

    def store(self, src: str, tile: str) -> list[str]:
        """Write chunk ``(_r, _c)``'s bytes ``src`` into ``tile``."""
        if self.permute:
            at = "_cl" if self.halves else "_c"
            unpacked = f"{src}" if self.centered else f"{src} ^ 0x88888888u"
            return [
                f"const uint4 _u = {unpacked};",
                (
                    "threadgroup uint4* _d = reinterpret_cast<threadgroup uint4*>("
                    f"&{tile}[(_r * {self.pitch}u + {at} * 32u) / 4u]);"
                ),
                "_d[0] = ((_u & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;",
                "_d[1] = (((_u >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;",
            ]
        if not self.expand:
            return [
                (
                    "*reinterpret_cast<threadgroup uint4*>("
                    f"&{tile}[(_r * {self.pitch}u + _c * 16u) / 4u]) = {src};"
                )
            ]
        shift = "" if self.centered else " ^ 0x08080808u"
        return [
            f"const uint4 _lo = {src} & 0x0f0f0f0fu;",
            f"const uint4 _hi = ({src} >> 4) & 0x0f0f0f0fu;",
            (
                "uint4 _e0 = (_lo & 0xffu) | ((_hi & 0xffu) << 8) | "
                "((_lo & 0xff00u) << 8) | ((_hi & 0xff00u) << 16);"
            ),
            (
                "uint4 _e1 = ((_lo >> 16) & 0xffu) | ((_hi >> 8) & 0xff00u) | "
                "((_lo >> 8) & 0xff0000u) | (_hi & 0xff000000u);"
            ),
            f"_e0 = ((_e0{shift}) + 0x78787878u) ^ 0x80808080u;",
            f"_e1 = ((_e1{shift}) + 0x78787878u) ^ 0x80808080u;",
            (
                "threadgroup uint4* _d = reinterpret_cast<threadgroup uint4*>("
                f"&{tile}[(_r * {self.pitch}u + _c * 32u) / 4u]);"
            ),
            "_d[0] = uint4(_e0.x, _e1.x, _e0.y, _e1.y);",
            "_d[1] = uint4(_e0.z, _e1.z, _e0.w, _e1.w);",
        ]

    def copy(self, tile: str) -> list[str]:
        """Every thread copies its chunks into ``tile``."""
        assert not self.halves
        inner = [
            *self.chunk("_q"),
            "uint4 _w;",
            *self.load("_w"),
            *self.store("_w", tile),
        ]
        return [
            *self.bounds(),
            (
                f"for (uint _q = {_FLAT_THREAD}; _q < {self.total}u; "
                f"_q += {_THREADS}) {{"
            ),
            *(f"    {line}" for line in inner),
            "}",
        ]

    def slots(self) -> int:
        """The tile's 4-byte slots."""
        return self.rows * self.pitch // 4

    def _half_chunks(self, half: str, inner: list[str]) -> list[str]:
        """Each thread's chunks of the half ``half``, ``inner`` each: by row
        where the threads split the rows evenly (``per_row`` threads to a
        row, a chunk each in turn), else in turn over the half's chunks."""
        if self.per_row is None:
            return [
                "#pragma clang loop unroll(full)",
                f"for (uint _i = 0; _i < {self.per_thread()}; _i++) {{",
                f"    const uint _q = {_FLAT_THREAD} + _i * {_THREADS};",
                f"    if (_q >= {self.total}u) break;",
                *(f"    {line}" for line in [*self.chunk("_q", half), *inner]),
                "}",
            ]
        per_row = self.per_row
        return [
            "#pragma clang loop unroll(full)",
            f"for (uint _i = 0; _i < {self.span // per_row}u; _i++) {{",
            f"    const uint _r = ({_FLAT_THREAD}) / {per_row}u;",
            f"    const uint _cl = ({_FLAT_THREAD}) % {per_row}u + _i * {per_row}u;",
            f"    const uint _c = _cl + (uint)({half}) * {self.span}u;",
            *(f"    {line}" for line in inner),
            "}",
        ]

    def per_thread(self) -> str:
        """The most chunks a thread copies, at the launch's threads."""
        return f"(({self.total}u + {_THREADS} - 1) / {_THREADS})"

    def prefetch(
        self,
        pipe: NibblePipe,
        at: str,
        half: str | None = None,
    ) -> list[str]:
        """Each thread's chunks of the K tile at loop offset ``at``, or of
        its half ``half``, read into the registers ``pipe.regs``: the body's
        definitions the view reads, and its bounds, computed at
        that offset."""
        loop_var, nx, regs = pipe.loop_var, self.nx, pipe.regs
        subs = {loop_var: nx}
        lines = [f"const {pipe.counter} {nx} = {at};"]
        for name, value in pipe.defs:
            quotient = self.quotients.get(name)
            text = (
                f"c10::metal::floor_divide(static_cast<int>({nx}), {quotient[1]})"
                if quotient is not None and quotient[0] == loop_var
                else _ast_expr_to_msl(value, subs=subs)
            )
            lines.append(f"auto {nx}_{name} = {text};")
            subs[name] = f"{nx}_{name}"
        if half is not None:
            return [
                *lines,
                *self.bounds(subs),
                *self._half_chunks(half, self.load(f"{regs}[_i]")),
            ]
        inner = [*self.chunk("_q"), *self.load(f"{regs}[_i]")]
        return [
            *lines,
            *self.bounds(subs),
            "#pragma clang loop unroll(full)",
            f"for (uint _i = 0; _i < {self.per_thread()}; _i++) {{",
            f"    const uint _q = {_FLAT_THREAD} + _i * {_THREADS};",
            f"    if (_q >= {self.total}u) break;",
            *(f"    {line}" for line in inner),
            "}",
        ]

    def pipelined(self, pipe: NibblePipe, tile: str) -> list[str]:
        """Every thread writes the chunks it read into ``pipe.regs`` a K tile ago
        into ``tile``, then reads the next K tile's (where the loop has
        one), whose loads are in flight across this tile's barrier and
        run."""
        inner = [*self.chunk("_q"), *self.store(f"{pipe.regs}[_i]", tile)]
        return [
            "#pragma clang loop unroll(full)",
            f"for (uint _i = 0; _i < {self.per_thread()}; _i++) {{",
            f"    const uint _q = {_FLAT_THREAD} + _i * {_THREADS};",
            f"    if (_q >= {self.total}u) break;",
            *(f"    {line}" for line in inner),
            "}",
            f"if ({pipe.next_offset} < {pipe.end}) {{",
            *(f"    {line}" for line in self.prefetch(pipe, pipe.next_offset)),
            "}",
        ]

    def write_half(self, pipe: NibblePipe, tile: str, half: str) -> list[str]:
        """Every thread writes the chunks of the half ``half`` it read into
        ``pipe.regs`` into ``tile``, then reads the next half's: the K tile's
        next, or the next K tile's first (where the loop has one), whose
        loads are in flight across this half's barrier and steps."""
        nxt = pipe.next_offset
        lines = self._half_chunks(half, self.store(f"{pipe.regs}[_i]", tile))
        halves = self.chunks // self.span
        if halves == 1:
            return [
                *lines,
                f"if ({nxt} < {pipe.end}) {{",
                *(f"    {line}" for line in self.prefetch(pipe, nxt, "0")),
                "}",
            ]
        # After the write, load the K tile's next half from device memory
        # into the registers while it has one, else the next K tile's first:
        # one load, at an offset and a half computed here, not one versioned.
        last = f"({half}) + 1 == {halves}"
        # No underscore after the root: the recomputed definitions take
        # ``{nx}_{name}``, and no identifier of the kernel starts with the
        # root, so neither name can be one of theirs.
        at, at_half = f"{self.nx}t", f"{self.nx}h"
        return [
            *lines,
            f"const {pipe.counter} {at} = {last} ? {nxt} : {pipe.loop_var};",
            f"const int {at_half} = {last} ? 0 : ({half}) + 1;",
            f"if ({at} < {pipe.end}) {{",
            *(f"    {line}" for line in self.prefetch(pipe, at, at_half)),
            "}",
        ]

    def handle(self, tile: str) -> str:
        """The op's handle of ``tile``: K innermost, as the view's handle has
        it, the rows past N's live length zeros, which the op adds nothing
        from; static extents where K's is (a whole K tile), which MPP's run
        specializes on; a row's stride in the op's elements, int8 codes or
        4-bit ones."""
        k_extent = self.extents[self.k]
        dims = f"{k_extent}, {self.rows}"
        static = k_extent.isdigit()
        shape = f"extents<int32_t, {dims}>" if static else "dextents<int32_t, 2>"
        dtype, pointer, stride = (
            ("int8_t", "threadgroup int8_t*", self.pitch)
            if self.expand
            else (NIBBLE_FORMATS[0], "threadgroup uchar*", 2 * self.pitch)
        )
        return (
            f"auto {self.var} = tensor<threadgroup {dtype}, {shape}, tensor_inline>("
            f"({pointer})({tile}), {shape}({'' if static else dims}), "
            f"metal::array<int32_t, 2>({{1, {stride}}}));"
        )


@dataclasses.dataclass
class _NibbleRun:
    """A run's 4-bit view staged in a threadgroup tile: its side, the tile,
    the copy and the tiles it alternates (1 or 2)."""

    side: int
    tile: str
    stage: _NibbleStage
    buffers: int
    #: ``metal_mpp_stage_nibbles``: 1 and 2 stage the tile for the
    #: threadgroup's op, 3 steps each SIMD group's op over it
    #: (:func:`_emit_step_run`).
    form: int


def _nibble_run(call: ast.Call, state: EmitState) -> _NibbleRun | None:
    """The run's 4-bit view staged in a threadgroup tile, from its
    ``nibbles=[side, tile, pitch, form, buffers]``
    (``mpp_matmul._codegen_matmul``), or None."""
    entry = next((k.value for k in call.keywords if k.arg == "nibbles"), None)
    if entry is None:
        return None
    assert isinstance(entry, ast.List)
    side, tile_name, pitch, form_arg, buffers_arg = entry.elts
    i = int(ast.literal_eval(side))
    form, buffers = int(ast.literal_eval(form_arg)), int(ast.literal_eval(buffers_arg))
    tile_dims = [bool(ast.literal_eval(a)) for a in call.args[20:24]]
    blocks = [int(ast.literal_eval(a)) for a in call.args[24:28]]
    wholes = [
        bool(w)
        for k in call.keywords
        if k.arg == "whole"
        for w in ast.literal_eval(k.value)
    ] or [False] * 4
    (outers,) = [k.value for k in call.keywords if k.arg == "outer"]
    assert isinstance(outers, ast.List)
    outer = outers.elts[i]
    assert isinstance(outer, ast.List)
    centered = any(
        k.arg == "centered" and bool(ast.literal_eval(k.value)) for k in call.keywords
    )
    stage = _NibbleStage(
        call.args[2 + 9 * i : 11 + 9 * i],
        state.fresh(("_mpp_a", "_mpp_b")[i]),
        (tile_dims[2 * i], tile_dims[2 * i + 1]),
        (blocks[2 * i], blocks[2 * i + 1]),
        outer.elts,
        int(ast.literal_eval(pitch)),
        form,
        views=state.device_views,
        whole=(wholes[2 * i], wholes[2 * i + 1]),
        halves=form == 3 and buffers == 2,
        threads=state.threads,
        narrow=form == 3 and state.index32,
        quotients=state.quotients,
        nx=state.fresh("_nx"),
        centered=centered,
    )
    return _NibbleRun(i, _ast_expr_to_msl(tile_name), stage, buffers, form)


@dataclasses.dataclass
class NibblePipe:
    """A K loop's pipelined copy of a 4-bit view into two alternating tiles
    (:func:`_pipeline_nibble_stages`): the registers each thread reads its
    chunks of the next K tile into, the loop body's definitions the view
    reads, and the loop's counter and bounds. The prefetch takes the same
    next offset as the loop, including a saturating final increment."""

    regs: str
    defs: list[tuple[str, ast.expr]]
    loop_var: str
    start: str
    end: str
    step: str
    counter: str
    next_offset: str
    #: Whether the loop carries the stepped form's activation words across
    #: its K tiles (:func:`_emit_step_run`), read before the loop for the
    #: first.
    gather: bool = False
    #: The tests, computed before the loop, that the view's chunks
    #: (``stage``) and the carried gather's words (``gather``) are aligned at
    #: every K tile where they are at the first (:func:`_aligned_steps`).
    aligned: dict[str, str] = dataclasses.field(default_factory=dict)


def _pure(expr: ast.expr) -> bool:
    """Whether ``expr`` reads only names and constants through arithmetic,
    comparisons and casts: a value a K loop can compute for its next tile."""
    for node in ast.walk(expr):
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            if name != "static_cast" and not name.startswith("c10.metal."):
                return False
        elif not isinstance(
            node,
            (
                ast.Name,
                ast.Constant,
                ast.BinOp,
                ast.UnaryOp,
                ast.BoolOp,
                ast.Compare,
                ast.IfExp,
                ast.operator,
                ast.unaryop,
                ast.boolop,
                ast.cmpop,
                ast.expr_context,
            ),
        ):
            return False
    return True


#: The marker lines of a read written in both versions inside a range loop
#: versioned on its views' alignment (:func:`_emit_for`): the lines after
#: ``_PLAIN`` read as the loop's own copy does, testing each K tile's
#: alignment; those after ``_ALIGNED``, up to ``_END``, as its aligned copy
#: does, with no test.  :func:`_versions` keeps one version.
_PLAIN = "//@helion-version-plain"
_ALIGNED = "//@helion-version-aligned"
_END = "//@helion-version-end"


def _both_versions(plain: list[str], aligned: list[str]) -> list[str]:
    """``plain`` and ``aligned`` as the two versions of a read
    (:data:`_PLAIN`)."""
    return [_PLAIN, *plain, _ALIGNED, *aligned, _END]


def _versions(lines: list[str], aligned: bool) -> list[str]:
    """``lines`` with the reads written in both versions (:data:`_PLAIN`)
    kept in one: the aligned copy's or the loop's own."""
    out: list[str] = []
    keep = None
    for line in lines:
        tag = line.strip()
        if tag in (_PLAIN, _ALIGNED, _END):
            # The versions never nest: each read writes its own pair.
            assert (keep is None) == (tag == _PLAIN), (tag, keep)
            keep = None if tag == _END else (tag == _ALIGNED) == aligned
            continue
        if keep is not False:
            out.append(line)
    return out


def _literal_int(expr: ast.expr) -> int | None:
    """``expr``'s value if it is an integer literal."""
    if isinstance(expr, ast.Constant) and type(expr.value) is int:
        return expr.value
    return None


def _aligned_steps(
    terms: list[tuple[ast.expr, ast.expr]],
    loop_var: str,
    step: int | None,
    varying: set[str],
    unit: int,
) -> bool:
    """Whether a view's address moves by a multiple of ``unit`` elements from
    one iteration of a loop to the next, so that it is as aligned at every
    iteration as at the first: each of its terms, an origin or an outer
    index times its stride, that reads a name the loop changes
    (``varying``, its offset among them) has a literal stride that is a
    multiple of ``unit``, or a unit stride under the loop's offset itself,
    which the loop steps by a multiple of ``unit``."""
    for origin, stride in terms:
        if not _names(origin) & varying:
            continue
        literal = _literal_int(stride)
        if literal is not None and literal % unit == 0:
            continue
        if not (
            literal == 1
            and isinstance(origin, ast.Name)
            and origin.id == loop_var
            and step is not None
            and step % unit == 0
        ):
            return False
    return True


def _pipeline_nibble_stages(
    body: list[ast.stmt],
    loop_var: str,
    start: str,
    end: str,
    step: str,
    counter: str,
    next_offset: str,
    pad: str,
    state: EmitState,
) -> list[str]:
    """Software pipelining of a K loop's copies of 4-bit views into two
    alternating threadgroup tiles (``metal_mpp_stage_buffers=2``): the lines
    to emit before the loop, where each thread reads its chunks of the first
    K tile into registers; each run then writes them into its K tile's tile
    and reads the next K tile's (:meth:`_NibbleStage.pipelined`), so those
    loads are in flight across the run, and a run needs one barrier, before
    it.  The view's names the loop body assigns are computed again at the
    next tile's offset: each must be assigned once, at the top of the body
    before the run, from names and constants (:func:`_pure`); a run whose
    view reads another copies its tile at the run, into one tile."""
    assigned = None
    before: list[str] = []
    for at, stmt in enumerate(body):
        if not (
            isinstance(stmt, ast.Assign)
            and isinstance(stmt.value, ast.Call)
            and _is_call_to(stmt.value, "_helion_mpp_run")
        ):
            continue
        nibble = _nibble_run(stmt.value, state)
        if nibble is None or nibble.buffers != 2:
            continue
        if assigned is None:
            # Only a pipelined copy needs the whole loop's definitions.
            assigned = Counter(
                node.id
                for child in body
                for node in ast.walk(child)
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
            )
        top = {
            s.targets[0].id: s.value
            for s in body[:at]
            if isinstance(s, ast.Assign)
            and len(s.targets) == 1
            and isinstance(s.targets[0], ast.Name)
        }
        stage = nibble.stage
        reads = {n for a in [*stage.args, *stage.outer] for n in _names(a)}
        defs = _loop_defs(sorted(reads), loop_var, assigned, top)
        if defs is None:
            continue
        root = state.fresh(f"{nibble.tile}_")
        regs = f"{root}pf"
        half = "0" if stage.halves else None
        pipe = state.nibble_pipes[nibble.tile] = NibblePipe(
            regs, defs, loop_var, start, end, step, counter, next_offset
        )
        first = stage.prefetch(pipe, start, half)
        terms = [(stage.args[1 + 4 * d], stage.args[4 + 4 * d]) for d in range(2)]
        terms += [
            (e.elts[0], e.elts[2]) for e in stage.outer if isinstance(e, ast.Tuple)
        ]
        test = f"{root}kal"
        # A chunk is 16 bytes, 32 codes: where the view's address moves by
        # whole chunks from one K tile to the next, every K tile's chunks are
        # as aligned as the first's, whose test the copy before the loop makes.
        if (
            nibble.form == 3
            and all(stage.whole)
            and _aligned_steps(
                terms, loop_var, _loop_step(step, state), {loop_var, *assigned}, 32
            )
        ):
            before.append(f"{pad}bool {test} = false;")
            first = [*first, f"{test} = {stage.var}_vec;"]
            pipe.aligned["stage"] = test
        before += [
            f"{pad}uint4 {regs}[{stage.per_thread()}];",
            f"{pad}if ({start} < {end}) {{",
            *(f"{pad}    {line}" for line in first),
            f"{pad}}}",
        ]
        if nibble.form == 3:
            before += _carry_step_words(
                stmt.value, body[:at], pipe, pad, state, assigned
            )
    return before


def _loop_step(step: str, state: EmitState) -> int | None:
    """A range loop's step as an integer: a literal or a block size."""
    if step.isdigit():
        return int(step)
    return state.block_sizes.get(step)


def _carry_step_words(
    call: ast.Call,
    top_stmts: list[ast.stmt],
    pipe: NibblePipe,
    pad: str,
    state: EmitState,
    assigned: dict[str, int],
) -> list[str]:
    """The stepped form's activation words of the K loop's first step, read
    before the loop, which the loop then carries (:func:`_emit_step_run`):
    each K tile's last step reads the next K tile's first, its block of
    codes on.  None unless the view's K origin is the loop's offset and
    nothing else of the view but K's extent (its rows' origin and extent,
    its sizes, strides and pointer, and its outer indices) reads the loop's
    names, so that the next tile's first step lies there through the same
    rows."""
    src = call.args[0]
    assert isinstance(src, ast.Name)
    # The body's aliases of a carried accumulator (``acc_copy = acc``) lead
    # back to the tensor declared before the loop, whose register atom and
    # grid origin the gather takes; a K tile's own product has neither yet.
    aliases = {
        st.targets[0].id: st.value.id
        for st in top_stmts
        if isinstance(st, ast.Assign)
        and len(st.targets) == 1
        and isinstance(st.targets[0], ast.Name)
        and isinstance(st.value, ast.Name)
    }
    name, seen = src.id, set()
    while name not in state.coop and name in aliases and name not in seen:
        seen.add(name)
        name = aliases[name]
    root = state.coop.get(name)
    if root is not None:
        atom = state.register_atoms.get(root)
        if atom is None or root not in state.coop_grid:
            return []
        gid = state.coop_group[root][0]
        m0 = state.coop_grid[root][0]
        dead_rows = state.coop_rows.get(root)
        idle_sg = state.coop_idle_sg.get(root)
    else:
        acc = next(
            (
                st.value
                for st in top_stmts
                if isinstance(st, ast.Assign)
                and isinstance(st.targets[0], ast.Name)
                and st.targets[0].id == src.id
                and isinstance(st.value, ast.Call)
                and _is_call_to(st.value, "_helion_mpp_acc")
            ),
            None,
        )
        atom = None if acc is None else register_atom(acc)
        grid = (
            None
            if acc is None
            else next((k.value for k in acc.keywords if k.arg == "grid"), None)
        )
        if acc is None or atom is None or grid is None:
            return []
        gid = int(ast.literal_eval(acc.args[0]))
        grid_dims = ast.literal_eval(grid)
        m0 = grid_origins(state, gid, grid_dims, atom)[0]
        block_m = int(ast.literal_eval(acc.args[ACC_SEED - 2]))
        rows_kw = next((k.value for k in acc.keywords if k.arg == "rows"), None)
        dead_rows = (
            None
            if rows_kw is None
            else cast("tuple[str, int]", tuple(ast.literal_eval(rows_kw)[2:]))
        )
        idle_sg = _idle_sg_cond(m0, block_m, grid_dims[0], atom.m, dead_rows)
    view = _step_view(call)
    loop_var = pipe.loop_var
    # The view's every argument but K's origin and extent, and its outer
    # indices, are the same at every K tile where none reads the loop's
    # names: the next tile's first step then reads the same rows.
    args = [a for i, a in enumerate(view[0]) if i not in (5, 6)]
    reads = {n for a in [*args, *view[3]] for n in _names(a)}
    k_reads = _names(view[0][6]) - {loop_var}
    if (
        _ast_expr_to_msl(view[0][5]) != loop_var
        or reads & ({loop_var} | set(assigned))
        or k_reads & set(assigned)
    ):
        return []
    ax = state.fresh("_ax")
    subs = {loop_var: ax}
    lines = [f"const {pipe.counter} {ax} = {pipe.start};"]
    gather = _StepGather(
        state,
        atom,
        *view,
        m0,
        state.fresh(f"_g{gid}"),
        subs,
        dead_rows=dead_rows,
    )
    if idle_sg is not None:
        gather.live.append(idle_sg)
    pipe.gather = True
    first = gather.versions(lambda al: gather.load("w", "0", al))
    declared = [*gather.declare("w")]
    setup = gather.setup()
    # Only K's origin, the loop's offset at unit stride, moves the words'
    # address from one K tile to the next (the test above): stepping by whole
    # words, it keeps every K tile's words as aligned as the first's.
    if gather.width > 1 and _aligned_steps(
        [(view[0][5], view[0][8])],
        loop_var,
        _loop_step(pipe.step, state),
        {loop_var},
        gather.width,
    ):
        test = f"{gather.p}kal"
        declared.append(f"bool {test} = false;")
        setup = [*setup, f"{test} = {gather.p}al;"]
        pipe.aligned["gather"] = test
    return [
        *(f"{pad}{line}" for line in declared),
        f"{pad}if ({pipe.start} < {pipe.end}) {{",
        *(f"{pad}    {line}" for line in lines),
        *(f"{pad}    {line}" for line in setup),
        *(f"{pad}    {line}" for line in _guarded(gather.live, first)),
        f"{pad}}}",
    ]


def _guarded(live: list[str], lines: list[str]) -> list[str]:
    """``lines`` under a view's live test (:func:`_view_bounds`), if it has
    one."""
    if not live:
        return lines
    return [f"if ({' && '.join(live)}) {{", *(f"    {line}" for line in lines), "}"]


def _step_view(
    call: ast.Call,
) -> tuple[
    list[ast.expr],
    tuple[bool, bool],
    tuple[int, int],
    list[ast.expr],
    tuple[bool, bool],
]:
    """The stepped form's activation view of its run: its nine arguments,
    tile-dim flags, blocks, outer indices and whole dims."""
    tile_dims = [bool(ast.literal_eval(a)) for a in call.args[20:24]]
    blocks = [int(ast.literal_eval(a)) for a in call.args[24:28]]
    wholes = [
        bool(w)
        for k in call.keywords
        if k.arg == "whole"
        for w in ast.literal_eval(k.value)
    ] or [False] * 4
    (outers,) = [k.value for k in call.keywords if k.arg == "outer"]
    assert isinstance(outers, ast.List)
    outer = outers.elts[0]
    assert isinstance(outer, ast.List)
    return (
        list(call.args[2:11]),
        (tile_dims[0], tile_dims[1]),
        (blocks[0], blocks[1]),
        list(outer.elts),
        (wholes[0], wholes[1]),
    )


def _loop_defs(
    names: list[str],
    loop_var: str,
    assigned: dict[str, int],
    top: dict[str, ast.expr],
) -> list[tuple[str, ast.expr]] | None:
    """The definitions of ``names`` a K loop's body assigns, and of the names
    those read, each after the names it reads: each assigned once
    (``assigned`` counts the body's assignments), at the top of the body
    (``top``), from names and constants (:func:`_pure`); None where one
    isn't.  The loop's variable and names the body doesn't assign need
    none."""
    defs: list[tuple[str, ast.expr]] = []
    seen: set[str] = set()
    pending: set[str] = set()
    work = [(name, False) for name in reversed(names)]
    while work:
        name, ready = work.pop()
        if name == loop_var or name not in assigned or name in seen:
            continue
        value = top.get(name)
        if assigned[name] != 1 or value is None or not _pure(value):
            return None
        if ready:
            pending.discard(name)
            seen.add(name)
            defs.append((name, value))
            continue
        if name in pending:
            return None
        pending.add(name)
        work.append((name, True))
        work += [(r, False) for r in sorted(_names(value), reverse=True)]
    return defs


def _names(expr: ast.AST) -> set[str]:
    """The names ``expr`` reads."""
    return {
        n.id
        for n in ast.walk(expr)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }


_FLAT_THREAD = "tid[0] + _TG_SIZE_X * (tid[1] + _TG_SIZE_Y * tid[2])"
_THREADS = "(_TG_SIZE_X * _TG_SIZE_Y * _TG_SIZE_Z)"


def _typed(pointer: str, space: str, dtype: str) -> str:
    """*pointer* as a pointer to the op's element type: an int8 tensor's
    ``char`` pointer cast to ``int8_t``, which MSL keeps distinct."""
    if dtype == "int8_t":
        return f"({space} int8_t*)({pointer})"
    return pointer


def _staged_view(
    args: list[ast.expr], dtype: str, var: str, blocks: tuple[int, int]
) -> str:
    """The handle of a staged tile (``mpp_matmul._stage``), written row-major,
    from ``tile, (0, extent, rows, cols), (0, extent, cols, 1)``, or K-major
    (``mpp_matmul._Operand.k_major``), from ``tile, (0, extent, rows, 1),
    (0, extent, cols, rows)``: each extent is a live length, capped at the
    tile, since a K extent runs from the tile's offset to the loop's end."""

    def extent(e: ast.expr, block: int) -> str:
        msl = _ast_expr_to_msl(e)
        return (
            msl
            if msl == str(block)
            else f"(int)metal::min((long)({msl}), (long){block})"
        )

    rows, cols = blocks
    if _ast_expr_to_msl(args[4]) == "1":
        # K-major: the rows at unit stride, which the op's descriptor reads
        # transposed.  A row-major tile's row stride is its column count,
        # never 1: a staged operand's M or N of 1 is refused
        # (``mpp_matmul._acc_expr``), and K is a multiple of 16.
        return (
            f"auto {var} = tensor<threadgroup {dtype}, dextents<int32_t, 2>, tensor_inline>("
            f"{_typed(_ast_expr_to_msl(args[0]), 'threadgroup', dtype)}, "
            f"dextents<int32_t, 2>({extent(args[2], rows)}, "
            f"{extent(args[6], cols)}), metal::array<int32_t, 2>({{1, {rows}}}));"
        )
    return (
        f"auto {var} = tensor<threadgroup {dtype}, dextents<int32_t, 2>, tensor_inline>("
        f"{_typed(_ast_expr_to_msl(args[0]), 'threadgroup', dtype)}, "
        f"dextents<int32_t, 2>({extent(args[6], cols)}, "
        f"{extent(args[2], rows)}), metal::array<int32_t, 2>({{1, {cols}}}));"
    )


def _invariant_run(call: ast.Call) -> bool:
    """Whether an MPP run's staged tiles are all staged before its loop
    (``mpp_matmul._codegen_matmul``'s ``invariant``)."""
    return any(k.arg == "invariant" for k in call.keywords)


#: The steps of ``metal_mpp_stage_nibbles=3`` one body of its rolled loop
#: runs, unrolled (``mpp_matmul.steps_nibbles``): a K tile's half, the codes
#: one of the two pipelined tiles holds.
_STEP_GROUP = STEP_HALF // STEP_K


class _StepGather:
    """The left input of each SIMD group's op in the stepped form
    (``mpp_matmul.steps_nibbles``), built in registers from the activation's
    device view (:func:`_coop_view`'s dims: M, then K at unit stride): the
    elements a lane holds of a step's 16 x 32 input are its layout's
    (``mpp_registers.operand_lanes``), each at its K position in the staged
    tile's order, position ``p`` of a step the activation's ``2 p`` for ``p
    < 16`` and ``2 (p - 16) + 1`` past it.  The lane's elements of a row then
    lie in a few aligned words of the row, from ``2 b`` for its layout's K
    base ``b`` (the M5 Max's layout takes one 8-byte word per row, the M4's
    two 4-byte ones), which it reads, the next step's before this step's
    run, and takes its bytes from; a word whose address isn't aligned is read
    a byte at a time.  A row past the view's live rows reads the last live
    one's words, an address inside the view, which its row's mask (0 there,
    ~0 for a live row, set once per K tile) zeroes as the view's zero fill
    would: one AND per word, which a select per element in every step ran
    2-8% slower than at 508 rows (M5 Max).  Where nothing reads the op's
    rows past M's loop end (``dead_rows``, M's tile offset and loop end,
    ``EmitState.coop_rows``) and the view's live rows are the tile's, its
    origin the offset and its extent and size the end, those rows keep the
    last live row's words."""

    def __init__(
        self,
        state: EmitState,
        atom: Atom,
        args: list[ast.expr],
        tile_dims: tuple[bool, bool],
        blocks: tuple[int, int],
        outer: list[ast.expr],
        whole: tuple[bool, bool],
        m0: str,
        prefix: str,
        subs: dict[str, str] | None = None,
        dead_rows: tuple[str, int] | None = None,
    ) -> None:
        self.p = prefix
        self.narrow = state.index32
        self.decls, self.live, extents, strides, terms = _view_bounds(
            args,
            f"{prefix}v",
            tile_dims,
            blocks,
            outer,
            None,
            "0",
            True,
            state.device_views,
            whole,
            subs,
            self.narrow,
        )
        if strides[1] != "1":
            raise exc.BackendUnsupported(
                "metal",
                "metal_mpp_stage_nibbles=3 over an activation whose K isn't at "
                "unit stride",
            )
        ptr = _ast_expr_to_msl(args[0], subs=subs)
        self.origin = f"(device const int8_t*)({ptr}) + ({' + '.join(terms)})"
        self.rows_live, self.stride, self.m0 = extents[0], strides[0], m0
        #: Whether the rows past the live ones read zeros.
        self.masked = not whole[0] and not (
            dead_rows is not None
            and _ast_expr_to_msl(args[1]) == dead_rows[0]
            and all(_literal_int(a) == dead_rows[1] for a in args[2:4])
        )
        lanes = operand_lanes(state, atom, "left")
        row_bases = {b for b, _ in lanes.rows}
        k_bases = {b for b, _ in lanes.cols}
        if lanes.valid is not None or len(row_bases) != 1 or len(k_bases) != 1:
            raise exc.BackendUnsupported(
                "metal",
                "metal_mpp_stage_nibbles=3 on a GPU whose op's left input layout "
                "isn't a lane base plus a constant",
            )
        self.row_base, self.k_base = row_bases.pop(), k_bases.pop()
        multiple, most = 1, 0
        if self.k_base is not None:
            fact = state.lane_facts[self.k_base]
            assert fact.hi is not None
            multiple, most = fact.multiple, fact.hi
        half = STEP_K // 2
        offsets = []
        for _, k in lanes.cols:
            if not (k < half and most + k < half) and not (
                k >= half and most + k < STEP_K
            ):
                raise exc.BackendUnsupported(
                    "metal",
                    "metal_mpp_stage_nibbles=3 on a GPU whose op's lanes hold "
                    "K positions of both halves of a step at one element",
                )
            offsets.append(2 * k if k < half else 2 * (k - half) + 1)
        # Words of 8 bytes where every lane's base keeps them aligned, else
        # 4, else bytes: the gather's loads are as wide as the K offsets'
        # common factor allows (one 8-byte word a row on the M5).
        self.width = next(w for w in (8, 4, 1) if (2 * multiple) % w == 0)
        rows = sorted({r for _, r in lanes.rows})
        self.rows = rows
        self.words: list[list[int]] = [
            sorted(
                {
                    d - d % self.width
                    for (_, r2), d in zip(lanes.rows, offsets, strict=True)
                    if r2 == r
                }
            )
            for r in rows
        ]
        self.elements = [
            (
                rows.index(r),
                self.words[rows.index(r)].index(d - d % self.width),
                d % self.width,
            )
            for (_, r), d in zip(lanes.rows, offsets, strict=True)
        ]

    def _type(self) -> str:
        return {8: "uint2", 4: "uint", 1: "uint"}[self.width]

    def setup(self) -> list[str]:
        """The rows' pointers at the lane's K base, and whether their words
        are aligned."""
        rb = "0" if self.row_base is None else self.row_base
        kb = "0" if self.k_base is None else self.k_base
        p = self.p
        w = "int" if self.narrow else "long"
        lines = [
            *self.decls,
            f"device const int8_t* {p}a = {self.origin};",
            f"const {w} {p}s = ({w})({self.stride});",
            (
                f"const bool {p}al = ((((ulong){p}a) | (ulong){p}s) & "
                f"{self.width - 1}) == 0;"
            ),
        ]
        for i, r in enumerate(self.rows):
            row = f"{self.m0} + {rb} + {r}"
            first = f"metal::min({row}, ({self.rows_live}) - 1)"
            lines.append(
                f"device const int8_t* {p}r{i} = {p}a + ({first} * {p}s + 2 * {kb});"
                if self.narrow
                else f"device const int8_t* {p}r{i} = {p}a + (long){first} * {p}s + 2 * {kb};"
            )
            if self.masked:
                lines.append(
                    f"const uint {p}mk{i} = {row} < ({self.rows_live}) ? ~0u : 0u;"
                )
        return lines

    def declare(self, prefix: str) -> list[str]:
        """The words ``{prefix}{row}_{word}``."""
        return [
            f"{self._type()} {self.p}{prefix}{i}_{j};"
            for i, words in enumerate(self.words)
            for j in range(len(words))
        ]

    def load(self, prefix: str, at: str, aligned: bool) -> list[str]:
        """The lane's words of the step at code offset ``at`` into
        ``{prefix}{row}_{word}``: whole words where they are ``aligned``,
        else a byte at a time."""
        lines = []
        typ = self._type()
        for i, words in enumerate(self.words):
            for j, w in enumerate(words):
                var = f"{self.p}{prefix}{i}_{j}"
                ptr = f"({self.p}r{i} + ({at}) + {w})"
                if self.width == 1:
                    lines.append(f"{var} = (uint)(uchar){ptr}[0];")
                elif aligned:
                    lines.append(f"{var} = *(device const {typ}*){ptr};")
                else:
                    index = f"{var}[_b / 4]" if self.width > 4 else var
                    lines += [
                        f"{var} = {typ}(0u);",
                        (
                            f"for (int _b = 0; _b < {self.width}; _b++) {index} |= "
                            f"(uint)(uchar){ptr}[_b] << (8 * (_b % 4));"
                        ),
                    ]
        return lines

    def versions(
        self, body: Callable[[bool], list[str]], versioned: bool = False
    ) -> list[str]:
        """``body(aligned)`` under a uniform test of the rows' alignment:
        one branch around the steps rather than one per word, whose
        fallback's loops kept the hot loop's loads apart (1.3x the GEMM at
        128 rows, M5 Max).  ``versioned``, in a loop versioned on the words'
        alignment (:func:`_emit_for`), writes the aligned body alone as the
        aligned copy's version."""
        if self.width == 1:
            return body(True)
        aligned = body(True)
        lines = [
            f"if ({self.p}al) {{",
            *(f"    {line}" for line in aligned),
            "} else {",
            *(f"    {line}" for line in body(False)),
            "}",
        ]
        if versioned:
            return _both_versions(lines, ["{", *(f"    {x}" for x in aligned), "}"])
        return lines

    def fill(self, tensor: str, prefix: str) -> list[str]:
        """``tensor``'s elements from the words ``{prefix}...``, each word ANDed
        with its row's mask first where the rows past the live ones read zeros
        (``masked``)."""
        lines = []
        if self.masked:
            for i, words in enumerate(self.words):
                for j in range(len(words)):
                    word = f"{self.p}{prefix}{i}_{j}"
                    lines.append(
                        f"const {self._type()} {word}m = {word} & {self.p}mk{i};"
                    )
        for e, (i, j, b) in enumerate(self.elements):
            word = f"{self.p}{prefix}{i}_{j}" + ("m" if self.masked else "")
            if self.width == 8:
                word += ".x" if b < 4 else ".y"
            lines.append(f"{tensor}[{e}] = as_type<char4>({word}).{'xyzw'[b % 4]};")
        return lines

    def moves(self) -> list[str]:
        """The next step's words become the current ones."""
        p = self.p
        return [
            f"{p}w{i}_{j} = {p}n{i}_{j};"
            for i, words in enumerate(self.words)
            for j in range(len(words))
        ]


def _emit_step_run(
    name: str,
    call: ast.Call,
    parts: list[str],
    pad: str,
    state: EmitState,
    nibble: _NibbleRun,
) -> None:
    """One K tile of the stepped form (``mpp_matmul.steps_nibbles``): the
    threads stage the 4-bit view's codes as int8 in the tile's K order
    (:class:`_NibbleStage`), and each SIMD group runs its op, over its rows
    of the tile (``mpp_registers.grid_origins``), a K step of 32 codes at a
    time, its left input gathered in registers (:class:`_StepGather`) and its
    right the step's columns of the staged tile.  The steps run
    :data:`_STEP_GROUP` at a time, the body of a loop the compiler keeps
    rolled.  With one tile: the copy, a barrier, the steps and a barrier.
    With two (``metal_mpp_stage_buffers=2``, :func:`_pipeline_nibble_stages`
    read the first half's chunks before the loop): for each half of the K
    tile, the threads write the chunks they read into registers into the
    half's tile and read the next half's, then a barrier, then the half's
    steps; the next write of a half's tile follows the other half's barrier,
    which every SIMD group reaches after its reads of the tile."""
    src = call.args[0]
    assert isinstance(src, ast.Name) and src.id in state.coop
    root = state.coop[src.id]
    gid, _ = state.coop_group[root]
    state.stepped_gids.add(gid)
    atom = state.register_atoms[root]
    m0, n0 = state.coop_grid[root]
    _, grid_n = state.coop_grid_dims[root]
    assert nibble.side == 1
    view = _step_view(call)
    if not view[4][1]:
        raise exc.BackendUnsupported(
            "metal",
            "metal_mpp_stage_nibbles=3 over a K loop whose tiles aren't all whole",
        )
    p = state.fresh(f"_g{gid}")
    gather = _StepGather(state, atom, *view, m0, p, dead_rows=state.coop_rows.get(root))
    idle_sg = state.coop_idle_sg.get(root)
    if idle_sg is not None:
        gather.live.append(idle_sg)
    stage, tile = nibble.stage, nibble.tile
    pipe = state.nibble_pipes.get(tile)
    # The loop carries the words across its K tiles (:func:`_carry_step_words`):
    # each tile's last step reads the next tile's first, a block of codes on,
    # so no K tile waits on its first words.
    carried = pipe is not None and pipe.gather
    op = f"_mpp_op_{gid}"
    pitch, columns = stage.pitch, atom.n
    n_off = f" + ({n0}) * {pitch}" if grid_n > 1 else ""
    b_type = (
        f"tensor<threadgroup int8_t, extents<int32_t, {STEP_K}, {columns}>, "
        "tensor_inline>"
    )

    def steps(base: str, tile_at: str) -> list[str]:
        """The :data:`_STEP_GROUP` steps from code offset ``base`` of the K
        tile, their columns of the staged tile from ``tile_at``."""
        last = stage.codes - STEP_K
        if carried:
            assert pipe is not None
            following = (
                f"({p}kk + {STEP_K} < {stage.codes}) ? {p}kk + {STEP_K} : "
                f"({pipe.next_offset} < {pipe.end} ? {stage.codes} : {p}kk)"
            )
        else:
            following = f"metal::min({p}kk + {STEP_K}, {last})"

        def body(aligned: bool) -> list[str]:
            step = [
                f"const int {p}kk = {base} + {p}st * {STEP_K};",
                f"const int {p}kn = {following};",
                *gather.declare("n"),
                *gather.load("n", f"{p}kn", aligned),
                *gather.fill(f"{p}c", "w"),
                (
                    f"auto {p}b = {b_type}((threadgroup int8_t*)({tile_at}){n_off} + "
                    f"{p}st * {STEP_K}, extents<int32_t, {STEP_K}, {columns}>(), "
                    f"metal::array<int32_t, 2>({{1, {pitch}}}));"
                ),
                f"{op}.run({p}c, {p}b, {src.id});",
                *gather.moves(),
            ]
            return [
                "#pragma clang loop unroll(full)",
                f"for (int {p}st = 0; {p}st < {_STEP_GROUP}; {p}st++) {{",
                *(f"    {line}" for line in step),
                "}",
            ]

        lines = gather.versions(
            body, state.versioning and pipe is not None and "gather" in pipe.aligned
        )
        if gather.live:
            lines = [
                f"if ({' && '.join(gather.live)}) {{",
                *(f"    {line}" for line in lines),
                "}",
            ]
        return lines

    barrier = "threadgroup_barrier(mem_flags::mem_threadgroup);"
    lines = [*gather.setup(), f"auto {p}c = {atom.tensor(op, 'left')};"]
    if not carried:
        first = gather.versions(lambda aligned: gather.load("w", "0", aligned))
        lines += [*gather.declare("w"), *_guarded(gather.live, first)]
    if pipe is None and stage.halves:
        # Sized for half a K tile each, the tiles take the loop's prefetch
        # (:func:`_pipeline_nibble_stages`), which needs the view's names
        # computable at the next K tile.
        raise exc.BackendUnsupported(
            "metal",
            "metal_mpp_stage_nibbles=3 with metal_mpp_stage_buffers=2 over a 4-bit "
            "view whose names the K loop can't compute for its next tile",
        )
    if pipe is None:
        quads = stage.codes // STEP_HALF
        lines += [
            "{",
            *(f"    {line}" for line in stage.copy(tile)),
            "}",
            barrier,
            # Rolled: an unrolled body of eight steps ran 1.4 to 2.6 times
            # as long (mpp_matmul.steps_nibbles), so a half's four steps are
            # the body and the halves the loop.
            "#pragma clang loop unroll(disable)",
            f"for (int {p}q = 0; {p}q < {quads}; {p}q++) {{",
            *(
                f"    {line}"
                for line in steps(
                    f"{p}q * {STEP_HALF}",
                    f"(threadgroup int8_t*)({tile}) + {p}q * {STEP_HALF}",
                )
            ),
            "}",
            barrier,
        ]
    else:
        stage.versioned = state.versioning and "stage" in pipe.aligned
        halves = stage.codes // STEP_HALF
        # The tiles alternate by half, over the K tiles' halves in turn: an
        # odd count of halves a K tile makes the parity read the K tile's
        # index too, so consecutive halves never share a tile.
        h, cur = f"{p}h", f"{p}cur"
        parity = f"({h} & 1)"
        if halves % 2:
            tile_index = f"((({pipe.loop_var}) - ({pipe.start})) / ({pipe.step}))"
            parity = f"(({tile_index} * {halves} + {h}) & 1)"
        lines += [
            "#pragma clang loop unroll(disable)",
            f"for (int {h} = 0; {h} < {halves}; {h}++) {{",
            f"    threadgroup uint* {cur} = {tile} + {parity} * {stage.slots()}u;",
            "    {",
            *(f"        {line}" for line in stage.write_half(pipe, cur, h)),
            "    }",
            f"    {barrier}",
            *(f"    {line}" for line in steps(f"{h} * {STEP_HALF}", cur)),
            "}",
        ]
    parts.append(f"{pad}{{")
    parts.extend(f"{pad}    {line}" for line in lines)
    parts.append(f"{pad}}}")
    state.wrote(tile)
    state.vector_tiles.add(tile)
    state.tg_written = set()
    if state.coop.get(name) != root:
        parts.append(f"{pad}thread auto& {name} = {src.id};")
        state.coop[name] = root
        state.declare(name)


def _emit_coop_run(
    name: str, call: ast.Call, parts: list[str], pad: str, state: EmitState
) -> None:
    """One K tile, or a whole ``:`` K, of an MPP group: ``op.run(lhs, rhs,
    acc)`` on device views or staged tiles (``mpp_matmul``'s ``_helion_mpp_run``)."""
    src = call.args[0]
    assert isinstance(src, ast.Name) and src.id in state.coop
    nibble = _nibble_run(call, state)
    if nibble is not None and nibble.form == 3:
        _emit_step_run(name, call, parts, pad, state, nibble)
        return
    root = state.coop[src.id]
    gid, dtypes = state.coop_group[root]
    # _helion_mpp_run's arguments: acc, gid, the lhs and rhs views (nine each), four
    # tile-dim flags, four block sizes.
    tile_dims = [bool(ast.literal_eval(a)) for a in call.args[20:24]]
    blocks = [int(ast.literal_eval(a)) for a in call.args[24:28]]
    wholes = [
        bool(w)
        for k in call.keywords
        if k.arg == "whole"
        for w in ast.literal_eval(k.value)
    ] or [False] * 4
    (spaces,) = [ast.literal_eval(k.value) for k in call.keywords if k.arg == "spaces"]
    (outers,) = [k.value for k in call.keywords if k.arg == "outer"]
    assert isinstance(outers, ast.List)
    nibble_side = -1 if nibble is None else nibble.side
    stage_lines: list[str] = []
    current: list[str] = []
    handles: list[tuple[list[str], list[str], str]] = []
    operands = [state.fresh(var) for var in ("_mpp_a", "_mpp_b")]
    for i, var in enumerate(operands):
        args = call.args[2 + 9 * i : 11 + 9 * i]
        dims = (blocks[2 * i], blocks[2 * i + 1])
        dtype = dtypes[i]
        if spaces[i]:
            handles.append(([], [], _staged_view(args, dtype, var, dims)))
        elif nibble is not None and i == nibble_side:
            stage, tile_name = nibble.stage, nibble.tile
            pipe = state.nibble_pipes.get(tile_name)
            bound_decls = stage.declarations()
            if pipe is None:
                stage_lines = stage.copy(tile_name)
                handles.append((bound_decls, [], stage.handle(tile_name)))
            else:
                # The two tiles alternate by K tile: each run writes one from
                # the registers its copy loaded a K tile ago and then reads it,
                # the other tile's reads being the previous run's.
                cur = f"{state.fresh(f'{tile_name}_')}cur"
                parity = f"(((({pipe.loop_var}) - ({pipe.start})) / ({pipe.step})) & 1)"
                current.append(
                    f"threadgroup uint* {cur} = {tile_name} + {parity} * {stage.slots()}u;"
                )
                stage_lines = stage.pipelined(pipe, cur)
                handles.append((bound_decls, [], stage.handle(cur)))
        else:
            tile = (tile_dims[2 * i], tile_dims[2 * i + 1])
            outer = outers.elts[i]
            assert isinstance(outer, ast.List)
            handles.append(
                _coop_view(
                    args,
                    dtype,
                    var,
                    tile,
                    dims,
                    outer.elts,
                    views=state.device_views,
                    whole=(wholes[2 * i], wholes[2 * i + 1]),
                )
            )
    (a_decls, a_live, a_handle), (b_decls, b_live, b_handle) = handles
    inner = pad + "    "
    body = [
        a_handle,
        b_handle,
        f"_mpp_op_{gid}.run({operands[0]}, {operands[1]}, {src.id});",
    ]
    if (high := state.coop_hi.get(root)) is not None:
        # Before M5 matmul2d rounds an int8 sum through float. Starting
        # with just the low bits bounds every partial sum in this tile by
        # 65535 + 256 * 128**2 < 2**24. Carry into the high bits in uint
        # after each run, including the borrow for a negative product.
        low = f"{src.id}[_e]"
        total = f"(uint({high}[_e]) << 16) + uint({low})"
        body += [
            "#pragma clang loop unroll(full)",
            f"for (ushort _e = 0; _e < {src.id}.get_capacity(); _e++) "
            f"if ({src.id}.is_valid_element(_e)) "
            + state.put_element(low, high, total, "_e"),
        ]
    # An op whose staged tiles are all staged before its loop
    # (``mpp_matmul._hoist_invariant``) reads tiles nothing writes in the
    # loop: the barriers around the loop (:func:`_emit_for`) order them.
    staged = any(spaces) and not _invariant_run(call)
    tiles = {_ast_expr_to_msl(call.args[2 + 9 * i]) for i in range(2) if spaces[i]}
    # A pipelined copy writes the tile the previous run didn't read: the
    # barrier before the run orders both the copy's writes and the previous
    # run's reads of the other tile.
    pipelined = nibble is not None and nibble.tile in state.nibble_pipes
    if nibble is not None:
        # Every thread copies its share of the view into the tile before the
        # run; the barriers around the run order the copy with every SIMD
        # group's reads, this run's and the previous one's.
        parts.extend(f"{pad}{line}" for line in current)
        parts.append(f"{pad}{{")
        parts.extend(f"{pad}    {line}" for line in stage_lines)
        parts.append(f"{pad}}}")
        state.wrote(nibble.tile)
        state.vector_tiles.add(nibble.tile)
        staged = True
        tiles.add(nibble.tile)
    if staged and (state.tg_written is None or state.tg_written & tiles):
        # Every thread's staging writes are visible to every SIMD group's
        # run; a barrier since the last write of the tiles already makes
        # them so.
        state.barrier(parts, pad)
    parts.append(f"{pad}{{")
    parts.extend(inner + line for line in a_decls + b_decls)
    live = a_live + b_live
    fill = state.coop_fresh.get(root)
    if live:
        # An empty view adds nothing to the accumulator, and MPP reads real
        # rows for one at 64-row descriptors.  Every term is a tile offset, a
        # uniform base, bound or outer index, so every thread of the scope
        # takes the same branch.
        parts.append(f"{inner}if ({' && '.join(live)}) {{")
        parts.extend(f"{inner}    {line}" for line in body)
        if fill is not None:
            # A fresh accumulator holds the product of empty views: its fill.
            parts += [
                f"{inner}}} else {{",
                f"{inner}    #pragma clang loop unroll(full)",
                (
                    f"{inner}    for (ushort _e = 0; _e < {src.id}.get_capacity(); "
                    f"_e++) {src.id}[_e] = {fill};"
                ),
            ]
        parts.append(f"{inner}}}")
    else:
        parts.extend(inner + line for line in body)
    parts.append(f"{pad}}}")
    if staged and not (pipelined and not any(spaces)):
        # Every run has read the staged tiles before the next K tile's writes.
        state.barrier(parts, pad)
    if state.coop.get(name) != root:
        parts.append(f"{pad}thread auto& {name} = {src.id};")
        state.coop[name] = root
        state.declare(name)


def _descending(step: ast.expr | None) -> bool:
    """Only a descending ``hl.grid`` takes a negative literal step."""
    return (
        isinstance(step, ast.UnaryOp)
        and isinstance(step.op, ast.USub)
        and isinstance(step.operand, ast.Constant)
        and type(step.operand.value) is int
        and step.operand.value > 0
    ) or (isinstance(step, ast.Constant) and type(step.value) is int and step.value < 0)


def _emit_for(
    stmt: ast.For,
    parts: list[str],
    indent: int,
    state: EmitState,
    subs: dict[str, str] | None = None,
) -> None:
    """Emit MSL for a for-loop.  Supports two iterator shapes:

    - ``range(...)`` / ``tl.range(...)`` → signed C-style for loop
    - ``_helion_mpp_elements(coop, ...)``
      → a loop over a cooperative tensor's elements unrolled over the
      thread's slots (:func:`_unrolled_elements`), with the tensor's names
      substituted by ``(*_it)`` in the body (``as_type<float>(*_it)`` for a
      tensor holding a float's bits), or a fragment group's unrolled
      loop over the elements each lane holds
      (``fragment_mma.fragment_elements``).  A loop that ends in a tile
      store puts its values into a cooperative tensor, then stores that
      after the loop (:func:`_coop_tile_store`)
    - ``_helion_mpp_fragments(acc, steps, facts, tables, k_step, split)`` → a
      fragment group's op over one K tile (``fragment_mma.emit_fragment_run``)

    A range loop whose fragment or register runs SIMD groups split runs
    each from its own tile over every ``split``-th one
    (``operand_elements.split_range``), then adds their accumulators
    (``fragment_mma.emit_split_combine``,
    ``mpp_registers.emit_register_combine``).
    """
    pad = " " * indent
    it = stmt.iter
    if not isinstance(it, ast.Call):
        raise exc.BackendUnsupported("metal", f"for loop iter: {ast.unparse(it)}")

    func = it.func

    # --- An op on register operands over one K tile (mpp_registers) ---
    if isinstance(func, ast.Name) and func.id == REG_RUN:
        emit_register_run(
            stmt,
            parts,
            indent,
            state,
            lambda body, out, ind, st: _emit_stmts(body, out, indent=ind, state=st),
            functools.partial(_coop_view, views=state.device_views),
            _ast_expr_to_msl,
        )
        return

    # --- A hoisted fragment operand (fragment_mma.codegen_fragment_hoist) ---
    if isinstance(func, ast.Name) and func.id == FRAG_HOIST_LOOP:
        emit_fragment_hoist(
            stmt,
            parts,
            indent,
            state,
            lambda body, out, ind, st, extra: _emit_stmts(
                body, out, indent=ind, state=st, subs={**(subs or {}), **extra}
            ),
        )
        return

    # --- A fragment group's op over one K tile (fragment_mma.fragment_run) ---
    if isinstance(func, ast.Name) and func.id == FRAG_RUN:
        emit_fragment_run(
            stmt,
            parts,
            indent,
            state,
            lambda body, out, ind, st, extra: _emit_stmts(
                body, out, indent=ind, state=st, subs={**(subs or {}), **extra}
            ),
            lambda e: _ast_expr_to_msl(e, subs=subs),
        )
        return

    # --- Fragment row values and held element values (fragment_lines) ---
    if isinstance(func, ast.Name) and func.id in (LINES, LINE_RED, HOLD_LOOP):

        def emit_line_body(
            body: list[ast.stmt], out: list[str], ind: int, extra: dict[str, str]
        ) -> None:
            _emit_stmts(
                body, out, indent=ind, state=state, subs={**(subs or {}), **extra}
            )

        emit = {
            LINES: emit_line_loop,
            LINE_RED: emit_line_reduce,
            HOLD_LOOP: emit_hold_loop,
        }[func.id]
        emit(stmt, parts, indent, state, emit_line_body)
        return

    # --- MPP element loop over a cooperative tensor (mpp_matmul.elementize) ---
    if isinstance(func, ast.Name) and func.id == "_helion_mpp_elements":
        assert isinstance(it.args[0], ast.Name)
        coop = it.args[0].id
        root = state.coop[coop]
        # A fragment element is read once, as ``_fv``, and written through
        # ``state.put``.
        element = "_fv" if root in state.fragments else state.coop_element(root)
        element_subs = {
            **(subs or {}),
            **{name: element for name, r in state.coop.items() if r == root},
        }
        rows_loop = mpp_lines.reads_rows(state, root, stmt)
        if root in state.fragments:
            element_subs |= element_reads(state, root, stmt)
        elif rows_loop:
            # Lines and held values (``mpp_lines``), read at the element's
            # row slot and element slot.
            element_subs |= mpp_lines.element_reads(state, root, stmt)
        # Partners' tensors (``mpp_matmul._classify_partner_uses``) hold the
        # same element at each slot as this one: read at the loop's.
        # A fragment loop's partners are among its element reads above.
        partners = mpp_lines.partners_of(stmt)
        if partners and root not in state.fragments:
            element_subs |= {
                name: state.coop_element(r, f"{r}[_ei]")
                for name, r in state.coop.items()
                if r in partners
            }
            # And their held values (``mpp_lines``), at the same slot.
            element_subs |= {
                name: f"{name}[_ei]" for name, r in state.held.items() if r in partners
            }
        if root in state.coop_fold:
            # A fold's update reads its product's element at its own slot: the
            # two tensors hold the same element at each index
            # (``mpp_matmul._plan_fold``), the slot ``_ei`` of an MPP element
            # loop (:func:`_unrolled_elements`) or ``_fi`` of a fragment one
            # (``fragment_elements``).
            gid = state.coop_group[root][0]
            products = {
                r
                for r, (g, _) in state.coop_group.items()
                if g == gid and r not in state.coop_fold
            }
            product_names = {name for name, r in state.coop.items() if r in products}
            slot = state_atom(state).element("") if root in state.fragments else "[_ei]"
            element_subs |= {
                name: f"{state.coop[name]}{slot}" for name in product_names
            }
        fenced = len(it.args) > 1 and ast.literal_eval(it.args[1])
        if fenced:
            # The loop reads a staged vector's tile: after its staging writes.
            state.barrier(parts, pad)

        tile_store = _coop_tile_store(stmt, root, state)
        stmts = stmt.body if tile_store is None else stmt.body[:-1]
        if tile_store is not None or rows_loop:
            run_store = None
        elif root in state.fragments:
            run_store = _fragment_run_store(stmt, root, state)
        else:
            run_store = _run_store(stmt, root, state)

        def body(ind: int, captured: bool = False) -> list[str]:
            """The loop's statements at indent ``ind``; ``captured``, a run
            store's slot, captures the closing store (:class:`_RunStore`)."""
            lines: list[str] = []
            # The update's write puts the value back as its bits.
            saved, state.put_bits = state.put_bits, state.coop_bits.get(root)
            saved_hi, state.put_hi = state.put_hi, state.coop_hi.get(root)
            with state.isolated_scope():
                own = stmts[:-1] if captured else stmts
                _emit_stmts(own, lines, indent=ind, state=state, subs=element_subs)
                if captured:
                    assert run_store is not None
                    lines.extend(run_store.capture(" " * ind, element_subs))
                if tile_store is not None:
                    lines.append(tile_store.put(" " * ind, element_subs))
            state.put_bits = saved
            state.put_hi = saved_hi
            return lines

        if root in state.fragments:
            parts.extend(
                fragment_elements(coop, root, pad, state, body, runs=run_store)
            )
        else:
            if tile_store is not None:
                parts.append(f"{pad}{tile_store.declaration()}")
            if rows_loop:
                parts.extend(mpp_lines.element_loop(coop, root, pad, state, body))
            else:
                parts.extend(
                    _unrolled_elements(coop, root, pad, state, body, runs=run_store)
                )
            if tile_store is not None:
                parts.extend(tile_store.store(pad))
        if fenced:
            # Every element has read the tile before its next writes.
            state.barrier(parts, pad)
        return

    # --- Regular range / tl.range ---
    assert isinstance(stmt.target, ast.Name)
    loop_var = stmt.target.id

    start = "0"
    end = "0"
    step = "1"

    it = stmt.iter
    # range(end) / range(start, end) / range(start, end, step)
    if not isinstance(it, ast.Call) or not _is_range(it):
        raise exc.BackendUnsupported("metal", f"for loop iter: {ast.unparse(it)}")
    args = it.args
    if len(args) == 1:
        end = _ast_expr_to_msl(args[0], subs=subs)
    elif len(args) == 2:
        start = _ast_expr_to_msl(args[0], subs=subs)
        end = _ast_expr_to_msl(args[1], subs=subs)
    elif len(args) >= 3:
        start = _ast_expr_to_msl(args[0], subs=subs)
        end = _ast_expr_to_msl(args[1], subs=subs)
        step = _ast_expr_to_msl(args[2], subs=subs)

    runs = split_runs(stmt.body, loop_var)
    register_runs = register_split_runs(stmt.body, loop_var)
    saved_steps = state.register_steps
    state.register_steps = sum(
        int(ast.literal_eval(k.value))
        for s in stmt.body
        for node in ast.walk(s)
        if isinstance(node, ast.For)
        and _is_call_to(node.iter, REG_RUN)
        and isinstance(node.iter, ast.Call)
        for k in node.iter.keywords
        if k.arg == "steps"
    )
    counter, saturate = counter_type(
        args,
        state.block_sizes,
        state.split if runs or register_runs else 1,
        state.baked_ints,
        it.keywords,
        state.small_stops,
    )
    if counter == "long" and state.quotients:
        # index_quotients requires a unique definition of the offset. Keep
        # its original long division in both the body and the prefetch.
        state.quotients = {
            name: q for name, q in state.quotients.items() if q[0] != loop_var
        }
    if runs or register_runs:
        start, step = split_range(start, step, state.split, wide=counter == "long")
        state.split_loops.append(loop_var)
    descending = _descending(args[2] if len(args) >= 3 else None)
    cond = f"{loop_var} {'>' if descending else '<'} {end}"
    next_offset = f"{loop_var} + {step}"
    increment = f"{loop_var} += {step}"
    if saturate:
        if counter == "int":
            next_offset = f"metal::addsat({loop_var}, int({step}))"
        else:
            # The unsigned distance is exact even across zero. Avoid
            # evaluating an overflowing final signed addition.
            distance = f"ulong({end}) - ulong({loop_var})"
            stride = f"ulong({step})"
            if descending:
                distance = f"ulong({loop_var}) - ulong({end})"
                stride = f"(0ul - ulong({step}))"
            next_offset = (
                f"({distance} <= {stride} ? long({end}) : {loop_var} + ({step}))"
            )
        increment = f"{loop_var} = {next_offset}"
    before, top = prefetch_loads(
        stmt.body,
        loop_var,
        end,
        counter,
        next_offset if saturate else None,
        pad,
        state,
        lambda body, out, ind, st, extra: _emit_stmts(
            body, out, indent=ind, state=st, subs={**(subs or {}), **extra}
        ),
        lambda e: _ast_expr_to_msl(e, subs=subs),
    )
    piped = set(state.tile_regs)
    tile_before, tile_top = pipeline_tile_copies(
        stmt.body,
        loop_var,
        start,
        end,
        counter,
        next_offset,
        pad,
        state,
        lambda e: _ast_expr_to_msl(e, subs=subs),
    )
    piped_nibbles = set(state.nibble_pipes)
    parts += before + tile_before
    parts += _pipeline_nibble_stages(
        stmt.body, loop_var, start, end, step, counter, next_offset, pad, state
    )
    # The tiles of the loop's ops that are staged before it are written
    # before the first barrier, and read until the one after it.
    invariant = any(
        isinstance(node, ast.Call)
        and _is_call_to(node, "_helion_mpp_run")
        and _invariant_run(node)
        for node in ast.walk(stmt)
    )
    if invariant:
        state.barrier(parts, pad)
    header = f"for ({counter} {loop_var} = {start}; {cond}; {increment}) {{"
    # A loop the tile stash reads its array across (``tile_stash``), and every
    # lane loop inside one (``range``; a device loop's ``tl.range`` keeps its
    # trips): unrolled whole, the array's indices are constants and it stays
    # in registers (a plain ``#pragma unroll`` leaves it in memory).
    whole = any(k.arg == UNROLL for k in it.keywords) or (
        state.unroll_whole and isinstance(it.func, ast.Name) and it.func.id == "range"
    )
    if whole:
        header = f"#pragma clang loop unroll(full)\n{pad}{header}"
    # The stepped form's reads whose alignment at the first K tile holds at
    # every one (NibblePipe.aligned) version the loop: one uniform test
    # before it picks a copy whose reads take no per-tile test or fallback,
    # or the loop as it is.  The fallbacks' code in the loop, never run,
    # still cost the M5 Max 2-4% of the W4A8 GEMMs at 128 and 512 rows.
    tests = sorted(
        {
            test
            for buf in set(state.nibble_pipes) - piped_nibbles
            for test in state.nibble_pipes[buf].aligned.values()
        }
    )
    lines: list[str] = []
    # The writes of the body's last iteration reach its start.
    state.tg_written = None
    saved_versioning, state.versioning = state.versioning, bool(tests)
    saved_whole, state.unroll_whole = state.unroll_whole, whole
    with state.block_scope():
        state.declare(loop_var)
        _emit_stmts(stmt.body, lines, indent=indent + 4, state=state, subs=subs)
    state.versioning = saved_versioning
    state.unroll_whole = saved_whole
    if tests and any(line.strip() == _PLAIN for line in lines):
        # Hinting the aligned copy hot keeps register allocation focused on it
        # without dropping the unaligned fallback (1-2% on M5 Max at 508 rows).
        parts.append(f"{pad}if (__builtin_expect({' && '.join(tests)}, 1)) {{")
        for aligned in (True, False):
            parts.append(f"{pad}    {header}")
            parts += [f"    {line}" for line in top + tile_top]
            parts += [f"    {line}" for line in _versions(lines, aligned)]
            parts.append(f"{pad}    }}")
            parts.append(f"{pad}}} else {{" if aligned else f"{pad}}}")
    else:
        parts.append(f"{pad}{header}")
        parts += top + tile_top
        parts += _versions(lines, False)
        parts.append(f"{pad}}}")
    state.tg_written = None
    if invariant:
        state.barrier(parts, pad)
    state.register_steps = saved_steps
    for buf in set(state.tile_regs) - piped:
        del state.tile_regs[buf]
    looped = set(state.nibble_pipes) - piped_nibbles
    for buf in looped:
        del state.nibble_pipes[buf]
    if looped:
        # The tiles' parity restarts at the loop's next entry (an enclosing
        # loop's next iteration), whose first copy could write the tile the
        # last run still reads without the barrier the loop's own iterations
        # take before each run.
        state.barrier(parts, pad)
    if runs or register_runs:
        state.split_loops.pop()
    if runs:
        emit_split_combine(runs, parts, pad, state)
    if register_runs:
        emit_register_combine(register_runs, parts, pad, state)


@dataclasses.dataclass
class _TileStore:
    """A store of an MPP group's tile (``mpp_matmul.tile_store_keyword``)
    written as a cooperative tensor of the stored tensor's type: the element
    loop puts each value at its slot (:meth:`put`), then one
    ``cooperative_tensor::store`` writes the tensor to a view of the tile
    (:meth:`store`)."""

    name: str
    gid: int
    op: DestinationOp
    dtype: str
    #: The view's ``tensor, (origin, extent, size, stride) per dim``.
    args: list[ast.expr]
    outer: list[ast.expr]
    blocks: tuple[int, int]
    value: ast.expr

    def declaration(self) -> str:
        return (
            f"auto {self.name} = _mpp_op_{self.gid}.get_destination_cooperative_"
            f"tensor<{self.op.left}, {self.op.right}, {self.dtype}>();"
        )

    def put(self, pad: str, subs: dict[str, str]) -> str:
        value = _ast_expr_to_msl(self.value, subs=subs)
        return f"{pad}{self.name}[_ei] = static_cast<{self.dtype}>({value});"

    def store(self, pad: str) -> list[str]:
        """The view and the store, in a block of their own; a store whose
        outer index lies outside its dim stores nothing (the element-wise
        form doesn't check such an index, which no valid program has).  The
        view's tile dims run from their loops' offsets to the tensor's end
        (``tile_store_keyword``), so they are live."""
        view = f"{self.name}_view"
        decls, live, handle = _coop_view(
            self.args,
            self.dtype,
            view,
            (True, True),
            self.blocks,
            self.outer,
            views=set(),
        )
        inner = pad + "    "
        body = [handle, f"{self.name}.store({view});"]
        lines = [f"{pad}{{", *(inner + d for d in decls)]
        if live:
            lines.append(f"{inner}if ({' && '.join(live)}) {{")
            lines.extend(f"{inner}    {line}" for line in body)
            lines.append(f"{inner}}}")
        else:
            lines.extend(inner + line for line in body)
        lines.append(f"{pad}}}")
        return lines


def _coop_tile_store(stmt: ast.For, root: str, state: EmitState) -> _TileStore | None:
    """The cooperative form of the store that ends element loop ``stmt``
    over ``root``, if it has one: a tile store
    (``mpp_matmul.tile_store_keyword``) of an op at the threadgroup's scope
    on device or threadgroup tensors whose destination of the stored type
    keeps its accumulator's slots (``coop_layout.same_destination_layout``),
    with no SIMD groups splitting a K loop.  A store into a staging tile,
    and a fragment group's or a register op's, keeps its element-wise
    form."""
    last = stmt.body[-1] if stmt.body else None
    call = tl_store(last.value) if isinstance(last, ast.Expr) else None
    if call is None:
        return None
    tile = next((k.value for k in call.keywords if k.arg == "tile"), None)
    op = state.coop_ops.get(root)
    if tile is None or op is None or state.split > 1 or state.threads is None:
        return None
    assert isinstance(tile, ast.Tuple)
    *dims, outer, dtype, block_m, block_n = tile.elts
    dtype_name = ast.literal_eval(dtype)
    # A full-width int may round even on assignment to a cooperative
    # tensor on older systems. Write it directly from the rejoined slots.
    if root in state.coop_hi and dtype_name == "int":
        return None
    if not same_destination_layout(
        op, dtype_name, state.threads // SIMD_WIDTH, state.on_gpu
    ):
        return None
    base = call.args[0]
    while isinstance(base, ast.BinOp):
        base = base.left
    assert isinstance(base, ast.Name) and isinstance(outer, ast.List)
    name = f"_mpp_store{state.tile_stores}"
    state.tile_stores += 1
    return _TileStore(
        name,
        state.coop_group[root][0],
        op,
        dtype_name,
        [ast.Name(base.id, ast.Load()), *dims],
        list(outer.elts),
        (ast.literal_eval(block_m), ast.literal_eval(block_n)),
        call.args[1],
    )


#: The elements an element loop's store writes as one vector
#: (:func:`_run_store`): ``vec<T, 4>``, the widest vector of each MSL scalar.
_STORE_RUN = 4


@dataclasses.dataclass
class _RunStore:
    """An element loop's closing ``tl.store``, written a run of
    :data:`_STORE_RUN` consecutive slots at a time: each slot's value, its
    offset in the stored tensor and whether it stores are captured
    (:meth:`capture`), then one vector store writes the run when its slots
    all store, to consecutive, aligned elements, and each slot stores alone
    otherwise (:meth:`store`).  MPP's destination layouts give each thread
    runs of four adjacent columns at consecutive slots (M5 Max, every op
    probed), where one 8-byte store replaces four 2-byte ones: up to 9% of an
    int8 x int4b GEMM with a half epilogue at 512 x 39936 x 6656."""

    base: str
    #: The stored tensor's MSL element type.
    dtype: str
    offset: ast.expr
    value: ast.expr
    mask: ast.expr | None
    split: int

    def capture(self, pad: str, subs: dict[str, str]) -> list[str]:
        mask = (
            "true"
            if self.mask is None
            else f"({_ast_expr_to_msl(self.mask, subs=subs)})"
        )
        if self.split > 1:
            mask = f"{SIMDGROUP} == 0 && {mask}"
        return [
            f"{pad}_rs_o[_er] = (long)({_ast_expr_to_msl(self.offset, subs=subs)});",
            f"{pad}_rs_v[_er] = {_ast_expr_to_msl(self.value, subs=subs)};",
            f"{pad}_rs_k[_er] = {mask};",
        ]

    def declarations(self, pad: str) -> list[str]:
        return [
            f"{pad}using _rs_t = {self.dtype};",
            f"{pad}long _rs_o[{_STORE_RUN}];",
            f"{pad}_rs_t _rs_v[{_STORE_RUN}];",
            f"{pad}bool _rs_k[{_STORE_RUN}] = {{{', '.join(['false'] * _STORE_RUN)}}};",
        ]

    def store(self, pad: str) -> list[str]:
        run = range(_STORE_RUN)
        whole = " && ".join(
            [f"_rs_k[{r}]" for r in run]
            + [f"_rs_o[{r}] == _rs_o[0] + {r}" for r in run[1:]]
            + [f"((ulong)({self.base} + _rs_o[0]) & (sizeof(_rs_v) - 1)) == 0"]
        )
        vec = f"vec<_rs_t, {_STORE_RUN}>"
        values = ", ".join(f"_rs_v[{r}]" for r in run)
        return [
            f"{pad}if ({whole}) {{",
            f"{pad}    *(device {vec}*)({self.base} + _rs_o[0]) = {vec}({values});",
            f"{pad}}} else {{",
            f"{pad}    #pragma clang loop unroll(full)",
            (
                f"{pad}    for (ushort _er = 0; _er < {_STORE_RUN}; _er++) "
                f"if (_rs_k[_er]) {self.base}[_rs_o[_er]] = _rs_v[_er];"
            ),
            f"{pad}}}",
        ]


def _fragment_run_store(stmt: ast.For, root: str, state: EmitState) -> _RunStore | None:
    """The store that ends a fragment group's element loop as runs of four
    elements (:class:`_RunStore`, ``fragment_mma.fragment_elements``): on the
    16x16 atom, whose lane holds four adjacent columns of one row at elements
    ``4 q`` to ``4 q + 3`` of an untransposed grid; else None.  Writing them
    as one vector made the 6-bit 6656 x 19968 GEMM at 508 rows (M5 Max) 0.9%
    faster."""
    rows, cols, flipped = state.fragments[root]
    if not state.nax or flipped or (2 * rows * cols) % _STORE_RUN:
        return None
    return _run_store(stmt, root, state, fragment=True)


def _run_store(
    stmt: ast.For, root: str, state: EmitState, fragment: bool = False
) -> _RunStore | None:
    """The store that ends element loop ``stmt`` over ``root`` as runs of
    slots (:class:`_RunStore`): a ``tl.store`` to ``base + offset``, ``base``
    a tensor argument's ``device`` buffer, in a loop whose unrolled slots
    (:func:`_unrolled_elements`) split into whole runs; else None, for one
    store per slot.  A phase's ``coherent(device)`` alias of a buffer
    (``msl_phases.coherent_param_prologue``) keeps its own stores, whose
    coherence a vector store through a ``device`` pointer would drop."""
    last = stmt.body[-1] if stmt.body else None
    call = tl_store(last.value) if isinstance(last, ast.Expr) else None
    if call is None or state.threads is None:
        return None
    ptr = call.args[0]
    if not (
        isinstance(ptr, ast.BinOp)
        and isinstance(ptr.op, ast.Add)
        and isinstance(ptr.left, ast.Name)
        and ptr.left.id in state.tensor_types
    ):
        return None
    if not fragment and state.coop_group[root][0] in state.stepped_gids:
        return None
    if not fragment and _element_slots(root, state) % _STORE_RUN:
        return None
    mask = call.args[2] if len(call.args) >= 3 else None
    if isinstance(mask, ast.Constant) and mask.value is None:
        mask = None
    base = ptr.left.id
    return _RunStore(
        base, state.tensor_types[base], ptr.right, call.args[1], mask, state.split
    )


def _element_head(
    coop: str, root: str, pad: str, state: EmitState, skip: str, clip: bool = False
) -> list[str]:
    """The head of an element loop's body: skip the element when ``skip``
    holds or it lies past a rounded block (past the block whatever the
    descriptor with ``clip``), else bind its row and column to ``_e_m`` and
    ``_e_n``.  A cooperative tensor's multidimensional index is (column,
    row)."""
    m0 = n0 = ""
    if root in state.coop_grid:
        # A grid run's accumulator covers its SIMD group's sub-tile.
        m0, n0 = (f" + {origin}" for origin in state.coop_grid[root])
    lines = [
        f"{pad}    if ({skip}) continue;",
        f"{pad}    auto _md = {coop}.get_multidimensional_index(_it);",
        f"{pad}    int _e_n = (int)_md[0]{n0};",
        f"{pad}    int _e_m = (int)_md[1]{m0};",
    ]
    if clip or root in state.coop_rounded:
        block_m, block_n = state.coop_tile[root]
        lines.append(f"{pad}    if (_e_m >= {block_m} || _e_n >= {block_n}) continue;")
    return lines


#: The fewest elements per thread an unrolled element loop covers: an op on a
#: small tile gives each thread more element slots than its share of the tile
#: (4 for 16x16 on eight SIMD groups, measured on an M4).
_MIN_UNROLLED_ELEMENTS = 8


def _element_slots(root: str, state: EmitState) -> int:
    """The slots an element loop over ``root`` unrolls
    (:func:`_unrolled_elements`' ``_mpp_slots``) at the launch's threads."""
    assert state.threads is not None
    tm, tn = state.coop_dims[root]
    threads = state.threads
    if root in state.register_atoms:
        threads = SIMD_WIDTH
    return max(-(-tm * tn // threads), _MIN_UNROLLED_ELEMENTS)


def _unrolled_elements(
    coop: str,
    root: str,
    pad: str,
    state: EmitState,
    body: Callable[..., list[str]],
    clip: bool = False,
    runs: _RunStore | None = None,
) -> list[str]:
    """A loop over the elements of a cooperative tensor (every element loop
    but a fragment group's), unrolled over a compile-time bound on the
    thread's element slots: the op's tile over the threadgroup's threads, at
    least ``_MIN_UNROLLED_ELEMENTS``.  Unrolled, every slot index is a
    constant, so each element stays in its register and the compiler hoists
    the slot's validity and position out of any enclosing loop.  A loop over
    the tensor's iterator does neither: it keeps the whole tensor out of
    registers for the whole kernel, which costs as much again as the op on a
    64x64x32 int8 tile (measured on an M4), and up to 7% of a 1024 x 12288 x
    1024 fp16 GEMM whose store loop ran over it (M5 Max).  A remainder loop
    covers the slots past the bound, if a layout has more, so the bound only
    affects speed.  Each slot is the index ``_ei``, at which partners
    (``mpp_matmul._classify_partner_uses``) and a fold's product
    (``mpp_matmul._plan_fold``) are read.  ``clip`` skips the elements past
    the block (:func:`_element_head`), as a copy to or from a block-sized
    threadgroup tile does.  With ``runs``, the store that ends ``body``
    (``body(indent, True)`` captures it) writes the unrolled slots a run at a
    time (:class:`_RunStore`)."""
    tm, tn = state.coop_dims[root]
    threads = "(_TG_SIZE_X * _TG_SIZE_Y * _TG_SIZE_Z)"
    if root in state.register_atoms:
        # One SIMD group's op (``mpp_registers``).
        threads = str(SIMD_WIDTH)
    share = f"(({tm * tn}u + {threads} - 1) / {threads})"
    least = f"{_MIN_UNROLLED_ELEMENTS}u"
    slots = f"{share} > {least} ? {share} : {least}"
    if runs is not None:
        # The count the runs were planned on (:func:`_run_store`), so they
        # cover the unrolled slots whole.
        slots = str(_element_slots(root, state))
    lines = [f"{pad}{{", f"{pad}constexpr ushort _mpp_slots = {slots};"]
    idle_sg = state.coop_idle_sg.get(root)
    if idle_sg is not None:
        lines[0] = f"{pad}if ({idle_sg}) {{"
    if runs is not None:
        # The unrolled slots a run at a time: each slot's statements in a
        # block of their own, which its skip leaves, then the run's store;
        # the remainder loop stores per slot.
        inner = pad + "        "
        # Fully unrolled, the run's arrays stay in registers: under a plain
        # ``#pragma unroll`` they, and with them the accumulator, went to
        # memory (13% of the int8 x int4b GEMM above).
        lines += [
            f"{pad}#pragma clang loop unroll(full)",
            f"{pad}for (ushort _ej = 0; _ej < _mpp_slots; _ej += {_STORE_RUN}) {{",
            *runs.declarations(pad + "    "),
            f"{pad}    #pragma clang loop unroll(full)",
            f"{pad}    for (ushort _er = 0; _er < {_STORE_RUN}; _er++) {{",
            f"{pad}        const ushort _ei = _ej + _er;",
            f"{pad}        do {{",
            f"{inner}auto _it = {coop}.begin() + _ei;",
            *_element_head(
                coop,
                root,
                inner[:-4],
                state,
                f"_ei >= {coop}.get_capacity() || !{coop}.is_valid_element(_it)",
                clip,
            ),
            *body(len(inner), True),
            f"{pad}        }} while (false);",
            f"{pad}    }}",
            *runs.store(pad + "    "),
            f"{pad}}}",
        ]
        loops = (
            (
                [
                    f"{pad}for (ushort _ei = _mpp_slots; _ei < {coop}.get_capacity(); _ei++) {{"
                ],
                f"!{coop}.is_valid_element(_it)",
            ),
        )
    else:
        loops = (
            (
                [
                    f"{pad}#pragma unroll",
                    f"{pad}for (ushort _ei = 0; _ei < _mpp_slots; _ei++) {{",
                ],
                f"_ei >= {coop}.get_capacity() || !{coop}.is_valid_element(_it)",
            ),
            (
                [
                    f"{pad}for (ushort _ei = _mpp_slots; _ei < {coop}.get_capacity(); _ei++) {{"
                ],
                f"!{coop}.is_valid_element(_it)",
            ),
        )
    for head, skip in loops:
        lines.extend(head)
        lines.append(f"{pad}    auto _it = {coop}.begin() + _ei;")
        lines.extend(_element_head(coop, root, pad, state, skip, clip))
        lines.extend(body(len(pad) + 4))
        lines.append(f"{pad}}}")
    lines.append(f"{pad}}}")
    return lines


def _ptr_access_expr(ptr_node: ast.AST, subs: dict[str, str] | None = None) -> str:
    """Convert a pointer expression to an MSL memory access.

    Recognizes ``buf + offset`` and emits ``buf[offset]``
    instead of ``*(buf + offset)``.
    """
    if isinstance(ptr_node, ast.BinOp) and isinstance(ptr_node.op, ast.Add):
        base = ptr_node.left
        if isinstance(base, ast.Name):
            offset = _ast_expr_to_msl(ptr_node.right, subs=subs)
            return f"{base.id}[{offset}]"
    return f"*({_ast_expr_to_msl(ptr_node, subs=subs)})"


def _is_call_to(node: ast.AST, name: str) -> bool:
    """Return True if *node* is a ``name(...)`` call."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == name
    )


# ---------------------------------------------------------------------------
# AST-to-MSL expression converter (module-level pure functions)
# ---------------------------------------------------------------------------


def _ast_expr_to_msl(
    node: ast.AST,
    *,
    subs: dict[str, str] | None = None,
) -> str:
    """Recursively convert an AST expression node to MSL C++ string.

    *subs*: optional substitution dict mapping variable names to replacement
    strings.  Used by the epilogue loop to replace MMA result variables with
    ``(*_it)``.  Propagated through all recursive calls.
    """
    if isinstance(node, ast.Name):
        if subs and node.id in subs:
            return subs[node.id]
        return node.id

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return "true" if node.value else "false"
        if isinstance(node.value, float):
            return repr(node.value)
        if isinstance(node.value, int):
            return str(node.value)
        if node.value is None:
            return "None"  # used as sentinel (e.g. mask=None)
        raise exc.BackendUnsupported(
            "metal", f"constant type: {type(node.value).__name__}"
        )

    if isinstance(node, ast.UnaryOp):
        operand = _ast_expr_to_msl(node.operand, subs=subs)
        if isinstance(node.op, ast.USub):
            return f"(-{operand})"
        if isinstance(node.op, ast.Not):
            return f"(!{operand})"
        if isinstance(node.op, ast.Invert):
            return f"(~{operand})"
        if isinstance(node.op, ast.UAdd):
            return f"(+{operand})"
        raise exc.BackendUnsupported("metal", f"unary op: {type(node.op).__name__}")

    if isinstance(node, ast.BinOp):
        left = _ast_expr_to_msl(node.left, subs=subs)
        right = _ast_expr_to_msl(node.right, subs=subs)
        op = node.op
        if isinstance(op, ast.Mult):
            if isinstance(node.right, ast.Constant) and node.right.value == 1:
                return left
            if isinstance(node.left, ast.Constant) and node.left.value == 1:
                return right
        if isinstance(op, ast.FloorDiv):
            # FloorDiv comes from Helion's index arithmetic (sympy FloorDiv),
            # not from MetalOverrides (which emits c10.metal.floor_divide as
            # a function call that the generic handler processes).
            return f"c10::metal::floor_divide({left}, {right})"
        if isinstance(op, ast.Add):
            op_str = "+"
        elif isinstance(op, ast.Sub):
            op_str = "-"
        elif isinstance(op, ast.Mult):
            op_str = "*"
        elif isinstance(op, ast.Div):
            op_str = "/"
        elif isinstance(op, ast.Mod):
            op_str = "%"
        elif isinstance(op, ast.BitAnd):
            op_str = "&"
        elif isinstance(op, ast.BitOr):
            op_str = "|"
        elif isinstance(op, ast.BitXor):
            op_str = "^"
        elif isinstance(op, ast.LShift):
            op_str = "<<"
        elif isinstance(op, ast.RShift):
            op_str = ">>"
        else:
            raise exc.BackendUnsupported("metal", f"binary op: {type(op).__name__}")
        return f"({left} {op_str} {right})"

    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            op_str = " && "
        elif isinstance(node.op, ast.Or):
            op_str = " || "
        else:
            raise exc.BackendUnsupported("metal", f"bool op: {type(node.op).__name__}")
        parts = [_ast_expr_to_msl(v, subs=subs) for v in node.values]
        return f"({op_str.join(parts)})"

    if isinstance(node, ast.Compare):
        left = _ast_expr_to_msl(node.left, subs=subs)
        parts = [left]
        for op, comp in zip(node.ops, node.comparators, strict=True):
            if isinstance(op, ast.Eq):
                parts.append("==")
            elif isinstance(op, ast.NotEq):
                parts.append("!=")
            elif isinstance(op, ast.Lt):
                parts.append("<")
            elif isinstance(op, ast.LtE):
                parts.append("<=")
            elif isinstance(op, ast.Gt):
                parts.append(">")
            elif isinstance(op, ast.GtE):
                parts.append(">=")
            else:
                raise exc.BackendUnsupported(
                    "metal", f"comparison op: {type(op).__name__}"
                )
            parts.append(_ast_expr_to_msl(comp, subs=subs))
        return f"({' '.join(parts)})"

    if isinstance(node, ast.IfExp):
        test = _ast_expr_to_msl(node.test, subs=subs)
        body = _ast_expr_to_msl(node.body, subs=subs)
        orelse = _ast_expr_to_msl(node.orelse, subs=subs)
        return f"({test} ? {body} : {orelse})"

    if isinstance(node, ast.Call):
        return _ast_call_to_msl(node, subs=subs)

    if isinstance(node, ast.Subscript):
        return _ast_subscript_to_msl(node, subs=subs)

    if isinstance(node, ast.Attribute):
        # C++ namespace access: metal.precise.sin → metal::precise::sin, and
        # _msl_global.metal.precise.atan2 → ::metal::precise::atan2 (see
        # msl_expr).
        if isinstance(node.value, ast.Name) and node.value.id == GLOBAL_SCOPE:
            return f"::{node.attr}"
        value = _ast_expr_to_msl(node.value, subs=subs)
        sep = "::" if _is_cpp_namespace_root(node) else "."
        return f"{value}{sep}{node.attr}"

    raise exc.BackendUnsupported("metal", f"AST expression type: {type(node).__name__}")


def _ast_call_to_msl(node: ast.AST, subs: dict[str, str] | None = None) -> str:
    """Convert an AST Call node to MSL with optional variable substitutions.

    Handles tl.load specifically; everything else falls through to a
    generic ``func(args, ...)`` emit (the path used by MetalOverrides
    expressions like ``c10.metal.max`` and ``metal.precise.sin``).
    """
    assert isinstance(node, ast.Call)
    func = node.func

    if isinstance(func, ast.Name) and func.id == "_metal_lane_get":
        array, lane = (_ast_expr_to_msl(a, subs=subs) for a in node.args)
        return f"{array}[{lane}]"

    # Inductor's constant_repr spells non-finite floats as float("inf") /
    # float("-inf") / float("nan"); MSL has literals for those.  Reduction
    # identities for max/min are the main source.
    if (
        isinstance(func, ast.Name)
        and func.id == "float"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    ):
        text = node.args[0].value.strip().lower()
        literal = _NON_FINITE_FLOATS.get(text)
        if literal is None:
            raise exc.BackendUnsupported("metal", f"float constant: {text!r}")
        return literal

    # tl.load(ptr + offset, mask, other=0) → (mask ? *(ptr+offset) : (other))
    if (load := tl_load(node)) is not None:
        access = _ptr_access_expr(load.args[0], subs=subs)
        masked = load_mask_other(load)
        if masked is None:
            return access
        mask, other = masked
        if other is None:
            raise exc.BackendUnsupported(
                "metal", "tl.load with mask requires 'other' argument"
            )
        mask_msl = _ast_expr_to_msl(mask, subs=subs)
        return f"({mask_msl} ? {access} : ({_ast_expr_to_msl(other, subs=subs)}))"

    # A C++ cast or MSL template function: static_cast(T, x) → static_cast<T>(x)
    if _template_name(func) in TEMPLATE_CALLS:
        callee = _ast_expr_to_msl(func, subs=subs)
        template_arg, *args = node.args
        args_msl = [_ast_expr_to_msl(a, subs=subs) for a in args]
        return f"{callee}<{_template_arg_to_msl(template_arg, subs)}>({', '.join(args_msl)})"

    # Generic function call (main path for MetalOverrides expressions)
    func_msl = _ast_expr_to_msl(func, subs=subs)
    args_msl = [_ast_expr_to_msl(a, subs=subs) for a in node.args]
    return f"{func_msl}({', '.join(args_msl)})"


def _template_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


#: A cooperative tensor's element at an element loop's slot (``t[_ei]``), or at
#: a fragment element loop's: a held value's or a 16x16-atom accumulator's
#: (``t[_fi]``), an 8x8-atom accumulator's
#: (``t[_fi >> 1].thread_elements()[_fi & 1]``, ``FragmentAtom.element``).
_ELEMENT_AT_SLOT = re.compile(
    r"\w+\[_ei\]|\w+\[_fi\]|\w+\[_fi >> 1\]\.thread_elements\(\)\[_fi & 1\]"
)


def _template_arg_to_msl(node: ast.AST, subs: dict[str, str] | None) -> str:
    """A template argument: ``float``, ``metal::half``, ``decltype(a + b)``."""
    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id == GLOBAL_SCOPE:
            return f"::{node.attr}"
        return f"{_template_arg_to_msl(node.value, subs)}::{node.attr}"
    if _is_call_to(node, "decltype"):
        assert isinstance(node, ast.Call)
        (operand,) = node.args
        inner = _ast_expr_to_msl(operand, subs=subs)
        # An element, (*_it) or a partner's or a product's t[_ei], is a
        # reference; its value type is decltype(+(*_it)).
        if inner == "(*_it)" or _ELEMENT_AT_SLOT.fullmatch(inner):
            return f"decltype(+{inner})"
        return f"decltype({inner})"
    return _ast_expr_to_msl(node, subs=subs)


#: ``m ? v : other`` as a call, so ``v`` (a load at a safe index) is
#: evaluated unconditionally; the result has the conditional's own type.
MASKED_LOAD_PREAMBLE = f"""template <typename T, typename O>
inline auto {MASKED_LOAD}(T v, bool m, O other) {{
    return m ? v : other;
}}"""

#: Beside :data:`MASKED_LOAD_PREAMBLE` in a kernel with bfloat tensors: a
#: bfloat element with an integer or bfloat ``other`` (a bfloat result)
#: selects its bits, read from the buffer, still unconditionally.  The
#: template's select of a bfloat value passed to it goes through float,
#: where Metal flushes bfloat subnormals: a bfloat row a kernel copies in
#: lane copies beside a reduction stored 0 for each of its subnormal
#: elements.  (A load that stays under its condition, ``mask ? x[i] : 0``,
#: keeps them.)
BF16_MASKED_LOAD_PREAMBLE = "\n".join(
    f"""template <typename O, typename = metal::enable_if_t<
    metal::is_integral_v<O> || metal::is_same_v<O, bfloat>>>
inline bfloat {MASKED_LOAD}(const {space} bfloat& v, bool m, O other) {{
    ushort bits = as_type<ushort>(v);
    return as_type<bfloat>(m ? bits : as_type<ushort>(static_cast<bfloat>(other)));
}}"""
    for space in ("device", "constant")
)


def read_only_buffers(
    stmts: list[ast.stmt], candidates: frozenset[str]
) -> frozenset[str]:
    """The buffers in *candidates* that *stmts* only load: every mention of
    one is the pointer of a ``tl.load``, or the buffer of a run's vector load
    or of its alignment check (``lane_vectors``)."""
    loaded = Counter(
        ptr.left.id
        for stmt in stmts
        for node in ast.walk(stmt)
        if (load := tl_load(node)) is not None
        for ptr in (
            load.args[0],
            *(k.value for k in load.keywords if k.arg == INSIDE_LOAD),
        )
        if isinstance(ptr, ast.BinOp) and isinstance(ptr.left, ast.Name)
    )
    # A run's vector load reads its buffer, and an alignment check names it
    # without an access.
    loaded.update(
        arg.id
        for stmt in stmts
        for node in ast.walk(stmt)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        for arg in (
            [run_buffer(a) for a in node.args[1:2]]
            if node.func.id in VECTOR_LOADS
            else node.args[:1]
            if node.func.id in (VECTOR_ALIGNED, *RUN_LOADS)
            else []
        )
        if isinstance(arg, ast.Name)
    )
    named = Counter(
        node.id
        for stmt in stmts
        for node in ast.walk(stmt)
        if isinstance(node, ast.Name)
    )
    return frozenset(name for name in candidates if loaded[name] == named[name])


def standalone_loads(stmts: list[ast.stmt]) -> set[int]:
    """The ids of the ``tl.load`` calls in *stmts* that stand alone, hoisted
    ahead of a loop: each the only load of its run of simple statements (the
    statements between two compound ones in a block; a vector load of
    ``lane_vectors`` counts as a load), in no loop but lane loops, whose
    value, through the run's statements after it, a loop later in its block
    reads (in either copy of an alignment version, which holds the loop as
    it was).  A load in a device loop's body issues with its other iterations'
    loads, and a run of several loads issues them together, so those stay
    unconditional; so does a load read only beside it or by a branch, where
    the MSL compiler sinks it into the masked region itself
    (:func:`select_masked_loads`)."""
    alone: set[int] = set()

    def names(tree: ast.AST, ctx: type[ast.expr_context]) -> set[str]:
        return {
            n.id
            for n in ast.walk(tree)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ctx)
        }

    def loops(stmt: ast.stmt) -> list[ast.stmt]:
        """*stmt* if it is a loop; the loops of an alignment version's two
        copies of a statement (``lane_vectors.is_alignment_version``)."""
        if isinstance(stmt, (ast.For, ast.While)):
            return [stmt]
        if is_alignment_version(stmt):
            assert isinstance(stmt, ast.If)
            return [loop for s in (*stmt.body, *stmt.orelse) for loop in loops(s)]
        return []

    def walk(block: list[ast.stmt], in_loop: bool) -> None:
        start = 0
        while start <= len(block):
            end = start
            while end < len(block) and not isinstance(
                block[end], (ast.For, ast.While, ast.If)
            ):
                end += 1
            run = block[start:end]
            loads = [
                (k, load)
                for k, stmt in enumerate(run)
                for node in ast.walk(stmt)
                if (load := tl_load(node)) is not None
            ]
            vectors = any(
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in (*VECTOR_LOADS, *RUN_LOADS)
                for stmt in run
                for node in ast.walk(stmt)
            )
            if len(loads) == 1 and not vectors and not in_loop:
                k, load = loads[0]
                value = names(run[k], ast.Store)
                for stmt in run[k + 1 :]:
                    if names(stmt, ast.Load) & value:
                        value |= names(stmt, ast.Store)
                if any(
                    names(loop, ast.Load) & value
                    for later in block[end:]
                    for loop in loops(later)
                ):
                    alone.add(id(load))
            if end < len(block):
                stmt = block[end]
                assert isinstance(stmt, (ast.For, ast.While, ast.If))
                inner = in_loop or (
                    isinstance(stmt, (ast.For, ast.While)) and not is_lane_loop(stmt)
                )
                walk(stmt.body, inner)
                walk(stmt.orelse, inner)
            start = end + 1

    walk(stmts, False)
    return alone


def select_masked_loads(
    stmts: list[ast.stmt],
    candidates: frozenset[str],
    blocked: set[str],
    uniform: frozenset[str],
    inside_slices: Mapping[str, frozenset[str]],
    lane_copies: frozenset[str],
    narrow_loads: frozenset[str] = frozenset(),
) -> tuple[list[ast.stmt], set[str]]:
    """Rewrite each masked ``tl.load(buf + offset, mask, other)`` of a buffer
    in *candidates* to ``_helion_masked(tl.load(buf + (offset if mask else
    0)), mask, other)``: load unconditionally, at element 0 when masked off,
    and select afterwards.  A load under the condition is a branch per load,
    which keeps Metal from issuing loads together.  A load that carries its
    own in-bounds pointer (``INSIDE_LOAD``, a fragment operand's element
    with each masked position moved inside its dim) loads at that pointer
    instead. For buffers in *narrow_loads*, the native launch proves that
    every valid element offset fits a uint. Only narrow the offset when
    selecting the whole address, never a position the mask still needs.

    Where the offset reads a full ``:`` slice of the buffer that no mask
    bounds, that index stays out of the select
    (:func:`_masked_positions_moved`): ``k[(mask ? b * s + i * d : 0) + e]``
    for a head dim ``e`` beside a key ``i`` the mask bounds.  A thread's
    consecutive elements along ``e`` then keep consecutive addresses, which
    Metal loads together, where a select of the whole offset makes each
    element's address its own.

    Return the statements and the buffers whose selection consulted
    *blocked*, including those whose possible alias with a writer prevented
    the selection. The launch plan keys on those decisions.

    *candidates* are the buffers with an element 0 that no other parameter
    shares storage with; *uniform* names what every thread of the launch
    reads the same value of (the parameters and declared constants), and
    *inside_slices* each buffer's full ``:`` slices that no mask bounds
    (``INSIDE_SLICE_GLOBAL``), and *lane_copies* the names the lane passes
    made (``indices_4__lane1``), none of codegen's.  A candidate's loads
    still stay conditional where the kernel uses it other than through
    ``tl.load`` (a store, an atomic, an MPP operand), since another thread
    may write element 0 while a masked-off lane reads it.

    A load that stands alone ahead of a loop stays conditional too
    (:func:`standalone_loads`): the only load of its run of statements,
    outside every device loop, whose value a later loop reads (a row scale
    loaded beside a lane loop over columns that reads it under the mask).
    It has no other load to issue with, and the branch runs once per lane,
    while the unconditional load would cost every masked-off thread a load
    the MSL compiler can't sink into the masked region past the loop, as it
    does a load beside its masked use."""
    read_only = read_only_buffers(stmts, candidates)
    alone = standalone_loads(stmts)
    checked: set[str] = set()

    class Select(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.AST:
            self.generic_visit(node)
            if (load := tl_load(node)) is None or (
                masked := load_mask_other(load)
            ) is None:
                return node
            if id(node) in alone:
                return node
            mask, other = masked
            ptr = load.args[0]
            inside = next(
                (k.value for k in load.keywords if k.arg == INSIDE_LOAD), None
            )
            if not (
                other is not None
                and isinstance(ptr, ast.BinOp)
                and isinstance(ptr.op, ast.Add)
                and isinstance(ptr.left, ast.Name)
                and ptr.left.id in read_only
            ):
                return node
            checked.add(ptr.left.id)
            if ptr.left.id in blocked:
                return node
            if inside is not None:
                # The load's own in-bounds pointer (``INSIDE_LOAD``): each
                # masked position moved inside its dim rather than the whole
                # offset to 0, so a lane's consecutive elements stay
                # consecutive and Metal can load them together.
                safe = inside
            elif (
                moved := _masked_positions_moved(
                    ptr.right,
                    mask,
                    inside_slices.get(ptr.left.id, frozenset()),
                    uniform,
                    lane_copies,
                )
            ) is not None:
                safe = ast.BinOp(left=ptr.left, op=ast.Add(), right=moved)
            else:
                # The native launch bounds these buffers, not the individual
                # indices. Narrow only the final live offset, so Metal can use
                # 32-bit address arithmetic without truncating the mask.
                offset = ptr.right
                if ptr.left.id in narrow_loads:
                    offset = _cast("uint", offset)
                safe = ast.BinOp(
                    left=ptr.left,
                    op=ast.Add(),
                    right=ast.IfExp(
                        test=copy.deepcopy(mask), body=offset, orelse=ast.Constant(0)
                    ),
                )
            return ast.Call(
                func=ast.Name(id=MASKED_LOAD, ctx=ast.Load()),
                args=[
                    ast.Call(func=node.func, args=[safe], keywords=[]),
                    mask,
                    other,
                ],
                keywords=[],
            )

    return [Select().visit(stmt) for stmt in stmts], checked


def _inside_term(
    term: ast.expr,
    inside: frozenset[str],
    uniform: frozenset[str],
    lane_copies: frozenset[str],
) -> bool:
    """Whether *term* is a slice's index in *inside*, or a lane pass's copy
    of one (``indices_4__lane1`` in *lane_copies*), times a stride of
    parameters and constants or plus zeros."""
    if isinstance(term, ast.Name):
        return term.id in inside or (
            term.id in lane_copies and re.sub(r"__lane\d+$", "", term.id) in inside
        )
    if isinstance(term, ast.BinOp) and isinstance(term.op, ast.Mult):
        return any(
            all(
                isinstance(n, (ast.Constant, ast.BinOp, ast.operator, ast.Load))
                or (isinstance(n, ast.Name) and n.id in uniform)
                for n in ast.walk(b)
            )
            and _inside_term(a, inside, uniform, lane_copies)
            for a, b in ((term.left, term.right), (term.right, term.left))
        )
    if isinstance(term, ast.BinOp) and isinstance(term.op, ast.Add):
        return any(
            isinstance(b, ast.Constant)
            and b.value == 0
            and _inside_term(a, inside, uniform, lane_copies)
            for a, b in ((term.left, term.right), (term.right, term.left))
        )
    return False


def _masked_positions_moved(
    offset: ast.expr,
    mask: ast.expr,
    inside: frozenset[str],
    uniform: frozenset[str],
    lane_copies: frozenset[str],
) -> ast.expr | None:
    """*offset* as ``(mask ? moved : 0) + kept``, so a masked-off element
    loads at the positions *kept* alone, position 0 along every other dim
    (:func:`select_masked_loads`); None where it keeps or moves nothing.

    A term is kept where it is the index of one of the buffer's full ``:``
    slices that no mask bounds (*inside*, ``INSIDE_SLICE_GLOBAL``), or a
    lane pass's copy of one (*lane_copies*), times its stride: such an
    index walks positions 0 to the dim's size, inside the dim whatever the
    masks, the branches or the loops around the load.  Every other term
    moves."""
    terms = _sum_terms(offset)
    if terms is None:
        return None
    kept: list[ast.expr] = []
    moved: list[ast.expr] = []
    for term in terms:
        if isinstance(term, ast.Constant) and term.value == 0:
            continue
        inner = _inside_term(term, inside, uniform, lane_copies)
        (kept if inner else moved).append(term)
    if not kept or not moved:
        return None

    def total(parts: list[ast.expr]) -> ast.expr:
        out = copy.deepcopy(parts[0])
        for part in parts[1:]:
            out = ast.BinOp(left=out, op=ast.Add(), right=copy.deepcopy(part))
        return out

    return ast.BinOp(
        left=ast.IfExp(
            test=copy.deepcopy(mask), body=total(moved), orelse=ast.Constant(0)
        ),
        op=ast.Add(),
        right=total(kept),
    )


#: What Inductor's ``constant_repr`` emits for non-finite float constants.
_NON_FINITE_FLOATS = {
    "inf": "INFINITY",
    "-inf": "(-INFINITY)",
    "nan": "NAN",
}

_CPP_NAMESPACE_ROOTS = frozenset(
    {"metal", "c10", REDUCTION_NAMESPACE, PHASE_NAMESPACE, GLOBAL_SCOPE}
)


def _is_cpp_namespace_root(node: ast.Attribute) -> bool:
    """Return True if *node* is an attribute chain rooted at a C++ namespace.

    ``msl_expr`` parses C++ namespace syntax (``metal::precise::sin``) into
    Python dot notation (``metal.precise.sin``).  This detects those chains so
    the walker can emit ``::`` instead of ``.``.
    """
    while isinstance(node.value, ast.Attribute):
        node = node.value
    return isinstance(node.value, ast.Name) and node.value.id in _CPP_NAMESPACE_ROOTS


def _is_broadcast_subscript(index: ast.expr) -> bool:
    """Return True for a pure reshape/broadcast index such as ``[:, None]``."""
    elts = index.elts if isinstance(index, ast.Tuple) else [index]
    if not elts:
        return False
    return all(
        (
            isinstance(elt, ast.Slice)
            and elt.lower is None
            and elt.upper is None
            and elt.step is None
        )
        or (isinstance(elt, ast.Constant) and elt.value is None)
        for elt in elts
    )


def _ast_subscript_to_msl(node: ast.AST, subs: dict[str, str] | None = None) -> str:
    """Convert an AST Subscript node to MSL.

    Only simple index subscripts (e.g. ``tgid[0]``) are supported, plus
    tile-shape broadcasts (``x[:, None]``), which Helion emits when a reduced
    value is broadcast back over the reduction axis.  Metal values are
    per-thread scalars, so those are a no-op.
    """
    assert isinstance(node, ast.Subscript)
    if _is_broadcast_subscript(node.slice):
        return _ast_expr_to_msl(node.value, subs=subs)
    buf_name = _ast_expr_to_msl(node.value, subs=subs)
    idx = _ast_expr_to_msl(node.slice, subs=subs)
    return f"{buf_name}[{idx}]"
