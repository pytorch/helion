"""Stage the span of a tensor that a CTA's overlapping loads read.

Role: the second form of ``cute_staged_load``, tried by ``stage_cta_loads``
where it stages no box (``staged_loads``).

A window kernel (a pooling, a stencil: ``out[p, h, w]`` from ``x[p, s * h + i,
s * w + j]`` for the taps ``(i, j)`` of a window) loads every element of its
input several times, each time as one scalar a thread: nine load instructions
an output for a 3x3 window, each of which reads a few bytes of every line it
touches.  Yet a CTA whose tile holds whole planes reads one dense span of the
input.  With the knob on, the CTA copies that span to shared memory in aligned
16-byte packets, thread ``t`` taking packets ``t``, ``t + T``, ..., meets at
one barrier, and every load reads its element from the image.

The box form of ``staged_loads`` does not take such a kernel: a tile of whole
planes has masked lanes (block sizes are powers of two, a plane's extent is
not), whose masks bound the output's indices and not a row or a column of the
image; the rows of a contiguous plane join into one run, which that form
stages only in unmasked packets unless its rows are whole packets; and a plane
may start anywhere on the packet grid.  This form asks less of the layout:

* The span.  The elements that the loads of one CTA read, each load under its
  mask, lie in ``[lo, lo + L)`` past a CTA-uniform base; the image holds that
  whole span, and a load's image index is its element offset less the image's
  origin: one subtraction, no row or column.  Elements of the span that no
  load reads (the padding between two planes) are copied and never read.
* The phase.  The image's origin is the 16-byte packet boundary at or below
  the span's first element, so the fill moves aligned packets wherever a span
  starts; the phase is one value a CTA (a constant where every CTA has the
  same).
* The ends.  A packet of the fill may hold elements outside its CTA's span.
  It is loaded whole where all of it lies between the first and the last
  element that the kernel reads at any CTA: those are addresses of one
  allocation, so every address between them is too.  A packet that reaches
  past either end moves the elements inside by element and leaves the others.

Soundness.  The effects are ``staged_loads``'s: every load of the tensor is a
scalar ``name = (T.iterator + ...).load()``, bare or under an ``IfExp`` mask;
the tensor is named nowhere else, is not written and is proven disjoint from
every tensor the kernel writes; the body has no barrier, shared memory, warp
collective or early ``return``, and its other calls are loads, stores and pure
ones.  The body is run for every thread of a CTA as that form runs it, with
one addition: a branch the threads disagree on runs under its mask (a load
inside it is recorded under the conjunction of the masks around it and its
own, and every name the branch assigns is unknown behind it).  A mask's
comparison over CTA-uniform symbols is monotone in them, so the masks are
evaluated at the CTA where they hold for the most threads (a ``<`` at the
least value of its symbols on the static grid), which gives the span, and
again for each of the few sets of values at which a mask holds for fewer (a
partial last tile reads a part of the span): the first and the last element
the kernel reads are exact.  Loads that read each element once gain nothing
from an image (the box form takes the transposed ones), and one statement that
reads an element many times is a broadcast: the form applies where two or more
statements load the tensor, the loads of a CTA are at least one and a half
times its distinct elements, and those elements
are at least half of the span they lie in.  Every integer of the proof and of
the staged code stays within signed 32 bits.

Anything else declines and leaves the body as it was.  The staged kernel reads
the same values and computes the same results.
"""

from __future__ import annotations

import ast
import dataclasses
import itertools
from typing import TYPE_CHECKING
from typing import cast

import numpy as np

from ..ast_extension import statement_from_string
from .cache_policy_loads import element_packet_policy
from .emitters.lane_packets import _CUTE_VECTOR_UNROLL_CARRIER
from .packet_access import render_packet_load
from .staged_loads import _WARP
from .staged_loads import _effects_allow
from .staged_loads import _linear_ids
from .staged_loads import _Load
from .staged_loads import _LoadInterpreter
from .staged_loads import _Relabel
from .staged_loads import _sites
from .staged_loads import _store_lines
from .staged_loads import _thread_index_subscripted_only
from .staged_stores import _INDEX_RANGE
from .staged_stores import PACKET_BYTES
from .staged_stores import _Bound
from .staged_stores import _combination_source
from .staged_stores import _Decline
from .staged_stores import _Grid
from .staged_stores import _if
from .staged_stores import _in_range
from .staged_stores import _with_static_strides
from .staged_stores import grid_admitted
from .staged_stores import lane_pair_packets

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Mapping
    from collections.abc import Sequence

    import torch

    from .cache_policy_loads import CachePolicy
    from .staged_stores import _Mask

# The packets a thread issues ahead of their shared-memory stores, so that
# their global loads overlap (``staged_loads._BATCH_LOAD_BYTES``).
_BATCH_PACKETS = 4
# The sets of mask values past the first tile's that the proof evaluates.
_MAX_PARTIAL_MASKS = 16
# The statements that load a staged tensor: one statement that reads an
# element several times is a broadcast (a bias along a tile's rows), not the
# taps of a window.
_MIN_TAP_STATEMENTS = 2


@dataclasses.dataclass(frozen=True)
class SpanPlan:
    """What the proof found: the load statements; the span (``lo`` past the
    combination ``symbols``, ``length`` elements); the phase of the span's
    first element on the packet grid when every CTA has the same (None: read
    at run time); the packets of the fill; the first and the last element the
    kernel reads at any CTA, with the packets that may reach past them (those
    below ``low_edge`` and those from ``high_edge`` on); the thread axis order
    (``staged_loads``'s relabeling); and the first top-level statement holding
    a staged load."""

    sites: tuple[ast.Assign, ...]
    symbols: tuple[tuple[str, int], ...]
    lo: int
    length: int
    width: int
    phase: int | None
    packets: int
    first_element: int
    last_element: int
    low_edge: int
    high_edge: int
    axis_order: tuple[int, ...]
    first_site: int


class _SpanInterpreter(_LoadInterpreter):
    """``staged_loads``'s interpreter, which also runs a branch the threads of
    a CTA disagree on when it holds a staged load: under the branch's mask,
    which every load recorded inside carries, and with every name the branch
    assigns unknown behind it."""

    branch_masks: list[_Mask]

    def run(self, body: Sequence[ast.stmt]) -> None:
        self.branch_masks = []
        super().run(body)

    def _record_site(
        self, statement: ast.Assign | ast.Expr, mask: _Mask | None
    ) -> None:
        if self.branch_masks:
            around = tuple(item for held in self.branch_masks for item in held)
            mask = around + (mask or ())
        super()._record_site(statement, mask)

    def branch(self, branch: ast.If) -> None:
        mask = self.eval(branch.test)
        if (
            isinstance(mask, tuple)
            and self.decided(mask) is None
            and any(self.holds_site(statement) for statement in branch.body)
            and not any(self.holds_site(statement) for statement in branch.orelse)
        ):
            self.branch_masks.append(mask)
            self.depth += 1
            for statement in branch.body:
                self.execute(statement)
            self.depth -= 1
            self.branch_masks.pop()
            self.forget(branch)
            return
        super().branch(branch)


def _truth(
    mask: _Mask | None,
    shape: tuple[int, ...],
    shifts: Mapping[tuple[tuple[str, int], ...], int],
) -> np.ndarray:
    """The truth of ``mask`` at every thread of a CTA where each combination
    of symbols has the value ``shifts`` gives (``True`` everywhere for no
    mask)."""
    truth = np.ones(shape, dtype=bool)
    for item in mask or ():
        if isinstance(item, _Bound):
            value = np.broadcast_to(np.asarray(item.value.const), shape)
            negative = value + shifts[item.value.symbols] < 0
            truth = truth & (negative if item.less else ~negative)
        else:
            truth = truth & np.broadcast_to(np.asarray(item, dtype=bool), shape)
    return truth


def _mask_shifts(
    loads: Sequence[_Load], grid: _Grid
) -> tuple[
    dict[tuple[tuple[str, int], ...], int], dict[tuple[tuple[str, int], ...], int]
]:
    """Per combination of symbols that a mask compares: its least value on
    the grid, and (where the grid has more than one) the largest value at
    which every comparison over it still has the truth it has at the least.
    A comparison is monotone in the combination, and a ``<`` holds for the
    most threads at the least value: the CTAs up to that limit read what the
    first one reads, the CTAs past it (a partial last tile) a part of it.
    ``_Decline`` for a ``>=`` whose truth changes on the grid."""
    least: dict[tuple[tuple[str, int], ...], int] = {}
    limits: dict[tuple[tuple[str, int], ...], int] = {}
    for load in loads:
        for item in load.mask or ():
            if not isinstance(item, _Bound):
                continue
            combination = item.value.symbols
            shift = grid.combination(combination)
            low, high = int(shift.min()), int(shift.max())
            least[combination] = low
            if low == high:
                continue
            value = np.asarray(item.value.const)
            held = value[value + low < 0]
            if not item.less:
                if held.size and int(held.max()) + high >= 0:
                    raise _Decline
                continue
            limit = -int(held.max()) - 1 if held.size else high
            limits[combination] = min(limits.get(combination, high), limit)
    return least, limits


def prove_span(
    interpreter: _SpanInterpreter,
    body: Sequence[ast.stmt],
    *,
    sites: Sequence[ast.Assign],
    itemsize: int,
    constexpr_values: Mapping[str, int],
    thread_block_dims: tuple[int, int, int],
    block_grid_dims: tuple[int, int, int],
    smem_budget: int,
) -> SpanPlan:
    """The plan for the loads ``interpreter`` recorded while it ran ``body``
    (every statement of ``sites``), or ``_Decline``."""
    width = PACKET_BYTES // itemsize
    loads = interpreter.loads
    if width <= 1 or not loads or len(sites) < _MIN_TAP_STATEMENTS:
        raise _Decline
    if {id(load.site) for load in loads} != {id(site) for site in sites}:
        raise _Decline
    grid = _Grid(interpreter.symbols, constexpr_values, block_grid_dims)
    shape = interpreter.shape
    for combination, (low, high) in interpreter.spans.items():
        values = grid.combination(combination)
        if not _in_range(
            np.asarray([int(values.min()) + low, int(values.max()) + high]),
            _INDEX_RANGE,
        ):
            raise _Decline

    symbols: tuple[tuple[str, int], ...] | None = None
    offsets: list[np.ndarray] = []
    for load in loads:
        if not load.values:
            # A tensor without dimensions: its loads read one element.
            raise _Decline
        total = load.values[0]
        for value in load.values[1:]:
            total = total.plus(value)
        if symbols is None:
            symbols = total.symbols
        elif total.symbols != symbols:
            raise _Decline
        offsets.append(np.broadcast_to(np.asarray(total.const), shape))
    assert symbols is not None
    least, limits = _mask_shifts(loads, grid)
    executed = np.concatenate(
        [
            offset[_truth(load.mask, shape, least)]
            for load, offset in zip(loads, offsets, strict=True)
        ]
    )
    if not executed.size:
        raise _Decline
    elements = np.unique(executed)
    lo = int(elements[0])
    length = int(elements[-1]) - lo + 1
    if 2 * executed.size < 3 * elements.size or 2 * elements.size < length:
        raise _Decline

    origin = grid.combination(symbols)
    bases = lo + origin
    if bool(np.any(bases < 0)):
        raise _Decline
    phases = bases % width
    origins = bases - phases
    packets = int(-(-(int(phases.max()) + length) // width))
    if packets * PACKET_BYTES > smem_budget:
        raise _Decline
    # The fill computes the address of every packet of the image at every
    # CTA, a partial last tile's included, whose image reaches up to a span
    # past the last element the kernel reads.
    if not _in_range(
        np.asarray([int(origins.min()), int(origins.max()) + packets * width]),
        _INDEX_RANGE,
    ):
        raise _Decline

    # The first and the last element that the kernel reads at any CTA: the
    # span's ends at the CTAs that read all of it, and what the others read,
    # one evaluation for every set of values their masks compare.
    partial = np.zeros(grid.shape, dtype=bool)
    for combination, limit in limits.items():
        partial = partial | (grid.combination(combination) > limit)
    firsts: list[int] = []
    lasts: list[int] = []
    if not bool(np.all(partial)):
        firsts.append(int(bases[~partial].min()))
        lasts.append(int(bases[~partial].max()) + length - 1)
    if bool(np.any(partial)):
        varying = sorted(limits)
        keys, classes = np.unique(
            np.stack([grid.combination(c)[partial] for c in varying], axis=1),
            axis=0,
            return_inverse=True,
        )
        if len(keys) > _MAX_PARTIAL_MASKS:
            raise _Decline
        classes = classes.reshape(-1)
        for index, key in enumerate(keys):
            shifts = least | {c: int(v) for c, v in zip(varying, key, strict=True)}
            mine = np.concatenate(
                [
                    offset[_truth(load.mask, shape, shifts)]
                    for load, offset in zip(loads, offsets, strict=True)
                ]
            )
            if mine.size:
                at = origin[partial][classes == index]
                firsts.append(int(mine.min()) + int(at.min()))
                lasts.append(int(mine.max()) + int(at.max()))
    if not firsts:
        raise _Decline
    first_element = min(firsts)
    last_element = max(lasts)
    if not _in_range(
        np.asarray([first_element - width, last_element + 2 * width]), _INDEX_RANGE
    ):
        raise _Decline
    # The packets of a CTA that are not whole within the kernel's reads: those
    # below ``low_edge`` and those from ``high_edge`` on.
    low_edge = int((-(-(first_element - origins) // width)).max())
    high_edge = int(((last_element + 1 - origins) // width).min())

    # The thread axis order under which the warps' stores touch the fewest
    # lines, as the box form picks it (the order as generated wins ties): the
    # image serves the loads in any order, the stores go to global memory.
    axis_order = tuple(range(3))
    stores = [*interpreter.stores, *interpreter.masked_stores]
    if stores and _thread_index_subscripted_only(body):
        axes = [axis for axis in range(3) if thread_block_dims[axis] > 1]
        fewest = _store_lines(
            stores, _linear_ids(interpreter, axis_order) // _WARP, shape
        )
        for permutation in itertools.permutations(axes):
            order = (*permutation, *(a for a in range(3) if a not in permutation))
            lines = _store_lines(
                stores, _linear_ids(interpreter, order) // _WARP, shape
            )
            if lines < fewest:
                axis_order, fewest = order, lines

    staged = {id(site) for site in sites}
    first_site = min(
        position
        for position, statement in enumerate(body)
        if any(id(node) in staged for node in ast.walk(statement))
    )
    if any(
        name in interpreter.rebound or interpreter.symbols[name].position >= first_site
        for name, _ in symbols
    ):
        raise _Decline
    return SpanPlan(
        sites=tuple(sites),
        symbols=symbols,
        lo=lo,
        length=length,
        width=width,
        phase=int(phases.min()) if int(phases.min()) == int(phases.max()) else None,
        packets=packets,
        first_element=first_element,
        last_element=last_element,
        low_edge=min(max(low_edge, 0), packets),
        high_edge=min(max(high_edge, 0), packets),
        axis_order=axis_order,
        first_site=first_site,
    )


def emit_span(
    body: list[ast.stmt],
    tensor: str,
    plan: SpanPlan,
    *,
    terms: Mapping[int, tuple[tuple[ast.expr, int], ...]],
    strides: Mapping[tuple[str, int], int],
    thread_block_dims: tuple[int, int, int],
    index_type: str,
    element_type: str,
    carrier: str,
    policy: CachePolicy,
    new_var: Callable[[str], str],
) -> None:
    """Rewrite ``body`` in place: the fill and its barrier ahead of the first
    staged load, every staged load from the image."""
    dims = thread_block_dims
    threads = int(np.prod(dims))
    width = plan.width
    tid = new_var("_cta_span_thread")
    stage = new_var("_cta_span")
    origin = new_var("_cta_span_origin")
    hardware = " + ".join(
        f"cutlass.Int32(cute.arch.thread_idx()[{axis}]) * {scale}"
        for axis, scale in enumerate((1, dims[0], dims[0] * dims[1]))
        if dims[axis] > 1
    )

    for site in plan.sites:
        offset = " + ".join(
            f"({ast.unparse(_with_static_strides(index, strides))}) * {stride}"
            if stride != 1
            else f"({ast.unparse(_with_static_strides(index, strides))})"
            for index, stride in terms[id(site)]
        )
        load = cast(
            "ast.Expr",
            statement_from_string(f"({stage} + (({offset or '0'}) - {origin})).load()"),
        ).value
        if isinstance(site.value, ast.IfExp):
            site.value.body = load
        else:
            site.value = load

    base = _combination_source(plan.symbols, index_type, plan.lo)
    elements = plan.packets * width
    lines = [
        f"{stage} = cute.arch.alloc_smem({element_type}, {elements}, alignment=16)"
    ]
    if plan.phase is None:
        start = new_var("_cta_span_base")
        lines += [
            f"{start} = {base}",
            f"{origin} = {start} - ({start} & {width - 1})",
        ]
    elif plan.phase:
        lines.append(f"{origin} = {base} - {plan.phase}")
    else:
        lines.append(f"{origin} = {base}")
    statements = [statement_from_string(line) for line in lines]

    pending: list[ast.stmt] = []
    for first in range(0, plan.packets, threads):
        packet_index = f"({tid} + {first})" if first else tid
        element = f"({origin} + {index_type}({packet_index} * {width}))"
        packet = new_var("_cta_span_packet")
        load_packet = statement_from_string(
            f"{packet} = "
            + render_packet_load(
                f"{tensor}.iterator + {element}",
                width,
                carrier,
                helper=policy.vector_helper(PACKET_BYTES),
                kwargs=policy.load_kwargs,
            )
        )
        store_packet = statement_from_string(
            f"cute.arch.store({stage} + ({packet_index} * {width}), {packet})"
        )
        last = min(first + threads, plan.packets) - 1
        inside: list[str] = []
        if first < plan.low_edge:
            inside.append(f"{element} >= {plan.first_element}")
        if last >= plan.high_edge:
            inside.append(f"{element} + {width - 1} <= {plan.last_element}")
        partial = first + threads > plan.packets
        if not inside and not partial:
            statements.append(load_packet)
            pending.append(store_packet)
            if len(pending) == _BATCH_PACKETS:
                statements.extend(pending)
                pending.clear()
            continue
        statements.extend(pending)
        pending.clear()
        moves: list[ast.stmt] = [load_packet, store_packet]
        if inside:
            by_element: list[ast.stmt] = []
            for lane in range(width):
                bounds = []
                if first < plan.low_edge:
                    bounds.append(f"{element} + {lane} >= {plan.first_element}")
                if last >= plan.high_edge:
                    bounds.append(f"{element} + {lane} <= {plan.last_element}")
                by_element.append(
                    _if(
                        " and ".join(bounds),
                        [
                            statement_from_string(
                                f"({stage} + ({packet_index} * {width} + {lane}))"
                                f".store(({tensor}.iterator + ({element} + {lane}))"
                                ".load())"
                            )
                        ],
                        [],
                    )
                )
            moves = [_if(" and ".join(inside), moves, by_element)]
        if partial:
            moves = [_if(f"{packet_index} < {plan.packets}", moves, [])]
        statements.extend(moves)
    statements.extend(pending)
    statements.append(statement_from_string("cute.arch.sync_threads()"))

    head = [f"{tid} = {hardware or 'cutlass.Int32(0)'}"]
    if plan.axis_order != tuple(range(3)):
        coordinates: dict[int, str] = {}
        scale = 1
        for axis in plan.axis_order:
            if dims[axis] <= 1:
                continue
            coordinates[axis] = new_var(f"_cta_thread_{axis}")
            head.append(f"{coordinates[axis]} = ({tid} // {scale}) % {dims[axis]}")
            scale *= dims[axis]
        _Relabel("cute.arch.thread_idx", coordinates).body(body)
    body[plan.first_site : plan.first_site] = statements
    body[0:0] = [statement_from_string(line) for line in head]


def stage_cta_span_loads(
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
    packet_policies: Mapping[str, CachePolicy | None],
    moved: Collection[str] = (),
) -> bool:
    """Stage the span that the loads of one tensor of the kernel ``body`` read
    (in place) when the proof of the module docstring holds; False, with
    ``body`` as it was, otherwise.  The arguments are ``stage_cta_loads``'s,
    which the pipeline calls first: this form is for a body that one left as
    it was.  ``moved``: the tensors that a launch may have at another base
    residue than the trace proved (``affine_vector_io._moved_tensors``) or
    at other strides than it saw (``affine_vector_io._untraced_tensors``),
    whose taps stay as they are: the fill's packets start at that base and
    step by those strides, and the taps loaded single elements at any, by
    the launched strides."""
    if thread_block_dims is None or block_grid_dims is None:
        return False
    if not grid_admitted(int(np.prod(block_grid_dims))):
        return False
    try:
        loads, _, terms, site_tests, stores, _, _, written = _sites(
            body, tensors, proven_tensor_stride_values
        )
    except _Decline:
        return False
    packets = lane_pair_packets(body, parameters)
    for tensor, sites in loads.items():
        dtype = tensors[tensor].dtype
        if (
            tensor in written
            or tensor in moved
            or dtype not in _CUTE_VECTOR_UNROLL_CARRIER
            or not base_aligned(tensors[tensor])
            or any(
                frozenset((tensor, other)) not in proven_disjoint_tensor_pairs
                for other in written
            )
            or not _effects_allow(body, tensor, sites, stores, tensors, packets)
        ):
            continue
        interpreter = _SpanInterpreter(
            tensor=tensor,
            sites={id(site) for site in sites},
            terms=terms,
            site_tests=site_tests,
            stores=stores,
            strides=proven_tensor_stride_values,
            constexpr_values=constexpr_values,
            thread_block_dims=thread_block_dims,
        )
        try:
            interpreter.run(body)
            plan = prove_span(
                interpreter,
                body,
                sites=sites,
                itemsize=dtype.itemsize,
                constexpr_values=constexpr_values,
                thread_block_dims=thread_block_dims,
                block_grid_dims=block_grid_dims,
                smem_budget=smem_budget,
            )
        except _Decline:
            continue
        emit_span(
            body,
            tensor,
            plan,
            terms=terms,
            strides=proven_tensor_stride_values,
            thread_block_dims=thread_block_dims,
            index_type=index_type,
            element_type=dtype_str(dtype),
            carrier=_CUTE_VECTOR_UNROLL_CARRIER[dtype],
            policy=element_packet_policy(packet_policies, tensor),
            new_var=new_var,
        )
        return True
    return False
