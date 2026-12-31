"""A row scanned in packets: a thread folds a run of elements, the threads combine once.

The scan of ``cute/scan_ops.py`` walks a row a warp at a time, one element for each
thread, and every element takes five shuffles.  In this layout a thread holds several
consecutive elements in each round, which it loads and stores as packets::

    for scan_round in range(rounds):
        scan_base = thread * run + scan_round * threads * run
        for lane in range_constexpr(run):  # the values of its elements
            scan_values.append(...)
        ...  # their prefixes, in the thread
        ...  # the fold of what lies ahead of them: the
        # threads before it, and the rounds before
        for lane in range_constexpr(run):  # what is done with the results
            scan_out = combine(scan_start, scan_prefix[lane])

``packet_scan_blocks`` finds the rows that can take it, and a config asks for it with an
entry of ``cute_vector_widths`` above 1 for the row (``plan_packet_scan``).  The memory
ops and the scan are emitted into one lane loop over all of a thread's elements, that of a
chunked persistent row, on which the passes prove the order of the accesses.  The scan
leaves a marker there, and ``expand_packet_scans`` makes the rounds.
"""

from __future__ import annotations

import ast
from collections import Counter
import dataclasses
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

import torch

from ... import exc
from ...language._tracing_ops import _mask_to
from ...language.scan_ops import _associative_scan
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..ast_read_writes import ReadWrites
from ..per_thread_planning import MAX_THREADS_PER_BLOCK
from ..per_thread_planning import WARP_THREADS
from ..tile_strategy import _clone_lane_loop_with_body
from ._ast_pass_utils import is_name_assign
from .analysis.elementwise_kernel import computes_each_element
from .analysis.elementwise_kernel import slices_in_packets
from .dtypes import CUTLASS_UNSIGNED_DTYPE_NAMES
from .lane_memory_order import unversioned_aot_holds_the_code_of
from .reduction_lanes import fits_row_packets
from .scalar_recipe import _clone

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Mapping

    from ...autotuner.config_spec import ConfigSpec
    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR
    from ..device_ir import HelperFunctionGraphInfo
    from ..inductor_lowering import CodegenState

_MARKER = "_helion_packet_scan"

# The elements of a round that a thread holds in registers, at most.
_MAX_RUN = 32


@dataclasses.dataclass(frozen=True)
class PacketScanRow:
    """How the threads hold a scanned row (``CuteLaneState.packet_scan_rows``, by the
    variable of the row's lane loop)."""

    index_var: str
    #: True for a packet inside the row, where the packets do not fill the last round.
    mask_var: str | None
    size: int
    threads: int
    #: Elements of a packet, and consecutive elements of a thread in one round.
    width: int
    run: int
    rounds: int
    round_var: str
    #: The type of an index into the row.
    index_type: str
    #: The variable of a thread's first element (``emit_synthetic_lane_preamble``).
    base_var: str = ""


@dataclasses.dataclass(frozen=True)
class PacketScan:
    """The statements of one scan over such a row (``CuteLaneState.packet_scans``)."""

    lane_var: str
    #: Trace-time lists: a thread's values of a round, and their prefixes.
    values: str
    prefixes: str
    #: The fold of the values so far, and the variable of the loop over the others.
    fold: str
    position: str
    fold_next: tuple[str, ...]
    #: Combines the threads, and then a result with what lies ahead of its run.
    across: tuple[str, ...]
    finish: tuple[str, ...]


def packet_scan_blocks(env: CompileEnvironment, device_ir: DeviceIR) -> frozenset[int]:
    """The row that a kernel scans where threads can hold it in runs of packets, or
    none: one root loop that computes elementwise beside its scans, which run forward along
    the row, and its reductions of it."""
    from ..device_ir import RootGraphInfo
    from ..inductor_lowering import ReductionLowering
    from .reduction_emitter import _scanned_block_id
    from .scan_ops import _cute_scan_input_is_sorted

    rows = {
        env.canonical_block_id(block.block_id)
        for block in env.block_sizes
        if block.reduction
    }

    def beside(node: torch.fx.Node) -> bool:
        lowering = node.meta.get("lowering")
        if isinstance(lowering, ReductionLowering):
            return env.canonical_block_id(lowering.block_index) in rows
        return node.target in (
            _associative_scan,
            _mask_to,
            torch.ops.aten.scalar_tensor.default,
        )

    if len(rows) != 1 or not computes_each_element(device_ir, beside):
        return frozenset()
    for info in device_ir.graphs:
        for node in info.graph.find_nodes(op="call_function", target=_associative_scan):
            _, value, _, reverse, is_tuple = node.args[:5]
            block_id = _scanned_block_id(node)
            if (
                reverse
                or is_tuple
                or block_id is None
                or env.canonical_block_id(block_id) not in rows
                or not isinstance(info, RootGraphInfo)
                or _cute_scan_input_is_sorted(value)
            ):
                return frozenset()
            dtype = cast("torch.fx.Node", value).meta["val"].dtype
            if (
                dtype is torch.bool
                or env.backend.dtype_str(dtype) in CUTLASS_UNSIGNED_DTYPE_NAMES
            ):
                return frozenset()
    return slices_in_packets(env, device_ir) & rows


class PacketScanRefused(exc.BackendUnsupported):
    """The lowering refused a kernel with a row scanned in packets.  ``generate_ast``
    generates the kernel again with the lanes of ``scan_ops``
    (``CuteEnvState.packet_scans_disabled``)."""


class PacketScanPlan(NamedTuple):
    """How a config lays a row out that it scans in packets."""

    threads: int
    #: The elements of a packet, and the packets that a thread takes in a round.
    width: int
    packets: int
    rounds: int


def plan_packet_scan(
    config_spec: ConfigSpec, block_id: int, threads: int, width: int, packets: int
) -> PacketScanPlan | None:
    """The layout of the row ``block_id`` for a config that gives it ``threads`` threads
    and vectors of ``width`` elements, ``packets`` of them in each round; None where the
    row keeps the layout of ``scan_ops``.  Vectors that are no packet, or do not divide
    the row, are cut in halves."""
    size = config_spec.cute_static_reduction_extents.get(block_id)
    if (
        block_id not in config_spec.cute_packet_scan_block_ids
        or unversioned_aot_holds_the_code_of(config_spec)
        or size is None
        # (An argmin or argmax combines over one warp.)
        or block_id in config_spec.cute_indexed_reduction_block_ids
    ):
        return None
    itemsize = config_spec.cute_row_itemsizes.get(block_id)
    capability = config_spec.target_device_capability
    while width > 1 and (
        size % width or not fits_row_packets(itemsize, width, capability)
    ):
        width //= 2
        packets *= 2
    if width <= 1:
        return None
    packets = max(1, min(packets, _MAX_RUN // width))
    run = width * packets
    # Groups of consecutive threads are warps, or a part of one.
    threads = 1 << (min(max(threads, 1), MAX_THREADS_PER_BLOCK).bit_length() - 1)
    while threads > 1 and threads // 2 * run >= size:
        threads //= 2
    if threads < 2:
        return None
    return PacketScanPlan(threads, width, packets, -(-size // (threads * run)))


def emit_packet_scan(
    state: CodegenState,
    lane_var: str,
    row: PacketScanRow,
    helper_graph_info: HelperFunctionGraphInfo,
    arg: ast.AST,
    fake_value: torch.Tensor,
) -> ast.AST:
    """Leave the marker of a scan of ``arg`` in the lane loop of ``row``; returns the
    result of the lane."""
    from .scan_ops import _CuteScanEmitter
    from .scan_ops import _CuteScanGeometry

    grid = state.codegen.current_grid_state
    assert grid is not None
    threads, rounds = row.threads, row.rounds
    emitter = _CuteScanEmitter(
        state,
        _CuteScanGeometry(
            block_id=-1,
            extent=threads * rounds,
            threads=threads,
            lane_var=row.round_var,
            lane_steps=rounds,
            vec_lane_var=None,
            vec_width=1,
            strided=True,
            inner_lanes=(),
            # (Runs past the row follow every other one.)
            mask_expr=None,
            owner=grid,
            totals_take_turns=True,
        ),
        helper_graph_info,
        reverse=False,
    )
    streams = [emitter.stream(arg, fake_value)]
    names = ("scan_values", "scan_prefixes", "scan_fold", "scan_position")
    values, prefixes, fold, position = map(emitter.new_var, names)
    with emitter.capture() as fold_next:
        (folded,) = emitter.combine(streams, [fold], [f"{values}[{position}]"])
        emitter.emit(f"{fold} = {folded}")
    with emitter.capture() as across:
        lane, inclusive, _ = emitter.warp_scan(streams, [fold], None)
        # What the lanes before this one hold.
        start = [emitter.new_var("scan_start")]
        emitter.emit(f"{start[0]} = {emitter.shuffle('up', inclusive[0], '1', False)}")
        known: str | None = f"{lane} >= 1"
        if threads > WARP_THREADS:
            ahead, any_ahead, total, _ = emitter.exchange_warp_totals(
                streams, lane, inclusive, None
            )
            start, known = emitter.merge(
                streams, ahead, start, None, left_valid=any_ahead, right_valid=known
            )
        else:
            last = emitter.last_lane_of_group(threads)
            total = [emitter.new_var("scan_total")]
            emitter.emit(
                f"{total[0]} = {emitter.shuffle('idx', inclusive[0], last, False)}"
            )
        if rounds > 1:
            carry = emitter.declare_carry(streams)
            later = emitter.new_var("scan_rest")
            emitter.emit(
                f"{later} = cutlass.Int32({row.round_var}) != cutlass.Int32(0)"
            )
            start, known = emitter.merge(
                streams, carry.values, start, later, right_valid=known
            )
            carried, _ = emitter.merge(streams, carry.values, total, later)
            emitter.store_carry(carry, carried, None)
    with emitter.capture() as finish:
        (out,), _ = emitter.merge(streams, start, [f"{prefixes}[{lane_var}]"], known)
    lanes = state.device_function.cute_state.lanes
    lanes.packet_scans[out] = PacketScan(
        lane_var=lane_var,
        values=values,
        prefixes=prefixes,
        fold=fold,
        position=position,
        fold_next=tuple(fold_next),
        across=tuple(across),
        finish=tuple(finish),
    )
    emitter.emit(f"{out} = {_MARKER}({streams[0].value})")
    return expr_from_string(out)


def _marked(stmt: ast.stmt) -> tuple[str, ast.expr] | None:
    """The result and the value of a scan's marker."""
    if (
        is_name_assign(stmt)
        and isinstance(call := stmt.value, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == _MARKER
    ):
        return cast("ast.Name", stmt.targets[0]).id, call.args[0]
    return None


def _refuse(detail: str) -> exc.BackendUnsupported:
    return exc.BackendUnsupported("cute", f"a row scanned in packets {detail}")


def expand_packet_scans(
    body: list[ast.stmt],
    rows: Mapping[str, PacketScanRow],
    scans: Mapping[str, PacketScan],
    new_var: Callable[[str], str],
) -> list[ast.stmt]:
    """Make the rounds of every loop over a row of ``rows``, those that reduce it too: a
    thread's elements of all rounds in one trace-time loop would be as many registers."""
    if not rows:
        return body
    expanded: set[str] = set()

    class Expand(ast.NodeTransformer):
        #: The loops around the statement that do not walk a scanned row.
        around = 0

        def visit_For(self, node: ast.For) -> ast.AST | list[ast.stmt]:
            row = (
                rows.get(node.target.id) if isinstance(node.target, ast.Name) else None
            )
            if row is None:
                return self.visit_While(node)
            marks = {
                mark[0] for stmt in node.body if (mark := _marked(stmt)) is not None
            }
            if row.rounds == 1 and not marks:
                return node
            rounds = _expand_row(node, row, scans, new_var)
            repeated = self.around or marks & expanded
            if marks and repeated and row.threads > WARP_THREADS and row.rounds % 2:
                # The scan runs again, for the next row of these threads: its first
                # round fills the totals that a thread may still read for the last round
                # of the row before.  (After an even number of rounds those are the other
                # ones of the two that take turns.)
                barrier = statement_from_string("cute.arch.sync_threads()")
                rounds.insert(0, cast("ast.stmt", barrier))
            expanded.update(marks)
            return rounds

        def visit_While(self, node: ast.For | ast.While) -> ast.AST:
            self.around += 1
            try:
                return self.generic_visit(node)
            finally:
                self.around -= 1

    module = Expand().visit(ast.Module(body=body, type_ignores=[]))
    left = sum(
        isinstance(node, ast.Name) and node.id == _MARKER for node in ast.walk(module)
    )
    if left:
        raise _refuse("has a scan under a condition or in a loop of its own")
    return ast.fix_missing_locations(module).body


def _expand_row(
    loop: ast.For,
    row: PacketScanRow,
    scans: Mapping[str, PacketScan],
    new_var: Callable[[str], str],
) -> list[ast.stmt]:
    """The rounds of ``row``, whose scans split the body of ``loop`` into parts."""
    lane_var = cast("ast.Name", loop.target).id
    several = row.rounds > 1
    base = new_var("scan_base")
    # The lanes of the loop are those of all rounds.
    place: dict[str, str] = {}
    if several:
        place[row.index_var] = f"{base} + cutlass.Int32({lane_var})"
        if row.mask_var is not None:
            packet = f"{lane_var} // {row.width} * {row.width}"
            place[row.mask_var] = f"{base} + cutlass.Int32({packet}) < {row.size}"
    parts: list[list[ast.stmt]] = [[]]
    order: list[PacketScan] = []

    def statements(texts: Iterable[str]) -> list[ast.stmt]:
        return [cast("ast.stmt", statement_from_string(text)) for text in texts]

    for stmt in loop.body:
        if (mark := _marked(stmt)) is not None:
            scan = scans[mark[0]]
            order.append(scan)
            parts[-1] += statements([f"{scan.values}.append({ast.unparse(mark[1])})"])
            parts.append(statements(scan.finish))
            continue
        name = cast("ast.Name", stmt.targets[0]).id if is_name_assign(stmt) else None
        if name in place:
            (stmt,) = statements([f"{name} = {place[name]}"])
        elif several and (
            lane_var in ReadWrites.from_ast(stmt).reads
            or any(
                isinstance(node, ast.Attribute) and node.attr == "append"
                for node in ast.walk(stmt)
            )
        ):
            raise _refuse("keeps a value for each lane of every round")
        parts[-1].append(stmt)
    kept = _keep_across_parts(parts, lane_var, new_var)
    out: list[ast.stmt] = []
    if several:
        step = f"{row.index_type}({row.round_var}) * {row.threads * row.run}"
        out += statements([f"{base} = {row.base_var} + {step}"])
    for index, lanes in enumerate(parts):
        lists = [*kept[index].values()]
        if index < len(order):
            lists.append(order[index].values)
        out += statements(f"{name} = []" for name in lists)
        lanes += statements(
            f"{held}.append({name})" for name, held in kept[index].items()
        )
        sweep = _clone_lane_loop_with_body(loop, cast("list[ast.AST]", lanes))
        sweep.iter = cast(
            "ast.expr", expr_from_string(f"cutlass.range_constexpr({row.run})")
        )
        out.append(sweep)
        if index < len(order):
            out += _fold_the_run(order[index], row.run)
    if not several:
        return out
    rounds = cast(
        "ast.For",
        statement_from_string(f"for {row.round_var} in range({row.rounds}):\n    pass"),
    )
    rounds.body = out
    return [rounds]


def _fold_the_run(scan: PacketScan, run: int) -> list[ast.stmt]:
    """The prefixes of a thread's values of a round, and what lies ahead of them."""
    lines = [*scan.fold_next, f"{scan.prefixes}.append({scan.fold})"]
    rest = "\n".join(f"    {line}" for text in lines for line in text.split("\n"))
    return [
        cast("ast.stmt", statement_from_string(text))
        for text in (
            f"{scan.fold} = {scan.values}[0]",
            f"{scan.prefixes} = [{scan.fold}]",
            f"for {scan.position} in cutlass.range_constexpr(1, {run}):\n{rest}",
            *scan.across,
        )
    ]


def _writes(stmt: ast.stmt) -> Iterable[str]:
    return ReadWrites.from_ast(stmt).writes


def _is_address(value: ast.expr) -> bool:
    """Whether ``value`` calls nothing but conversions and the coordinates of a thread, as
    an address does: it is computed again where it is read (the packets of a store need the
    index in their own loop)."""
    return all(
        not isinstance(node, ast.Call)
        or ast.unparse(node.func)
        in ("cutlass.Int32", "cute.arch.thread_idx", "cute.arch.block_idx")
        for node in ast.walk(value)
    )


def _keep_across_parts(
    parts: list[list[ast.stmt]], lane_var: str, new_var: Callable[[str], str]
) -> list[dict[str, str]]:
    """Bring back, at the head of every part, what it reads of the parts before it.
    Returns the trace-time lists that each part keeps such values in, by the name of the
    value."""
    writers = Counter(
        name for part in parts for stmt in part for name in set(_writes(stmt))
    )
    kept: list[dict[str, str]] = [{} for _ in parts]
    for index in range(1, len(parts)):
        needed: set[str] = set()
        for stmt in reversed(parts[index]):
            needed -= set(_writes(stmt))
            needed |= set(ReadWrites.from_ast(stmt).reads)
        head: list[ast.stmt] = []
        for before in range(index - 1, -1, -1):
            for position in range(len(parts[before]) - 1, -1, -1):
                stmt = parts[before][position]
                written = sorted(set(_writes(stmt)) & needed)
                needed -= set(written)
                if any(writers[name] > 1 for name in written):
                    raise _refuse("assigns a value twice")
                if written and is_name_assign(stmt) and _is_address(stmt.value):
                    head.append(_clone(stmt))
                    needed |= set(ReadWrites.from_ast(stmt.value).reads)
                    continue
                for name in written:
                    if name not in kept[before]:
                        kept[before][name] = new_var("scan_kept")
                    restore = f"{name} = {kept[before][name]}[{lane_var}]"
                    head.append(cast("ast.stmt", statement_from_string(restore)))
        parts[index][:0] = reversed(head)
    return kept
