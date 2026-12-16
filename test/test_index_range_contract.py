"""The index evaluator's contract, checked by enumeration (a test, not a checker).

A kernel lowers once, at its example call. The claims it makes hold for every
call its binding serves, so they are checked at several: the example, each int
argument at -3, 0 and 1 and, under dynamic shapes, each input size at 0, 1 and
3 past the example (one value at a time). At each, the tile-dependency
oracle's evaluator gives the values each index takes in every iteration of
every loop (``tile_dependency_oracle``), and:

- every footprint the barrier walk reads (``_Proofs.dims``) contains the
  in-bounds indices of its access;
- every pair of accesses the walk calls apart (``_apart``) touches no byte in
  common in the iterations its claim covers: one iteration; or, for an access
  a loop issued earlier, any values of the loops it varies, two iterations of
  its loop differing on the loop's coordinates while it is still running;
- every division the sign proofs lower plainly (``_can_simplify_div``) divides
  nonnegative values by one positive integer, in every lane;
- every span of a memory op (``memory_op_spans``, the tile-dependency
  analysis's ``TileAccess.spans``) contains the in-bounds indices each task
  takes along its dimension and, for an access without an explicit mask, is
  exactly them;
- every scalar relation the tile-dependency analysis calls nondecreasing
  (``_scalar_relation_is_nondecreasing``: a key's task order, a prefix's
  bound) is a total function of its source points whose value never
  decreases from one point to the next.
"""

from __future__ import annotations

import collections
import math
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import sympy
import torch
from torch._inductor.virtualized import V

from . import test_barrier_hazards as hazards
from . import test_cartesian_grid_codegen as signs
from .test_tile_dependency_oracle import CASES
import helion
from helion._compiler import loop_dependency_checker as ldc
from helion._compiler import tile_dependency as td
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.compile_environment import FixedBlockSizeSource
from helion._compiler.device_function import DeviceFunction
from helion._compiler.device_ir import ForLoopGraphInfo
from helion._compiler.device_ir import _root_loop_begin_and_step
from helion._compiler.device_ir import control_flow_child_graph_ids
from helion._compiler.host_function import HostFunction
from helion._compiler.triton.overrides import HelionTritonOverrides
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEager
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing import skipUnlessCudaBuilt
from helion._testing import tile_dependency_oracle as oracle
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cuda_metadata_trace
import helion.language as hl
from helion.language import _tracing_ops


class _Values(oracle._Evaluator):
    """The oracle's evaluator over one lowering's graphs, with the begins of
    the loops around one access and the blocks whose masks codegen gives it."""

    def __init__(
        self, contract: _Contract, graphs: list, loops: dict, masks: object
    ) -> None:
        super().__init__(contract.points, contract.hints, contract.block, loops, masks)
        self.graph_info = {info.graph: info for info in graphs}
        self.carried = td.loop_carried(graphs)


class _Contract:
    def __init__(
        self, hints: dict, runtime: oracle._Runtime, config: helion.Config
    ) -> None:
        self.hints, self.runtime, self.config = hints, runtime, config
        self.failures: list[str] = []
        self.checked: collections.Counter[str] = collections.Counter()
        self.graphs: list | None = None

    def block(self, block_id: int) -> int:
        return self.blocks[block_id]

    def setup(self, graphs: list) -> None:
        """The instance: block sizes, every loop's trip count, the points."""
        if self.graphs is graphs:
            return
        env = CompileEnvironment.current()
        self.blocks = {}
        for info in env.block_sizes:
            source = info.block_size_source
            try:
                self.blocks[info.block_id] = info.from_config_int(self.config)
            except Exception:
                if isinstance(source, FixedBlockSizeSource):
                    self.blocks[info.block_id] = oracle.integer(
                        source.value, self.hints
                    )
        device_ir = HostFunction.current().device_ir
        loops = {b for ids in device_ir.grid_block_ids for b in ids}
        loops.update(
            b
            for info in graphs
            if isinstance(info, ForLoopGraphInfo)
            for b in info.block_ids
        )
        self.counts = {}
        for b in sorted(loops):
            extent = oracle.integer(env.block_sizes[b].size, self.hints)
            if self.blocks[b] == 0:
                raise oracle.Skip("a grid step of 0 (no valid call)")
            self.counts[b] = max(0, -(-extent // self.blocks[b]))
        axes = tuple(self.counts)
        total = math.prod(self.counts.values())
        if total > 1 << 14:
            raise oracle.Skip(f"{total} points")
        if total == 0:
            raise oracle.Skip("no task runs")
        grids = np.meshgrid(*(np.arange(self.counts[b]) for b in axes), indexing="ij")
        self.points = oracle.Points(
            axes,
            tuple(self.counts[b] for b in axes),
            {
                b: g.reshape(-1).astype(np.int64)
                for b, g in zip(axes, grids, strict=True)
            },
            total,
            {},
        )
        self.parent = {
            child: (info.graph_id, node)
            for info in graphs
            for node in info.graph.nodes
            for child in control_flow_child_graph_ids(node)
        }
        self.roots = {}
        for phase in device_ir.phases:
            for root, node in zip(phase.roots, phase.root_nodes, strict=True):
                self.roots[device_ir.root_ids[root]] = (root, node)
        self.values_of: dict[object, _Values] = {}
        self.graphs = graphs

    def values(self, node: torch.fx.Node) -> _Values:
        """The evaluator of ``node``'s graph: the begins of its own loops."""
        graph_id = next(
            info.graph_id for info in self.graphs if info.graph is node.graph
        )
        if graph_id in self.values_of:
            return self.values_of[graph_id]
        loops: dict[int, tuple[object, object] | None] = {}
        current = graph_id
        while current in self.parent:
            current, call = self.parent[current]
            if _tracing_ops.is_for_loop_target(call.target):
                info = self.graphs[call.args[0]]
                for b, begin, end in zip(
                    info.block_ids, call.args[1], call.args[2], strict=True
                ):
                    loops.setdefault(b, (begin, end))
        if current in self.roots:
            root, node_ = self.roots[current]
            block_ids = HostFunction.current().device_ir.grid_block_ids[root]
            bounds = _root_loop_begin_and_step(node_.iter)
            if bounds is not None and bounds[0] is not None and bounds[1] is None:
                info = bounds[0]._type_info
                begins = [info] if len(block_ids) == 1 else info.unpack()
                for b, begin in zip(block_ids, begins, strict=True):
                    loops.setdefault(b, (begin.proxy(), None))
        parents = {child: parent for child, (parent, _call) in self.parent.items()}
        masks = td.loop_blocks(self.graphs, graph_id, parents)
        self.values_of[graph_id] = _Values(self, self.graphs, loops, masks)
        return self.values_of[graph_id]

    def concrete(self, expression: sympy.Expr, values: _Values) -> np.ndarray:
        env: dict[sympy.Symbol, object] = {}
        names = {
            td.block_symbol(info.block_id).name: info.block_id
            for info in CompileEnvironment.current().block_sizes
        }
        for symbol in sympy.sympify(expression).free_symbols:
            name = str(symbol)
            axis = next(
                (b for b in self.counts if td.coordinate_axis_symbol(b) == symbol), None
            )
            if axis is not None:
                env[symbol] = self.points.coordinates[axis]
            elif name.startswith("origin_"):
                env[symbol] = values.bounds(int(name[7:]))[0]
            elif name.startswith("count_"):
                env[symbol] = self.counts[int(name[6:])]
            elif name in names:
                env[symbol] = self.blocks[names[name]]
            else:
                env[symbol] = next(v for s, v in self.hints.items() if str(s) == name)
        return np.asarray(oracle.evaluate(expression, env))

    def bytes(self, node: torch.fx.Node) -> list[np.ndarray]:
        access = SimpleNamespace(node=node, owner_rank=None)
        with mock.patch.object(oracle, "_access_node", lambda access: access.node):
            layout = oracle.access_layout(access, self.hints, self.runtime)
            found, _exact = oracle.task_bytes(
                access, self.points, layout, self.values(node)
            )
        return found

    def fail(self, what: str) -> None:
        self.failures.append(what)

    # ---- the three contracts
    def dims(self, node: torch.fx.Node, dims: tuple, graphs: list) -> None:
        self.setup(graphs)
        values = self.values(node)
        index = (
            node.args[1] if isinstance(node.args[1], (list, tuple)) else [node.args[1]]
        )
        positions = [
            sizes
            for entry, sizes in zip(index, td.index_position_sizes(index), strict=True)
            if entry is not None
        ]
        index = [entry for entry in index if entry is not None]
        fake = node.args[0].meta["val"]
        for position, item in enumerate(dims):
            if item.kind == "data":
                continue
            entry, sizes = (
                (index[position], positions[position])
                if position < len(index)
                else (slice(None), None)
            )
            size = oracle.integer(fake.size(position), self.hints)
            found = oracle._entry_values(values, entry, size, sizes)
            if found is None:
                continue
            actual, lanes = oracle._full(found)
            lanes = lanes & (actual >= 0) & (actual < size)
            end = item.hi if item.cap is None else sympy.Min(item.hi, item.cap)
            lo, end = (
                oracle._aligned(
                    np.broadcast_to(self.concrete(e, values), (self.points.count,)),
                    actual.ndim - 1,
                )
                for e in (item.lo, end)
            )
            if not np.all(~lanes | ((actual >= lo) & (actual < end))):
                self.fail(
                    f"{node.name} dim {position}: {item} misses {actual[lanes & ((actual < lo) | (actual >= end))][:4]}"
                )
            self.checked["dims"] += 1

    def apart(
        self, earlier: ldc._Access, later: ldc._Access, proofs: ldc._Proofs
    ) -> None:
        self.setup(proofs.graphs)
        varying = proofs.varying(earlier.loop)
        varying = (
            set(self.counts) if varying is None else set(varying) & set(self.counts)
        )
        held = set(self.counts) - varying if earlier.stale else set(self.counts)
        moved = earlier.stale and earlier.loop and not earlier.finished
        first, second = self.bytes(earlier.node), self.bytes(later.node)
        coords = self.points.coordinates
        loop = [b for b in earlier.loop or () if b in coords]
        groups = collections.defaultdict(list)
        for p in range(self.points.count):
            groups[tuple(int(coords[b][p]) for b in sorted(held))].append(p)
        for group in groups.values():
            # Every byte ``earlier`` touches in the group, and its task.
            touched = np.concatenate([first[p] for p in group])
            order = np.argsort(touched, kind="stable")
            touched = touched[order]
            owner = np.concatenate(
                [np.full(first[p].size, p, np.int64) for p in group]
            )[order]
            for q in group:
                # The tasks whose bytes ``later`` at ``q`` touches too.
                lo = np.searchsorted(touched, second[q], "left")
                count = np.searchsorted(touched, second[q], "right") - lo
                start = np.repeat(lo - np.cumsum(count) + count, count)
                met = owner[start + np.arange(start.size)]
                met = met if earlier.stale else met[met == q]
                if moved:  # the same iteration of the loop is not this claim's
                    other = [coords[b][met] != coords[b][q] for b in loop]
                    met = met[np.any(other, axis=0)] if other else met[:0]
                if met.size:
                    self.fail(
                        f"{earlier.node.name} at {met[0]} meets {later.node.name} at {q}"
                    )
                    return
        self.checked["apart"] += 1

    def spans(self, node: torch.fx.Node, spans: tuple, graphs: list) -> None:
        from helion.language import memory_ops

        self.setup(graphs)
        values = self.values(node)
        index = (
            node.args[1] if isinstance(node.args[1], (list, tuple)) else [node.args[1]]
        )
        positions = [
            sizes
            for entry, sizes in zip(index, td.index_position_sizes(index), strict=True)
            if entry is not None
        ]
        index = [entry for entry in index if entry is not None]
        fake = node.args[0].meta["val"]
        exact = (
            node.target in (memory_ops.load, memory_ops.store)
            and oracle._explicit_mask(node) is None
        )
        count = self.points.count
        for dim, span in enumerate(spans):
            if span is None:
                continue
            entry, sizes = (
                (index[dim], positions[dim])
                if dim < len(index)
                else (slice(None), None)
            )
            size = oracle.integer(fake.size(dim), self.hints)
            found = oracle._entry_values(values, entry, size, sizes)
            if found is None:
                self.fail(f"{node.name} dim {dim}: {span} of a data index")
                continue
            actual, lanes = oracle._full(found)
            lanes = (lanes & (actual >= 0) & (actual < size)).reshape(count, -1)
            actual = actual.reshape(count, -1)

            def per_task(expression: object) -> np.ndarray:
                found = self.concrete(sympy.sympify(expression), values)
                return np.broadcast_to(found, (count,)).astype(np.int64)

            lo = per_task(span.offset)
            if span.axis is not None:
                if span.axis not in self.counts:
                    self.fail(f"{node.name} dim {dim}: {span} moves with no loop")
                    continue
                lo = lo + self.points.coordinates[span.axis] * per_task(span.size)
            hi = lo + per_task(span.size)
            if span.end is not None:
                hi = np.minimum(hi, per_task(span.end))
            for task in range(count):
                seen = np.unique(actual[task][lanes[task]])
                if seen.size and (seen[0] < lo[task] or seen[-1] >= hi[task]):
                    self.fail(
                        f"{node.name} dim {dim}: {span} at {task} is [{lo[task]}, "
                        f"{hi[task]}) but takes {seen[:4]}..{seen[-1]}"
                    )
                    break
                want = np.arange(max(lo[task], 0), min(hi[task], size))
                if exact and not np.isin(want, seen).all():
                    self.fail(
                        f"{node.name} dim {dim}: {span} at {task} is [{lo[task]}, "
                        f"{hi[task]}) but misses {want[~np.isin(want, seen)][:4]}"
                    )
                    break
            self.checked["spans"] += 1

    def monotone(self, relation: td.CoordinateRelation) -> None:
        (axis,) = relation.source_domain.axis_order
        symbol = td.coordinate_axis_symbol(axis)
        extent = oracle.integer(relation.source_domain.size_expr, self.hints)
        values = np.zeros(extent, dtype=np.int64)
        seen = np.zeros(extent, dtype=np.int64)
        for piece in relation.pieces:
            ((_axis, begin, end, step),) = piece.source_bounds_items
            ((_target, value, _end, _step),) = piece.target_ranges
            points = np.arange(
                oracle.integer(begin, self.hints),
                oracle.integer(end, self.hints),
                step,
                dtype=np.int64,
            )
            found = oracle.evaluate(value, {**self.hints, symbol: points})
            values[points] = np.broadcast_to(found, points.shape)
            seen[points] += 1
        if (seen != 1).any():
            self.fail(f"nondecreasing {relation}: points covered {seen.tolist()}")
        elif (np.diff(values) < 0).any():
            self.fail(f"nondecreasing {relation}: values {values.tolist()}")
        self.checked["monotone"] += 1

    def division(self, node: torch.fx.Node) -> None:
        self.setup(DeviceFunction.current().codegen.codegen_graphs)
        values = self.values(node)
        for operand, positive in ((node.args[0], False), (node.args[1], True)):
            # Every lane divides, past a loop's end too.
            seen, _inside = oracle._full(values.value(operand))
            if positive and (np.unique(seen).size > 1 or (seen < 1).any()):
                self.fail(f"{node.name}: divisor {np.unique(seen)[:4]}")
            if not positive and (seen < 0).any():
                self.fail(f"{node.name}: dividend {seen.min()}")
        self.checked["division"] += 1


def _calls(bound, args) -> dict[str, tuple[object, ...]]:
    """The calls to check besides the example, one symbol of its binding
    varied at a time: an int argument to -3, 0 and 1; an input size (every
    dimension it is) to 0, 1 and 3 past the example. A specialized symbol is
    a key, not a variable."""
    fixed = bound.env.specialized_vars
    calls: dict[str, tuple[object, ...]] = {}
    sizes: dict[sympy.Symbol, list[tuple[int, int]]] = collections.defaultdict(list)
    for i, (fake, arg) in enumerate(zip(bound.fake_args, args, strict=False)):
        if isinstance(fake, torch.SymInt) and type(arg) is int:
            if (symbol := fake._sympy_()).is_Symbol and symbol not in fixed:
                for value in (-3, 0, 1):
                    if value != arg:
                        calls[f"{symbol}={value}"] = (*args[:i], value, *args[i + 1 :])
        elif isinstance(fake, torch.Tensor) and isinstance(arg, torch.Tensor):
            for d, size in enumerate(fake.size()):
                if isinstance(size, torch.SymInt):
                    symbol = size._sympy_()
                    if symbol.is_Symbol and symbol not in fixed:
                        sizes[symbol].append((i, d))
    for symbol, places in sizes.items():
        example = args[places[0][0]].size(places[0][1])
        for value in (0, 1, example + 3):
            shapes = {
                i: [
                    value if (i, d) in places else n
                    for d, n in enumerate(args[i].size())
                ]
                for i, _d in places
            }
            if all(_fits(args[i], shape) for i, shape in shapes.items()):
                call = list(args)
                for i, shape in shapes.items():
                    call[i] = args[i].new_zeros(shape)
                calls[f"{symbol}={value}"] = tuple(call)
    return calls


def _fits(tensor: torch.Tensor, shape: list[int]) -> bool:
    """Whether a varied input stays small enough to allocate: an empty
    example beside a dimension of 2**32 (a wide grid's begin) would take tens
    of GB once the empty dimension is 1 or 3."""
    return math.prod(shape) * tensor.element_size() <= 1 << 30


def _serves(bound, args, call) -> bool:
    """Whether the binding of ``args`` serves ``call`` (after lowering, which
    may add guards on input sizes)."""
    kernel = bound.kernel
    return kernel._base_specialization_key(call) == kernel._base_specialization_key(
        args
    ) and all(fact(call) == fact(args) for fact in bound._guarded_input_facts())


class _Checked:
    """The claims of one lowering, checked at every call its binding serves."""

    def __init__(self, contracts: dict[str, _Contract]) -> None:
        self.failures = [
            f"{label}: {failure}"
            for label, contract in contracts.items()
            for failure in contract.failures
        ]
        self.checked: collections.Counter[str] = collections.Counter()
        for contract in contracts.values():
            self.checked.update(contract.checked)
        self.calls = list(contracts)


def _contract(kernel, args, config=None, megakernel=False) -> _Checked:
    """Lower ``kernel`` for ``args`` (block sizes 16 unless ``config``; 1 for
    "rows") and check every claim at each call ``_calls`` gives the binding
    serves; ``megakernel``: roots a cross-loop schedule orders."""
    nondecreasing = td._scalar_relation_is_nondecreasing
    monotone: list[td.CoordinateRelation] = []

    def nondecreasing_hook(relation: td.CoordinateRelation) -> bool:
        found = nondecreasing(relation)
        if found:
            monotone.append(relation)
        return found

    with (
        cuda_metadata_trace() if megakernel else cpu_render_target(),
        mock.patch.object(td, "_scalar_relation_is_nondecreasing", nondecreasing_hook),
    ):
        bound = cpu_bind(kernel, args)
        default = bound.config_spec.default_config().config
        block = 1 if config == "rows" else 16
        config = None if config == "rows" else config
        merged = helion.Config(
            **{
                **default,
                "block_sizes": [block] * len(default.get("block_sizes", [])),
                **(config or {}),
            }
        )
        calls = {"example": args, **_calls(bound, args)}
        contracts = {
            label: _Contract(
                *oracle.instance_values(bound, args, None if call is args else call),
                merged,
            )
            for label, call in calls.items()
        }
        dims, apart, divides = (
            ldc._Proofs.dims,
            ldc._apart,
            HelionTritonOverrides._can_simplify_div,
        )

        def checked(what, run):
            for contract in contracts.values():
                try:
                    run(contract)
                except (oracle.Skip, oracle._DataDependent) as skip:
                    contract.checked[f"skipped {what}: {skip}"[:70]] += 1

        def dims_hook(self, node, branches=()):
            found = dims(self, node, branches)
            # The values enumerated are those of the branch the run takes: a
            # footprint under assigned branches (``_Evaluator.branches``) is
            # checked through the pairs it calls apart instead.
            if found is not None and not branches:
                checked("dims", lambda c: c.dims(node, found, self.graphs))
            return found

        def apart_hook(earlier, later, proofs):
            found = apart(earlier, later, proofs)
            if found:
                checked("apart", lambda c: c.apart(earlier, later, proofs))
            return found

        def divides_hook():
            found = divides()
            if found:
                node = V.current_node
                checked("division", lambda c: c.division(node))
            return found

        with (
            mock.patch.object(ldc._Proofs, "dims", dims_hook),
            mock.patch.object(ldc, "_apart", apart_hook),
            mock.patch.object(
                HelionTritonOverrides, "_can_simplify_div", staticmethod(divides_hook)
            ),
        ):
            bound.to_code(merged)
        for relation in monotone:
            checked("monotone", lambda c, r=relation: c.monotone(r))
        # Every memory op's spans, as the tile-dependency analysis takes them.
        with bound.env, bound.host_function:
            graphs = bound.host_function.device_ir.graphs
            evaluator = td.kernel_evaluator(fold=False)
            for info in graphs:
                for node in info.graph.nodes:
                    source = node.args[0] if node.args else None
                    if node.op != "call_function" or not isinstance(
                        source, torch.fx.Node
                    ):
                        continue
                    fake = source.meta.get("val")
                    if not isinstance(fake, torch.Tensor):
                        continue
                    found, _data = td.memory_op_spans(
                        evaluator, node, [sympy.sympify(size) for size in fake.size()]
                    )
                    if any(found):
                        checked(
                            "spans", lambda c, n=node, f=found: c.spans(n, f, graphs)
                        )
        return _Checked(
            {
                label: contract
                for label, contract in contracts.items()
                if label == "example" or _serves(bound, args, calls[label])
            }
        )


def _below_zero_ids(out: torch.Tensor) -> None:
    for g in hl.grid(out.size(0)):
        lanes = hl.arange(16)
        for t in hl.tile(-64, 0, block_size=16):
            out[g, t.index + 64] = (lanes * 0 + t.id) // 3


def _down_a_grid(out: torch.Tensor, step: int) -> None:
    for g in hl.grid(out.size(0)):
        lanes = hl.arange(4)
        for i in hl.grid(63, -65, step):
            out[g, (i + 64) * 4 + lanes] = (lanes + i) // 3


def _shared_block_begins(out: torch.Tensor) -> None:
    block = hl.register_block_size(16, 16)
    for g in hl.grid(out.size(0)):
        for t in hl.tile(-64, 0, block_size=block):
            out[g, t.index + 64] = t.index // 3
        for t in hl.tile(64, 128, block_size=block):
            out[g, t] = t.index // 5


def _root_and_loop_share_a_block(out: torch.Tensor) -> None:
    block = hl.register_block_size(16, 16)
    for t in hl.tile(-64, 0, block_size=block):
        out[0, t.index + 64] = t.index // 3
    for g in hl.grid(4):
        for later in hl.tile(64, 128, block_size=block):
            out[g + 1, later] = later.index // 5


def _mirrors_a_rolled_row(x: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        row = x[tile, :]
        columns = hl.arange(x.size(1))
        x[tile, :] = hl.load(x, [tile, (x.size(1) - 1) - columns]) * 2.0 + row
    return x


def _bool_divides(out: torch.Tensor) -> None:
    for g in hl.grid(out.size(0)):
        lanes = hl.arange(16)
        flag = (lanes - 20).to(torch.bool).to(torch.int32)
        out[g, lanes] = (flag - 3) // 2


def _splits(out: torch.Tensor, width: hl.constexpr) -> None:
    for t in hl.tile(out.size(1) // width):
        flat = hl.arange(t.block_size * width)
        out[0, t.begin * width + flat] = flat // width
        out[1, t.begin * width + flat] = flat % width


def _descending(out: torch.Tensor) -> None:
    for t in hl.tile(8):
        descending = torch.ops.prims.iota.default(
            8, start=7, step=-1, dtype=out.dtype, device=out.device, requires_grad=False
        )
        out[0, t] = t.index // 3
        out[1, t] = descending // t.block_size
        out[2, t] = (t.index % 5) // 3
        out[3, t] = descending % 3


def _hashes_rows(out: torch.Tensor) -> None:
    for t in hl.tile(out.size(0)):
        # The product wraps in 32 bits from row 2148 on.
        out[t] = (t.index * 1000003) % 64


def _subtracts_digits(out: torch.Tensor) -> None:
    for t in hl.tile(out.size(0), block_size=1):
        # ((i % 6) // 2) % 2 - (i // 2) % 2 is -1 at i = 6.
        out[t] = (((t.index % 6) // 2) % 2 - (t.index // 2) % 2) // 2


def _hashes_rows_widened(out: torch.Tensor) -> None:
    for t in hl.tile(out.size(0)):
        # The 32-bit product wraps before the 64-bit zero widens it.
        out[t] = ((t.index * 1000003 + t.index.to(torch.int64) * 0) // 7).to(out.dtype)


def _divides_a_grid_from_the_minimum(out: torch.Tensor) -> None:
    for g in hl.grid(out.size(0)):
        lanes = hl.arange(16)
        for i in hl.grid(-(2**31) + 16, 2**31 - 2**28, 2**28):
            # i + 2**31 - 16 wraps from iteration 8 on.
            out[g, lanes] = (lanes * 0 + i + 2**31 - 16) // 3


def _span_forms(out: torch.Tensor, flat: torch.Tensor) -> None:
    # Spans of every form: a new axis and a trailing dim, a dense run of two
    # tiles, halves, a tile id, a tile from 7, a tile clipped at 100 in 128.
    for t in hl.tile(100, block_size=16):
        out[None, 0, t] = hl.zeros([t, 4], dtype=torch.int32)[None, :, :] + 1
        flat[0, t.begin * 2 + hl.arange(32)] = t.id
        flat[1, t.index // 2] = t.id
        flat[2, (t.index + 1) // 2] = t.id
        flat[3, t.id] = t.id
    hl.barrier()
    for t in hl.tile(7, 100, block_size=16):
        out[1, t, :] = (t.index * 0)[:, None]
    hl.barrier()
    for g in hl.grid(8):
        out[2, g + 3, 1] = g


def _one_tile_rows(out: torch.Tensor) -> None:
    # One tile of 8 rows of 16: its loop keeps its coordinate.
    for t in hl.tile(8, block_size=8):
        out[t, :] = t.index[:, None]
    hl.barrier()
    for t in hl.tile(16, block_size=16):
        out[t, 0] = t.index


def _masked_lanes(out: torch.Tensor) -> None:
    # An iota a block sizes, in its loop of partial tiles: lanes past the
    # loop's end may run or not (pointer masks, a descriptor's box), no run;
    # a tile's indices clip at 100.
    for t in hl.tile(100, block_size=64):
        out[0, t.begin + hl.arange(t.block_size)] = t.index
        out[1, hl.arange(t.block_size)] = t.index
        out[2, t.index - t.begin] = t.index


_GLOBAL_BLOCK = 32


def _global_block(out: torch.Tensor) -> None:
    # A module-level block size is a constant of the kernel's definition.
    for t in hl.tile(out.size(0), block_size=_GLOBAL_BLOCK):
        out[t] = t.index


def _windows(
    x: torch.Tensor, width: hl.constexpr, offset: hl.constexpr, reverse: hl.constexpr
) -> torch.Tensor:
    """Each consumer task's nested iterations read the producer's tiles of 16
    in its window of ``width`` tiles, ``offset`` elements in (the groups in
    reverse order with ``reverse``): the readiness keys of the producer's
    tiles are a floor of the tile, a scalar relation the schedule may call
    nondecreasing."""
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    groups = (n - offset) // (16 * width)
    for t in hl.tile(n, block_size=16):
        tmp[t] = x[t] + 1
    for g in hl.tile(groups, block_size=1):
        for k in hl.tile(width, block_size=1):
            group = g.begin + reverse * (groups - 1 - 2 * g.begin)
            base = offset + group * 16 * width + k.begin * 16
            out[base + hl.arange(16)] = hl.load(tmp, [base + hl.arange(16)]) * 2
    return out


def _ints(*shape: int) -> torch.Tensor:
    return torch.zeros(shape, dtype=torch.int32)


_static = lambda fn: helion.kernel(fn, static_shapes=True)  # noqa: E731


def _hazard_cases(
    prefix: str = "hazard:", static_shapes: bool = True
) -> dict[str, tuple[object, ...]]:
    """The barrier-hazard tests' kernels (both directions) as they render
    them: a row per program, a whole row per access."""
    cases = {}
    for test in (
        hazards.test_accesses_that_may_meet_follow_a_barrier,
        hazards.test_accesses_that_never_meet_take_no_barrier,
        hazards.test_a_sibling_loop_follows_one_barrier,
    ):
        for mark in test.pytestmark:
            for param in mark.args[1] if mark.name == "parametrize" else ():
                fn, args = (
                    (param[0], param[3]) if isinstance(param, tuple) else (param, ())
                )
                args = args or hazards._ARGS.get(fn, (torch.randn(32, 128),))
                cases[f"{prefix}{fn.__name__}"] = (
                    helion.kernel(fn, static_shapes=static_shapes),
                    args,
                    "rows",
                )
    return cases


def _sign_cases() -> dict[str, tuple[object, ...]]:
    """The sign tests' kernels: values the device's integers may wrap."""
    test = signs.test_a_division_of_a_value_the_device_may_wrap_keeps_its_sign
    return {
        f"sign:{fn.__name__}": (
            helion.kernel(fn, backend="triton", **{"static_shapes": True, **settings}),
            args,
            None,
        )
        for mark in test.pytestmark
        if mark.name == "parametrize"
        for fn, args, settings in mark.args[1]
    }


# name: (kernel, args, config)
_ADVERSARIAL = {
    "tile_id_below_zero": (_static(_below_zero_ids), (_ints(4, 64),), None),
    "symbolic_step_down": (_static(_down_a_grid), (_ints(2, 512), -1), None),
    "shared_block_begins": (_static(_shared_block_begins), (_ints(4, 128),), None),
    "root_and_loop_share": (
        _static(_root_and_loop_share_a_block),
        (_ints(8, 128),),
        None,
    ),
    "rolled_row": (
        _static(_mirrors_a_rolled_row),
        (torch.randn(4, 64),),
        {"reduction_loops": [16]},
    ),
    "bool_divides": (_static(_bool_divides), (_ints(4, 16),), None),
    "split_divides": (_static(_splits), (_ints(2, 256), 8), {"block_sizes": [4]}),
    "descending_divides": (_static(_descending), (_ints(4, 8),), {"block_sizes": [8]}),
    "wrapped_divides": (_static(_hashes_rows), (_ints(4096),), None),
    "digit_divides": (_static(_subtracts_digits), (_ints(64),), None),
    "widened_divides": (_static(_hashes_rows_widened), (_ints(4096),), None),
    "offset_grid_divides": (
        _static(_divides_a_grid_from_the_minimum),
        (_ints(2, 16),),
        None,
    ),
    # A tile's lanes past its loop's end, reshaped off the masked position.
    "reshaped_run": (
        _static(hazards._stores_reshaped_pairs_of_a_run),
        (torch.randn(4, 128),),
        {"block_sizes": [32]},
    ),
    "reshaped_tile": (
        _static(hazards._stores_reshaped_pairs_of_a_tile),
        (torch.randn(4, 128),),
        {"block_sizes": [32]},
    ),
    "tile_spread_over_a_block": (
        _static(hazards._stores_tiles_spread_over_a_block),
        (torch.randn(4, 128),) * 2,
        {"block_sizes": [64, 1]},
    ),
    "permuted_tile": (
        _static(hazards._stores_a_permuted_tile),
        (torch.randn(4, 128),) * 2,
        {"block_sizes": [1]},
    ),
    "tile_aligned_by_block": (
        _static(hazards._stores_a_tile_aligned_by_its_block),
        (torch.randn(32, 64),),
        None,
    ),
    "tile_beside_a_column": (
        _static(hazards._stores_a_tile_beside_a_column),
        (torch.randn(128, 32),),
        None,
    ),
    "pairs_past_a_short_row": (
        _static(hazards._stores_pairs_past_a_short_row),
        (torch.randn(4, 96),),
        None,
    ),
    "narrowed_tile": (
        _static(hazards._stores_a_narrowed_tile),
        (torch.randn(4, 384),),
        None,
    ),
    "wrapped_product_of_a_tile": (
        _static(hazards._stores_a_wrapped_product_of_a_tile),
        (torch.randn(2, 4096),),
        None,
    ),
    "wrapped_shift_of_a_tile": (
        _static(hazards._stores_a_wrapped_shift_of_a_tile),
        (torch.randn(512),),
        None,
    ),
    "squeezed_scalar": (
        _static(hazards._stores_through_a_squeezed_scalar),
        (torch.randn(64),),
        None,
    ),
    "span_forms": (
        _static(_span_forms),
        (_ints(3, 128, 4), _ints(4, 256)),
        None,
    ),
    "one_tile_rows": (_static(_one_tile_rows), (_ints(16, 4),), None),
    "masked_lanes": (_static(_masked_lanes), (_ints(3, 128),), None),
    "global_block": (_static(_global_block), (_ints(100),), None),
    **_hazard_cases(),
    **_sign_cases(),
}


# Under dynamic shapes one binding serves every size, 0 and 1 included. One
# hazard kernel does not lower there: the cross-loop dependency check asks for
# an hl.barrier() between its roots.
_DYNAMIC = {
    name: case
    for name, case in _hazard_cases("dynamic:", static_shapes=False).items()
    if name != "dynamic:_mirrors_its_tile_beside_a_root_sharing_its_block"
}


# Megakernels whose schedule calls scalar relations nondecreasing (or not):
# name: (kernel, args).
_MONOTONE = {
    f"windows:{width}x{offset}{'r' if reverse else ''}:{n}": (
        _static(_windows),
        (torch.randn(n), width, offset, reverse),
    )
    for width, offset, reverse, n in (
        (4, 0, 1, 256),
        (3, 0, 0, 240),
        (3, 0, 1, 240),
        (4, 32, 0, 288),
        (2, 0, 0, 256),
        (2, 16, 1, 272),
        (1, 0, 0, 128),
    )
}


# The oracle's cases at static shapes: a dynamic megakernel needs a fixed task
# capacity these do not have.
_ORACLE = sorted(n for n, case in CASES.items() if case[0].settings.static_shapes)


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not support barrier operations")
@skipIfRefEager("barriers are placed only in compiled mode")
@pytest.mark.parametrize(
    "name",
    sorted(_ADVERSARIAL)
    + sorted(_DYNAMIC)
    + sorted(_MONOTONE)
    + [f"oracle:{n}" for n in _ORACLE],
)
@skipUnlessCudaBuilt()
def test_every_claim_holds_on_the_enumerated_values(name: str) -> None:
    config = {"pid_type": "persistent_blocked", "cross_loop_pipeline": "static"}
    if name.startswith("oracle:"):
        kernel, args, _precision, _unchecked = CASES[name[7:]]
        contract = _contract(kernel, args, config, megakernel=True)
    elif name in _MONOTONE:
        contract = _contract(*_MONOTONE[name], config, megakernel=True)
    else:
        contract = _contract(*{**_ADVERSARIAL, **_DYNAMIC}[name])
    assert not contract.failures, (contract.failures, contract.checked)
