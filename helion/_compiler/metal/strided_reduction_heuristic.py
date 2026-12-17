"""Seed, and default to, coalesced layouts for reductions over a strided axis."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch.fx import Node

from ...runtime.config import Config
from ..autotuner_heuristics.registry import AutotunerHeuristic
from ._constants import SIMD_WIDTH
from .backend import indexed_reduction_blocks
from .loop_counter import steps_fit_int

if TYPE_CHECKING:
    import sympy

    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR


_ADD = torch.ops.aten.add.Tensor
_SUB = torch.ops.aten.sub.Tensor
_MUL = torch.ops.aten.mul.Tensor
_CONVERT = torch.ops.prims.convert_element_type.default
#: Index computations that keep the values they address.
_AFFINE_RESHAPES = frozenset(
    (
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.expand.default,
    )
)
#: Integer casts that keep an address's value: the same type, or widened.
_KEEPING_CASTS = frozenset(
    (
        (torch.int32, torch.int32),
        (torch.int64, torch.int64),
        (torch.int32, torch.int64),
    )
)
#: Nodes one address may visit before the walk gives up.
_AFFINE_NODE_BUDGET = 32


class MetalStridedReductionHeuristic(AutotunerHeuristic):
    """Thread the contiguous output axis of a strided reduction; walk the
    reduced axis privately in each thread.

    A reduction over an axis that is not the unit-stride one (a column sum
    of a row-major tensor, the per-channel statistics of a channels-last
    activation) with threads on the reduced axis makes each SIMD instruction
    read lanes a whole row apart, and a collective combines them per tile.
    With threads on the contiguous axis instead, each SIMD group reads one
    contiguous run per element, each thread accumulates its own column, and
    no thread exchanges values with another.  The seed is also the default.
    """

    name = "metal_strided_reduction"
    backend = "metal"
    promote_seed_to_default = True

    #: Threads across the contiguous axis, one element each.
    THREADS = (32, 64, 128)
    #: Rows each thread walks per iteration of a reduction loop.
    LOOP_TILES = (64, 32)
    #: The fewest threadgroups a seed may leave for the GPU's cores.
    MIN_GROUPS = 64
    # One seed: seeds are measured before the default, and a bounded search
    # measures only the first few, so more layouts of this one family would
    # take the default's and the search's share (one channels-last BatchNorm
    # pass ran 1.6x slower than the default's neighbourhood found).

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return bool(cls.get_seed_configs(env, device_ir))

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        from ..device_ir import ForLoopGraphInfo

        spec = env.config_spec
        if (
            not env.settings.static_shapes
            or spec.matmul_facts
            or spec.reduction_loops
            or len(device_ir.grid_block_ids) != 1
        ):
            return []
        (grid,) = device_ir.grid_block_ids
        loops = [g for g in device_ir.graphs if isinstance(g, ForLoopGraphInfo)]
        if not loops or any(len(g.block_ids) != 1 for g in loops):
            return []
        loop_ids = {g.block_ids[0] for g in loops}
        axes = set(grid) | loop_ids
        if (
            loop_ids & set(grid)
            or set(spec.block_sizes.valid_block_ids()) != axes
            or set(spec.num_threads.valid_block_ids()) != axes
        ):
            return []
        fact = spec.reduction_kernel_fact
        if (
            fact is None
            or not fact.reductions
            or any(r.block_id not in loop_ids for r in fact.reductions)
            # Metal keeps no private lanes for an argmax-style reduction.
            or indexed_reduction_blocks(device_ir)
        ):
            return []
        contiguous = cls._contiguous_grid_axis(env, device_ir, grid, loop_ids)
        if contiguous is None:
            return []
        blocks = {item.block_id: item for item in spec.block_sizes}
        extent = blocks[contiguous].size_hint
        others = [axis for axis in grid if axis != contiguous]
        programs = math.prod(blocks[axis].size_hint for axis in others)
        # The first layout that fits: wider thread counts and shorter steps
        # are fallbacks for an axis or loop whose fragment excludes the first.
        for threads in cls.THREADS:
            if threads > 1 << (extent - 1).bit_length():
                break
            tiles = -(-extent // threads)
            # Leave at most a quarter of the lanes idle in the last tile,
            # and enough threadgroups to occupy the GPU.
            if 4 * extent < 3 * tiles * threads or programs * tiles < cls.MIN_GROUPS:
                continue
            for rows in cls.LOOP_TILES:
                sizes = {contiguous: threads, **dict.fromkeys(others, 1)}
                for axis in loop_ids:
                    sizes[axis] = min(
                        rows, 1 << (blocks[axis].size_hint - 1).bit_length()
                    )
                # A loop's counter is a signed int: no step past INT_MAX.
                if all(
                    (bounds := blocks[axis]._fragment(spec)).low
                    <= sizes[axis]
                    <= bounds.high
                    for axis in axes
                ) and steps_fit_int(
                    device_ir, {axis: sizes[axis] for axis in loop_ids}
                ):
                    return [
                        Config(
                            block_sizes=[sizes[b.block_id] for b in spec.block_sizes],
                            num_threads=[
                                threads if b.block_id == contiguous else 1
                                for b in spec.num_threads
                            ],
                            num_warps=max(1, threads // SIMD_WIDTH),
                        )
                    ]
        return []

    @staticmethod
    def _contiguous_grid_axis(
        env: CompileEnvironment,
        device_ir: DeviceIR,
        grid: list[int],
        loop_ids: set[int],
    ) -> int | None:
        """The grid axis every large access walks with unit stride, when no
        large access walks a loop axis with unit stride (that is a row
        reduction's contiguous reduced axis) and every access's address is
        affine in the tile indices (no gather).  A small access (a per-channel
        vector, a per-row scale) is read the same by many threads and may
        take any layout."""
        accesses = _access_strides(env, device_ir)
        if not accesses:
            return None
        largest = max(numel for numel, _strides in accesses)
        found: int | None = None
        for numel, strides in accesses:
            if 8 * numel < largest:
                continue
            if any(strides.get(axis) == 1 for axis in loop_ids):
                return None
            unit = [axis for axis in grid if strides.get(axis) == 1]
            if len(unit) != 1 or found not in (None, unit[0]):
                return None
            found = unit[0]
        return found


def _access_strides(
    env: CompileEnvironment, device_ir: DeviceIR, *, skip_unread: bool = False
) -> list[tuple[int, dict[int, int]]] | None:
    """Each load, store and atomic as the elements its tensor holds and the
    element stride its address takes along each block: a tile subscript, or
    an affine sum of tile indices (a split reduction's flattened
    ``x + 512 * r + 1048064 * y`` into a 1-D view), each term times the
    subscripted dimension's stride.  None when an address is anything else
    (a gather, a modulo, a loaded or loop-carried index) or an access reaches
    memory through device pointers; with ``skip_unread``, such an access is
    left out instead, and the others still read."""
    # Imported here: device_ir imports the backends while it is initialized.
    from ...language.memory_ops import load
    from ..device_ir import ReductionLoopGraphInfo
    from ..loop_dependency_checker import memory_write_target

    walk = _AffineWalk(env, device_ir)
    accesses: list[tuple[int, dict[int, int]]] = []
    for info in device_ir.graphs:
        if isinstance(info, ReductionLoopGraphInfo):
            continue  # the rolled form repeats the grid body's accesses
        for node in info.graph.nodes:
            if node.op != "call_function":
                continue
            if node.target is load:
                target = node.args[0]
            elif (target := memory_write_target(node)) is None:
                continue
            # The argument, not an alias of it: ``_new_var``'s fake tensor is an
            # ``empty_like``, which can change the argument's strides.
            memory = walk.memory(target)
            if memory is None and node.target is load and walk.index_value(target):
                continue  # ``tile.index[None, :]``: a value, not memory
            access = _read_access(env, walk, memory, node.args[1])
            if access is None:
                if skip_unread:
                    continue
                return None
            accesses.append(access)
    return accesses


def _read_access(
    env: CompileEnvironment, walk: _AffineWalk, memory: Node | None, index: object
) -> tuple[int, dict[int, int]] | None:
    """One access's elements and strides (``_access_strides``); None where
    it names no argument (``memory`` None: a computed value, or a stack
    tensor's ``(tensor_like, dev_ptrs)``) or its address is not affine."""
    if memory is None:
        return None
    fake = memory.meta.get("val")
    if not isinstance(fake, torch.Tensor) or not isinstance(index, (list, tuple)):
        return None
    subscripts = [k for k in index if k is not None]
    if len(subscripts) != fake.ndim:
        return None
    strides: dict[int, int] = {}
    numel = 1
    for dim, subscript in enumerate(subscripts):
        stride = env.size_hint(fake.stride(dim))
        if stride:
            numel *= env.size_hint(fake.size(dim))
        terms = walk.terms(subscript)
        if terms is None:
            return None
        for block, coefficient in terms.items():
            strides[block] = strides.get(block, 0) + coefficient * stride
    return numel, strides


class _AffineWalk:
    """Read an address as integer coefficients of tile indices plus a
    constant.  Block-size symbols resolve through ``env.block_sizes``:
    ``env.resolve_block_id`` needs the host function, which is not current
    while heuristics run."""

    def __init__(self, env: CompileEnvironment, device_ir: DeviceIR) -> None:
        # Imported here: device_ir imports the backends while it is
        # initialized.
        from ...language import tile_ops
        from ...language import view_ops
        from ...language._tracing_ops import _host_tensor
        from ...language._tracing_ops import _new_var
        from ...language._tracing_ops import _phi
        from ...language.memory_ops import load
        from ..device_ir import ForLoopGraphInfo
        from ..device_ir import NodeArgsGraphInfo

        self.host_tensor = _host_tensor
        self.phi = _phi
        self.for_loop_info = ForLoopGraphInfo
        self.node_args_info = NodeArgsGraphInfo
        self.new_var = _new_var
        self.load = load
        self.symbols: dict[sympy.Basic, int] = {
            info.symbol(): info.block_id for info in env.block_sizes
        }
        self.graphs = {info.graph: info for info in device_ir.graphs}
        self.tile_index = tile_ops.tile_index
        self.subscript = view_ops.subscript
        #: A tile's begin, end, size, count and id: one value across its lanes.
        self.constants = frozenset(
            (
                tile_ops.tile_begin,
                tile_ops.tile_end,
                tile_ops.tile_block_size,
                tile_ops.tile_count,
                tile_ops.tile_id,
            )
        )

    def terms(self, value: object) -> dict[int, int] | None:
        """``value`` as ``{block_id: coefficient}``, or None when it is not
        affine in the tile indices."""
        terms: dict[int, int] = {}
        pending: list[tuple[object, int]] = [(value, 1)]
        visits = 0
        while pending:
            visits += 1
            if visits > _AFFINE_NODE_BUDGET:
                return None
            item, scale = pending.pop()
            if isinstance(item, int):
                continue  # a constant offset
            if not isinstance(item, Node) or (node := self._resolve(item)) is None:
                return None
            if (block := self._tile_block(node)) is not None:
                terms[block] = terms.get(block, 0) + scale
                continue
            target, args = node.target, node.args
            if node.op != "call_function" or node.kwargs:
                return None  # ``alpha=`` scales an add
            if target in self.constants:
                continue
            if (
                target is self.tile_index
                or target in _AFFINE_RESHAPES
                or (
                    # ``index[None, :]``, which a captured index reads as a
                    # load of itself: the same values in another shape.
                    (
                        target is self.subscript
                        or (target is self.load and self.index_value(args[0]))
                    )
                    and len(args) >= 2
                    and isinstance(args[1], (list, tuple))
                    and all(k is None or k == slice(None) for k in args[1])
                    and all(a is None for a in args[2:])
                )
                or (
                    target is _CONVERT
                    and len(args) == 2
                    and (_dtype(args[0]), args[1]) in _KEEPING_CASTS
                )
            ) and args:
                pending.append((args[0], scale))
            elif target in (_ADD, _SUB) and len(args) == 2:
                sign = 1 if target is _ADD else -1
                pending.extend(((args[0], scale), (args[1], sign * scale)))
            elif target is _MUL and len(args) == 2:
                factor, operand = args
                if not isinstance(factor, int):
                    factor, operand = operand, factor
                if not isinstance(factor, int):
                    return None
                pending.append((operand, scale * factor))
            else:
                return None
        return {block: c for block, c in terms.items() if c}

    def memory(self, target: object) -> Node | None:
        """The kernel argument in memory that a load's or store's ``target``
        names, through aliases; None for a value the kernel computed."""
        if not isinstance(target, Node) or (node := self._resolve(target)) is None:
            return None
        if node.op == "call_function" and node.target is self.host_tensor:
            return node
        return None

    def index_value(self, target: object) -> bool:
        """Whether a load's ``target`` is a tile's index, which a loop body
        reads as a load of itself (``tile.index[None, :]``)."""
        return self._resolves_to(target, self.tile_index)

    def _resolves_to(self, target: object, op: object) -> bool:
        if not isinstance(target, Node) or (node := self._resolve(target)) is None:
            return False
        return node.op == "call_function" and node.target is op

    def _resolve(self, node: Node) -> Node | None:
        """``node`` through the names that alias it (``_new_var``) and, for a
        placeholder of a loop body, to the value the enclosing graph passes
        in; None for a value the loop carries (its start would stand for
        every iteration) or a capture of another control-flow graph."""
        seen: set[Node] = set()
        while True:
            if node in seen:
                return None
            seen.add(node)
            if node.op == "call_function" and node.target is self.new_var:
                if not node.args or not isinstance(node.args[0], Node):
                    return None
                node = node.args[0]
                continue
            if node.op != "placeholder":
                return node
            info = self.graphs.get(node.graph)
            if not isinstance(info, self.node_args_info):
                return node
            if not isinstance(info, self.for_loop_info):
                return None
            outer = info.placeholder_to_outer_arg(node)
            if any(
                user.target is self.phi and user.args[0] is outer
                for user in outer.users
            ):
                return None
            node = outer

    def _tile_block(self, node: Node) -> int | None:
        """The block a tile subscript or a block-size symbol node stands for."""
        meta = node.meta.get("tile_with_offset")
        if isinstance(meta, dict) and isinstance(block := meta.get("block_id"), int):
            return block  # its offset is a constant term
        value = node.meta.get("val")
        if isinstance(value, torch.SymInt):
            return self.symbols.get(value.node.expr)
        return None


def _dtype(value: object) -> torch.dtype | None:
    fake = value.meta.get("val") if isinstance(value, Node) else None
    return fake.dtype if isinstance(fake, torch.Tensor) else None
