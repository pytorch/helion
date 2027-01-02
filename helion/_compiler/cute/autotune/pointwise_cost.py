"""What a pointwise loop over several axes runs with when nobody searched: the one of its
seeds that a model of the launch takes for the fastest.

The reference tile gives each thread one element of [32, 32], and the lanes of a warp follow
the first axis.  A load of ``x[i, j]`` touches 32 rows then: 32 cache lines for 128 bytes.
In ``x[i, j] + y[j, i].T`` one operand pays for it in either order of the loop.  The seeds
of a search have better tiles (packets along a row, lanes that share one, several steps a
thread), for other kernels others.  What tells them apart is how many cache lines they touch,
how many blocks they launch and how often a thread waits for its loads.

Role: analysis (section 6 of ``../README.md``).
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import itertools
import math
import operator
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple
from typing import cast

import torch

from ....exc import InvalidConfig
from ...per_thread_planning import demote_auto_thread_axes
from ...per_thread_planning import shrink_auto_thread_counts
from ..companion_config import PACKET_BYTES
from ..loop_launch_config import outside_the_kernel
from ..reduction_lanes import WARP_THREADS
from ..state import cute_env_state
from .heuristics.cute_launch_bounds import POINTWISE_DEFAULT_CAPABILITIES
from .heuristics.cute_launch_bounds import POINTWISE_DEFAULT_ELEMENTS
from .heuristics.cute_launch_bounds import tile_is_modelled

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ....autotuner.config_spec import ConfigSpec
    from ....autotuner.config_spec import MemoryOpFact
    from ....runtime.config import Config
    from ....runtime.kernel import BoundKernel
    from ...compile_environment import CompileEnvironment
    from ...device_ir import DeviceIR


_CACHE_LINE = 128
_MAX_THREADS = 1024
# What an SM holds at once: blocks, and threads of 32 registers.
_RESIDENT_BLOCKS = 32
_RESIDENT_THREADS = 2048
# Microseconds on a GB300, fitted to 2276 launches of 267 random kernels: the launch itself,
# each cache line that an SM serves, and each block.
_LAUNCH = 2.85
_LINE = 4.3e-4
_BLOCK = 3.5e-4
# Each trip of a thread's loop over its elements waits for loads: from the L2 cache, or
# from memory where the tensors are larger than that.
_TRIP = 0.04
_TRIP_FROM_MEMORY = 0.4
_CACHED_BYTES = 48 << 20
# The bytes of such tensors that arrive in a microsecond, those that the cache keeps too.
_MEMORY_BYTES = 9.7e6
# The model is right to about 10% for half of the launches, and orders those of one kernel
# better than that.  It has to promise this much for another tile, or for tiles of all axes.
_GAIN = 1.05
# What the seeds that it can judge set.  It knows no staged loads, no clusters, and no
# launch ahead of the end of the kernel before.
_MODELLED = frozenset(
    {
        "block_sizes",
        "cute_lane_layouts",
        "cute_lane_unroll",
        "cute_proven_bounds",
        "cute_vector_widths",
        "cute_vloop_sink",
        "flatten_loops",
        "load_eviction_policies",
        "loop_orders",
        "num_threads",
    }
)


class _Axes(NamedTuple):
    """The tiles of a loop, in their order, and then the axes that it takes whole."""

    blocks: tuple[int, ...]
    extents: tuple[int, ...]
    # What a block has of each whole axis: its elements and the lanes past their end.
    whole: tuple[int, ...]


@dataclass(frozen=True)
class _Access:
    """A load or a store: the bytes of an element, the elements between two places that are
    next to each other along each axis of the loop, and whether the axes of the tensor are
    those of the loop, in their order and as long."""

    size: int
    strides: tuple[int, ...]
    fits_loop: bool = True


@dataclass(frozen=True)
class _Launch:
    """How a config runs a loop: ``blocks`` of ``threads``, each of which takes ``steps``
    elements in loops of which ``unroll`` trips are one.  ``widths`` has the elements of a
    packet along each axis, ``lanes`` the place of the first element of each lane of a warp,
    and ``flat`` the axes of a flattened tile, the slowest one first, with the steps of the
    flat offset along them."""

    blocks: int
    threads: int
    steps: int
    widths: tuple[int, ...]
    unroll: int
    lanes: tuple[tuple[int, ...], ...]
    flat: tuple[tuple[int, int], ...] = ()


def _axes(env: CompileEnvironment) -> _Axes | None:
    """The axes of a pointwise loop, or None where the length of one is not static.  (No loop
    with whole slices, ``x[i, :]``, has its config chosen here: ``tile_is_modelled``.)"""
    spec = env.config_spec
    tiles = {block.block_id: block.size_hint for block in spec.block_sizes}
    whole = {}
    for item in spec.num_threads:
        for block in item.block_ids:
            if block not in tiles:
                size = env.block_sizes[block].size
                if not isinstance(size, (int, torch.SymInt)) or (
                    (extent := env.static_kernel_tensor_extent(size)) is None
                ):
                    return None
                whole[block] = extent
    return _Axes(
        (*tiles, *whole),
        (*tiles.values(), *whole.values()),
        tuple(map(env.backend.static_rdim_size, whole.values())),
    )


def _expressions(device_ir: DeviceIR) -> dict[torch.fx.Node, int]:
    """A number for each operation of a kernel, the same one for two that are written the
    same: those of ``x[i, j] * x[i, j]``, which the compiler loads once, and those of the
    graphs that a loop with whole slices has one more of for each slice."""
    numbers: dict[object, int] = {}
    found: dict[torch.fx.Node, int] = {}

    def written(value: object) -> object:
        if isinstance(value, torch.fx.Node):
            return found.get(value, value)
        if isinstance(value, slice):
            return (slice, *map(written, (value.start, value.stop, value.step)))
        if isinstance(value, (list, tuple)):
            return tuple(map(written, value))
        return type(value), value

    for info in device_ir.graphs:
        for node in info.graph.nodes:
            if node.op == "call_function":
                text = (
                    node.target,
                    written(node.args),
                    tuple((key, written(value)) for key, value in node.kwargs.items()),
                )
                found[node] = numbers.setdefault(text, len(numbers))
    return found


def _accesses(device_ir: DeviceIR, axes: _Axes) -> list[_Access] | None:
    """The loads and stores of a kernel, or None where one takes a part of an axis or finds
    its address in memory."""
    from ...device_ir import MEMORY_OP_FACT_META

    found = {}
    tiles = len(axes.blocks) - len(axes.whole)
    # (Whole slices of one length are one axis.)
    whole = dict(zip(axes.extents[tiles:], axes.blocks[tiles:], strict=True))
    for node, number in _expressions(device_ir).items():
        ops: tuple[MemoryOpFact, ...] = node.meta.get(MEMORY_OP_FACT_META, ())
        for op in ops:
            if op.dtype is None or op.loaded_index_block_ids:
                return None
            strides = dict.fromkeys(axes.blocks, 0)
            dims = []
            for block, stride, scale, extent in zip(
                op.subscript_block_ids,
                op.subscript_strides,
                op.subscript_index_scales,
                op.subscript_extents,
                strict=True,
            ):
                if block is None:
                    block = whole.get(extent)
                if block in strides:
                    strides[block] += stride * scale
                elif extent != 1:
                    return None
                dims.append((block, extent))
            found[number] = _Access(
                op.dtype.itemsize,
                tuple(strides.values()),
                # (A plain number among the indexes has no entry.)
                op.ndim == len(dims)
                and dims == [*zip(axes.blocks, axes.extents, strict=True)],
            )
    return list(found.values())


def _launch(spec: ConfigSpec, config: Config, axes: _Axes) -> _Launch:
    blocks, extents, whole = axes
    sizes = [*config.block_sizes, *whole]
    tiles = blocks[: len(config.block_sizes)]

    def given(key: str) -> list[Any]:
        return cast("list[Any]", config.config.get(key) or [])

    threads = [
        spec.num_threads.config_get(given("num_threads"), block, 0) for block in blocks
    ]
    widths = [
        spec.cute_vector_widths.config_get(given("cute_vector_widths"), block, 1)
        for block in blocks
    ]
    strided = [
        spec.cute_lane_layouts.config_get(given("cute_lane_layouts"), block, "blocked")
        == "strided"
        for block in blocks
    ]
    order = spec.loop_orders.config_get_for_tile(given("loop_orders"), tiles)
    order = [*(order or range(len(tiles))), *range(len(tiles), len(blocks))]
    # The axes that each axis of the threads walks, the fastest one first: one, or all of a
    # flattened tile, whose last block has the packets and the layout.
    walks: list[tuple[int, ...]] = [(axis,) for axis in order]
    if spec.flatten_loops.config_get(given("flatten_loops"), blocks[0], False):
        last = len(tiles) - 1
        walks[: len(tiles)] = [tuple(reversed(order[: len(tiles)]))]
        widths[order[last]], strided[order[last]] = widths[last], strided[last]
        for axis in order[:last]:
            widths[axis] = 1
    else:
        # As the planner has it: three axes of threads at most, and 1,024 threads.
        demote_auto_thread_axes(
            threads,
            3,
            lambda axis, count: 1 not in (sizes[axis], count),
            lambda _: True,
        )
        shrink_auto_thread_counts(sizes, threads, _MAX_THREADS)
    split, number, packets = [], 1, [1] * len(blocks)
    for walk in walks:
        size = math.prod(sizes[axis] for axis in walk)
        # (The threads given for the axes of a flattened tile are factors of one number.)
        counts = [threads[axis] or sizes[axis] for axis in walk]
        count = min(math.prod(counts), size, _MAX_THREADS)
        each, fastest = size // count, walk[0]
        if each % widths[fastest] == 0:
            packets[fastest] = widths[fastest]
        # From a thread to the next: what it takes, or one packet of that.
        split.append(
            (walk, count, each, packets[fastest] if strided[fastest] else each)
        )
        number *= math.ceil(math.prod(extents[axis] for axis in walk) / size)
    total = math.prod(count for _walk, count, _each, _step in split)
    lanes = []
    # (The first axis is the fastest one of the threads.)
    for lane in range(min(total, WARP_THREADS)):
        rest, place = lane, [0] * len(blocks)
        for walk, count, _each, step in split:
            rest, at = divmod(rest, count)
            at *= step
            for axis in walk[:-1]:
                at, place[axis] = divmod(at, extents[axis])
            place[walk[-1]] = at
        lanes.append(tuple(place))
    return _Launch(
        number,
        total,
        math.prod(each for _walk, _count, each, _step in split),
        tuple(packets),
        cast("int", config.config.get("cute_lane_unroll") or 1),
        tuple(lanes),
        tuple(
            (axis, math.prod(extents[faster] for faster in walks[0][:at]))
            for at, axis in enumerate(walks[0])
        )[::-1]
        if len(walks[0]) > 1
        else (),
    )


def _loads(launch: _Launch, access: _Access) -> tuple[float, int]:
    """How often a thread loads or stores, and how many elements at once."""
    flat = launch.flat
    # A flattened tile has packets for tensors with the axes of the loop alone, and walks
    # the axes in their order then.
    fits = access.fits_loop and flat == tuple(sorted(flat))
    # (no gaps between the rows)
    dense = (
        bool(flat) and fits and all(access.strides[axis] == step for axis, step in flat)
    )
    for axis, width in enumerate(launch.widths):
        whole = min(PACKET_BYTES, width * access.size)
        if (
            width > 1
            and access.strides[axis] == 1
            # Where the tensor has gaps, a flattened tile finds the row of each packet, if
            # the rows of the loop have whole ones.
            and (not flat or dense or (fits and flat[-2][1] % width == 0))
            # Rows that start inside a packet are read by elements, except by a flat offset
            # into a tensor without gaps.
            and (
                dense
                or all(
                    stride * access.size % whole == 0
                    for other, stride in enumerate(access.strides)
                    if other != axis
                )
            )
        ):
            return launch.steps / (whole // access.size), whole // access.size
    # One value serves all elements of a packet along an axis that the tensor lacks.  A packet
    # of a flattened tile may go on into the next row, and loads it for each element.
    shared = [
        width
        for width, stride in zip(launch.widths, access.strides, strict=True)
        if stride == 0 and not flat
    ]
    return launch.steps / max(shared, default=1), 1


def _lines(launch: _Launch, access: _Access) -> float:
    """The cache lines that a warp touches in all steps of its threads."""
    times, packet = _loads(launch, access)
    lines = set()
    for lane in launch.lanes:
        start = access.size * sum(map(operator.mul, lane, access.strides))
        lines |= {
            start // _CACHE_LINE,
            (start + packet * access.size - 1) // _CACHE_LINE,
        }
    return times * len(lines)


def launch_microseconds(
    spec: ConfigSpec, config: Config, axes: _Axes, accesses: Sequence[_Access]
) -> float:
    """What the model takes a launch with ``config`` for."""
    launch = _launch(spec, config, axes)
    held = math.ceil(launch.blocks / spec.num_sm)
    at_once = max(1, min(_RESIDENT_BLOCKS, _RESIDENT_THREADS // launch.threads))
    waves = math.ceil(held / at_once)
    warps = max(launch.threads / WARP_THREADS, 1)
    lines = held * warps * sum(_lines(launch, access) for access in accesses)
    moved = sum(
        access.size
        * math.prod(e for e, s in zip(axes.extents, access.strides, strict=True) if s)
        for access in accesses
    )
    # (The loads of one trip wait together.)
    trips = max(_loads(launch, access)[0] for access in accesses) / launch.unroll
    serve, trip = lines * _LINE, _TRIP
    if moved >= _CACHED_BYTES:
        serve, trip = max(serve, moved / _MEMORY_BYTES), _TRIP_FROM_MEMORY
    return _LAUNCH + launch.blocks * _BLOCK + serve + waves * trips * trip


def unsearched_pointwise_default(
    env: CompileEnvironment, device_ir: DeviceIR
) -> Config | None:
    """The seed of a pointwise loop over several axes that the model takes for the fastest,
    or None where it does not promise enough or where another tile may compute something
    else (``CutePointwiseVecHeuristic.tiles_are_free``)."""
    spec = env.config_spec
    if not (tile_is_modelled(env) and cute_env_state(env).pointwise_tiles_are_free):
        return None
    # An unversioned AOT bundle launches its code for inputs at any address, and keeps the
    # default that loads single elements.
    spec.seeds_rest_on_addresses = True
    if spec.unversioned_aot_code:
        return None
    axes = _axes(env)
    if axes is None or math.prod(axes.extents) < POINTWISE_DEFAULT_ELEMENTS:
        return None
    accesses = _accesses(device_ir, axes)
    if accesses is None:
        return None
    reference = spec.autotune_reference_config().config
    configs = [spec.default_config()]
    for seed in spec.compiler_seed_configs:
        with contextlib.suppress(InvalidConfig):
            configs.append(spec.normalized_config({**reference, **seed.config}))
    known = [
        all(key in _MODELLED or reference.get(key) == value for key, value in given)
        for given in (config.config.items() for config in configs)
    ]
    if not known[0]:
        return None
    configs = list(itertools.compress(configs, known))
    times = [launch_microseconds(spec, config, axes, accesses) for config in configs]
    best = min(times)
    if times[0] < _GAIN * best:
        return None
    return configs[times.index(best)]


def starts_over_all_axes(
    bound: BoundKernel[Any], tiled: BoundKernel[Any], config: dict[str, object]
) -> bool:
    """Whether a pointwise loop that nobody tunes runs over tiles of all axes, as the kernel
    ``tiled`` with ``config`` (``memory_order_tiles.py``), and not as it is written.

    Loops that start from the reference tile take less than a quarter of the time so, 85
    random ones on average.  The seeds of packets along whole rows are good defaults
    (``CutePointwiseVecHeuristic``): a loop that starts from one leaves it where the model
    takes the other form for faster.  On GB300 these are 89 of 111 loops (63 random ones, and
    three sums and multiples of rows at 16 sizes each), which run 1.22 times as fast on
    average; 8 of them take over 5% longer."""
    env = bound.env
    spec = env.config_spec
    axes = _axes(env)
    if (
        spec.target_device_capability not in POINTWISE_DEFAULT_CAPABILITIES
        or axes is None
        or math.prod(axes.extents) < POINTWISE_DEFAULT_ELEMENTS
    ):
        return False
    if (
        spec.compiler_default_config is None
        or not cute_env_state(env).pointwise_tile_is_default
    ):
        return True
    written = spec.default_config()
    times = []
    for kernel, default in ((bound, written), (tiled, type(written).from_dict(config))):
        with outside_the_kernel(), kernel.env:
            axes = _axes(kernel.env)
            assert kernel.host_function is not None
            if (
                axes is None
                or (accesses := _accesses(kernel.host_function.device_ir, axes)) is None
            ):
                return False
            times.append(
                launch_microseconds(kernel.config_spec, default, axes, accesses)
            )
    return times[0] >= _GAIN * times[1]
