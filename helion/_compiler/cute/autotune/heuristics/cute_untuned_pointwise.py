"""The default of an untuned pointwise kernel.

With ``autotune_effort="none"`` a kernel runs its default config, which has
one warp per CTA. The cast of a weight before a matmul,

    for tile_x in hl.tile(4194304):
        out[tile_x] = w[tile_x].to(torch.bfloat16)

ran on 131072 CTAs of block_sizes=[32]: 67 us on a GB300. The seeds of a
search load vectors on 128 threads or more. block_sizes=[2048] on 256
threads takes 5.3 us.
"""

from __future__ import annotations

from collections import Counter
from math import prod
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch.fx import Node

from ....._utils import cdiv
from .....language import memory_ops
from .....runtime.config import Config
from ....rebound_dims import VIEW_TARGETS
from ...tcgen05.search_plan import TCGEN05_L2_SECTOR_BYTES

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .....autotuner.config_spec import ConfigSpec
    from .....autotuner.config_spec import MemoryOpFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR

MIN_THREADS = 128


def _updates_in_place(device_ir: DeviceIR) -> bool:
    """Whether the kernel accesses a tensor again that it writes, e.g.

        out[tile_y, tile_x] = out[tile_y, tile_x] + x[tile_y, tile_x]

    Where one thread runs several rows of the tile, code generation refuses
    the two accesses of ``out``. A search skips such a seed. A default that
    does not compile fails the call."""
    accesses: Counter[int] = Counter()
    written = set()
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            if (
                node.op != "call_function"
                or getattr(node.target, "__module__", None) != memory_ops.__name__
                or not isinstance(tensor := node.args[0], Node)
                or not isinstance(value := tensor.meta.get("val"), torch.Tensor)
            ):
                continue
            storage = value.untyped_storage()._cdata
            accesses[storage] += 1
            if node.target is not memory_ops.load:
                written.add(storage)
    return any(accesses[storage] > 1 for storage in written)


def _regroups_tile_axes(env: CompileEnvironment, device_ir: DeviceIR) -> bool:
    """Whether a reshape merges or splits axes of a tile, e.g.

        out[tile_y, :, :] = x[tile_y, :].reshape(tile_y, 8, 2)

    With threads along those axes, an element of the result can belong to
    another thread than the one that loaded it, which code generation refuses.
    A search skips such a seed. A default that does not compile fails the call.
    An axis of one element moves nothing:

        out[tile_y, :] = x[tile_y, :] * tile_y.index.reshape(tile_y, 1)"""

    def axes(node: Node) -> list[int | torch.SymInt]:
        shape = node.meta["val"].shape
        return [size for size in shape if not (isinstance(size, int) and size == 1)]

    for info in device_ir.graphs:
        for target in VIEW_TARGETS:
            for node in info.graph.find_nodes(op="call_function", target=target):
                before, after = axes(cast("Node", node.args[0])), axes(node)
                if len(before) != len(after) or not all(
                    map(env.known_equal, before, after)
                ):
                    return True
    return False


def _accesses_whole_sectors(
    spec: ConfigSpec, seed: Config, tensors: Sequence[MemoryOpFact]
) -> bool:
    """Whether the threads of a CTA access whole sectors of the L2 cache at
    once in every one of ``tensors``. In

        for tile_y, tile_x in hl.tile([4096, 1024]):  # num_threads [1, 256]
            out[tile_y, tile_x] = x[tile_y, tile_x] * 2

    each thread stores into another sector of ``out`` if ``out`` is contiguous
    along the rows. Every 32 bytes of it then take 8 or 16 stores."""
    # The threads and the packets are also those of loops inside the tile, each
    # list in an order of its own.
    threads = cast("list[int]", seed.config["num_threads"])
    widths = cast("list[int]", seed.config.get("cute_vector_widths") or [])
    at_once = {
        # A count of 0 is a thread per element of the tile.
        axis.block_id: (spec.num_threads.config_get(threads, axis.block_id, 1) or block)
        * spec.cute_vector_widths.config_get(widths, axis.block_id, 1)
        for axis, block in zip(spec.block_sizes, seed.block_sizes, strict=True)
    }
    flattened = cast("list[bool]", seed.config.get("flatten_loops") or [])
    for group in spec.flatten_loops:
        if spec.flatten_loops.config_get(flattened, group.block_ids[0], False):
            # Its threads run along the last axis.
            run = prod(at_once.get(block, 1) for block in group.block_ids)
            at_once.update(dict.fromkeys(group.block_ids, 1))
            at_once[group.block_ids[-1]] = run
    return all(
        at_once[block] * fact.dtype.itemsize
        >= min(extent * fact.dtype.itemsize, TCGEN05_L2_SECTOR_BYTES)
        for fact in tensors
        for block, stride, extent in zip(
            fact.subscript_block_ids,
            fact.subscript_strides,
            fact.subscript_extents,
            strict=True,
        )
        if fact.dtype is not None and stride == 1 and block in at_once
    )


def promote_pointwise_seed(
    env: CompileEnvironment, device_ir: DeviceIR, seeds: Sequence[Config]
) -> None:
    """Start an untuned pointwise kernel from a seed of at least 128 threads
    where no heuristic promoted a default: the first whose CTAs fill the
    device, or the one with the most CTAs.

    The first seed of the list can have one row per CTA. For an output of
    [100000, 3] that is block_sizes=[1, 4], which took 61 us on an H100
    against 1.9 for [128, 4]. A tuned kernel keeps its default: the search
    starts from the same seeds.

    Of those the first that accesses whole sectors of every tensor comes
    first, then the first that stores whole sectors. Without either the kernel
    keeps its default. The first seed can have all threads along the inputs.
    For a transposed bf16 output of [32, 384, 196] elements that took 22.8 us
    on a GB300 against 10.3 for the default. [1, 64, 64] on 8 x 16 threads
    takes 2.8."""
    spec = env.config_spec
    grid = spec.kernel_grid_fact
    if (
        env.settings.autotune_effort != "none"
        or not spec.pointwise_facts
        or spec.compiler_default_config is not None
        # The count of CTAs below is that of one grid.
        or (grid is not None and len(grid.roots) > 1)
        or _updates_in_place(device_ir)
        or _regroups_tile_axes(env, device_ir)
    ):
        return

    def grid_size(blocks: list[int]) -> int:
        return prod(
            cdiv(axis.size_hint, block)
            for axis, block in zip(spec.block_sizes, blocks, strict=True)
        )

    if grid_size(spec.autotune_reference_config().block_sizes) <= spec.num_sm:
        # A grid that runs at once keeps the default. It has at most a few
        # microseconds to gain: 3.5 to 1.2 us for 128 x 768 outputs (H100).
        return
    candidates: list[tuple[int, Config]] = []
    for seed in seeds:
        blocks = seed.config.get("block_sizes")
        threads = seed.config.get("num_threads")
        if (
            isinstance(blocks, list)
            and isinstance(threads, list)
            and len(blocks) == len(spec.block_sizes)
            # A count of 0 leaves its axis to one thread per element of a warp.
            and prod(count or 1 for count in threads) >= MIN_THREADS
        ):
            candidates.append((grid_size(blocks), seed))
    if not candidates:
        return
    # A tensor smaller than the tiled extents is read again and again.
    numel = spec.pointwise_facts[0].total_numel
    tensors = [f for f in spec.memory_op_facts if f.accessed_numel >= numel]
    outputs = [fact for fact in tensors if fact.kind == "store"]
    most = max(ctas for ctas, _ in candidates)
    best = next(
        (
            seed
            for facts in (tensors, outputs)
            for ctas, seed in candidates
            if ctas >= min(most, spec.num_sm)
            and _accesses_whole_sectors(spec, seed, facts)
        ),
        None,
    )
    if best is not None:
        values = dict(best.config)
        # PDL stays a decision of the base default.
        values.pop("cute_pdl", None)
        spec.compiler_default_config = Config.from_dict(values)
