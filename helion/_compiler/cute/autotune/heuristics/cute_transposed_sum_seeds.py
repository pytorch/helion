from __future__ import annotations

from typing import TYPE_CHECKING
from typing import NamedTuple

from ....._utils import next_power_of_2
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ...emitters.lane_packets import _CUTE_VECTOR_UNROLL_CARRIER
from ...lane_memory_order import unversioned_aot_holds_the_code
from ...lane_memory_order import unversioned_aot_holds_the_code_of
from ...staged_stores import PACKET_BYTES
from .cute import _seq_config_list

if TYPE_CHECKING:
    from .....autotuner.config_spec import ConfigSpec
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


class _Axes(NamedTuple):
    """The tile along which some tensors of a sum are contiguous, the dim of the
    sum, the bytes of an element of the tensors along either of them, and whether
    each of the slices along the sum is whole packets, from one on."""

    tile: int
    summed: int
    columns: dict[str | None, int]
    rows: dict[str | None, int]
    rows_in_packets: bool


class CuteTransposedSumSeedsHeuristic(AutotunerHeuristic):
    """Seeds for a sum over a slice of tensors laid out along different axes,

        for tile_y, tile_x in hl.tile([Y, X]):
            total = torch.sum(a[tile_y, tile_x, :] * b[tile_y, tile_x, :], -1)

    with ``b`` contiguous along ``tile_x``. A block copies its part of ``b`` to
    shared memory in packets (``cute_staged_load``) and loads the other tensors
    in packets along the axis that most of them have in common.

    The search alone does not get there. It needs one row of ``tile_y`` in a
    block, below the floor of its block sizes, and staging, packets and threads
    that fit each other: the full search of an RMS norm of fp8 values divided by
    transposed fp32 ones ends at 176 us with these seeds and at 205 without them
    (GB300).
    """

    name = "cute_transposed_sum"
    backend = "cute"
    priority = 119

    # A block is a quarter of a cache line of the transposed tensor wide, a half or a
    # whole one, and has 4, 8 or 16 warps.
    LINE_BYTES = 128
    LINE_PARTS = (4, 2, 1)
    BLOCK_THREADS = (128, 256, 512)
    # With the packets along ``tile_x`` a thread holds one of 8 bytes, and a pass of the
    # sum is an element for each of the threads along it, 32 at least.
    TILE_PACKET_BYTES = 8
    TILE_CHUNK = 32

    @classmethod
    def _axes(cls, spec: ConfigSpec) -> _Axes | None:
        if not spec.cute_transposed_sum_sites or not spec.supports_config_key(
            "cute_staged_load"
        ):
            return None
        reduced = spec.reduction_block_ids
        grid = spec.block_sizes.valid_block_ids()
        if len(reduced) != 1:
            return None
        (summed,) = reduced
        # The bytes of an element of each tensor that is contiguous along a tile,
        # by tile, and of those contiguous along the sum, with the blocks of their
        # dims.
        columns: dict[int, dict[str | None, int]] = {}
        rows: dict[str | None, tuple[list[int | None], int]] = {}
        in_packets = True
        for op in spec.memory_op_facts:
            # A slice has no block in its subscript. Another dim of the extent of
            # the sum has one, though its size names the same block.
            blocks = [
                summed if block is None and size_block == summed else block
                for block, size_block in zip(
                    op.subscript_block_ids, op.indexed_block_ids, strict=False
                )
            ]
            if (
                op.dtype is None
                or summed not in blocks
                or 1 not in op.subscript_strides
            ):
                continue
            unit = blocks[op.subscript_strides.index(1)]
            itemsize = op.dtype.itemsize
            if unit == summed:
                rows[op.tensor_name] = blocks, itemsize if itemsize in (2, 4) else 4
                extent = op.subscript_extents[blocks.index(summed)]
                in_packets = in_packets and all(
                    size * itemsize % PACKET_BYTES == 0
                    for size in (extent, *op.subscript_strides)
                    if size != 1
                )
            elif unit is not None and unit in grid:
                # The image takes no other dtype.
                if op.dtype in _CUTE_VECTOR_UNROLL_CARRIER:
                    columns.setdefault(unit, {})[op.tensor_name] = itemsize
        if len(columns) != 1:
            return None
        ((tile, staged),) = columns.items()
        beside = {name: size for name, (blocks, size) in rows.items() if tile in blocks}
        return _Axes(tile, summed, staged, beside, in_packets) if beside else None

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls._axes(env.config_spec) is not None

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
        spec = env.config_spec
        axes = cls._axes(spec)
        # An unversioned AOT bundle launches the code for inputs at any address, where
        # the packets that fill the image may not be aligned, a stage's with its
        # kernel's. A cache of such bundles that takes the binding later has the seeds
        # ranked again.
        if axes is None or unversioned_aot_holds_the_code(env):
            return []
        spec.seeds_rest_on_addresses = True
        tile, summed = axes.tile, axes.summed
        columns = spec.block_sizes.block_id_lookup(tile).size_hint
        rows = int(env.block_sizes[summed].numel)
        orders = {
            item.block_id: [
                item.block_ids.index(tile),
                *(i for i, block in enumerate(item.block_ids) if block != tile),
            ]
            for item in spec.loop_orders
            if tile in item.block_ids
        }

        def seed(
            wide: int,
            across: int,
            along: int,
            widths: dict[int, int],
            chunk: int,
            **options: object,
        ) -> Config:
            values: dict[str, object] = {
                "block_sizes": _seq_config_list(
                    spec.block_sizes,
                    dict.fromkeys(spec.block_sizes.valid_block_ids(), 1) | {tile: wide},
                ),
                "num_threads": _seq_config_list(
                    spec.num_threads,
                    dict.fromkeys(spec.num_threads.valid_block_ids(), 1)
                    | {tile: across, summed: along},
                ),
                "cute_vector_widths": _seq_config_list(
                    spec.cute_vector_widths,
                    dict.fromkeys(spec.cute_vector_widths.valid_block_ids(), 1)
                    | widths,
                ),
                # The next block takes the next columns: it reads on in the rows
                # of the transposed tensor.
                "loop_orders": _seq_config_list(spec.loop_orders, orders),
                "reduction_loops": _seq_config_list(
                    spec.reduction_loops, {summed: chunk}
                ),
                "cute_staged_load": True,
            }
            return Config.from_dict(values | options)

        reloads = (
            {
                "cute_reduction_reloads": _seq_config_list(
                    spec.cute_reduction_reloads, {summed: "register"}
                )
            }
            if spec.cute_reduction_reloads
            else {}
        )
        # In a pass a thread adds up eight elements of its slice where a dtype along the
        # sum has two bytes, or else four: a packet of that dtype, or value by value
        # where the slices do not start and end with one. Left open, the pass of 256
        # threads that hold 16 columns would have 64 values, four for each of the 16
        # threads along the sum (``normalize_reduction_threads``), and in place of
        #     packet = cute.arch.load(a.iterator + ..., vector8)
        # every value of bf16 its own load. A LayerNorm that is stored in both layouts
        # (bf16 [1024, 196, 768]) then takes 470 us instead of 173 (GB300).
        packet = PACKET_BYTES // min(axes.rows.values())
        longest = next_power_of_2(rows)
        widths = {summed: packet} if axes.rows_in_packets else {}
        line = cls.LINE_BYTES // min(axes.columns.values())
        # An image that does not fit into a block is not built. The shape stays: the
        # sum of products of fp32 [261, 79, 1302] is fastest in one that has none.
        shapes = [
            (line // part, threads)
            for threads in cls.BLOCK_THREADS
            for part in cls.LINE_PARTS
            if line // part < 2 * columns
        ]
        along_sum = [
            seed(wide, wide, along, widths, along * packet, **reloads)
            for wide, threads in shapes
            for along in (threads // wide,)
            if 1 < along <= longest // packet
        ]
        if not spec.cute_strided_reduction_sites:
            # The search varies ``cute_vloop_sink`` only where an input is
            # contiguous along a tile. A seed would open it at some extents and not
            # at others (``multi_shape_optional_fields``).
            return along_sum
        width = cls.tile_packets(axes)
        along_tile = [
            seed(
                wide,
                wide // width,
                along,
                {tile: width},
                max(cls.TILE_CHUNK, along),
                cute_lane_unroll=8,
                cute_vloop_sink=True,
            )
            for wide, threads in shapes
            for along in (threads * width // wide,)
            if along <= longest
        ]
        # Packets for the tensors that are more, the others through the image.
        if len(axes.columns) > len(axes.rows):
            return [*along_tile, *along_sum]
        return [*along_sum, *along_tile]

    @classmethod
    def tile_packets(cls, axes: _Axes) -> int:
        """The columns of a transposed tensor that a thread loads at once."""
        return max(1, cls.TILE_PACKET_BYTES // min(axes.columns.values()))


def sums_without_an_image(spec: ConfigSpec) -> tuple[dict[str, object], ...]:
    """What a search has to change together to go from a seed with the image to the
    form without one, in packets along the tile (``HeuristicPolicy.bundles``).

    From a seed with packets along the tile the search gets there by
    ``cute_staged_load`` alone. From one with packets along the sum no step alone
    helps: without the image each thread loads the transposed tensor value by value,
    and as long as the image takes that tensor, packets along the tile are none. The
    search still has to find the threads, as a packet needs all its columns in one
    thread. With ``autotune_effort="quick"``, which goes on from the best seed, it ended
    at 24.6 us, where a search without the seeds ends at 19.4: the same blocks and
    threads without the image (fp32 [1652, 235, 46] times bf16, GB300).
    """
    axes = CuteTransposedSumSeedsHeuristic._axes(spec)
    if (
        axes is None
        or unversioned_aot_holds_the_code_of(spec)
        or not spec.cute_strided_reduction_sites
    ):
        return ()
    width = CuteTransposedSumSeedsHeuristic.tile_packets(axes)
    return (
        {
            "cute_staged_load": False,
            "cute_vloop_sink": True,
            "cute_lane_unroll": 8,
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths,
                dict.fromkeys(spec.cute_vector_widths.valid_block_ids(), 1)
                | {axes.tile: width},
            ),
        },
    )
