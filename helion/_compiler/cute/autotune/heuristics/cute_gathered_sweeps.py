"""Seed of the sweeps that walk a grid cell by a gathered coordinate.

A kernel that takes a grid cell's statistics and then normalizes the cell
(a BatchNorm over a channel of a contiguous NCHW tensor in one kernel: the
channel's ``(n, h, w)`` elements are no dim of the tensor, so it walks them
in tile loops inside the grid's, through ``x_flat[(r // HW) * (C * HW) + c
* HW + r % HW]``) reduces beside a store through a computed coordinate
(``search_surface.reducing_gathered_store_sites``).  No heuristic seeds such
a kernel: its search starts from the default config, a thread to an element
of every tile, and from random configs, and ends by the basin its random
configs fall into.  Six cold searches of the BatchNorm over [128, 1024, 14,
14] bf16 on a GB300 ended on six layouts (64.5, 62.0, 60.4, 59.1, 54.2 and
44.4 us in one benchmark), the last of them at a layout of the seed's kind.

The seed, where the kernel has no other (``postprocess_seed_configs``), the
one seed and so the compiler's pick:

* One cell of each grid tile a CTA.
* ``SWEEP_THREADS`` threads on every sweep (a tile loop inside the grid's
  with a thread slot), ``SWEEP_LANES`` elements a thread a trip.
* A sweep that only loads gives a thread a run of neighbouring elements
  (``blocked`` lanes), four of them loaded ahead of their arithmetic
  (``cute_lane_unroll``) as one packet where the search offers them
  (``cute_unrolled_lane_packets``: the runs of a gathered flat index).
* A sweep that stores takes packets of ``PACKET_BYTES`` by its vector
  width (half of what a load takes at most: a plane of an odd number of
  four-element runs, 14 x 14, has no wider packet), a warp's packets side
  by side (``strided`` lanes); the unroll issues the four packets a thread
  has of each operand ahead of its stores.
* A trip's lanes share one compare with the sweep's bound
  (``cute_uniform_lane_compares``), and a sweep's sums are combined once,
  behind it (``cute_defer_tile_reduce``).  Where the kernel offers them:
  fp64 sums of narrower elements in integers (``cute_fixed_point_sums``)
  and the statistics behind the fold on the fold's owner lanes
  (``cute_owner_epilogue``).

Measured on that BatchNorm (GB300, the kernel alone, cold, outputs the same
bits throughout): the seed reads 43.8 to 44.6 us, and with one of its
choices changed: element loads in the sweep that sums 48.1 to 48.9; 8 or 32
lanes a trip there 48.0 to 48.2 and 56.1 to 56.2, and its lanes strided
52.2; 8 or 32 elements a thread a trip in the sweep that stores 49.0 to
49.1 and 60.7 to 61.5, its lanes blocked 50.2 to 52.2, and its packets of
16 bytes 108 to 110; 64 or 256 threads 58.2 and 57.1 to 57.3; a compare a
lane 47.9 to 48.0; the statistics on every thread 46.9 to 48.1; and an
unroll of 8 or 16 lanes level with it (43.8 to 44.1).  One kernel is what
the layout rests on: the benchmark corpus holds no other of this class.  It
is a start for the search, which times it beside its own configs.

No seed for a kernel with a dynamic extent on a tile (its blocks are sized
by the extents), a sweep shorter than its threads, or a reduction loop or a
slice beside the tiles (they have slots of their own).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ....._utils import prev_power_of_2
from .....exc import InvalidConfig
from .....language.memory_ops import store as memory_store
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ...affine_vector_io import PACKET_DTYPES
from ..search_surface import reducing_gathered_store_sites
from .cute import _cute_static_block_extent
from .cute import _seq_config_list

if TYPE_CHECKING:
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


class CuteGatheredSweepHeuristic(AutotunerHeuristic):
    """The one seed of a kernel that reduces beside a gathered store and has
    no other (the module docstring); planted by ``postprocess_seed_configs``,
    not an entry of the ranked registry."""

    name = "cute_gathered_sweeps"
    backend = "cute"

    #: Threads of a CTA: four warps on every sweep.
    SWEEP_THREADS = 128
    #: Elements of a thread a trip of a sweep.
    SWEEP_LANES = 16
    #: Lanes whose loads issue ahead of their arithmetic: a packet of the
    #: sweep that only loads, a thread's packets of the one that stores.
    LANE_UNROLL = 4
    #: Bytes of a packet of a sweep that stores.
    PACKET_BYTES = 8

    @classmethod
    def _sweeps(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> dict[int, torch.dtype | None] | None:
        """Each sweep of the kernel (the block of a tile loop inside the
        grid's) with the widest element type it stores (a vector width is
        in elements: no store of the sweep takes a packet above
        ``PACKET_BYTES``), None for a sweep that only loads; None for a
        kernel the seed does not lay out."""
        # The heuristics are imported while ``device_ir`` still is.
        from ....device_ir import ForLoopGraphInfo
        from ....device_ir import ReductionLoopGraphInfo

        spec = env.config_spec
        grid = {block for blocks in device_ir.grid_block_ids for block in blocks}
        ids = [item.block_id for item in spec.block_sizes]
        if (
            not grid
            or spec.reduction_block_ids
            or set(spec.num_threads.valid_block_ids()) != set(ids)
            or set(spec.cute_vector_widths.valid_block_ids()) != set(ids)
            or set(spec.cute_lane_layouts.valid_block_ids()) != set(ids)
        ):
            return None
        sweeps: dict[int, torch.dtype | None] = {}
        for info in device_ir.graphs:
            if not isinstance(info, ForLoopGraphInfo) or isinstance(
                info, ReductionLoopGraphInfo
            ):
                continue
            if len(info.block_ids) != 1 or info.block_ids[0] in grid:
                return None
            (block_id,) = info.block_ids
            stored = None
            for node in info.graph.find_nodes(op="call_function", target=memory_store):
                tensor = node.args[0] if node.args else None
                value = (
                    tensor.meta.get("val")
                    if isinstance(tensor, torch.fx.Node)
                    else None
                )
                if not isinstance(value, torch.Tensor):
                    return None
                if stored is None or value.dtype.itemsize > stored.itemsize:
                    stored = value.dtype
            sweeps[block_id] = stored
        if not sweeps or set(sweeps) | grid != set(ids):
            return None
        return sweeps

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        spec = env.config_spec
        if not reducing_gathered_store_sites(spec):
            return []
        sweeps = cls._sweeps(env, device_ir)
        if sweeps is None:
            return []
        fields = spec._flat_fields()
        blocks: dict[int, int] = {}
        threads: dict[int, int] = {}
        widths: dict[int, int] = {}
        layouts: dict[int, str] = {}
        for item in spec.block_sizes:
            block_id = item.block_id
            extent = _cute_static_block_extent(env, block_id)
            if extent is None:
                return []
            if block_id not in sweeps:
                blocks[block_id] = threads[block_id] = 1
                continue
            size = min(
                cls.SWEEP_THREADS * cls.SWEEP_LANES, prev_power_of_2(item.max_size)
            )
            if extent < cls.SWEEP_THREADS or size < cls.SWEEP_THREADS:
                return []
            blocks[block_id] = max(size, item.min_size)
            threads[block_id] = cls.SWEEP_THREADS
            stored = sweeps[block_id]
            layouts[block_id] = "blocked" if stored is None else "strided"
            if stored is not None and stored in PACKET_DTYPES:
                width = cls.PACKET_BYTES // stored.itemsize
                choices = (
                    spec.cute_vector_widths.block_id_lookup(block_id)
                    ._fragment(spec)
                    .choices
                )
                if width in choices:
                    widths[block_id] = width
        seed: dict[str, object] = {
            "block_sizes": _seq_config_list(spec.block_sizes, blocks),
            "num_threads": _seq_config_list(spec.num_threads, threads),
            "cute_vector_widths": _seq_config_list(spec.cute_vector_widths, widths),
            "cute_lane_layouts": _seq_config_list(spec.cute_lane_layouts, layouts),
        }
        if "cute_lane_unroll" in fields:
            seed["cute_lane_unroll"] = cls.LANE_UNROLL
        for knob in (
            "cute_defer_tile_reduce",
            "cute_uniform_lane_compares",
            "cute_unrolled_lane_packets",
            "cute_fixed_point_sums",
            "cute_owner_epilogue",
        ):
            if knob in fields:
                seed[knob] = True
        config = Config.from_dict(seed)
        try:
            spec.normalized_config(config)
        except InvalidConfig:
            return []
        return [config]
