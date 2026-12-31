"""Seed whole-window tiles whose CTAs stage the span their taps read.

A window kernel (a pooling, a stencil) loads one tensor at several constant
offsets of affine functions of its tiles: ``x[p, s * h + i, s * w + j]``.
``cute_staged_load`` stages the span a CTA reads where its loads of the tensor
overlap and fill most of one span past a CTA-uniform base
(``staged_span_loads``), which a tile that holds a whole window dimension
gives: one tile along each gathered dimension, as large as the next power of
two.  The flattened tiles that the pointwise seeds plant cut the planes
anywhere, and no mutation of them reaches that tile and the knob together.

The layout is the one that read best on a GB300 for a ReLU and a 3x3 maximum
of stride 2 over bf16 planes of three sizes, against the flattened tile's
scalar taps: every lane strided, a warp of threads along the stored tensor's
contiguous dimension so that a warp's stores are neighbours, and as many
threads on the other window dimensions as leave a thread eight lanes of the
tile (64 to 512 threads a tile; at most a warp along each window dimension,
so a tile much longer along one of them than a warp leaves a thread more
lanes).  The pass relabels the threads for the stores by itself, so the seeds
name no loop order.

    planes        tile     threads    seed      flattened
    8192 x 55x55  32 x 32  4 x 32     15.0 us   22.8 us
    1024 x 111^2  64 x 64  16 x 32     9.5 us   12.8 us  (4 x 32: 12.3 us)
    8192 x 27x27  16 x 16  4 x 16      6.9 us    7.5 us  (8 x 16:  7.9 us)

A second seed holds two tiles of the innermost bare dimension a CTA, on two
threads along it, where the image and 512 threads take them (level with the
first at these sizes: 15.4 us and 7.0 us).

Two knobs ride on the seeds where the kernel has them, because the layout
needs both and neither pays alone, so no search path keeps a seed without
them: ``cute_guarded_lanes`` (a tile of 32x32 lanes over 27x27 outputs has 29%
of its lanes masked, and an unguarded lane runs its taps) and
``cute_fmnmx_extrema`` (a window's maximum in one instruction a tap).  On the
55x55 planes the seed reads 23.3 us without them, 23.2 us and 20.7 us with
one, and 15.0 us with both.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from typing import NamedTuple

from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ...emitters.lane_packets import _CUTE_VECTOR_UNROLL_CARRIER
from ...staged_stores import PACKET_BYTES
from ...target_facts import static_smem_budget
from ..search_surface import fmnmx_extrema_offered
from ..search_surface import guarded_lanes_offered
from .cute import _seq_config_list

if TYPE_CHECKING:
    from .....autotuner.config_spec import MemoryOpFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR

# A seed's window tile: lanes a thread, and the threads that bound it.
_THREAD_LANES = 8
_MIN_TILE_THREADS = 64
_MAX_CTA_THREADS = 512
_WARP = 32
# The slots of a window tile a seed plants: 8 lanes on each of 512 threads.
_MAX_TILE_SLOTS = 4096


class _Window(NamedTuple):
    """A window kernel's layout: per stored dim its block; the blocks the
    taps gather along (outermost first) and the bare ones; the block of the
    stored tensor's contiguous dim; and the elements of the loaded tensor that
    one tile of every bare block spans, with the element step of the innermost
    bare block."""

    blocks: tuple[int, ...]
    window: tuple[int, ...]
    bare: tuple[int, ...]
    contiguous: int
    span: int
    bare_step: int
    itemsize: int


class CuteWindowSpanSeedsHeuristic(AutotunerHeuristic):
    """Seed ``cute_staged_load`` on tiles of whole window dimensions."""

    name = "cute_window_span_seeds"
    backend = "cute"
    priority = 122

    @staticmethod
    def _extent(env: CompileEnvironment, block: int) -> int | None:
        """The static extent of the dim that ``block`` tiles."""
        size = env.block_sizes[block].size
        return size if type(size) is int else None

    @classmethod
    def _window(cls, env: CompileEnvironment) -> _Window | None:
        spec = env.config_spec
        if not spec.pointwise_facts or not spec.cute_transposed_load_sites:
            return None
        facts = spec.memory_op_facts
        stores = [fact for fact in facts if fact.kind == "store"]
        if not stores or len({fact.graph_id for fact in facts}) != 1:
            return None
        # Every store over the same tiles, contiguous along the same one (a
        # pooling that also stores its windows' offsets has two).
        store = stores[0]
        if any(
            (fact.subscript_block_ids, fact.subscript_strides.count(1))
            != (store.subscript_block_ids, 1)
            or fact.subscript_strides.index(1) != store.subscript_strides.index(1)
            for fact in stores
        ):
            return None
        blocks = tuple(b for b in store.subscript_block_ids if b is not None)
        if (
            store.ndim < 2
            or len(blocks) != store.ndim
            or len(set(blocks)) != len(blocks)
        ):
            return None
        tiled = (
            set(spec.block_sizes.valid_block_ids())
            & set(spec.num_threads.valid_block_ids())
            & set(spec.cute_lane_layouts.valid_block_ids())
        )
        if not set(blocks) <= tiled or any(
            cls._extent(env, block) is None for block in blocks
        ):
            return None
        by_tensor: dict[str, list[MemoryOpFact]] = {}
        for fact in facts:
            if fact.kind == "load" and fact.tensor_name is not None:
                by_tensor.setdefault(fact.tensor_name, []).append(fact)
        for loads in by_tensor.values():
            first = loads[0]
            affine = first.subscript_affine_block_ids
            if (
                first.dtype not in _CUTE_VECTOR_UNROLL_CARRIER
                or first.dtype.itemsize >= PACKET_BYTES
                or len(affine) != first.ndim
                or set(affine) != set(blocks)
                or len(set(affine)) != len(affine)
                or any(
                    (
                        fact.subscript_block_ids,
                        fact.subscript_affine_block_ids,
                        fact.subscript_index_scales,
                        fact.subscript_strides,
                    )
                    != (
                        first.subscript_block_ids,
                        affine,
                        first.subscript_index_scales,
                        first.subscript_strides,
                    )
                    for fact in loads
                )
            ):
                continue
            window = [
                position
                for position, block in enumerate(first.subscript_block_ids)
                if block is None
            ]
            # Taps that read each element once gain nothing from an image
            # (``staged_span_loads``): at least three loads for every two
            # elements of the strides' grid.
            if not window or 2 * len(loads) < 3 * math.prod(
                first.subscript_index_scales[position] for position in window
            ):
                continue
            bare = [
                position for position in range(first.ndim) if position not in window
            ]
            contiguous = blocks[store.subscript_strides.index(1)]
            # The seeds put a warp along the stored tensor's contiguous dim,
            # which the taps have to gather along.
            if contiguous not in {affine[position] for position in window}:
                continue
            span = 1 + sum(
                (first.subscript_extents[position] - 1)
                * abs(first.subscript_strides[position])
                for position in window
            )
            return _Window(
                blocks=blocks,
                window=tuple(
                    block
                    for position in window
                    if (block := affine[position]) is not None
                ),
                bare=tuple(
                    block
                    for position in bare
                    if (block := affine[position]) is not None
                ),
                contiguous=contiguous,
                span=span,
                bare_step=abs(first.subscript_strides[bare[-1]]) if bare else 0,
                itemsize=first.dtype.itemsize,
            )
        return None

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls._window(env) is not None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        return None

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        found = cls._window(env)
        if found is None:
            return []
        spec = env.config_spec
        sizes: dict[int, int] = {}
        for block in found.window:
            extent = cls._extent(env, block)
            assert extent is not None
            size = 1 << max(extent - 1, 0).bit_length()
            if size > spec.block_sizes.block_id_lookup(block).max_size:
                return []
            sizes[block] = size
        slots = math.prod(sizes.values())
        if slots > _MAX_TILE_SLOTS:
            return []
        # A warp along the stored tensor's contiguous dim, which the taps
        # gather along; the other window dims share what is left of the
        # tile's threads, innermost first.
        threads: dict[int, int] = {}
        left = min(
            max(slots // _THREAD_LANES, _MIN_TILE_THREADS), _MAX_CTA_THREADS, slots
        )
        others = [block for block in found.window if block != found.contiguous]
        for block in [found.contiguous, *reversed(others)]:
            threads[block] = min(sizes[block], _WARP, left)
            left //= threads[block]
        tile_threads = math.prod(threads.values())
        seeds: list[Config] = []
        for tiles in (1, 2):
            if tiles > 1 and (
                not found.bare
                or tiles > (cls._extent(env, found.bare[-1]) or 0)
                or tiles * tile_threads > _MAX_CTA_THREADS
            ):
                break
            # The image of the tiles' span within the pass's budget.
            span = found.span + (tiles - 1) * found.bare_step
            if span * found.itemsize > static_smem_budget():
                break
            block_sizes = dict(sizes) | dict.fromkeys(found.bare, 1)
            num_threads = dict(threads) | dict.fromkeys(found.bare, 1)
            if found.bare:
                block_sizes[found.bare[-1]] = tiles
                num_threads[found.bare[-1]] = tiles
            values: dict[str, object] = {
                "block_sizes": _seq_config_list(spec.block_sizes, block_sizes),
                "num_threads": _seq_config_list(spec.num_threads, num_threads),
                "cute_lane_layouts": _seq_config_list(
                    spec.cute_lane_layouts, dict.fromkeys(found.blocks, "strided")
                ),
                "cute_staged_load": True,
            }
            if guarded_lanes_offered(spec):
                values["cute_guarded_lanes"] = True
            if fmnmx_extrema_offered(spec):
                values["cute_fmnmx_extrema"] = True
            if len(spec.flatten_loops):
                values["flatten_loops"] = [False for _ in spec.flatten_loops]
            if spec.supports_config_key("cute_vector_widths"):
                values["cute_vector_widths"] = _seq_config_list(
                    spec.cute_vector_widths, dict.fromkeys(found.blocks, 1)
                )
            seeds.append(Config.from_dict(values))
        return seeds
