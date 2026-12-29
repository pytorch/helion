"""Seeds for masked reductions and short pointwise rows.

Pointwise full slices have the same configuration axes as reductions.
They can pack a row into fewer than one warp (``_short_store_seeds``).
Try these layouts only after the existing pointwise choices.

A padded persistent row whose whole-warp threads hold its lanes in registers,
chunks of V elements ``threads * V`` apart, loaded as predicated packets
(``CutePersistentReductionEmitter._plan_unrolled_masked_row``), is reached
only by configs that spell its threads and vector width; the search drew
them at random.  This family seeds the layouts measured on GB300 against
Inductor's persistent Triton kernels, which hold the row in registers the
same way: 256 threads (more where 256 would hold more lanes than the
register budget) with a 16-byte packet per chunk (DenseNet's BatchNorm over
a cat of 3136-element channel rows), with half a packet (a 288-channel cat)
and with scalar lanes, which a row whose index admits no packet takes (a
[96, 320, 7, 7] BatchNorm's runs of 49 elements); and a short row on one
warp with a packet or half a packet per chunk, four rows per CTA on four
warps (a 192-wide LayerNorm over a cat).  The commits that added them hold
the timings.

A row of a power of two elements holds no masked lane, and the older row
families seed it, except below the occupancy floor of a large grid
(``ConfigSpec.raise_grid_block_minimums``): a LayerNorm of [6000, 128, 256]
has 768,000 rows, its tile axes a floor above one row, and those families
decline it, so its search started from random configs alone.  Where no
older family seeds such a row it gets the short row's seeds, which put its
values in registers on whole warps (``_full_row_layouts``).

Seeds only, appended after every older family (``postprocess_seed_configs``),
so no default changes.  A seed whose normalized config does not keep the
row persistent in that layout, on its threads and at its width
(``cute_config_forms_unrolled_masked_row``, for a row of a power of two
elements its gates, ``row_keeps_requested_threads``: a row an argmin, an
``hl.reduce`` or a scan reduces, a kernel of several root loops, a row whose
kernel needs an order across threads beside a tile axis walking lanes) is
dropped.  Every seed asks for ``register`` reloads: the layout's point is
the row's values in registers across its sweeps, and ``auto`` reloads a
later sweep's packets past a store between the sweeps (a BatchNorm's
running statistics written back in place) or past its fragment budget,
which costs the LayerNorm over a cat's short-row seed a fifth of its time.

A row that ``cute_unpadded_rows`` covers exactly at its packet width (a
whole number of warps of one packet each) gets no seed where an earlier seed
already holds it so, persistent and unpadded (``_unpadded_row_seeded``; the
``cute_persistent_unpadded_rows`` family seeds a lone row within the
reduction thread cap so): the unpadded seeds are preferred.  A LayerNorm of
768-wide fp32 rows (7b097b88) took 51.9 to 54.8 us at the masked layouts (256
threads at V = 4, 2 and 1) against 38.6 for 96 threads of 8 unpadded
(GB300).  Where no seed holds the row unpadded (past the reduction thread
cap, where its unpadded config rolls, or beside a tile axis the unpadded
family does not seed) the masked seeds stay: a 2560-wide dropout LayerNorm
(b3d1cca6) took 17.34 us at 256 threads and V = 2 against 20.69 for its
searched rolled config.

The tile axes take one element each, below a grid axis's occupancy floor
(``autotuner_min``) as well, where the other one-row families decline: the
floor shapes the search space, and one row per CTA is the layout of
Inductor's persistent rows (XBLOCK 1) that the seeds reproduce.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch

from ....._utils import next_power_of_2
from .....exc import InvalidConfig
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ...reduction_lanes import MAX_VECTOR_ROW_LANES
from ...reduction_lanes import WARP_THREADS
from ...reduction_lanes import unrolled_masked_row_lanes
from ...unpadded_rows import unpadded_row_layout
from ..search_surface import cute_config_forms_unrolled_masked_row
from ..search_surface import row_keeps_requested_threads
from .cute import _cute_tile_inner_block_dtype
from .cute import _cute_tile_seed_vec_width_for_dtype
from .cute import _seq_config_list

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .....autotuner.config_spec import ConfigSpec
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR

# The threads a wide row's seeds take, the fewest whose lanes fit the
# register budget (``unrolled_masked_row_lanes``): Inductor's eight warps for
# its persistent rows of 2048 to 8192 padded elements, 512 for a longer row
# (12544 bf16 elements hold 56 lanes per thread on 256 threads, 32 on 512).
# Not 1024: a 1024-thread CTA leaves 64 registers per thread, about 16 lanes
# (32 lanes took 96 registers at 128 x 8), and 512 threads hold any row 16
# lanes on 1024 would at 32 (04752777 ran 3.65 us there against 3.81).
WIDE_ROW_THREADS = (256, 512)
# Rows per CTA, one warp each, of a short row's seed.
SHORT_ROW_WARPS = 4
# Bytes of a load packet.
PACKET_BYTES = 16


class CuteUnrolledMaskedRowHeuristic(AutotunerHeuristic):
    """``unrolled_masked_row_seed_configs``, appended after every other seed
    (``postprocess_seed_configs``); a seed family of that postprocessor, not
    an entry of the ranked registry."""

    name = "cute_unrolled_masked_rows"
    backend = "cute"


def sole_row(spec: ConfigSpec) -> tuple[int, int] | None:
    """``(block_id, extent)`` of the kernel's sole reduction row with a
    thread slot, of static extent past one element."""
    rows = [
        block_id
        for block_id in sorted(spec.reduction_block_ids)
        if block_id in spec.num_threads.valid_block_ids()
    ]
    if len(rows) != 1:
        return None
    (block_id,) = rows
    extent = spec.cute_static_reduction_extents.get(block_id)
    if extent is None or extent <= 1:
        return None
    return block_id, extent


def _packet_width(env: CompileEnvironment, device_ir: DeviceIR, block_id: int) -> int:
    """The elements of a 16-byte packet of the row's widest value
    (``cute_row_itemsizes``, else the dtype its loads read), 1 for none."""
    itemsize = env.config_spec.cute_row_itemsizes.get(block_id)
    if itemsize in (2, 4):
        return PACKET_BYTES // itemsize
    return _cute_tile_seed_vec_width_for_dtype(
        _cute_tile_inner_block_dtype(env, device_ir, block_id)
    )


def _layouts(extent: int, packet: int) -> list[tuple[int, int, int]]:
    """``(threads, vector width, rows per CTA)`` of each seed of a row of
    ``extent`` elements and ``packet``-element packets, before
    normalization: at a packet, half a packet and one element, the fewer of
    256 and 512 threads whose lanes fit, where more than half of them hold a
    chunk; and a short row on one warp, four rows per CTA, at the
    widest of a packet and its halves down to two elements that divides the
    row and gives more than half the warp a chunk (196 bf16 elements: 4; 48:
    2; 24: none), and at half that width: the fp32 values of a bf16 row fill
    a 16-byte packet at four elements (one RMSNorm of 700,000 bf16 rows of 192
    on a B200: 398 us at eight, 241 at four; eight norms: 210 and 241)."""
    layouts: list[tuple[int, int, int]] = []
    for vec in dict.fromkeys((packet, packet // 2, 1)):
        threads = next(
            (
                count
                for count in WIDE_ROW_THREADS
                if vec >= 1 and unrolled_masked_row_lanes(extent, count, vec)
            ),
            None,
        )
        if threads is not None and 2 * extent > threads * vec:
            layouts.append((threads, vec, 1))
    if packet > 1 and 2 * extent <= WIDE_ROW_THREADS[0] * packet:
        vec = packet
        while vec > 2 and (extent % vec or 2 * extent <= WARP_THREADS * vec):
            vec //= 2
        if 2 * extent > WARP_THREADS * vec:
            layouts += [
                (WARP_THREADS, width, SHORT_ROW_WARPS)
                for width in (vec, vec // 2)
                if width > 1
            ]
    return [
        (threads, vec, rows)
        for threads, vec, rows in layouts
        if unrolled_masked_row_lanes(extent, threads, vec) is not None
    ]


def _full_row_layouts(extent: int, packet: int) -> list[tuple[int, int, int]]:
    """``_layouts``'s short row for a row of a power of two elements: one
    warp a row, at the widest packet that gives every thread one, and at
    half of it."""
    vec = min(packet, extent // WARP_THREADS)
    if extent // WARP_THREADS > MAX_VECTOR_ROW_LANES:
        return []
    return [
        (WARP_THREADS, width, SHORT_ROW_WARPS) for width in (vec, vec // 2) if width > 1
    ]


def _unpadded_row_seeded(
    spec: ConfigSpec,
    block_id: int,
    extent: int,
    packet: int,
    configs: Sequence[Config],
) -> bool:
    """Whether ``cute_unpadded_rows`` covers the row of ``extent`` elements
    exactly at its ``packet`` width (``extent / packet`` threads of one
    packet each, a whole number of warps: ``unpadded_row_layout``) and a
    seed of ``configs`` already holds it so: its normalized config keeps the
    knob and the row persistent, on whole warps of one vector each."""
    if (
        packet <= 1
        or extent % packet
        or not unpadded_row_layout(extent // packet, packet, extent)
    ):
        return False
    rolled = block_id in spec.reduction_loops.valid_block_ids()
    for seed in configs:
        if seed.config.get("cute_unpadded_rows") is not True:
            continue
        try:
            normalized = spec.normalized_config(seed)
        except InvalidConfig:
            continue
        if normalized.config.get("cute_unpadded_rows") is not True or (
            rolled
            and spec.reduction_loops.config_get(normalized.reduction_loops, block_id, 0)
            is not None
        ):
            continue
        threads = spec.num_threads.config_get(normalized.num_threads, block_id, 0)
        vec = spec.cute_vector_widths.config_get(
            cast("list[int]", normalized.config.get("cute_vector_widths", [])),
            block_id,
            1,
        )
        if unpadded_row_layout(threads, vec, extent):
            return True
    return False


def short_row_block(spec: ConfigSpec, rows: int) -> int | None:
    """The innermost tile block with a thread slot whose sizes admit
    ``rows``: where a short row's seed puts its rows, one warp each."""
    return next(
        (
            item.block_id
            for item in reversed(spec.block_sizes)
            if item.block_id not in spec.reduction_block_ids
            and item.min_size <= rows <= item.max_size
            and item.block_id in spec.num_threads.valid_block_ids()
        ),
        None,
    )


def row_seed(
    spec: ConfigSpec,
    row: int,
    threads: int,
    vec: int,
    rows: dict[int, int],
    chunk: int | None,
    reloads: str | None,
    **knobs: object,
) -> tuple[Config, Config] | None:
    """A persistent row family's seed and its normalized config, None where
    normalization rejects it, or where a fused lowering pins a tile block to another
    size (flash attention's 128 x 128 tile: the seed would normalize onto the pin,
    warning of a config nobody provided): ``row`` on ``threads`` threads of
    ``vec``-element lanes, ``chunk`` in its ``reduction_loops`` slot and ``reloads`` in
    its ``cute_reduction_reloads`` slot where it has them, ``rows`` the threads and
    block size of tile blocks (one row per CTA on the others) and the ``knobs``."""
    sizes = {
        item.block_id: rows.get(item.block_id, 1)
        for item in spec.block_sizes
        if item.block_id not in spec.reduction_block_ids
    }
    if any(
        item.structural_pin not in (None, sizes.get(item.block_id))
        for item in spec.block_sizes
    ):
        return None
    values: dict[str, Any] = {
        "block_sizes": _seq_config_list(spec.block_sizes, sizes),
        "num_threads": _seq_config_list(spec.num_threads, {row: threads, **rows}),
        "cute_vector_widths": _seq_config_list(spec.cute_vector_widths, {row: vec}),
        **knobs,
    }
    if row in spec.reduction_loops.valid_block_ids():
        values["reduction_loops"] = _seq_config_list(spec.reduction_loops, {row: chunk})
    if reloads is not None and row in spec.cute_reduction_reloads.valid_block_ids():
        values["cute_reduction_reloads"] = _seq_config_list(
            spec.cute_reduction_reloads, {row: reloads}
        )
    seed = Config.from_dict(values)
    try:
        return seed, spec.normalized_config(seed)
    except InvalidConfig:
        return None


def _short_store_seeds(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    block: int,
    extent: int,
    configs: Sequence[Config],
) -> list[Config]:
    """Try 16-byte stores on short pointwise rows.

    The thread count for one row is a power of two. For FP32 rows that end
    halfway through a packet, try pairs of rows per tile thread instead.
    This leaves contiguous packets crossing rows to the dense lowering.
    """
    from ...pointwise_row_packets import direct_row_io

    spec = env.config_spec
    if (
        not spec.pointwise_facts
        or len(spec.grid_block_ids) != 1
        or block not in spec.cute_vector_widths.valid_block_ids()
        or not spec.supports_config_key("cute_store_policy")
        or device_ir.host_function is None
    ):
        return []
    stores = {
        op.dtype
        for op in spec.memory_op_facts
        if op.kind == "store" and op.indexed_block_ids[-1:] == (block,)
    }
    if torch.int64 in stores:
        width = PACKET_BYTES // torch.int64.itemsize
    elif torch.float32 in stores:
        width = PACKET_BYTES // torch.float32.itemsize
    else:
        return []
    # Seed ranking runs outside codegen. Resolving a wrapper tensor on a
    # cache miss needs the host function's argument bindings.
    with device_ir.host_function:
        accesses = direct_row_io(env, device_ir)
    if accesses is None:
        return []
    if extent % width == 0:
        threads = next_power_of_2(extent) // width
        if not 1 <= threads < WARP_THREADS:
            return []
        rows = row_threads = SHORT_ROW_WARPS * WARP_THREADS // threads
    elif width == 4 and extent % 4 == 2 and 2 < extent <= 16:
        inputs, outputs = accesses
        if (
            not env.settings.static_shapes
            or len(outputs) != 1
            or sorted(t.ndim for t in inputs) != [1, 2]
            or outputs[0].ndim != 2
        ):
            return []
        # Two rows of at most sixteen elements take at most eight packets.
        threads = 1
        row_threads = 2 * WARP_THREADS
        rows = 2 * row_threads
    else:
        return []
    tile = short_row_block(spec, rows)
    if tile is None:
        return []
    result = row_seed(
        spec,
        block,
        threads,
        width,
        {tile: rows},
        None,
        None,
        num_threads=_seq_config_list(
            spec.num_threads, {block: threads, tile: row_threads}
        ),
        cute_store_policy="l2_evict_last"
        if spec.cute_l2_evict_last_store_policy_supported
        else "default",
    )
    if result is None:
        return []
    seed, normalized = result
    if (
        spec.num_threads.config_get(normalized.num_threads, block, 0) != threads
        or seed in configs
    ):
        return []
    return [seed]


def unrolled_masked_row_seed_configs(
    env: CompileEnvironment, device_ir: DeviceIR, configs: Sequence[Config]
) -> list[Config]:
    """Append short pointwise store choices after the existing masked row seeds.

    The unrolled masked row's seeds of the kernel's sole padded
    persistent row (``_layouts``), none where a seed of ``configs`` already
    holds the row unpadded (``_unpadded_row_seeded``), or of a row of a
    power of two elements that ``configs`` does not seed, each kept when its
    normalized config keeps the row persistent in that layout, on the seed's
    threads and at its width, and no seed of ``configs`` equals it.  The
    other blocks take one element each, but a short row's seed puts its four
    rows on the innermost tile block whose sizes admit four, one warp each
    (``short_row_block``), or else runs one row per CTA."""
    spec = env.config_spec
    row = sole_row(spec)
    if row is None:
        return []
    block_id, extent = row
    stores = _short_store_seeds(env, device_ir, block_id, extent, configs)
    full = extent & (extent - 1) == 0
    if full and configs:
        return stores
    packet = _packet_width(env, device_ir, block_id)
    if _unpadded_row_seeded(spec, block_id, extent, packet, configs):
        return stores
    choices = spec.cute_vector_widths.block_id_lookup(block_id)._fragment(spec).choices
    looped = block_id in spec.reduction_loops.valid_block_ids()
    seeds: list[Config] = []
    layouts = _full_row_layouts if full else _layouts
    for threads, vec, rows in layouts(extent, packet):
        inner = short_row_block(spec, rows) if rows > 1 else None
        found = (
            row_seed(
                spec,
                block_id,
                threads,
                vec,
                {} if inner is None else {inner: rows},
                None,
                "register",
            )
            if vec in choices
            else None
        )
        if found is None:
            continue
        seed, normalized = found
        # The normalized config keeps the row persistent on the seed's
        # threads and at its width.  Without this check a row that
        # ``cute_config_forms_unrolled_masked_row`` declines gets seeds that
        # normalize to a rolled loop: three for 64 x 3136 bf16 argmax rows (a
        # loop of 32, test_a_padded_row_that_normalization_rolls_gets_no_seed)
        # and for two root loops of 3136-wide sums (a loop of 1024).
        if (
            looped
            and spec.reduction_loops.config_get(normalized.reduction_loops, block_id, 0)
            is not None
        ) or not (
            row_keeps_requested_threads(
                spec, normalized.config, block_id, threads, None
            )
            if full
            else cute_config_forms_unrolled_masked_row(
                spec, normalized.config, block_id
            )
        ):
            continue
        if (
            spec.num_threads.config_get(normalized.num_threads, block_id, 0),
            spec.cute_vector_widths.config_get(
                cast("list[int]", normalized.config.get("cute_vector_widths", [])),
                block_id,
                1,
            ),
        ) != (threads, vec) or seed in configs:
            continue
        seeds.append(seed)
    return seeds + [seed for seed in stores if seed not in seeds]
