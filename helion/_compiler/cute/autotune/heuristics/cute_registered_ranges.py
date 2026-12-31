"""The seeds and the untuned config keep to the block sizes that a kernel registers."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

from .....autotuner.block_id_sequence import flattened_entries
from .....autotuner.config_spec import fit_thread_count
from .....runtime.config import Config

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .....autotuner.config_spec import ConfigSpec


def keep_registered_ranges(spec: ConfigSpec, configs: Sequence[Config]) -> list[Config]:
    """The seeds ``configs`` with no block above the maximum that the kernel registered
    for it.  The lead seeds and the untuned config of ``spec`` get the same change.

    A heuristic sizes a tile for the hardware, such as eight vectors of columns, and a
    config may name a longer block than the search draws.  But a kernel can need the
    range that it registers::

        for tile in hl.tile(x.size(0), block_size=hl.register_block_size(1, 1)):
            row = tile.begin
            out[row] = x[row, :].sum()  # a tile of 32 rows writes one of them

    The threads of a block shrink with it, so that each keeps its vector where one fits.
    The seed stays, since a knob is searched only where a seed sets it.

    The blocks of a matmul stay as they are.  Its lowerings need tiles of certain sizes,
    and the search of its output blocks may leave the range, too
    (``BlockSizeSpec.allow_overshoot``).
    """
    of_matmuls = {
        block_id
        for fact in spec.matmul_facts
        for block_id in (fact.m_block_id, fact.n_block_id, fact.k_block_id)
    }
    longest = {
        block.block_id: max(block.registered_bounds[1], block.min_size)
        for block in spec.block_sizes
        if block.registered_bounds is not None
        and block.structural_pin is None
        and block.block_id not in of_matmuls
    }
    if not longest:
        return list(configs)

    def kept(config: Config) -> Config:
        sizes, threads, widths = (
            cast("list[int | None]", flattened_entries(config.config.get(key)))
            for key in ("block_sizes", "num_threads", "cute_vector_widths")
        )
        shorter = {}
        for block_id, limit in longest.items():
            size = spec.block_sizes.config_get(sizes, block_id)
            if size is None or size <= limit:
                continue
            sizes[spec.block_sizes.block_id_to_index(block_id)] = limit
            shorter["block_sizes"] = sizes
            elements = limit
            if count := spec.num_threads.config_get(threads, block_id):
                count = fit_thread_count(max(count * limit // size, 1), limit)
                threads[spec.num_threads.block_id_to_index(block_id)] = count
                shorter["num_threads"] = threads
                elements = limit // count
            if width := spec.cute_vector_widths.config_get(widths, block_id):
                index = spec.cute_vector_widths.block_id_to_index(block_id)
                widths[index] = min(width, elements)
                shorter["cute_vector_widths"] = widths
        return Config.from_dict({**config.config, **shorter}) if shorter else config

    seeds = spec.seeds
    seeds.autotuner_lead_seeds = [kept(seed) for seed in seeds.autotuner_lead_seeds]
    seeds.cute_loads_first_seeds = [kept(seed) for seed in seeds.cute_loads_first_seeds]
    if seeds.compiler_default_config is not None:
        seeds.compiler_default_config = kept(seeds.compiler_default_config)
    return [kept(config) for config in configs]
