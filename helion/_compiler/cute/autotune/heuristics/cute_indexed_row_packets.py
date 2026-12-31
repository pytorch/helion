"""Seeds that load a rolled row's packets through an index or under a mask.

A row that ``reduction_loops`` rolls and that the kernel reads through an index
tensor loads as packets with ``cute_indexed_packets`` where the index steps by one
from a multiple of the packet's width.  That is enough if the index is proven to
stay in the tensor as well, as of a transposed row (``x[64 * (r // 32) + r % 32]``).
A row under a mask (a part of a cat) or at an index without that proof (a row at a
gathered base, ``x[1024 * idx[y] + r]``) needs ``cute_guarded_lanes`` too, or each lane
keeps a select (one vector lane of 16-byte packets, bf16):

    # neither: a load per element
    for lane in range(8):
        v = x[index(base + lane)].load() if mask(base + lane) else 0

    # cute_indexed_packets: one packet from an address that a select keeps in
    # bounds, then a select per lane
    p = load(x[index(base)] if mask(base) else x[0])
    for lane in range(8):
        v = p[lane] if mask(base + lane) else 0

    # with cute_guarded_lanes as well: one packet under a predicate, which reads
    # zeros where the mask is off
    p = load_if(x[index(base)], mask(base))

No other family sets both, and a search that changes one option at a time gets to
the second only where the first alone is faster already.  Nor does it help to turn
both on in the fastest seed: that is often a persistent row, whose masked loads are
packets without them.  So each seed that rolls such a row in more than two vector
lanes is seeded again with both.

Timed on a B200 over 32 kernels (LayerNorms, softmaxes and a mean, bf16 and fp32,
over rows of 128 to 30720 columns that are transposed, gathered or a cat of two or
three parts): of 165 such seeds, 164 are at least 3% faster with both options and one
is slower (2.51x at the geometric mean).  With the first option alone 15 are slower
(1.67x).  The fastest seed of a kernel gets 1.41x faster at the geometric mean, up to
2.64x.  With two lanes 10 of 24 seeds are slower with both options, and none of them
is the fastest seed of its kernel.

Nor is a row seeded again where one of its loads takes no packets under these two
options (``rows_that_may_load_packets``).  Of random rows on a GB300, 3,958 seeds where
the type of every tensor has packets are 1.35x faster with both, 5% of them slower.
With a tensor of 1-byte or 8-byte values in the row, 712 seeds are 1.07x faster, 19% of
them slower.  An fp16 packet takes no predicate (``PREDICATED_LANE_DTYPES``), so an fp16
row loads as with the first option alone: 1.24x over 426 seeds, 7% of them slower.

Seeds only, after every other family (``postprocess_seed_configs``): the older seeds
stay and no default changes.  A search orders its seeds by how much they differ
(``most_different_first``), so it can time a new one ahead of an older one.
"""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

from .....exc import InvalidConfig
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ..search_surface import _cute_reduction_plans
from ..search_surface import guarded_lanes_offered

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


class CuteIndexedRowPacketsHeuristic(AutotunerHeuristic):
    """``indexed_row_packet_seed_configs``, appended after every other seed
    (``postprocess_seed_configs``); a seed family of that postprocessor, not an
    entry of the ranked registry."""

    name = "cute_indexed_row_packets"
    backend = "cute"


def _rolls_in_vector_lanes(
    env: CompileEnvironment, seed: Config, rows: set[int]
) -> bool:
    """Whether ``seed``, as the search normalizes it, rolls one of ``rows`` (canonical
    ids) in more than two vector lanes.  That is the width its threads leave
    (``_CuteReductionPlan.rolled_width``), not the one it asks for: with a thread per
    element of the chunk there are no lanes, and no packets.  Where several tile loops
    reduce, the plan can count lanes that the code does not form
    (``_cute_reduction_plans``), and a seed comes again for nothing."""
    spec = env.config_spec
    try:
        config = spec.normalized_config(seed).config
    except InvalidConfig:
        return False
    return any(
        plan.rolled_width > 2 and env.canonical_block_id(plan.block_id) in rows
        for plan in _cute_reduction_plans(spec, config)
    )


def indexed_row_packet_seed_configs(
    env: CompileEnvironment, device_ir: DeviceIR, configs: Sequence[Config]
) -> list[Config]:
    """Each of ``configs`` that rolls, in vector lanes, a row which both options can
    load in packets (``rows_that_may_load_packets``), again with both on; no seed where
    the kernel is not offered both."""
    from ...reduction_coordinates import rows_that_may_load_packets

    spec = env.config_spec
    if not (spec.cute_indexed_row_sites and guarded_lanes_offered(spec)):
        return []
    host_function = device_ir.host_function
    assert host_function is not None
    # The blocks of a row are found through the host function's symbols, which a
    # direct call of ``compiler_seed_configs`` does not have current.
    with host_function:
        rows = rows_that_may_load_packets(device_ir)
        if not rows:
            return []
        return [
            Config.from_dict(
                deepcopy(seed.config)
                | {"cute_indexed_packets": True, "cute_guarded_lanes": True}
            )
            for seed in configs
            if _rolls_in_vector_lanes(env, seed, rows)
        ]
