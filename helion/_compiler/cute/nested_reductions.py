"""Two reductions of whole slices of which one reduces the results of the other.

``x[r, :, :].amax(-1).sum(-1)`` has a maximum for each row of a tile's element and sums
these.  The lane loops hold such a pair, however the threads are split between the two:
the one loop finishes its reductions before the other reads them.  A loop of the config
(``reduction_loops``) has no such form: it adds up one of the two along the other.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING
from typing import cast

import torch

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ...autotuner.config_spec import ConfigSpec
    from ..compile_environment import CompileEnvironment
    from ..device_ir import GraphInfo


def nested_reductions(
    env: CompileEnvironment, graphs: Sequence[GraphInfo]
) -> tuple[tuple[int, int], ...]:
    """The blocks of each such pair, that of the reduction which reduces the other's
    results first."""
    from ..inductor_lowering import ReductionLowering

    pairs: dict[tuple[int, int], None] = {}
    for info in graphs:
        # The reductions behind each value that has one for every element of a slice.
        behind: dict[torch.fx.Node, set[int]] = {}
        for node in info.graph.nodes:
            value = node.meta.get("val")
            if not isinstance(value, torch.Tensor):
                continue
            found = set().union(
                *(behind.get(source, ()) for source in node.all_input_nodes)
            )
            lowering = node.meta.get("lowering")
            if isinstance(lowering, ReductionLowering):
                own = lowering.block_index
                pairs.update(dict.fromkeys((own, inner) for inner in found - {own}))
                found.add(own)
            blocks = (env.resolve_block_id(size) for size in value.shape)
            if any(b is not None and env.block_sizes[b].reduction for b in blocks):
                behind[node] = found
    return tuple(
        pair for pair in pairs if all(env.block_sizes[b].reduction for b in pair)
    )


def keep_nested_reductions_whole(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """Take the loops of such a pair out of ``config``.  A config that names one itself
    keeps it (and is refused) unless it is one that the compiler or the search made
    (``fix_invalid``)."""
    loops = config_spec.reduction_loops
    chunks = config.get("reduction_loops")
    if not isinstance(chunks, list) or not fix_invalid:
        return
    pairs = {*itertools.chain.from_iterable(config_spec.cute_nested_reductions)}
    whole = [
        None if loop.block_id in pairs else chunk
        for loop, chunk in zip(loops, chunks, strict=True)
    ]
    if whole != chunks:
        config["reduction_loops"] = whole


def keeps_nested_reduction_whole(
    config_spec: ConfigSpec, config: Mapping[str, object], block_id: int
) -> bool:
    """Whether ``block_id`` is one of such a pair and neither of the two is a loop of
    ``config``: they stay whole then, however long they are."""
    chunks = cast("list[int | None]", config.get("reduction_loops") or [])
    return any(
        block_id in pair
        and not any(
            config_spec.reduction_loops.config_get(chunks, other, None)
            for other in pair
        )
        for pair in config_spec.cute_nested_reductions
    )
