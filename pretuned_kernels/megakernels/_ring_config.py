"""The config fields of a gluon megakernel that follow from its source and the
tensors it streams through tensor descriptors (the TMA ring)."""

from __future__ import annotations

import functools
from itertools import pairwise
from typing import TYPE_CHECKING
from typing import Literal

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection

    import helion
    from helion.runtime.kernel import BoundKernel


def ring_config_fields(
    bound: BoundKernel,
    loads: Collection[str],
    stores: Collection[str] = (),
    warp_specialize: Literal["roots", "root_loops", "k_loops"] = "roots",
    gathers: Collection[str] = (),
) -> dict[str, list[object]]:
    """``indexing`` and ``range_warp_specializes`` for ``bound``.

    ``indexing``: tensor descriptors for the loads of the tensors named in
    ``loads`` and the stores of those in ``stores`` (host argument names), and
    for the loads of those in ``gathers`` (row gathers: the body's TMA gathers,
    which make no root a ring root; a row gather in ``loads`` rides the ring,
    its producer loading the rows' index), pointers for every other memory op
    (``config_spec.memory_op_facts``).

    ``range_warp_specializes``, with ``warp_specialize``:

    * ``"roots"``: the roots whose dots read a descriptor-loaded operand
      (their persistent task loops split into load, MMA and epilogue
      partitions);
    * ``"root_loops"``: those roots and every loop nested in them, and no
      other loop (one MMA issuer: a root loop alone leaves its K loop's MMAs
      to the body, a second ring channel that the shared memory cannot hold);
    * ``"k_loops"``: the loop nested first in each three-dimensional root
      (GPT-OSS: an MMA partition for each projection / expert K loop, so a
      task's epilogue overlaps the next task's MMAs, and for the verify
      layer's attention key loop).
    """
    spec = bound.config_spec
    facts = spec.memory_op_facts
    # Any full config has one indexing slot a memory op. The reference config
    # gives the count without ranking the compiler seeds, which the default
    # config asks for (``ConfigSpec.defer_compiler_seeds``).
    count = len(spec.autotune_reference_config().config["indexing"])
    ring = {
        fact.indexing_index
        for fact in facts
        if fact.tensor_name in ((*loads, *gathers) if fact.kind == "load" else stores)
    }
    grid = spec.kernel_grid_fact
    assert grid is not None
    groups = [tuple(group.block_ids) for group in spec.range_warp_specialize]
    if warp_specialize != "k_loops":
        roots = {
            grid.group_for_graph(fact.graph_id)
            for fact in facts
            if fact.matmul_operand is not None and fact.tensor_name in loads
        }
        chosen = [group in roots for group in groups]
        if warp_specialize == "root_loops":
            # (the loops in source order: a root's nested loops follow it)
            for i, group in enumerate(groups):
                if group not in grid.grid_groups:
                    chosen[i] = chosen[i - 1]
    else:
        # (the loops in source order: a root's nested loops follow it)
        roots = set(grid.grid_groups)
        chosen = [
            group not in roots and outer in roots and len(outer) == 3
            for outer, group in pairwise([(), *groups])
        ]
    return {
        "indexing": [
            "tensor_descriptor" if index in ring else "pointer"
            for index in range(count)
        ],
        "range_warp_specializes": [True if c else None for c in chosen],
    }


def lamport_transports(bound: BoundKernel) -> list[str]:
    """``cross_loop_transport`` for ``bound``: Lamport words for every entry
    that can take them (``TransportEntry.lamport``), tagged words for every
    other one (an in-band mailbox's epoch words, a ring-polled mirror's)."""
    return [
        "lamport" if entry.lamport else "tagged"
        for entry in bound.config_spec.cross_loop_transport_entries
    ]


def compiled(
    kernel: helion.Kernel,
    mk_config: Callable[[BoundKernel], helion.Config],
    args: tuple[object, ...],
) -> Callable[..., object]:
    """``kernel`` compiled for ``args`` with the config ``mk_config`` derives from
    its binding: derived and compiled once per binding, which the kernel caches
    by its specialization key. The kernels whose positional config lists follow
    from their source this way (``ring_config_fields``) serve every world size
    and window from one source."""
    return _compiled(kernel.bind(args), mk_config)


@functools.cache
def _compiled(
    bound: BoundKernel, mk_config: Callable[[BoundKernel], helion.Config]
) -> Callable[..., object]:
    return bound.compile_config(mk_config(bound))
