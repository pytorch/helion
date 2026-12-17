"""The CuTe backend's config features (``BackendSearchSurface.config_features``).

Role: heuristic.

A CuTe config lays the tile out on threads: ``num_threads`` threads along
each axis that has an entry (0 asks for one thread per element of the
block), each thread walking ``block / threads`` elements, in vectors of
``cute_vector_widths`` elements along an axis that has an entry.
These features name what that layout does to the kernel's memory traffic, in
terms that compare across kernels (``helion.autotuner.config_model.features``):
the threads of a CTA, the elements each thread walks, the width in bytes of
the vectors along the axis most bytes are contiguous along, the bytes a
warp's access reads contiguously along it, and the share of
load bytes read contiguously along an axis with fewer threads than that one
(a transposing read, which no vector packs).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from typing import Any

from ....autotuner.config_model.features import axis_sizes
from ....autotuner.config_model.features import knob_by_axis
from ....autotuner.config_model.features import log2

if TYPE_CHECKING:
    from collections.abc import Mapping

# The threads of one CTA, and of one warp.
_MAX_CTA_THREADS = 1024
_WARP = 32
# The thread axes of a launch (x, y, z).
_THREAD_AXES = 3


def cute_config_features(
    kernel: Mapping[str, Any], config: Mapping[str, object]
) -> dict[str, float]:
    sizes = axis_sizes(kernel, config)
    requested = knob_by_axis(kernel, config, "num_threads", 0)
    widths = knob_by_axis(kernel, config, "cute_vector_widths", 1)
    if sizes is None or requested is None or widths is None:
        return {}
    threads: dict[int, int] = {}
    for block_id, value in requested.items():
        if not isinstance(value, int) or block_id not in sizes:
            return {}
        # No axis takes more threads than a CTA has.
        threads[block_id] = min(
            value if value > 0 else sizes[block_id], _MAX_CTA_THREADS
        )
    # A CTA runs one chain of loops at a time (``paths``): its threads and
    # tile are those of the chain that takes the most.
    paths = [path["axes"] for path in kernel["paths"]] or [list(sizes)]
    cta_threads = max(
        min(math.prod(threads.get(b, 1) for b in path), _MAX_CTA_THREADS)
        for path in paths
    )
    tile = max(math.prod(sizes[b] for b in path) for path in paths)
    out: dict[str, float] = {
        "cute.log2_cta_threads": log2(cta_threads),
        "cute.log2_elems_per_thread": log2(max(tile / cta_threads, 1.0)),
    }
    contiguous = kernel["contiguous_axis"]
    if contiguous is None:
        return out
    along = threads.get(contiguous, 1)
    run = _lane_run(kernel, config, sizes, threads, contiguous)
    layouts = knob_by_axis(kernel, config, "cute_lane_layouts", "blocked")
    if run is None or layouts is None:
        return out
    lanes, per_thread, knob_axis = run
    width = widths.get(knob_axis, 1)
    if not isinstance(width, int):
        return out
    # A vector holds no more than the elements a thread walks along the axis.
    width = min(width, per_thread)
    rows = kernel["memory_ops"]
    itemsize = max(
        (op["itemsize"] for op in rows if op["contiguous_axis"] == contiguous),
        default=0,
    )
    out["cute.vector_bytes"] = float(width * itemsize)
    # The bytes one warp instruction reads contiguously, which decides how
    # much of each memory transaction it uses: its lanes along the axis
    # times their vectors when neighbouring lanes hold neighbouring vectors
    # (a "strided" lane layout, which a reduction always has, or one vector
    # per thread); one vector when each thread walks a run of its own
    # ("blocked").
    reduction = any(
        a["block_id"] == contiguous and a["role"] == "reduction" for a in kernel["axes"]
    )
    if not reduction and layouts.get(knob_axis) != "strided" and per_thread > width:
        lanes = 1
    out["cute.log2_warp_bytes"] = log2(lanes * width * itemsize)
    out["cute.log2_contiguous_threads"] = log2(along)
    out["cute.log2_contiguous_vectors"] = log2(per_thread / width)
    loads = [op for op in rows if op["kind"] == "load" and not op["broadcast"]]
    load_bytes = sum(op["accessed_numel"] * op["itemsize"] for op in loads)
    across = sum(
        op["accessed_numel"] * op["itemsize"]
        for op in loads
        if op["contiguous_axis"] not in (None, contiguous)
        and threads.get(op["contiguous_axis"], 1) < along
    )
    if load_bytes:
        out["cute.uncoalesced_load_share"] = across / load_bytes
    return out


def _thread_axes(
    kernel: Mapping[str, Any],
    config: Mapping[str, object],
    sizes: Mapping[int, int],
    threads: Mapping[int, int],
    path: list[int],
) -> list[tuple[list[int], int, int]] | None:
    """The launch's thread axes for the loop chain ``path``, x first: each
    as the axes it walks (the fastest first) and its threads.  None when
    ``config``'s loop orders do not fit the kernel.  Each also names the
    axis whose ``cute_vector_widths`` and ``cute_lane_layouts`` entries it
    uses: its own, or a flattened tile's last.

    Reductions with more than one thread take the first thread axes
    (``reduction_axis_first``); then the chain's tiles, outermost first, each
    giving its axes thread axes in its loop order (``loop_orders``).  A
    flattened tile (``flatten_loops``) takes one thread axis for all of its
    threads, over a flat index that walks the last axis of the order (of more
    than one element) fastest.  Axes with one thread take no thread axis.
    """
    orders = knob_by_axis(kernel, config, "loop_orders", None)
    flat = knob_by_axis(kernel, config, "flatten_loops", False)
    if orders is None or flat is None:
        return None
    role = {a["block_id"]: a["role"] for a in kernel["axes"]}
    extent = {a["block_id"]: a["extent"] for a in kernel["axes"]}
    groups = {b: g for g in kernel["knobs"].get("loop_orders", []) for b in g}

    def count(b: int) -> int:
        return min(threads.get(b, 1), sizes.get(b, 1))

    reductions = [b for b in path if role.get(b) == "reduction"]
    out = [([b], count(b), b) for b in reductions if count(b) > 1]
    seen = set(reductions)
    for b in path:
        if b in seen:
            continue
        group = groups.get(b, [b])
        seen.update(group)
        order = orders.get(b)
        if order is None:
            order = [*range(len(group))]
        if (
            not isinstance(order, list)
            or not all(type(i) is int for i in order)
            or sorted(order) != [*range(len(group))]
        ):
            return None
        ordered = [group[i] for i in order]
        if flat.get(b) is True:
            walked = [a for a in reversed(ordered) if extent.get(a, 1) > 1]
            out.append((walked, math.prod(map(count, group)), group[-1]))
        else:
            out.extend(([a], count(a), a) for a in ordered if count(a) > 1)
    return out


def _lane_run(
    kernel: Mapping[str, Any],
    config: Mapping[str, object],
    sizes: Mapping[int, int],
    threads: Mapping[int, int],
    axis: int,
) -> tuple[int, int, int] | None:
    """The lanes of one warp that step along ``axis``, the elements along
    it each thread walks, and the axis whose vector and lane-layout knobs
    its thread axis uses (:func:`_thread_axes`).  None when ``config``
    does not fit the kernel.

    A launch numbers a warp's lanes along thread axis x first
    (:func:`_thread_axes`): the threads of the thread axes ahead of ``axis``'s
    split the warp before it gets lanes, and a thread axis past z runs as a
    loop in each thread instead.  A flattened tile's lanes step along the
    axis its flat index walks fastest, so another of its axes gets none.
    """
    path = next((p["axes"] for p in kernel["paths"] if axis in p["axes"]), [*sizes])
    thread_axes = _thread_axes(kernel, config, sizes, threads, path)
    if thread_axes is None:
        return None
    index = next(
        (i for i, (walked, _, _) in enumerate(thread_axes) if axis in walked), None
    )
    if index is None:
        # No thread axis: each thread walks the whole axis.
        return 1, sizes.get(axis, 1), axis
    walked, count, knob_axis = thread_axes[index]
    ahead = math.prod(c for _, c, _ in thread_axes[:index])
    per_thread = max(math.prod(sizes.get(b, 1) for b in walked) // count, 1)
    if index >= _THREAD_AXES or walked[0] != axis:
        return 1, per_thread, knob_axis
    return min(count, max(_WARP // ahead, 1)), per_thread, knob_axis
