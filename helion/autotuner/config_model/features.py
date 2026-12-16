"""Features: the facts of a kernel, and of a config for it, as named numbers.

A config model (``model``) scores configs of kernels it has never seen, so it
needs inputs that mean the same thing from kernel to kernel. Facts
(``helion._compiler.analysis``) do not: they name block ids, graph nodes and
``Config.indexing`` slots of one kernel. Features are projections of facts
into named values that do:

- ``kernel_features(device_ir, env)``: the config-independent description of
  a bound kernel, a JSON-able dict computed once per kernel from its facts:
  kernel-wide scalars (``scalars``), a row per axis (``axes``: the block id,
  its extent, its role -- a grid axis, a reduction or another device loop --,
  the root it belongs to and the block size the kernel fixes, if any), the
  grid axes of each root (``roots``), the axes of each chain of nested loops
  a CTA runs (``paths``), a row per memory op (``memory_ops``: the axes it
  is subscripted by and the one it is contiguous along), and, for each
  per-axis knob (``ConfigSpec.per_axis_fields``), the block ids of each of
  its entries (``knobs``), so a config's lists can be read by axis.
- ``config_features(kernel_features, config, surface)``: the features of one
  config of that kernel: its knobs, and quantities that only the pair of
  kernel and config has (the CTAs a grid launches, the waves they take, the
  elements of a CTA's tile, the block along the axis most bytes are
  contiguous along). A pure function of the kernel features and the config
  dict, so it runs on logged searches offline exactly as it runs in a
  search. The backend adds its own through
  ``BackendSearchSurface.config_features`` (the threads and vector widths of
  the CuTe backend's lanes, say), so this module names no backend knob.

Feature names are stable strings; a model records the names it was trained
on, and a feature a kernel or config lacks is missing (NaN), not zero.
``FEATURES_VERSION`` changes whenever an existing feature changes meaning.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from typing import Any

import torch

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ..._compiler.compile_environment import CompileEnvironment
    from ..._compiler.device_ir import DeviceIR
    from ..config_spec import MemoryOpFact
    from ..search_surface import BackendSearchSurface

FEATURES_VERSION = 2

KernelFeatures = dict[str, Any]

# A string knob becomes a one-hot feature named after its value; longer
# values are cut, so a free-form string cannot make unbounded names.
_MAX_ONE_HOT_VALUE = 32


def log2(value: float) -> float:
    """``log2(value)``, NaN (missing) for a value that is not positive."""
    return math.log2(value) if value > 0 else math.nan


def _contiguous_axis(fact: MemoryOpFact) -> int | None:
    """The block id of the axis ``fact`` is contiguous along: that of its
    stride-1, unscaled, non-scalar subscript of more than one element (for a
    plain slice, the block of the dim it spans), None when no subscript is.
    A dim of one element has no meaningful stride."""
    extents = fact.subscript_extents
    for index, stride in enumerate(fact.subscript_strides):
        if stride != 1 or (index < len(extents) and extents[index] <= 1):
            continue
        scales = fact.subscript_index_scales
        if index < len(scales) and scales[index] != 1:
            return None  # a strided gather along the stride-1 dim
        scalars = fact.subscript_is_scalar
        if index < len(scalars) and scalars[index]:
            continue
        return _axis_at(fact, index)
    return None


def _axis_at(fact: MemoryOpFact, index: int) -> int | None:
    for ids in (
        fact.subscript_affine_block_ids,
        fact.subscript_block_ids,
        fact.indexed_block_ids,
    ):
        if index < len(ids) and ids[index] is not None:
            return ids[index]
    return None


def _memory_op_row(
    fact: MemoryOpFact,
    roots: Sequence[Sequence[int]],
    extent: Callable[[int], int],
) -> dict[str, Any]:
    """One memory op: its kind and element size, the axes its non-scalar
    subscripts index (``axes``), the axis it is contiguous along, the
    elements it moves, whether it gathers, whether it is broadcast (a stride-0
    dim, or no grid axis of any root: every CTA reads the same elements) and
    whether it is reused (it misses a grid axis of a root it is in, so the
    CTAs along that axis read the same elements, as a matmul's operands
    are)."""
    scalars = fact.subscript_is_scalar
    count = max(
        len(fact.subscript_strides),
        len(fact.subscript_block_ids),
        len(fact.indexed_block_ids),
    )
    axes = [
        _axis_at(fact, i) for i in range(count) if not (i < len(scalars) and scalars[i])
    ]
    covered = {a for a in axes if a is not None}
    touched = [set(root) for root in roots if set(root) & covered]
    extents = fact.subscript_extents
    stride_zero = any(
        stride == 0 and (i >= len(extents) or extents[i] > 1)
        for i, stride in enumerate(fact.subscript_strides)
    )
    numel = int(fact.accessed_numel or 0)
    if fact.gather_numel is not None:
        # A gather moves what its indices address, not its whole table.
        numel = fact.gather_numel * math.prod(
            extent(b) for b in fact.loaded_index_block_ids if b is not None
        )
    return {
        "kind": fact.kind,
        "itemsize": fact.dtype.itemsize if isinstance(fact.dtype, torch.dtype) else 0,
        "graph_id": fact.graph_id,
        "axes": axes,
        "contiguous_axis": _contiguous_axis(fact),
        "broadcast": stride_zero or (any(roots) and not touched),
        "reused": any(not root <= covered for root in touched),
        "accessed_numel": numel,
        "gather": fact.gather_numel is not None or bool(fact.loaded_index_block_ids),
    }


def _fixed_block_size(env: CompileEnvironment, block_id: int) -> int | None:
    """The block size of ``block_id`` when the kernel fixes it
    (``hl.tile(..., block_size=n)``; one for an ``hl.grid``, whose step is
    no tile), None when the config chooses it."""
    from ..._compiler.compile_environment import FixedBlockSizeSource

    source = env.block_sizes[block_id].block_size_source
    if not isinstance(source, FixedBlockSizeSource) or source.varies_with_config:
        return None
    if source.grid_step:
        return 1
    return int(env.size_hint(source.value))


def _loop_paths(
    device_ir: DeviceIR, rows: Sequence[Mapping[str, Any]], role: Mapping[int, str]
) -> list[dict[str, Any]]:
    """Each chain of nested device loops one CTA runs, root to innermost:
    its root and the axes it tiles at once (the root's grid axes, the
    blocks of every loop on the chain, and the reduction axes the memory ops
    on the chain index). Sibling loops run one after the other, so they
    are separate chains."""
    from ..._compiler.device_ir import ForLoopGraphInfo
    from ..._compiler.device_ir import ReductionLoopGraphInfo
    from ..._compiler.device_ir import control_flow_child_graph_ids

    ops_axes: dict[int, set[int]] = {}
    for row in rows:
        ops_axes.setdefault(row["graph_id"], set()).update(
            b for b in row["axes"] if b is not None and role.get(b) == "reduction"
        )
    paths: list[dict[str, Any]] = []

    def walk(graph_id: int, root: int, axes: list[int]) -> None:
        info = device_ir.graphs[graph_id]
        if isinstance(info, ForLoopGraphInfo):
            axes = [*axes, *(b for b in info.block_ids if b not in axes)]
        axes = [*axes, *sorted(ops_axes.get(graph_id, set()) - set(axes))]
        children = dict.fromkeys(
            child
            for node in info.graph.nodes
            for child in control_flow_child_graph_ids(node)
            if not isinstance(device_ir.graphs[child], ReductionLoopGraphInfo)
        )
        if not children:
            path = {"root": root, "axes": axes}
            if path not in paths:
                paths.append(path)
        for child in children:
            walk(child, root, axes)

    for root, (graph_id, grid) in enumerate(
        zip(device_ir.root_ids, device_ir.grid_block_ids, strict=True)
    ):
        walk(graph_id, root, list(grid))
    return paths


def kernel_features(device_ir: DeviceIR, env: CompileEnvironment) -> KernelFeatures:
    """The config-independent features of the kernel ``device_ir`` lowers,
    from its core facts (``helion._compiler.analysis.core``)."""
    # Imported here, so that helion.autotuner, which loads while
    # helion.language initializes, may import this module.
    from ..._compiler.analysis import core
    from ..._compiler.device_ir import ForLoopGraphInfo
    from ..._compiler.device_ir import ReductionLoopGraphInfo

    spec = env.config_spec
    analyses = device_ir.analyses
    reductions = analyses.get(core.ReductionAnalysis)
    pointwise = analyses.get(core.PointwiseAnalysis)
    matmul = analyses.get(core.MatmulAnalysis)

    roots = [list(ids) for ids in device_ir.grid_block_ids]
    root_of = {b: r for r, ids in enumerate(roots) for b in ids}
    reduction_ids = {d.block_id for d in reductions.reductions}
    knobs = {
        key: [list(item.block_ids) for item in field]
        for key, field in spec.per_axis_fields().items()
    }

    def extent_of(block_id: int) -> int:
        return int(env.block_sizes[block_id].size_hint())

    # A rolled reduction's loop is a copy of the persistent one's ops: count
    # each op once.
    facts = [
        f
        for f in analyses.get(core.MemoryOpAnalysis)
        if not (
            0 <= f.graph_id < len(device_ir.graphs)
            and isinstance(device_ir.graphs[f.graph_id], ReductionLoopGraphInfo)
        )
    ]
    rows = [_memory_op_row(f, roots, extent_of) for f in facts]

    block_ids = {b for ids in roots for b in ids}
    block_ids.update(b for ids in knobs.values() for entry in ids for b in entry)
    block_ids.update(b for r in rows for b in r["axes"] if b is not None)
    block_ids.update(
        b
        for info in device_ir.graphs
        if isinstance(info, ForLoopGraphInfo)
        and not isinstance(info, ReductionLoopGraphInfo)
        for b in info.block_ids
    )
    axes: list[dict[str, Any]] = []
    for block_id in sorted(block_ids):
        info = env.block_sizes[block_id]
        if block_id in root_of:
            role = "grid"
        elif block_id in reduction_ids or info.reduction:
            role = "reduction"
        else:
            role = "loop"
        axes.append(
            {
                "block_id": block_id,
                "extent": extent_of(block_id),
                "role": role,
                "root": root_of.get(block_id, -1),
                "fixed_block": _fixed_block_size(env, block_id),
            }
        )
    extent = {a["block_id"]: a["extent"] for a in axes}
    role = {a["block_id"]: a["role"] for a in axes}
    paths = _loop_paths(device_ir, rows, role)

    loads = [r for r in rows if r["kind"] == "load"]
    stores = [r for r in rows if r["kind"] == "store"]
    for load in loads:
        axis = load["contiguous_axis"]
        # Read along one axis and written along another: a transposing copy.
        load["transposed"] = (
            axis is not None
            and not load["broadcast"]
            and any(
                axis in store["axes"]
                and store["contiguous_axis"] is not None
                and store["contiguous_axis"] != axis
                for store in stores
            )
        )

    # The axis most bytes are contiguous along, loads before stores.
    weight: dict[int, tuple[int, int]] = {}
    for row in rows:
        axis = row["contiguous_axis"]
        if axis is None:
            continue
        moved = row["accessed_numel"] * row["itemsize"]
        load_bytes, store_bytes = weight.get(axis, (0, 0))
        if row["kind"] == "load":
            load_bytes += moved
        else:
            store_bytes += moved
        weight[axis] = (load_bytes, store_bytes)
    contiguous = max(weight, key=lambda b: (weight[b], -b), default=None)

    sized = [d for d in reductions.reductions if d.size_hint]
    capability = spec.target_device_capability or (0, 0)
    grid_numel = sum(math.prod(extent[b] for b in ids) for ids in roots)
    scalars: dict[str, float] = {
        "device.num_sm": float(spec.num_sm),
        "device.capability": float(capability[0] * 10 + capability[1]),
        "kernel.roots": float(len(roots)),
        "kernel.grid_axes": float(sum(r == "grid" for r in role.values())),
        "kernel.loop_axes": float(sum(r == "loop" for r in role.values())),
        "kernel.loop_paths": float(len(paths)),
        "kernel.loads": float(len(loads)),
        "kernel.stores": float(len(stores)),
        "kernel.broadcast_loads": float(sum(r["broadcast"] for r in loads)),
        "kernel.reused_loads": float(sum(r["reused"] for r in loads)),
        "kernel.gather_ops": float(sum(r["gather"] for r in rows)),
        "kernel.noncontiguous_loads": float(
            sum(
                r["contiguous_axis"] is None and not r["broadcast"] and not r["gather"]
                for r in loads
            )
        ),
        "kernel.transposed_loads": float(sum(r["transposed"] for r in loads)),
        "kernel.log2_grid_numel": log2(grid_numel),
        "kernel.log2_load_numel": log2(
            max((r["accessed_numel"] for r in loads), default=0)
        ),
        "kernel.log2_store_numel": log2(sum(r["accessed_numel"] for r in stores)),
        "kernel.log2_bytes": log2(
            sum(r["accessed_numel"] * r["itemsize"] for r in rows)
        ),
        "kernel.max_itemsize": float(max((r["itemsize"] for r in rows), default=0)),
        "kernel.reductions": float(len(sized)),
        "kernel.log2_reduction_extent": log2(
            max((d.size_hint for d in sized), default=0)
        ),
        "kernel.pointwise": float(pointwise is not None),
        "kernel.matmul": float(matmul is not None),
    }
    if contiguous is not None:
        scalars["kernel.log2_contiguous_extent"] = log2(extent[contiguous])
        scalars[f"kernel.contiguous_axis={role[contiguous]}"] = 1.0
    if pointwise is not None:
        scalars["pointwise.slab_numel"] = float(pointwise.slab_numel)
        scalars["pointwise.sfu_ops"] = float(pointwise.sfu_ops)
        scalars["pointwise.compute_itemsize"] = float(pointwise.compute_itemsize)
    return {
        "version": FEATURES_VERSION,
        "backend": env.backend.name,
        # A missing feature is left out (NaN is no JSON number).
        "scalars": _finite(scalars),
        "axes": axes,
        "roots": roots,
        "paths": paths,
        "knobs": knobs,
        "contiguous_axis": contiguous,
        "memory_ops": rows,
    }


def _finite(features: Mapping[str, object]) -> dict[str, float]:
    """The features with a finite number for a value. A missing feature,
    NaN, is dropped, and so is a value a log wrote as text (``"nan"``)."""
    return {
        name: float(value)
        for name, value in features.items()
        if isinstance(value, (int, float)) and math.isfinite(value)
    }


def knob_by_axis(
    kernel: Mapping[str, Any],
    config: Mapping[str, object],
    key: str,
    default: object,
) -> dict[int, object] | None:
    """The value of per-axis knob ``key`` of ``config`` for each block id of
    its entries (``kernel["knobs"]``); ``default`` for each when ``config``
    omits the knob, None when its list does not fit the kernel's."""
    entries = kernel["knobs"].get(key, [])
    value = config.get(key)
    if value is None:
        values: Sequence[object] = [default] * len(entries)
    elif isinstance(value, (list, tuple)) and len(value) == len(entries):
        values = value
    else:
        return None
    return {b: v for ids, v in zip(entries, values, strict=True) for b in ids}


def axis_sizes(
    kernel: Mapping[str, Any], config: Mapping[str, object]
) -> dict[int, int] | None:
    """The elements of each axis one CTA covers at a time under ``config``:
    its block size (the config's, or the kernel's fixed one), a reduction's
    chunk (all of it when not rolled), one for a grid axis without a block
    size, the whole extent for any other; never more than the extent. None when ``config``'s block sizes do
    not fit the kernel."""
    blocks = knob_by_axis(kernel, config, "block_sizes", None)
    loops = knob_by_axis(kernel, config, "reduction_loops", None)
    if blocks is None or loops is None or None in blocks.values():
        return None
    sizes: dict[int, int] = {}
    for axis in kernel["axes"]:
        block_id = axis["block_id"]
        size = blocks.get(block_id)
        if size is None:
            size = axis["fixed_block"]
        if size is None:
            size = loops.get(block_id)
        if size is None:
            size = 1 if axis["role"] == "grid" else axis["extent"]
        if not isinstance(size, int) or isinstance(size, bool):
            return None
        sizes[block_id] = max(min(size, axis["extent"]), 1)
    return sizes


def _knob_features(config: Mapping[str, object]) -> dict[str, float]:
    """Every knob of ``config`` as named numbers: a scalar as itself (a
    string as a one-hot ``knob.<key>=<value>``), a list by its
    position-free summaries (a list of strings by the count of each value, a
    list of numbers by its maximum, minimum and product); the geometry
    features read the per-axis lists by axis."""
    out: dict[str, float] = {}
    for key, value in config.items():
        if isinstance(value, (bool, int, float)):
            out[f"knob.{key}"] = float(value)
        elif isinstance(value, str):
            out[f"knob.{key}={value[:_MAX_ONE_HOT_VALUE]}"] = 1.0
        elif isinstance(value, (list, tuple)):
            flat = [v for v in value if not isinstance(v, (list, tuple, dict))]
            numbers = [
                float(v)
                for v in flat
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            ]
            if numbers and len(numbers) == len(flat):
                out[f"knob.{key}.max"] = max(numbers)
                out[f"knob.{key}.min"] = min(numbers)
                out[f"knob.{key}.log2_prod"] = log2(math.prod(numbers))
            for v in flat:
                if isinstance(v, (str, bool)) or v is None:
                    text = str(v)[:_MAX_ONE_HOT_VALUE]
                    name = f"knob.{key}={text}.count"
                    out[name] = out.get(name, 0.0) + 1.0
    return out


def config_features(
    kernel: KernelFeatures,
    config: Mapping[str, object],
    surface: BackendSearchSurface | None = None,
) -> dict[str, float]:
    """The features of ``config`` for the kernel of ``kernel`` (its
    ``kernel_features``): the kernel's scalars, the config's knobs, and the
    launch geometry they make together."""
    out = dict(kernel["scalars"])
    out.update(_knob_features(config))
    sizes = axis_sizes(kernel, config)
    if sizes is not None:
        extent = {a["block_id"]: a["extent"] for a in kernel["axes"]}
        roots = kernel["roots"]
        grid = {b for ids in roots for b in ids}
        ctas = sum(math.prod(-(-extent[b] // sizes[b]) for b in ids) for ids in roots)
        out["geom.log2_ctas"] = log2(ctas)
        out["geom.waves"] = ctas / max(kernel["scalars"]["device.num_sm"], 1.0)
        out["geom.log2_tile"] = log2(
            max((math.prod(sizes[b] for b in ids) for ids in roots), default=1)
        )
        # Of the chains of loops a CTA runs, the one with the largest tile.
        out["geom.log2_inner_tile"] = log2(
            max(
                (
                    math.prod(sizes[b] for b in path["axes"] if b not in grid)
                    for path in kernel["paths"]
                ),
                default=1,
            )
        )
        contiguous = kernel["contiguous_axis"]
        if contiguous is not None:
            out["geom.log2_contiguous_block"] = log2(sizes[contiguous])
            out["geom.contiguous_block_covers"] = sizes[contiguous] / extent[contiguous]
    loops = knob_by_axis(kernel, config, "reduction_loops", None)
    if loops:
        rolled = [c for c in loops.values() if isinstance(c, int)]
        out["geom.rolled_reductions"] = float(len(rolled))
        if rolled:
            out["geom.log2_reduction_chunk"] = log2(min(rolled))
    if surface is not None:
        out.update(surface.config_features(kernel, config))
    return _finite(out)
