"""Lower scalar-indexed loads from TPU VMEM-resident tensor references.

TPU VMEM is physically tiled in the two minor dimensions, and Mosaic cannot
project a runtime scalar index out of either one directly. For 32-bit dtypes
a dynamic index on the second-minor dimension is legal in the ref subscript
itself (``ref[i, :]``); the lane dimension is then selected with a static
index after the load. Packed dtypes and dynamic lane indices instead load
the window, pad it to the physical tile, rotate the requested element to
index zero, widen to a 32-bit register type, and extract statically.

``classify_vmem_scalar_load`` decides whether a load needs this lowering;
``emit_vmem_scalar_load`` generates it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import sympy
import torch
from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols

from helion._compat import shape_env_size_hint
from helion._compiler.ast_extension import expr_from_string

if TYPE_CHECKING:
    import ast

    from helion._compiler.inductor_lowering import CodegenState


@dataclass(frozen=True)
class VmemScalarLoad:
    """Runtime scalar indices on the minor dims of a VMEM-resident tensor.

    Attributes:
        scalar_dims: Minor dims (non-negative) that are scalar-indexed.
        extents: Extent of each scalar dim in the kernel's resident VMEM
            window (tensor dim size capped by the configured block size).
        static_indices: Normalized literal index for each scalar dim, or
            ``None`` when the index is only known at runtime.
        patterns: Per-dim indexing pattern, one entry per tensor dim.
        counts_from_the_end: Whether the runtime index of each scalar dim is
            a symbolic integer that can be below zero when the kernel runs
            (``indexing_strategy.scalar_index_may_be_negative``): it then
            counts from the end of its dim. Scalar tensors are handled
            separately in ``indexed_load``.
    """

    scalar_dims: list[int]
    extents: dict[int, int]
    static_indices: dict[int, int | None]
    patterns: tuple[object, ...]
    counts_from_the_end: dict[int, bool]

    def has_runtime_index(self, dim: int) -> bool:
        """Whether ``dim`` (may be negative) has a runtime-only scalar index."""
        dim %= len(self.patterns)
        return dim in self.static_indices and self.static_indices[dim] is None


def _is_scalar_index_pattern(pattern: object) -> bool:
    from helion._compiler.pallas.plan_tiling import ArbitraryIndexPattern
    from helion._compiler.pallas.plan_tiling import TensorIndexPattern
    from helion._compiler.pallas.plan_tiling import TileBeginWithOffsetPattern

    return isinstance(pattern, (ArbitraryIndexPattern, TileBeginWithOffsetPattern)) or (
        isinstance(pattern, TensorIndexPattern) and pattern.index_ndim == 0
    )


def _is_32bit(dtype: torch.dtype) -> bool:
    return dtype.itemsize == 4


def _resident_extent(state: CodegenState, tensor: torch.Tensor, dim: int) -> int:
    """Return the extent of one dimension in the kernel's resident VMEM window."""
    from helion._compiler.compile_environment import CompileEnvironment
    from helion._compiler.pallas.plan_tiling import shifted_tile

    env = CompileEnvironment.current()
    tiling = state.device_function.pallas_tensor_dim_tilings[id(tensor)][dim]
    dim_size = tensor.shape[dim]
    if isinstance(dim_size, torch.SymInt) and any(
        shifted_tile(env, bid) for bid in tiling.block_ids
    ):
        # A shifted tile.begin indexes the full resident axis. The roll
        # and pad below need its logical size before launcher padding.
        # Specialize just that extent and guard reuse of this binding.
        expr = env.specialize_expr(env.shape_env.simplify(dim_size._sympy_()))
        if isinstance(expr, sympy.Integer):
            dim_size = int(expr)
        elif (
            isinstance(expr, sympy.Symbol)
            and not free_unbacked_symbols(expr)
            and env.shape_env.var_to_sources.get(expr)
        ):
            dim_size = int(shape_env_size_hint(env.shape_env, expr))
            env.keyed_size_equalities.add((expr, sympy.Integer(dim_size)))
    if not isinstance(dim_size, int):
        raise NotImplementedError(
            "Pallas VMEM scalar load requires a static resident extent"
        )

    if tiling.can_tile and len(tiling.block_ids) == 1:
        block_size = env.block_sizes[tiling.block_ids[0]].from_config(state.config)
        if not isinstance(block_size, int):
            raise NotImplementedError(
                "Pallas VMEM scalar load requires a static block size"
            )
        return min(dim_size, block_size)
    return dim_size


def _static_index(index: str, extent: int) -> int | None:
    """Normalize an integer literal, or return ``None`` for a runtime index."""
    try:
        return int(index) % max(1, extent)
    except ValueError:
        return None


def _runtime_index_counts_from_the_end(entry: object) -> bool:
    """Whether a runtime scalar index counts from the end of its dim where it
    is below zero, by the sign analysis of symbolic integers."""
    from helion._compiler.indexing_strategy import scalar_index_may_be_negative

    if isinstance(entry, torch.fx.Node):
        entry = entry.meta.get("val")
    return isinstance(entry, torch.SymInt) and scalar_index_may_be_negative(entry)


def classify_vmem_scalar_load(
    state: CodegenState,
    tensor: torch.Tensor,
    index_parts: list[str],
    indexing_patterns: list[object],
    entries: list[object],
) -> VmemScalarLoad | None:
    """Decide whether a load needs the VMEM scalar-load lowering.

    ``None`` means an ordinary load: no runtime scalar index on the two minor
    dims, or a form Mosaic already lowers (static 32-bit extracts).

    ``entries`` are the subscript's entries that index a dim (its ``None``
    entries left out), one per ``index_parts`` item.
    """
    from helion._compiler.device_function import PallasMemorySpace
    from helion._compiler.pallas.plan_tiling import NonePattern

    if (
        tensor.dtype.itemsize > 4
        or state.device_function.pallas_memory_space.get(id(tensor))
        != PallasMemorySpace.VMEM
    ):
        return None
    patterns = tuple(p for p in indexing_patterns if not isinstance(p, NonePattern))
    if len(patterns) != tensor.ndim:
        return None
    scalar_dims = [
        d
        for d in range(max(0, tensor.ndim - 2), tensor.ndim)
        if _is_scalar_index_pattern(patterns[d])
    ]
    if not scalar_dims:
        return None
    if _is_32bit(tensor.dtype) and all(index_parts[d].isdigit() for d in scalar_dims):
        # A literal extract needs no roll, even when sharing a VMEM
        # window with a vector store through another host view.
        return None
    extents = {d: _resident_extent(state, tensor, d) for d in scalar_dims}
    static_indices = {d: _static_index(index_parts[d], extents[d]) for d in scalar_dims}
    if _is_32bit(tensor.dtype) and all(
        index is not None for index in static_indices.values()
    ):
        return None

    return VmemScalarLoad(
        scalar_dims=scalar_dims,
        extents=extents,
        static_indices=static_indices,
        patterns=patterns,
        counts_from_the_end={
            d: static_indices[d] is None
            and _runtime_index_counts_from_the_end(entries[d])
            for d in scalar_dims
        },
    )


# TODO(tcombes): Mosaic bug: x_ref[i, 255] with runtime i fails to compile
# when cols > 128 ("dynamic load with unaligned indices"). Fix there, then
# delete the sublane-load rewrite.
def _sublane_load_applies(tensor: torch.Tensor, load: VmemScalarLoad) -> bool:
    """32-bit dtypes can put a runtime sublane index in the ref subscript."""
    if not _is_32bit(tensor.dtype):
        return False
    # TODO(tcombes): when both indices are runtime values, compose the sublane
    # load with a lane roll instead of rolling both axes.
    return load.has_runtime_index(-2) and not load.has_runtime_index(-1)


def _sublane_load_expr(
    tensor: torch.Tensor,
    ref_name: str,
    index_parts: list[str],
    load: VmemScalarLoad,
) -> ast.AST:
    """Emit the ref load with the runtime sublane index in the subscript."""
    lane = tensor.ndim - 1
    parts = [*index_parts]
    row = lane - 1
    if load.counts_from_the_end[row]:
        parts[row] = f"({parts[row]}) % {load.extents[row]}"
    lane_index = load.static_indices.get(lane)
    if lane_index is not None:
        parts[lane] = ":"
    value = f"{ref_name}[{', '.join(parts)}]"
    if lane_index is not None:
        value = f"{value}[..., {lane_index}]"
    return expr_from_string(value)


def _roll_load_expr(
    tensor: torch.Tensor,
    ref_name: str,
    index_parts: list[str],
    load: VmemScalarLoad,
) -> ast.AST:
    """Emit load, pad, roll to index zero, widen, and static extraction."""
    from helion._compiler.compile_environment import CompileEnvironment
    from helion._compiler.pallas.backend import PallasBackend

    window_parts = [*index_parts]
    for dim in load.scalar_dims:
        window_parts[dim] = ":"
    value = f"{ref_name}[{', '.join(window_parts)}]"

    window_dims = [
        d
        for d in range(tensor.ndim)
        if d in load.scalar_dims or not _is_scalar_index_pattern(load.patterns[d])
    ]
    # A tiled access elsewhere may have padded the reference. Truncate
    # the loaded value to its logical extents before adding roll padding.
    # Keep the VMEM load itself full-width for Mosaic.
    slices = [
        f":{max(1, load.extents[d])}" if d in load.scalar_dims else ":"
        for d in window_dims
    ]
    value = f"{value}[{', '.join(slices)}]"
    expand_leading = len(window_dims) == 1
    axis_offset = int(expand_leading)
    if expand_leading:
        # Mosaic dynamic_rotate requires a physically tiled, rank >= 2 vector.
        value = f"jnp.expand_dims({value}, axis=0)"

    env = CompileEnvironment.current()
    assert isinstance(env.backend, PallasBackend)
    physical_dtype = torch.int32 if tensor.dtype == torch.bool else tensor.dtype
    sublane_tiling = env.backend.sublane_tiling(physical_dtype)
    # Predicates are physically int32 in Mosaic VMEM. Convert before layout
    # operations instead of treating predicates as packed 8-bit values.
    if tensor.dtype == torch.bool:
        value = f"lax.convert_element_type({value}, jnp.int32)"

    selectors = [":"] * (len(window_dims) + axis_offset)
    pads = [(0, 0)] * len(selectors)
    rolls: list[tuple[int, str]] = []
    if expand_leading:
        selectors[0] = "0"
    for dim in load.scalar_dims:
        axis = window_dims.index(dim) + axis_offset
        static = load.static_indices[dim]
        if static is not None or load.extents[dim] <= 1:
            selectors[axis] = str(static if static is not None else 0)
            continue
        alignment = 128 if dim == tensor.ndim - 1 else sublane_tiling
        padded_extent = load.extents[dim] + (-load.extents[dim]) % alignment
        pads[axis] = (0, padded_extent - load.extents[dim])
        index = index_parts[dim]
        if load.counts_from_the_end[dim] and padded_extent != load.extents[dim]:
            # A negative integer counts from the end of the dim, as a Python
            # int in that place does: not from the end of the padded window,
            # where the roll alone would take it.
            index = f"({index}) % {load.extents[dim]}"
        rolls.append((axis, f"-({index}) % {padded_extent}"))
        selectors[axis] = "0"
    if expand_leading and rolls:
        pads[0] = (0, sublane_tiling - 1)

    if any(pad for _, pad in pads):
        value = f"jnp.pad({value}, {tuple(pads)!r})"
    for axis, shift in rolls:
        value = f"pltpu.roll({value}, {shift}, axis={axis})"
    if tensor.dtype != torch.bool and tensor.dtype.itemsize < 4:
        widen_dtype = "jnp.float32" if tensor.dtype.is_floating_point else "jnp.int32"
        value = f"lax.convert_element_type({value}, {widen_dtype})"

    result = f"{value}[{', '.join(selectors)}]"
    if _is_32bit(tensor.dtype):
        return expr_from_string(result)
    return expr_from_string(
        f"lax.convert_element_type({result}, {env.backend.dtype_str(tensor.dtype)})"
    )


def emit_vmem_scalar_load(
    tensor: torch.Tensor,
    ref_name: str,
    index_parts: list[str],
    load: VmemScalarLoad,
) -> ast.AST:
    if _sublane_load_applies(tensor, load):
        return _sublane_load_expr(tensor, ref_name, index_parts, load)
    return _roll_load_expr(tensor, ref_name, index_parts, load)
