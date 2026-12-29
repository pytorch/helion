"""Static row packets for the fragment lowering's host loads and stores.

``cute_fragment_vector_io``: a host tensor window whose innermost logical
coordinate walks a unit-stride tensor dimension in whole, aligned groups is
moved as 16-byte packets (four fp32, eight 16-bit, or sixteen byte elements)
instead of one scalar per element. The proof uses these facts:

* the tensor's strides are static, the innermost indexed dimension has
  stride 1 and every other stride is a multiple of the packet (so a packet
  starting at an aligned base stays aligned),
* the base pointer is 16-byte aligned (an input's specialized residue or a
  fresh wrapper allocation with a static storage offset),
* the innermost index is a full slice, a tile whose block size and both
  interval bounds are packet multiples, or an ``hl.arange`` window starting
  at a packet multiple, over a static extent that is a packet multiple,

so one address and one predicate can serve a packet. The emitted transfer
checks the launched tensor layout: a host view can have an offset different
from the trace. Other layouts use the original per-element addresses and masks.

``cute_fragment_packet_loads`` can also prove packets across sibling gathers
or compare the scalar addresses within one gather at run time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import sympy
import torch
from torch.fx import Node

from .memory_ops import tensor_has_specialized_base_alignment
from .packet_loads import PACKET_DTYPES

if TYPE_CHECKING:
    from ..compile_environment import CompileEnvironment
    from .fragment_context import FragmentContext
    from .fragment_context import HostTensor

KEY = "cute_fragment_vector_io"
PACKET_BYTES = 16


def packet_lanes(dtype: torch.dtype) -> int | None:
    if dtype not in PACKET_DTYPES:
        return None
    return PACKET_BYTES // dtype.itemsize


def host_base_aligned(env: CompileEnvironment, tensor: torch.Tensor) -> bool:
    """Whether to offer an aligned packet at this binding; recheck the launch."""
    offset = tensor.storage_offset()
    if not isinstance(offset, int) or (offset * tensor.dtype.itemsize) % PACKET_BYTES:
        return False
    return tensor_has_specialized_base_alignment(
        env, tensor, PACKET_BYTES
    ) or env.tensor_storage_is_compiler_allocated(tensor)


def static_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, torch.SymInt):
        node = value.node
        if node.has_hint() and node.expr.is_number:
            return int(sympy.Integer(node.expr))
    return None


def static_strides(
    env: CompileEnvironment, tensor: torch.Tensor
) -> tuple[int, ...] | None:
    """Static strides which hold whenever the emitted packet is used.

    An Inductor placeholder can be contiguous even when the graph keeps an
    input stride symbolic. A wrapper clone can preserve that input layout;
    its freshly allocated base only proves pointer alignment.
    """
    if not env.traced_strides_hold(tensor):
        return None
    strides = [static_int(s) for s in tensor.stride()]
    if any(s is None for s in strides):
        return None
    return tuple(s for s in strides if s is not None)


def row_packet_lanes(
    compiler: FragmentContext,
    tensor: HostTensor,
    indices: list[object],
    values: dict[Node, object],
    shape: tuple[int, ...],
    dtype: torch.dtype,
    index_coordinates: list[tuple[int | None, ...]],
) -> int | None:
    """The packet width (in elements) when the window's innermost coordinate
    may be moved as whole aligned packets; None keeps the scalar walk."""
    if not host_base_aligned(compiler.env, tensor.value):
        return None
    return contiguous_packet_lanes(
        compiler, tensor, indices, values, shape, dtype, index_coordinates
    )


def contiguous_packet_lanes(
    compiler: FragmentContext,
    tensor: HostTensor,
    indices: list[object],
    values: dict[Node, object],
    shape: tuple[int, ...],
    dtype: torch.dtype,
    index_coordinates: list[tuple[int | None, ...]],
    lanes: int | None = None,
) -> int | None:
    """The address and predicate of the first lane cover the whole packet.

    The packet holds ``lanes`` elements, 16 bytes unless given. This does not
    prove base alignment: callers guard the effective address at runtime or
    separately prove that the allocation and its offset align.
    """
    from .fragment_context import Fragment

    if lanes is None or packet_lanes(dtype) is None:
        lanes = packet_lanes(dtype)
    if lanes is None or not shape or shape[-1] % lanes or shape[-1] < lanes:
        return None
    fake = tensor.value
    if fake.dtype != dtype:
        return None
    strides = static_strides(compiler.env, fake)
    if strides is None:
        return None
    ordinals = [ordinal for ordinal, index in enumerate(indices) if index is not None]
    if not ordinals or len(ordinals) != fake.ndim:
        return None
    last = ordinals[-1]
    inner_dim = fake.ndim - 1
    if strides[inner_dim] != 1 or any(
        stride % lanes for dim, stride in enumerate(strides) if dim != inner_dim
    ):
        return None
    # The innermost result coordinate must be the one the last index consumes,
    # and no other index may read it.
    inner_axis = len(shape) - 1
    if tuple(index_coordinates[last]) != (inner_axis,) or any(
        inner_axis in index_coordinates[ordinal]
        for ordinal in ordinals
        if ordinal != last
    ):
        return None
    size = compiler.static_extent(fake.shape[inner_dim])
    if size is None or size % lanes:
        return None
    index = indices[last]
    if isinstance(index, slice):
        return lanes if index == slice(None) and size == shape[-1] else None
    if isinstance(index, Node):
        value = values.get(index)
        proxy = index.meta.get("val")
        if isinstance(value, Fragment):
            affine = value.affine
            if (
                affine is None
                or value.shape != (shape[-1],)
                or value.logical_domain is not None
                or value.snapshot is not None
            ):
                return None
            start, step = affine
            if step != 1 or start % lanes or start < 0 or start + shape[-1] > size:
                return None
            return lanes
        if isinstance(proxy, torch.SymInt):
            block = compiler.env.resolve_block_id(proxy)
            if (
                block is None
                or block not in compiler.offsets
                or proxy._sympy_() != compiler.env.block_sizes[block].var._sympy_()
            ):
                return None
            block_size = compiler.df.resolved_block_size(block)
            if not isinstance(block_size, int) or block_size % lanes:
                return None
            # A root or nested tile starts at begin + i * block_size. The
            # predicate tests only the first lane, so neither edge may cut a packet.
            bounds = compiler.tile_intervals.get(compiler.offsets[block])
            if bounds is None:
                return None
            begin, end = bounds
            if not 0 <= begin <= end <= size or begin % lanes or end % lanes:
                return None
            return lanes if block_size == shape[-1] else None
    return None


def copy_atom(dtype: str, *, bits: int = PACKET_BYTES * 8) -> str:
    return (
        "cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), "
        f"{dtype}, num_bits_per_copy={bits})"
    )


def launched_packet_layout(tensor: HostTensor, lanes: int, nbytes: int) -> list[str]:
    """Terms under which the launched tensor still walks ``nbytes``-aligned
    packets of ``lanes`` elements along its last dim: the launch schema's
    base alignment, a unit last stride and whole-packet strides elsewhere. A
    host wrapper can launch another layout than the one the binding traced."""
    name, inner = tensor.name, tensor.value.ndim - 1
    return [
        f"cutlass.const_expr({name}.iterator.alignment >= {nbytes})",
        f"{name}.layout.stride[{inner}] == 1",
        *(f"{name}.layout.stride[{d}] % {lanes} == 0" for d in range(inner)),
    ]


def load_register_packet(
    compiler: FragmentContext,
    pointer: str,
    mask: str,
    lanes: int,
    dtype: torch.dtype,
    *,
    prefix: str = "fragment_packet",
) -> str:
    """Move an aligned host packet into registers, or fill the packet with zeros."""
    name = compiler.df.new_var(prefix)
    scalar = compiler.dtype(dtype)
    layout = f"cute.make_layout(({lanes},))"
    compiler.emit(f"{name} = cute.make_rmem_tensor({layout}, {scalar})")
    compiler.emit(f"{name}.fill({scalar}(0))")
    compiler.emit(
        f"if {mask}:\n"
        f"    cute.copy({copy_atom(scalar, bits=8 * lanes * dtype.itemsize)}, cute.make_tensor({pointer}.align({lanes * dtype.itemsize}), {layout}), {name})"
    )
    return name
