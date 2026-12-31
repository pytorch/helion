"""Read the W sibling columns W*iota + j of a readonly matrix in one packet.

Each logical fragment element owns a different contiguous packet of the
host matrix, even though each individual gather is strided across threads.
Keep the original shared publications so consumers can remap their elements.
The proof covers straight-line loads in a root graph, starting with offset
zero, with exactly one logical element per thread.
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch.fx import Node

from ...language import _tracing_ops
from ...language import memory_ops
from ...language import tile_ops
from ...language import view_ops
from ..device_ir import RootGraphInfo
from .fragment_vector_io import PACKET_BYTES
from .fragment_vector_io import launched_packet_layout
from .fragment_vector_io import load_register_packet
from .fragment_vector_io import packet_lanes
from .fragment_vector_io import static_int
from .fragment_vector_io import static_strides
from .lane_memory_order import unversioned_aot_holds_the_code
from .memory_ops import input_base_was_aligned
from .register_loads import has_opaque_inline_asm
from .row_carry_terms import empty_if

if TYPE_CHECKING:
    import ast
    from collections.abc import Callable
    from collections.abc import Sequence

    from ..compile_environment import CompileEnvironment
    from ..device_ir import GraphInfo
    from .fragment_context import Fragment
    from .fragment_context import FragmentContext
    from .fragment_context import HostTensor


def _broadcast(index: object, axes: list[object]) -> Node | None:
    if (
        isinstance(index, Node)
        and index.target in (view_ops.subscript, memory_ops.load)
        and len(index.args) >= 2
        and index.args[1] == axes
        and all(arg is None for arg in index.args[2:])
        and not index.kwargs
        and isinstance(index.args[0], Node)
    ):
        return index.args[0]
    return None


def _member(node: Node) -> tuple[Node, Node, Node, int, int] | None:
    """The matrix, row block, common iota, packet width and column offset."""
    if (
        node.target is not memory_ops.load
        or node.args[2:] != (None, None)
        or node.kwargs
    ):
        return None
    matrix, indices = node.args[:2]
    if (
        not isinstance(matrix, Node)
        or matrix.target is not _tracing_ops._host_tensor
        or not isinstance(indices, (list, tuple))
        or len(indices) != 2
    ):
        return None
    row = _broadcast(indices[0], [slice(None), None])
    column = _broadcast(indices[1], [None, slice(None)])
    if (
        row is None
        or row.target is not tile_ops.tile_index
        or len(row.args) != 1
        or not isinstance(row.args[0], Node)
        or column is None
    ):
        return None
    lane = 0
    if column.target is torch.ops.aten.add.Tensor:
        if len(column.args) != 2 or column.kwargs:
            return None
        column, offset = column.args
        if not isinstance(offset, int):
            return None
        lane = offset
    if (
        not isinstance(column, Node)
        or column.target is not torch.ops.aten.mul.Tensor
        or len(column.args) != 2
        or column.kwargs
    ):
        return None
    iota, width = column.args
    if (
        not isinstance(iota, Node)
        or iota.target is not torch.ops.prims.iota.default
        or iota.kwargs.get("start") != 0
        or iota.kwargs.get("step") != 1
        or not isinstance(iota.args[0], int)
        or not isinstance(width, int)
        or width != packet_lanes(matrix.meta["val"].dtype)
        or not 0 <= lane < width
    ):
        return None
    dtype = iota.kwargs.get("dtype")
    if (
        not isinstance(dtype, torch.dtype)
        or dtype not in (torch.int32, torch.int64)
        or iota.args[0] * width - 1 > torch.iinfo(dtype).max
    ):
        return None
    return matrix, row.args[0], iota, width, lane


class SiblingPacketLoads:
    def __init__(self, env: CompileEnvironment, graphs: Sequence[GraphInfo]) -> None:
        self.members: dict[Node, tuple[Node, int]] = {}
        self.packets: dict[Node, tuple[list[ast.AST], str, str]] = {}
        # Unversioned AOT bundles can reuse code at a different input residue;
        # a stage of a held kernel is held to it (``unversioned_aot_holds_the_code``).
        if unversioned_aot_holds_the_code(env) or has_opaque_inline_asm(graphs):
            return
        for info in graphs:
            if not isinstance(info, RootGraphInfo):
                continue
            groups: dict[tuple[Node, Node, Node, int], list[tuple[Node, int]]] = {}
            for node in info.graph.nodes:
                member = _member(node)
                if member is not None:
                    matrix, block, iota, width, lane = member
                    groups.setdefault((matrix, block, iota, width), []).append(
                        (node, lane)
                    )
            for (matrix, _block, _iota, width), members in groups.items():
                first, start = members[0]
                fake = matrix.meta["val"]
                if fake.ndim != 2:
                    continue
                strides = static_strides(env, fake)
                columns = static_int(fake.size(-1))
                if (
                    start != 0
                    or {j for _, j in members} != set(range(width))
                    or strides is None
                    or strides[-1] != 1
                    or strides[0] % width
                    or columns is None
                    or columns % width
                    # Offer the packet on aligned inputs. The wrapper can
                    # move one, so stage() checks the launched pointer.
                    or not input_base_was_aligned(env, fake, PACKET_BYTES)
                ):
                    continue
                for node, lane in members:
                    self.members[node] = (first, lane)

    def stage(
        self,
        compiler: FragmentContext,
        node: Node,
        tensor: HostTensor,
        value: Fragment,
        address: Callable[[tuple[str, ...]], tuple[str, str]],
        *,
        batched: bool,
    ) -> Fragment | None:
        member = self.members.get(node)
        if (
            member is None
            or math.prod(value.shape) != compiler.threads
            or compiler.block_volume is not None
            or compiler.warp_producer_recorder is not None
        ):
            return None
        first, lane = member
        body = compiler.cg.statements_stack[-1]
        if node is first:
            # The first lane's original predicate also guards the whole packet:
            # each row is a whole number of packets, and all siblings use the
            # same tile row and the same, non-wrapping column iota.
            pointer, mask = address(compiler.coordinates(compiler.thread, value.shape))
            width = packet_lanes(value.dtype)
            assert width is not None
            # A wrapper can change a bound tensor's metadata before launch.
            # The launcher's pointer type and layout come from the *actual*
            # launch argument. Otherwise each member retains its scalar read.
            eligible = compiler.df.new_var("fragment_sibling_layout")
            terms = [
                *launched_packet_layout(tensor, width, PACKET_BYTES),
                f"{tensor.name}.shape[1] % {width} == 0",
            ]
            compiler.emit(f"{eligible} = {' and '.join(terms)}")
            name = load_register_packet(
                compiler,
                pointer,
                f"({mask}) and {eligible}",
                width,
                value.dtype,
                prefix="fragment_sibling_packet",
            )
            self.packets[first] = (body, name, eligible)
        packet = self.packets.get(first)
        if packet is None or packet[0] is not body:
            return None
        # materialize's element loop has exactly one element per thread.
        # Only this publication reads the register; later users read shared.

        def element(coords: tuple[str, ...]) -> str:
            name = compiler.df.new_var("fragment_sibling_value")
            compiler.emit(f"{name} = {packet[1]}[{lane}]")
            fallback = empty_if(f"not {packet[2]}")
            # Computing the original address and mask can itself emit statements.
            with compiler.cg.set_statements(cast("list[ast.AST]", fallback.body)):
                compiler.emit(f"{name} = {value.read(coords)}")
            compiler.cg.add_statement(fallback)
            return name

        source = dataclasses.replace(value, element=element)
        return compiler.materialize(source, batched=batched)
