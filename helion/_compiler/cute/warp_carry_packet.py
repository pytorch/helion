"""Feed a register-owned row reduction from whole contiguous host packets."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch.fx import Node

from ...language import _tracing_ops
from ..ast_extension import statement_from_string
from .autotune.config_keys import ROW_DOT_KEY
from .fragment_vector_io import PACKET_BYTES
from .fragment_vector_io import copy_atom
from .fragment_vector_io import launched_packet_layout
from .row_carry_terms import empty_if
from .row_carry_terms import empty_loop

if TYPE_CHECKING:
    import ast
    from collections.abc import Callable
    from collections.abc import Mapping

    from ...autotuner.config_spec import ConfigSpec
    from .fragment_context import Fragment
    from .fragment_context import FragmentContext
    from .fragment_context import HostTensor


def warp_carry_tile(tile: int) -> bool:
    from .fragment_context import UNROLLED_SLOTS

    return tile % 32 == 0 and 32 <= tile <= 32 * UNROLLED_SLOTS


def uses_warp_carry(spec: ConfigSpec, config: Mapping[str, object]) -> bool:
    return (
        spec.cute_fragment_row_carry_shared
        and bool(config.get("cute_fragment_row_carry"))
        and config.get("cute_fragment_reduction") == "warp"
    )


def has_carry_packet(spec: ConfigSpec, config: Mapping[str, object]) -> bool:
    return uses_warp_carry(spec, config) and bool(
        spec.cute_fragment_row_carry_packet_tiles
    )


@dataclasses.dataclass(frozen=True)
class CarryPacketSource:
    """A matched 16-byte access; the address callback retains the load mask."""

    tensor: HostTensor
    address: Callable[[tuple[str, ...]], tuple[str, str]]


@dataclasses.dataclass
class WarpCarryPacket:
    """One packet per thread and K tile, published before its unrolled columns."""

    axis: int
    setup: list[ast.stmt]
    row: str
    lane: str
    column: str
    slot: str
    rows: int
    lanes: int
    sources: dict[Node, CarryPacketSource] = dataclasses.field(default_factory=dict)

    def accepts_indices(self, indices: list[object]) -> bool:
        # The address recipe runs before the scalar columns. Only capture
        # indices (and their transparent loop-entry aliases) or shape
        # expressions exist there. Do not hoist a computed value from inside
        # the scalar loop, even when its resulting address looks contiguous.
        return all(
            not isinstance(index, Node)
            or index.op == "placeholder"
            or index.target is _tracing_ops._get_symnode
            or index.target is torch.ops.aten.sym_size.int
            or (
                index.target is _tracing_ops._new_var
                and isinstance(index.args[0], Node)
                and index.args[0].op == "placeholder"
            )
            for index in indices
        )

    def wrap(
        self,
        c: FragmentContext,
        fragment: Fragment,
        address: Callable[[tuple[str, ...]], tuple[str, str]],
        *,
        node: Node,
        tensor: HostTensor,
    ) -> Fragment:
        prefix = (self.row,) if len(fragment.shape) == 2 else ()
        expected = (*prefix, self.column)
        packet: str | None = None

        def read(coords: tuple[str, ...]) -> str:
            nonlocal packet
            # Only a read at our exact owner coordinate can use the packet.
            # Broadcasts, reindexed views and index calculations keep their
            # scalar address recipe. No speculative load for an unused view.
            if coords != expected:
                return fragment.read(coords)
            if packet is None:
                if c.df.config.get(ROW_DOT_KEY):
                    self.sources[node] = CarryPacketSource(tensor, address)
                packet = c.df.new_var("fragment_carry_packet")
                dtype = c.dtype(fragment.dtype)
                with c.cg.set_statements(cast("list[ast.AST]", self.setup)):
                    c.emit(
                        f"{packet} = cute.make_rmem_tensor(({self.lanes},), {dtype})"
                    )
                    c.emit(f"{packet}.fill({c.cast('0', fragment.dtype)})")
                    first = f"({self.lane} * {self.lanes})"
                    source, valid = address((*prefix, first))
                    allowed = empty_if(valid)
                    with c.cg.set_statements(cast("list[ast.AST]", allowed.body)):
                        pointer = c.df.new_var("fragment_carry_pointer")
                        c.emit(f"{pointer} = {source}")
                        vector = (
                            f"cute.copy({copy_atom(dtype)}, cute.make_tensor("
                            f"{pointer}.align({PACKET_BYTES}), cute.make_layout(({self.lanes},))), {packet})"
                        )
                        # The packet proof read the binding's strides; a host
                        # wrapper can launch another layout. Use the launch
                        # schema's alignment and strides, else this packet's
                        # own address (CuTe's launcher need not specialize
                        # an aligned pointer), else the scalar walk's
                        # per-element addresses and masks.
                        launched = empty_if(
                            c.predicate(
                                launched_packet_layout(tensor, self.lanes, PACKET_BYTES)
                            )
                        )
                        launched.body = [statement_from_string(vector)]
                        inner = tensor.value.ndim - 1
                        aligned = empty_if(
                            f"{tensor.name}.layout.stride[{inner}] == 1 and "
                            f"(cutlass.Int64({pointer}.toint()) & {PACKET_BYTES - 1}) == 0"
                        )
                        aligned.body = [statement_from_string(vector)]
                        j = c.df.new_var("fragment_carry_scalar")
                        loop = empty_loop(
                            f"for {j} in cutlass.range_constexpr({self.lanes})"
                        )
                        with c.cg.set_statements(cast("list[ast.AST]", loop.body)):
                            element, mask = address((*prefix, f"{first} + {j}"))
                            load = c.cast(f"{element}.load()", fragment.dtype)
                            c.emit(f"if {mask}:\n    {packet}[{j}] = {load}")
                        aligned.orelse = [loop]
                        launched.orelse = [aligned]
                        c.cg.add_statement(launched)
                    c.cg.add_statement(allowed)
            return f"{packet}[{self.slot}]"

        return dataclasses.replace(fragment, element=read)
