"""What a kernel's inline assembly allows, read off its graphs.

``has_scalar_arithmetic_assembly``: which kernels open ``cute_asm_packets`` on
the configs a search decodes. The knob itself is lowered by
``affine_vector_io`` (the inline assembly of its module docstring); this module
holds the structural fact the search surface reads, apart from the pass so that
the pass does not import the language's tracing operations.

``refuse_asm_once_per_lane``: which kernels may not launch more threads.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ... import exc
from ...language.inline_asm_ops import inline_asm_elementwise
from ..fx_side_effects import is_impure_node
from .pure_lane_packets import is_lane_assembly

if TYPE_CHECKING:
    import torch

    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR
    from ..tile_dispatch import TileStrategyDispatch

# ``hl.inline_asm_elementwise``'s parameters, in order.
_PARAMETERS = ("asm", "constraints", "args", "dtype", "is_pure", "pack")


def has_scalar_arithmetic_assembly(device_ir: DeviceIR) -> bool:
    """Whether the kernel has an ``hl.inline_asm_elementwise`` whose assembly
    the lane passes take as arithmetic (``is_lane_assembly``: declared pure,
    proven scalar arithmetic, and not the compiler's own uniform stream,
    which ``hl.rand`` becomes ahead of this fact and whose lane loop another
    pass owns), the calls ``cute_asm_packets`` lets a lane loop keep its
    packets around.  The predicate is the pass's own.  Structure only:
    whether the call is in a loop whose lanes are packets (a unit-stride
    tile under vector lanes) is the pass's to decide, and where it is not
    the knob changes nothing."""
    for info in device_ir.graphs:
        for node in info.graph.find_nodes(
            op="call_function", target=inline_asm_elementwise
        ):
            arguments = dict(zip(_PARAMETERS, node.args, strict=False)) | node.kwargs
            if is_lane_assembly(
                arguments.get("asm"),
                arguments.get("constraints"),
                arguments.get("is_pure"),
            ):
                return True
    return False


def refuse_asm_once_per_lane(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    tile_strategy: TileStrategyDispatch,
    lanes: int,
) -> None:
    """Refuse an inline asm with side effects in a launch whose thread axis 0 was
    widened to the ``lanes`` of a reduction, unless those lanes hold the elements of
    the asm's value.

    Every thread of a block runs every statement, so any other asm would run once per
    lane where it ran once per element (``KNOWN_GAPS.md``,
    cute-impure-asm-repeats-on-threads-of-an-axis-it-does-not-index)."""

    def is_on_lanes(size: int | torch.SymInt) -> bool:
        block_id = env.resolve_block_id(size)
        return (
            block_id is not None
            and tile_strategy.thread_axis_for_block_id(block_id) == 0
            and tile_strategy.thread_extent_for_block_id(block_id) == lanes
        )

    for info in device_ir.graphs:
        for node in info.graph.find_nodes(
            op="call_function", target=inline_asm_elementwise
        ):
            if not is_impure_node(node):
                continue
            value = node.meta["val"]
            result = value[0] if isinstance(value, tuple) else value
            if not any(map(is_on_lanes, result.shape)):
                raise exc.BackendUnsupported(
                    "cute",
                    "an inline asm with side effects beside a reduction of one value "
                    "over several threads, each of which would run the asm",
                )
