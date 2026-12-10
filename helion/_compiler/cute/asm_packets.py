"""Which kernels open ``cute_asm_packets`` on the configs a search decodes.

The knob itself is lowered by ``affine_vector_io`` (the inline assembly of
its module docstring); this module holds the structural fact the search
surface reads, apart from the pass so that the pass does not import the
language's tracing operations.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...language.inline_asm_ops import inline_asm_elementwise
from .pure_lane_packets import is_lane_assembly

if TYPE_CHECKING:
    from ..device_ir import DeviceIR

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
