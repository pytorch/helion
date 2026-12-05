"""Which kernels open ``cute_pointer_packets`` on the configs a search decodes.

The knob itself is lowered by ``affine_vector_io`` (the device pointers of
its module docstring); this module holds the structural fact the search
surface reads, apart from the pass so that the pass does not import the
language's tracing operations.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ...language.memory_ops import load
from ...language.memory_ops import store
from .affine_vector_io import PACKET_DTYPES

if TYPE_CHECKING:
    from ..device_ir import DeviceIR


def has_device_pointer_accesses(device_ir: DeviceIR) -> bool:
    """Whether a load or store of the kernel goes through a stack tensor
    (``hl.stacktensor_like(template, addresses)``) whose template has a
    dtype ``affine_vector_io`` moves in packets.  Structure only: whether the
    lanes of a config are packets there (a unit-stride tile under vector
    lanes) is the pass's to decide, and where they are not the knob changes
    nothing."""
    for info in device_ir.graphs:
        for target in (load, store):
            for node in info.graph.find_nodes(op="call_function", target=target):
                stack = node.args[0]
                if not (isinstance(stack, tuple) and len(stack) == 2):
                    continue
                template = stack[0]
                if isinstance(template, torch.fx.Node):
                    template = template.meta.get("val")
                if (
                    isinstance(template, torch.Tensor)
                    and template.dtype in PACKET_DTYPES
                ):
                    return True
    return False
