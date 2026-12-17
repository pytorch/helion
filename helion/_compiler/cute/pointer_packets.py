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
    from collections.abc import Iterator

    from ..device_ir import DeviceIR


def _device_pointer_accesses(device_ir: DeviceIR) -> Iterator[tuple[torch.dtype, bool]]:
    """The element dtype of every load or store through a stack tensor
    (``hl.stacktensor_like(template, addresses)``) whose template has a dtype
    ``affine_vector_io`` moves in packets, and whether the access has an
    ``extra_mask``."""
    for info in device_ir.graphs:
        for target, mask_position in ((load, 2), (store, 3)):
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
                    mask = (
                        node.args[mask_position]
                        if len(node.args) > mask_position
                        else node.kwargs.get("extra_mask")
                    )
                    yield template.dtype, mask is not None


def device_pointer_accesses(device_ir: DeviceIR) -> tuple[int, bool]:
    """Two facts of the kernel's loads and stores through a stack tensor
    (``hl.stacktensor_like(template, addresses)``) whose template has a
    dtype ``affine_vector_io`` moves in packets, in one pass over them.

    * The widest element among them in bytes, 0 without such an access.  A
      stack tensor is no tensor of the kernel, so the facts built from the
      kernel's tensors do not see its elements: a kernel that moves nothing
      but rows at device addresses would size its packets by a one-byte
      element.
    * Whether one of them has an ``extra_mask``: the accesses whose packets
      ``cute_masked_packets`` puts under the mask of their own access.

    Structure only: whether the lanes of a config are packets there (a
    unit-stride tile under vector lanes), and which masks are one value for
    a packet, is the pass's to decide, and where they are not the knobs
    change nothing."""
    widest, any_masked = 0, False
    for dtype, masked in _device_pointer_accesses(device_ir):
        widest = max(widest, dtype.itemsize)
        any_masked |= masked
    return widest, any_masked
