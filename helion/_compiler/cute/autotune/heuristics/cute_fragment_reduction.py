"""``cute_fragment_reduction``: the modes and the reductions the warp lowering supports.

The knob's roots and coverage are the ``REDUCTION`` row of
``cute.autotune.fragment_knobs``; the emitter and the root projection share
this eligibility predicate.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch._inductor.ir import Reduction

from ....inductor_lowering import ReductionLowering

if TYPE_CHECKING:
    from torch.fx import Node

    from .....autotuner.config_spec import ConfigSpec

KEY = "cute_fragment_reduction"
MODES = ("serial", "warp", "cta", "cta_unroll")


# The accumulators that a lane can shuffle to another and keep in shared memory.
_ACCUMULATORS = frozenset(
    {
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.int32,
        torch.int64,
    }
)


def reduction_modes(spec: ConfigSpec) -> tuple[str, ...]:
    if spec.cute_fragment_reduction_shared or (
        spec.cute_fragment_cta_requires_flat and "flat" not in spec.allowed_pid_types
    ):
        return MODES[:2]
    return MODES


def fragment_warp_reduction_supported(node: Node) -> bool:
    """Match the scalar combines and accumulator types supported by the emitter."""
    lowering = node.meta.get("lowering")
    value = node.meta.get("val")
    return (
        isinstance(lowering, ReductionLowering)
        and lowering.reduction_type in ("sum", "min", "max", "prod")
        and isinstance(value, torch.Tensor)
        and value.dtype in _ACCUMULATORS
    )


def fragment_index_reduction_supported(node: Node) -> bool:
    """Whether lanes can exchange the elements that an argmin or argmax compares."""
    lowering = node.meta.get("lowering")
    return (
        isinstance(lowering, ReductionLowering)
        and lowering.reduction_type in ("argmin", "argmax")
        and isinstance(lowering.buffer.data, Reduction)
        and lowering.buffer.data.src_dtype in _ACCUMULATORS
    )
