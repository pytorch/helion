"""Byte-span specialization for Metal lane schedules over direct arguments."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch._dynamo.source import LocalSource
from torch._subclasses import FakeTensor

from ...language.memory_ops import store
from ..compile_environment import CompileEnvironment
from ..compile_environment import RuntimeInputSpecialization
from ..host_function import HostFunction
from .buffer_overlap import lane_arg_relations

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..device_ir import DeviceIR


_KEY = "metal_lane_argument_overlap_v3"


def _classify(values: Sequence[object]) -> tuple[tuple[int, int, bool], ...] | None:
    if not all(
        isinstance(v, torch.Tensor) and not isinstance(v, FakeTensor) for v in values
    ):
        return None
    return lane_arg_relations(tuple(values))


def register_lane_argument_overlap(device_ir: DeviceIR) -> None:
    """Key only kernels that might lane-split a store to a caller's buffer.

    This is a selection fact, not a proof that allows codegen to omit the
    launch guard. Use the launch's bounding-byte relation, not the dispatch
    partition used by barrier walks (which can distinguish interleaved views).
    """
    env = CompileEnvironment.current()
    # Symbolic exports and host-derived views are outside this rollout.
    if not env.settings.static_shapes:
        return
    from ..inductor_lowering import ReductionLowering

    nodes = [node for graph in device_ir.graphs for node in graph.graph.nodes]
    if not any(
        isinstance(node.meta.get("lowering"), ReductionLowering) for node in nodes
    ):
        return
    params = HostFunction.current().params.arguments
    tensors = {v for v in params.values() if isinstance(v, torch.Tensor)}
    if len(tensors) < 2 or not any(
        node.target is store
        and isinstance(target := node.args[0], torch.fx.Node)
        and isinstance(value := target.meta.get("val"), torch.Tensor)
        and value in tensors
        for node in nodes
    ):
        return
    sources = tuple(
        LocalSource(name, is_input=True)
        for name, value in params.items()
        if isinstance(value, torch.Tensor)
    )
    env.register_runtime_input_specialization(
        _KEY,
        RuntimeInputSpecialization(
            sources=sources,
            classifier_identity=(_KEY, tuple(map(repr, sources))),
            classifier=_classify,
            reusable_tensor_properties=frozenset(("storage_span",)),
        ),
    )


def lane_argument_pair_overlaps(left: torch.Tensor, right: torch.Tensor) -> bool | None:
    """True for a bound pair whose bytes overlap, False for one proven apart;
    None when the binding cannot tell: it has no classification, or a
    tensor's MPS storage is one the allocator's ownership check does not
    vouch for (``buffer_overlap.lane_arg_relations``)."""
    env = CompileEnvironment.current()
    specialization = env.runtime_input_specializations.get(_KEY)
    overlaps = env.bound_runtime_input_specialization_results.get(_KEY)
    if specialization is None or not isinstance(overlaps, tuple):
        return None
    args = HostFunction.current().params.arguments
    positions = []
    for tensor in (left, right):
        if not env.tensor_storage_provenance(tensor):
            return None
        source = env.tensor_input_source(tensor)
        if (
            not isinstance(source, LocalSource)
            or args.get(source.local_name) is not tensor
        ):
            return None
        if source not in specialization.sources:
            return None
        positions.append(specialization.sources.index(source))
    pair = tuple(sorted(positions))
    for i, j, proven in overlaps:
        if (i, j) == pair:
            return True if proven else None
    return False
