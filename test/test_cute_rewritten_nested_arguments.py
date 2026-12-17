"""A nested loop's arguments follow the values ``canonicalize_traced_graphs_pass``
rewrites (``helion/_compiler/cute/ir_passes.py``).

Each kernel computes, in a root graph, a value one of the rewrites replaces,
and sums a function of it over a nested loop's tile, which takes the value as
an argument.  The rewrite updates the nested loop's call, but the nested
graph's ``NodeArgsGraphInfo.node_args`` is a list of its own: unless it is
remapped, the masking analysis of the loop's sum follows the placeholder to
the erased node, which has no lowering, and binding fails with
``KeyError: 'lowering'``.

CPU code generation only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.device_ir import NodeArgsGraphInfo
from helion._compiler.device_ir import _control_flow_graph_entries
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion._compiler.device_ir import DeviceIR

pytest.importorskip("cutlass")

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True)
def captured_low_word(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """The low word of ``a * b`` from the limbs of the portable identity, which
    ``fuse_u32_multiply`` replaces with ``mul.lo.u32``."""
    for tile in hl.tile(out.size(0)):
        x = a[tile]
        y = b[tile]
        a0 = x & 0xFFFF
        a1 = (x >> 16) & 0xFFFF
        b0 = y & 0xFFFF
        b1 = (y >> 16) & 0xFFFF
        t0 = a0 * b0
        t1 = a1 * b0 + (t0 >> 16)
        t2 = a0 * b1 + (t1 & 0xFFFF)
        low = (((t2 & 0xFFFF) << 16) | (t0 & 0xFFFF)) & 0xFFFFFFFF
        acc = hl.zeros([tile], dtype=torch.float32)
        for tile_k in hl.tile(12):
            acc = acc + torch.sum(
                (low[:, None] + tile_k.index[None, :]).to(torch.float32), -1
            )
        out[tile] = acc


@helion.kernel(backend="cute", static_shapes=True)
def captured_one_hot_sum(
    labels: torch.Tensor, scales: torch.Tensor, logits: torch.Tensor, out: torch.Tensor
) -> None:
    """The sum of a one-hot row, which ``fold_one_hot_reductions`` folds."""
    for tile_r in hl.tile(logits.size(0)):
        label = labels[tile_r]
        scale = scales[tile_r]
        x = logits[tile_r, :].to(torch.float32)
        classes = hl.arange(x.size(1), dtype=torch.int64)
        grad = torch.where(label[:, None] == classes[None, :], -1.0, 0.0)
        grad_sum = torch.sum(grad * scale[:, None], dim=-1)
        acc = hl.zeros([tile_r], dtype=torch.float32)
        for tile_k in hl.tile(12):
            acc = acc + torch.sum(
                grad_sum[:, None] + tile_k.index[None, :].to(torch.float32), -1
            )
        out[tile_r] = acc + torch.sum(x, -1)


def _add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:  # noqa: FURB118
    return a + b


@helion.kernel(backend="cute", static_shapes=True)
def captured_builtin_reduce(x: torch.Tensor, out: torch.Tensor) -> None:
    """An ``hl.reduce`` of a builtin add, which ``canonicalize_reductions``
    replaces with an aten sum."""
    for tile_m in hl.tile(x.size(0)):
        total = hl.reduce(_add, x[tile_m, :], dim=1)
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_k in hl.tile(12):
            acc = acc + torch.sum(
                total[:, None] + tile_k.index[None, :].to(torch.float32), -1
            )
        out[tile_m] = acc


@helion.kernel(backend="cute", static_shapes=True)
def captured_one_hot_reduce(
    labels: torch.Tensor, logits: torch.Tensor, out: torch.Tensor
) -> None:
    """An ``hl.reduce`` of a one-hot row: ``canonicalize_reductions`` makes it
    a sum, which ``fold_one_hot_reductions`` folds in turn."""
    for tile_r in hl.tile(logits.size(0)):
        label = labels[tile_r]
        x = logits[tile_r, :].to(torch.float32)
        classes = hl.arange(x.size(1), dtype=torch.int64)
        grad = torch.where(label[:, None] == classes[None, :], -1.0, 0.0)
        grad_sum = hl.reduce(_add, grad, dim=1)
        acc = hl.zeros([tile_r], dtype=torch.float32)
        for tile_k in hl.tile(12):
            acc = acc + torch.sum(
                grad_sum[:, None] + tile_k.index[None, :].to(torch.float32), -1
            )
        out[tile_r] = acc + torch.sum(x, -1)


@helion.kernel(backend="cute", static_shapes=True)
def captured_split_join(x: torch.Tensor, out: torch.Tensor) -> None:
    """A split/join round trip, which ``elide_split_join_roundtrips`` replaces
    with its elementwise op on the tile."""
    for tile_m in hl.tile(x.size(0)):
        y = x[tile_m, :]
        lo, hi = hl.split(y.reshape([tile_m, 2, 32]).permute(0, 2, 1))
        z = hl.join(lo * 2.0, hi * 2.0).permute(0, 2, 1).reshape([tile_m, 64])
        acc = hl.zeros([tile_m, 64], dtype=torch.float32)
        for tile_k in hl.tile(12):
            acc = acc + torch.sum(
                z[:, :, None] + tile_k.index[None, None, :].to(torch.float32), -1
            )
        out[tile_m, :] = acc


@helion.kernel(backend="cute", static_shapes=True, fast_math=True)
def captured_affine_sum(
    base: torch.Tensor,
    scalar: torch.Tensor,
    direction: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """An affine sum over a tile, which ``factor_affine_reductions`` factors
    under ``fast_math``."""
    for tile_m in hl.tile(base.size(0)):
        for tile_n in hl.tile(base.size(1)):
            b = base[tile_m, tile_n]
            s = scalar[tile_m]
            d = direction[tile_n]
            w = weight[tile_n]
            total = torch.sum((b + s[:, None] * d[None, :]) * w[None, :], -1)
            acc = hl.zeros([tile_m], dtype=torch.float32)
            for tile_k in hl.tile(12):
                acc = acc + torch.sum(
                    total[:, None] + tile_k.index[None, :].to(torch.float32), -1
                )
            out[tile_m, tile_n] = b + acc[:, None]


CASES: dict[str, tuple[helion.Kernel, Callable[[], tuple[torch.Tensor, ...]]]] = {
    "u32_multiply": (
        captured_low_word,
        lambda: (
            torch.zeros(64, dtype=torch.int64),
            torch.zeros(64, dtype=torch.int64),
            torch.empty(64),
        ),
    ),
    "one_hot_sum": (
        captured_one_hot_sum,
        lambda: (
            torch.zeros(64, dtype=torch.int64),
            torch.empty(64),
            torch.empty(64, 128),
            torch.empty(64),
        ),
    ),
    "builtin_reduce": (
        captured_builtin_reduce,
        lambda: (torch.empty(64, 64), torch.empty(64)),
    ),
    "one_hot_reduce": (
        captured_one_hot_reduce,
        lambda: (
            torch.zeros(64, dtype=torch.int64),
            torch.empty(64, 128),
            torch.empty(64),
        ),
    ),
    "split_join": (captured_split_join, lambda: (torch.empty(64, 64),) * 2),
    "affine_sum": (
        captured_affine_sum,
        lambda: (
            torch.empty(64, 64),
            torch.empty(64),
            torch.empty(64),
            torch.empty(64),
            torch.empty(64, 64),
        ),
    ),
}


def _captured_operands(device_ir: DeviceIR) -> dict[int, list[torch.fx.Node]]:
    """Each nested graph's captured operands at its parent call, the graphs
    reachable from the roots only (rolling appends unreachable copies)."""
    graphs = {info.graph_id: info.graph for info in device_ir.graphs}
    operands: dict[int, list[torch.fx.Node]] = {}
    pending = list(reversed(device_ir.root_ids))
    visited: set[int] = set()
    while pending:
        graph_id = pending.pop()
        if graph_id in visited:
            continue
        visited.add(graph_id)
        for node in graphs[graph_id].nodes:
            for child_id, slot in _control_flow_graph_entries(node):
                if slot is not None:
                    operands.setdefault(child_id, list(node.args[slot]))
                    pending.append(child_id)
    return operands


@pytest.mark.parametrize("case", list(CASES))
def test_a_nested_loop_takes_the_rewritten_value(case: str) -> None:
    # Every nested graph's argument is a node of the device IR (not the
    # erased one) and the operand its parent call captures, and the kernel
    # binds and renders.
    kernel, make_args = CASES[case]
    with (
        cpu_render_target(reduction_smem_budget_bytes=232448),
        patch(
            "helion._compiler.cute.thread_budget.shared_memory_budget_bytes",
            return_value=232448,
        ),
    ):
        bound = cpu_bind(kernel, make_args())
        code = bound.to_code(bound.config_spec.default_config())
    graphs = bound.host_function.device_ir.graphs
    live = {node for info in graphs for node in info.graph.nodes}
    arguments = [
        node
        for info in graphs
        if isinstance(info, NodeArgsGraphInfo)
        for node in info.node_args
    ]
    assert arguments
    assert all(node in live for node in arguments)
    captured = _captured_operands(bound.host_function.device_ir)
    nested = [
        info
        for info in graphs
        if isinstance(info, NodeArgsGraphInfo) and info.graph_id in captured
    ]
    assert nested
    for info in nested:
        assert list(info.node_args) == captured[info.graph_id]
    assert "@cute.kernel" in code
