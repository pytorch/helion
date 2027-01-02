from __future__ import annotations

import ast
import dataclasses
import inspect
import os
import pathlib
import re
import tempfile
import textwrap
from types import SimpleNamespace
from typing import Any
from typing import cast
from unittest import mock

import pytest
import torch
import torch.distributed as dist

import helion
from helion._compat import gluon_api_available
from helion._compat import supports_host_tensor_descriptor
from helion._compiler import cross_loop_codegen
from helion._compiler import cross_loop_scheduler
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cross_loop_codegen import _CROSS_LOOP_COUNTER_ALIGNMENT_WORDS
from helion._compiler.cross_loop_codegen import _ast_fingerprint
from helion._compiler.cross_loop_codegen import _clone_opaque_loop_segment
from helion._compiler.cross_loop_codegen import _clone_opaque_statements
from helion._compiler.cross_loop_codegen import (
    _clone_opaque_statements_with_loop_segments,
)
from helion._compiler.cross_loop_codegen import _dry_pass_binds
from helion._compiler.cross_loop_codegen import _dry_pass_rewrite
from helion._compiler.cross_loop_codegen import _free_reads
from helion._compiler.cross_loop_codegen import _outline_cross_loop_region
from helion._compiler.cross_loop_codegen import _triton_root_requires_kernel_scope
from helion._compiler.device_function import DeviceFunction
from helion._compiler.device_function import SyncRole
from helion._compiler.device_function import _ModuleHelperName
from helion._compiler.program_id import PIDInfo
from helion._compiler.tile_dependency import TILE_DEPENDENCY_SITE_ID_ATTR
from helion._compiler.tile_dependency import CoordinateRelation
from helion._compiler.tile_dependency import DenseTaskOrder
from helion._compiler.tile_dependency import Incidence
from helion._compiler.tile_dependency import _CoordinateRelationPiece
from helion._compiler.triton.backend import TritonBackend
from helion._compiler.triton.spin_loops import pin_spin_loops
from helion._compiler.triton.spin_loops import pin_spin_loops_of
from helion._testing import DEVICE
from helion._testing import RefEagerTestBase
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import onlyBackends
from helion._testing import onlyOn
from helion._testing import output_only
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfNotTriton
from helion._testing import skipIfRefEager
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing import skipUnlessCudaBuilt
from helion._testing import skipUnlessTensorDescriptor
from helion._testing import tile_dependency_oracle
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cuda_metadata_trace
from helion._testing.distributed_kernels import fake_group as fake_group
from helion._testing.distributed_kernels import remote_views
from helion._testing.timeline_checks import check_written
from helion._testing.triton_codegen import compile_ttgir
from helion._testing.triton_codegen import gluon_cpu_codegen
from helion._testing.triton_codegen import token_slices
from helion.autotuner.benchmark_provider import _triton_compile
import helion.language as hl
from helion.runtime import timeline
from helion.runtime.triton.launcher import compile_only_launch_args


def _generated_function(code: str, name: str) -> ast.FunctionDef:
    matches = [
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    if len(matches) != 1:
        raise AssertionError(f"expected one generated function {name!r}")
    return matches[0]


def _call_name(node: ast.Call) -> str | None:
    return node.func.id if isinstance(node.func, ast.Name) else None


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def grouped_affine_chain(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    group_size: int,
    reverse_groups: hl.constexpr,
) -> torch.Tensor:
    m, hidden = x.size()
    _, twice_intermediate = w13.size()
    intermediate = twice_intermediate // 2
    _, out_features = w2.size()
    hl.specialize(group_size)
    groups = intermediate // group_size
    gate_up = torch.empty((m, twice_intermediate), dtype=x.dtype, device=x.device)
    activation = torch.empty((m, intermediate), dtype=x.dtype, device=x.device)
    activation_scale = torch.empty((m, groups), dtype=torch.float32, device=x.device)
    out = torch.empty((m, out_features), dtype=torch.float32, device=x.device)

    for tile_m, tile_n in hl.tile([m, twice_intermediate]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(hidden, block_size=32):
            acc = torch.addmm(acc, x[tile_m, tile_k], w13[tile_k, tile_n])
        gate_up[tile_m, tile_n] = acc.to(x.dtype)

    for tile_m, tile_i in hl.tile([m, intermediate], block_size=[1, group_size]):
        if reverse_groups:
            source_group = groups - 1 - tile_i.id
            source_i = source_group * group_size + hl.arange(group_size)
        else:
            source_i = tile_i
        gate = gate_up[tile_m, source_i].to(torch.float32)
        up = gate_up[tile_m, source_i + intermediate].to(torch.float32)
        activated = gate * up
        map_scale = torch.amax(torch.abs(activated), dim=-1) + 1
        activation[tile_m, tile_i] = activated.to(x.dtype)
        activation_scale[tile_m, tile_i.id] = map_scale

    for tile_m, tile_n in hl.tile([m, out_features]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(intermediate, block_size=group_size):
            values = activation[tile_m, tile_k].to(torch.float32)
            consumer_scale = activation_scale[tile_m, tile_k.id].to(torch.float32)
            acc = torch.addmm(
                acc,
                values * consumer_scale[:, None],
                w2[tile_k, tile_n].to(torch.float32),
            )
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def cartesian_affine_chain(x: torch.Tensor) -> torch.Tensor:
    batch, width = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)

    for tile_batch, tile_width in hl.tile([batch, width]):
        tmp[tile_batch, tile_width] = x[tile_batch, tile_width] + 1
    for tile_batch, tile_width in hl.tile([batch, width]):
        out[tile_batch, tile_width] = tmp[tile_batch, tile_width] * 2
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def size_one_view_chain(x: torch.Tensor) -> torch.Tensor:
    heads, width = x.size()
    tmp = torch.empty_like(x)
    viewed = tmp.unsqueeze(0)
    out = torch.empty_like(viewed)

    for tile_head in hl.tile(heads):
        tmp[tile_head, :] = x[tile_head, :] + 1
    for tile_batch, tile_head, tile_width in hl.tile([1, heads, width]):
        out[tile_batch, tile_head, tile_width] = (
            viewed[tile_batch, tile_head, tile_width] * 2
        )
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def computed_index_view_chain(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    tmp = torch.empty_like(x)
    tmp_groups = tmp.view(rows, width // 16, 16)
    x_groups = x.view(rows, width // 16, 16)
    out = torch.empty_like(x)

    # A computed (non-affine) group index, then a read through another view.
    for tile_row, tile_quarter in hl.tile([rows, width // 4], block_size=[1, 4]):
        group = tile_quarter.begin // 4
        tmp_groups[tile_row, group, :] = x_groups[tile_row, group, :] + 1
    for tile_row in hl.tile(rows, block_size=1):
        out[tile_row, :] = tmp[tile_row, :] * 2
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def overshooting_tile_chain(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)

    for tile_row, tile_col in hl.tile([rows, width]):
        tmp[tile_row, tile_col] = x[tile_row, tile_col] + 1
    for tile_row, tile_col in hl.tile([rows, width]):
        out[tile_row, tile_col] = tmp[tile_row, tile_col] * 2
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def three_way_affine_chain(x: torch.Tensor) -> torch.Tensor:
    batch, width = x.size()
    output_width = width // 3
    tmp = torch.empty_like(x)
    out = torch.empty((batch, output_width), dtype=x.dtype, device=x.device)

    for tile_batch, tile_width in hl.tile([batch, width]):
        tmp[tile_batch, tile_width] = x[tile_batch, tile_width] + 1
    for tile_batch, tile_width in hl.tile([batch, output_width]):
        out[tile_batch, tile_width] = (
            tmp[tile_batch, tile_width]
            + tmp[tile_batch, tile_width + output_width]
            + tmp[tile_batch, tile_width + 2 * output_width]
        )
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def readiness_counter_chain(x: torch.Tensor) -> torch.Tensor:
    rows, columns = x.size()
    assert rows == 8
    assert columns == 4
    tmp = torch.empty_like(x)
    partial = torch.empty((rows // 2, columns), dtype=x.dtype, device=x.device)
    reduced = torch.empty((columns,), dtype=x.dtype, device=x.device)
    out = torch.empty((1,), dtype=x.dtype, device=x.device)

    for producer_row, producer_column in hl.tile([rows, columns], block_size=[1, 1]):
        tmp[producer_row, producer_column] = x[producer_row, producer_column] + 1
    for partial_row, partial_column in hl.tile([rows, columns], block_size=[2, 1]):
        partial[partial_row.id, partial_column] = torch.sum(
            tmp[partial_row, partial_column], dim=0
        )
    for final_row, final_column in hl.tile(
        [rows // 2, columns], block_size=[rows // 2, 1]
    ):
        reduced[final_column] = torch.sum(partial[final_row, final_column], dim=0)
    for output_index in hl.tile(1, block_size=1):
        out[output_index] = torch.sum(reduced[:], dim=-1)
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def single_root_add(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + 1
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def cartesian_affine_join(x: torch.Tensor) -> torch.Tensor:
    batch, width = x.size()
    left = torch.empty_like(x)
    right = torch.empty_like(x)
    out = torch.empty_like(x)

    for tile_batch, tile_width in hl.tile([batch, width]):
        left[tile_batch, tile_width] = x[tile_batch, tile_width] + 1
    for tile_batch, tile_width in hl.tile([batch, width]):
        right[tile_batch, tile_width] = x[tile_batch, tile_width] - 1
    for tile_batch, tile_width in hl.tile([batch, width]):
        out[tile_batch, tile_width] = (
            left[tile_batch, tile_width] + right[tile_batch, tile_width]
        )
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def singleton_root_join(x: torch.Tensor) -> torch.Tensor:
    batch, width = x.size()
    left = torch.empty_like(x)
    right = torch.empty_like(x)
    out = torch.empty((batch,), dtype=torch.float32, device=x.device)

    for tile_batch, tile_width in hl.tile([batch, width]):
        left[tile_batch, tile_width] = x[tile_batch, tile_width] + 1
    for tile_batch, tile_width in hl.tile([batch, width]):
        right[tile_batch, tile_width] = x[tile_batch, tile_width] - 1
    for tile_batch in hl.tile(batch, block_size=1):
        out[tile_batch] = torch.sum(
            left[tile_batch, :].to(torch.float32)
            + right[tile_batch, :].to(torch.float32),
            dim=-1,
        )
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def streamed_singleton_reduction(x: torch.Tensor) -> torch.Tensor:
    batch, width = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty((batch,), dtype=torch.float32, device=x.device)

    for producer_batch, producer_width in hl.tile([batch, width]):
        tmp[producer_batch, producer_width] = x[producer_batch, producer_width] + 1
    for consumer_batch in hl.tile(batch, block_size=1):
        acc = hl.zeros([consumer_batch], dtype=torch.float32)
        for reduction_width in hl.tile(width, block_size=16):
            acc = acc + torch.sum(
                tmp[consumer_batch, reduction_width].to(torch.float32), dim=-1
            )
        out[consumer_batch] = acc + tmp[consumer_batch, 0].to(torch.float32)
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def prewait_singleton_reduction(x: torch.Tensor) -> torch.Tensor:
    """Keep the scalar read before the nested waits as an ordering adversary."""
    batch, width = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty((batch,), dtype=torch.float32, device=x.device)

    for producer_batch, producer_width in hl.tile([batch, width]):
        tmp[producer_batch, producer_width] = x[producer_batch, producer_width] + 1
    for consumer_batch in hl.tile(batch, block_size=1):
        first = tmp[consumer_batch, 0].to(torch.float32)
        acc = hl.zeros([consumer_batch], dtype=torch.float32)
        for reduction_width in hl.tile(width, block_size=16):
            acc = acc + torch.sum(
                tmp[consumer_batch, reduction_width].to(torch.float32), dim=-1
            )
        out[consumer_batch] = acc + first
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def singleton_gate_chain(x: torch.Tensor) -> torch.Tensor:
    batch, width = x.size()
    tmp = torch.empty_like(x)
    gate = torch.empty((batch,), dtype=torch.float32, device=x.device)
    out = torch.empty_like(x)

    for tile_batch, tile_width in hl.tile([batch, width]):
        tmp[tile_batch, tile_width] = x[tile_batch, tile_width] + 1
    for gate_batch in hl.tile(batch, block_size=1):
        gate[gate_batch] = torch.sum(tmp[gate_batch, :].to(torch.float32), dim=-1)
    for tile_batch, tile_width in hl.tile([batch, width]):
        out[tile_batch, tile_width] = tmp[tile_batch, tile_width] * gate[tile_batch]
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def fixed_block_dense_span_chain(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    y = torch.empty_like(x)
    out = torch.empty_like(x)
    for tile in hl.tile(n, block_size=16):
        y[tile] = x[tile] + 1
    for row in hl.tile(n // 16, block_size=1):
        columns = row.begin * 16 + hl.arange(16)
        out[columns] = y[columns] * 2
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def streamed_sibling_reductions(x: torch.Tensor) -> torch.Tensor:
    """Exercise two independently ready nested sites in one consumer root task."""
    batch, width = x.size()
    left = torch.empty_like(x)
    right = torch.empty_like(x)
    out = torch.empty((batch,), dtype=torch.float32, device=x.device)

    for producer_batch, producer_width in hl.tile([batch, width]):
        left[producer_batch, producer_width] = x[producer_batch, producer_width] + 1
    for producer_batch, producer_width in hl.tile([batch, width]):
        right[producer_batch, producer_width] = x[producer_batch, producer_width] * 2
    for consumer_batch in hl.tile(batch, block_size=1):
        left_acc = hl.zeros([consumer_batch], dtype=torch.float32)
        for reduction_width in hl.tile(width, block_size=16):
            left_acc = left_acc + torch.sum(
                left[consumer_batch, reduction_width].to(torch.float32), dim=-1
            )
        right_acc = hl.zeros([consumer_batch], dtype=torch.float32)
        for reduction_width in hl.tile(width, block_size=16):
            right_acc = right_acc + torch.sum(
                right[consumer_batch, reduction_width].to(torch.float32), dim=-1
            )
        out[consumer_batch] = left_acc + right_acc
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def nested_store_chain(x: torch.Tensor) -> torch.Tensor:
    batch, width = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)

    for producer_batch in hl.tile(batch, block_size=1):
        for producer_width in hl.tile(width, block_size=16):
            tmp[producer_batch, producer_width] = x[producer_batch, producer_width] + 1
    for consumer_batch, consumer_width in hl.tile([batch, width], block_size=[1, 16]):
        out[consumer_batch, consumer_width] = tmp[consumer_batch, consumer_width] * 2
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def conditional_payload_completion_chain(
    x: torch.Tensor,
    active_children: torch.Tensor,
) -> torch.Tensor:
    """Use an unconditional completion value to cover conditional payloads."""
    groups, fan_in, width = x.size()
    payload = torch.empty_like(x)
    completion = torch.empty((groups, fan_in), dtype=torch.int32, device=x.device)
    out = torch.empty((groups, width), dtype=torch.float32, device=x.device)

    for producer_group, producer_child, producer_width in hl.tile(
        [groups, fan_in, width], block_size=[1, 1, 32]
    ):
        active = hl.load(active_children, [producer_group.begin])
        if producer_child.begin < active:
            payload[producer_group, producer_child, producer_width] = (
                x[producer_group, producer_child, producer_width] + 1
            )
        completion[producer_group, producer_child] = 1

    for consumer_group, consumer_width in hl.tile([groups, width], block_size=[1, 32]):
        completed = torch.zeros([], dtype=torch.int32, device=x.device)
        for ready_child in hl.tile(fan_in, block_size=1):
            completed = completed + completion[consumer_group.begin, ready_child.begin]
        active = hl.load(active_children, [consumer_group.begin])
        acc = hl.zeros([consumer_width], dtype=torch.float32)
        child = torch.zeros([], dtype=torch.int32, device=x.device)
        while (child < active) & (completed == fan_in):
            acc = acc + payload[consumer_group.begin, child, consumer_width]
            child = child + 1
        out[consumer_group.begin, consumer_width] = acc
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def nested_early_completion_chain(x: torch.Tensor) -> torch.Tensor:
    """Do not let nested completion cover a later access in its parent."""
    batch, width = x.size()
    payload = torch.empty_like(x)
    completion = torch.empty_like(x, dtype=torch.int32)
    out = torch.empty_like(x)

    for producer_batch, producer_width in hl.tile([batch, width], block_size=[1, 32]):
        for _marker in hl.tile(1, block_size=1):
            completion[producer_batch.begin, producer_width] = 1
        payload[producer_batch.begin, producer_width] = (
            x[producer_batch.begin, producer_width] + 1
        )

    for consumer_batch, consumer_width in hl.tile([batch, width], block_size=[1, 32]):
        completed = torch.zeros([], dtype=torch.int32, device=x.device)
        for _ready in hl.tile(1, block_size=1):
            completed = completed + torch.sum(
                completion[consumer_batch.begin, consumer_width]
            ).to(torch.int32)
        if completed == consumer_width.block_size:
            out[consumer_batch.begin, consumer_width] = payload[
                consumer_batch.begin, consumer_width
            ]
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def nested_load_store_chain(x: torch.Tensor) -> torch.Tensor:
    """Make one nested scope both a readiness consumer and a producer."""
    batch, width = x.size()
    first = torch.empty_like(x)
    second = torch.empty_like(x)
    out = torch.empty_like(x)

    for producer_batch, producer_width in hl.tile([batch, width]):
        first[producer_batch, producer_width] = x[producer_batch, producer_width] + 1
    for middle_batch in hl.tile(batch, block_size=1):
        for middle_width in hl.tile(width, block_size=16):
            second[middle_batch, middle_width] = first[middle_batch, middle_width] * 2
    for consumer_batch, consumer_width in hl.tile([batch, width], block_size=[1, 16]):
        out[consumer_batch, consumer_width] = second[consumer_batch, consumer_width] + 3
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def pdl_store_chain(x: torch.Tensor) -> torch.Tensor:
    """Launch a cross-loop chain with PDL."""
    batch, width = x.size()
    first = torch.empty_like(x)
    out = torch.empty_like(x)

    hl.pdl_wait()
    for producer_batch, producer_width in hl.tile([batch, width]):
        first[producer_batch, producer_width] = x[producer_batch, producer_width] + 1
    for consumer_batch, consumer_width in hl.tile([batch, width], block_size=[1, 16]):
        out[consumer_batch, consumer_width] = first[consumer_batch, consumer_width] * 2
    hl.pdl_launch_dependents()
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def pdl_unwaited_chain(x: torch.Tensor) -> torch.Tensor:
    """Trigger PDL without waiting, which races the cross-loop state."""
    first = torch.empty_like(x)
    out = torch.empty_like(x)

    hl.pdl_launch_dependents()
    for producer_batch, producer_width in hl.tile(x.size()):
        first[producer_batch, producer_width] = x[producer_batch, producer_width] + 1
    for consumer_batch, consumer_width in hl.tile(x.size(), block_size=[1, 16]):
        out[consumer_batch, consumer_width] = first[consumer_batch, consumer_width] * 2
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def broadcast_index_consumer(x: torch.Tensor) -> torch.Tensor:
    """A consumer reading the producer's columns through broadcast index tensors
    (live rows, ``tile.index.unsqueeze(0)``): its column tile still keys it."""
    rows, columns = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for producer_column in hl.tile(columns, block_size=16):
        tmp[:, producer_column] = x[:, producer_column] + 1
    for consumer_column in hl.tile(columns, block_size=16):
        lanes = hl.arange(rows)
        live = torch.where(lanes < rows, lanes, 0)
        columns_index = consumer_column.index
        values = hl.load(tmp, [live[:, None], columns_index.unsqueeze(0)])
        out[:, consumer_column] = values * 2
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def nested_two_axis_consumer(x: torch.Tensor) -> torch.Tensor:
    """Exercise conservative fallback for an unrendered two-axis action scope."""
    rows, columns = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)

    # root: producer
    # (a label may sit above other comment lines)
    for producer_row, producer_column in hl.tile([rows, columns]):
        tmp[producer_row, producer_column] = x[producer_row, producer_column] + 1
    # A plain comment names nothing.
    for _consumer in hl.tile(1, block_size=1):
        for consumer_row, consumer_column in hl.tile(
            [rows, columns], block_size=[8, 8]
        ):
            out[consumer_row, consumer_column] = tmp[consumer_row, consumer_column] * 2
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def offset_affine_chain(x: torch.Tensor) -> torch.Tensor:
    width = x.size(0)
    tmp = torch.empty_like(x)
    out = torch.empty((width - 32,), dtype=x.dtype, device=x.device)

    for producer_tile in hl.tile(32, width):
        tmp[producer_tile] = x[producer_tile] + 1
    for consumer_tile in hl.tile(width - 32):
        out[consumer_tile] = tmp[consumer_tile + 32] * 2
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def partial_prefix_continuation(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    width = x.size(0)
    tmp = torch.empty_like(x)
    out = torch.empty((width - 32,), dtype=x.dtype, device=x.device)

    for producer_tile in hl.tile(width):
        tmp[producer_tile] = x[producer_tile] + 1
    for consumer_tile in hl.tile(width - 32):
        out[consumer_tile] = tmp[consumer_tile] * 2
    return tmp, out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def partial_prefix_in_place_chain(x: torch.Tensor) -> torch.Tensor:
    width = x.size(0)
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)

    for producer_tile in hl.tile(width):
        tmp[producer_tile] = x[producer_tile] + 1
    for prefix_tile in hl.tile(width - 32):
        tmp[prefix_tile] = tmp[prefix_tile] * 2
    for output_tile in hl.tile(width):
        out[output_tile] = tmp[output_tile]
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def multi_producer_join(
    x: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    left = torch.empty_like(x)
    right = torch.empty_like(y)
    out = torch.empty_like(x)

    for tile in hl.tile(x.size(0)):
        left[tile] = x[tile] + 1
    for tile in hl.tile(y.size(0)):
        right[tile] = y[tile] * 2
    for tile in hl.tile(x.size(0)):
        out[tile] = left[tile] + right[tile]
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def coalesced_multi_producer_join(
    x: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    heads, width = x.shape
    splits = 4
    left = torch.empty_like(x)
    right = torch.empty_like(y)
    out = torch.empty((splits, heads, width), dtype=x.dtype, device=x.device)

    for tile_head, tile_width in hl.tile([heads, width], block_size=[1, 1]):
        left[tile_head, tile_width] = x[tile_head, tile_width] + 1
    for tile_head in hl.tile(heads, block_size=1):
        right[tile_head] = y[tile_head] * 2
    for tile_split, tile_head, tile_width in hl.tile(
        [splits, heads, width], block_size=[1, 1, width]
    ):
        out[tile_split, tile_head, tile_width] = (
            left[tile_head, tile_width]
            + right[tile_head][:, None]
            + tile_split.index[:, None, None]
        )
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def coalesced_single_producer_fanout(x: torch.Tensor) -> torch.Tensor:
    heads, width = x.shape
    splits = 4
    tmp = torch.empty_like(x)
    out = torch.empty((splits, heads, width), dtype=x.dtype, device=x.device)

    for tile_head, tile_width in hl.tile([heads, width], block_size=[1, 1]):
        tmp[tile_head, tile_width] = x[tile_head, tile_width] + 1
    for tile_split, tile_head, tile_width in hl.tile(
        [splits, heads, width], block_size=[1, 1, width]
    ):
        out[tile_split, tile_head, tile_width] = (
            tmp[tile_head, tile_width] + tile_split.index[:, None, None]
        )
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def inline_then_two_rows(x: torch.Tensor) -> torch.Tensor:
    rows, cols = x.shape
    a = torch.empty_like(x)
    b = torch.empty_like(x)
    c = torch.empty((rows // 2, cols), dtype=x.dtype, device=x.device)
    d = torch.empty_like(x)
    for t in hl.tile(rows, block_size=1):
        a[t, :] = x[t, :] + 1
    for t in hl.tile(rows, block_size=1):
        v = a[t, :]
        b[t, :] = torch.sin(v) * torch.cos(v) + torch.exp(torch.sin(v * 3)) * 2
    for t in hl.tile(rows, block_size=2):
        c[t.id, :] = torch.sum(b[t, :], dim=0)
    for t in hl.tile(rows, block_size=4):
        d[t, :] = b[t, :] + 1
    return d


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def split_norm_then_scale(x: torch.Tensor) -> torch.Tensor:
    rows, splits, width = x.shape
    sums = torch.empty((splits, rows), dtype=x.dtype, device=x.device)
    doubled = torch.empty_like(x)
    scale = torch.empty((rows,), dtype=x.dtype, device=x.device)
    out = torch.empty_like(x)

    for tile_row, tile_split in hl.tile([rows, splits], block_size=[1, 1]):
        values = x[tile_row.begin, tile_split.begin, :] * 2
        doubled[tile_row.begin, tile_split.begin, :] = values
        sums[tile_split.begin, tile_row.begin] = torch.sum(values)
    for tile_row in hl.tile(rows, block_size=1):
        scale[tile_row] = torch.sum(sums[:, tile_row], dim=0) + 1
    for tile_row, tile_split in hl.tile([rows, splits], block_size=[1, 1]):
        out[tile_row.begin, tile_split.begin, :] = (
            doubled[tile_row.begin, tile_split.begin, :] * scale[tile_row.begin]
        )
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def shard_of_whole_rows(x: torch.Tensor, shard: hl.constexpr) -> torch.Tensor:
    rows, splits, width = x.shape
    own = splits // 2
    y = torch.empty((2 * rows, splits, width), dtype=x.dtype, device=x.device)
    out = torch.empty((own, width), dtype=x.dtype, device=x.device)

    for tile_row, tile_split in hl.tile([rows, splits], block_size=[1, 1]):
        values = x[tile_row.begin, tile_split.begin, :]
        y[tile_row.begin, tile_split.begin, :] = values * 2
        y[tile_row.begin + rows, tile_split.begin, :] = values * 3
    for tile_split, tile_col in hl.tile([own, width], block_size=[1, 16]):
        out[tile_split.begin, tile_col] = torch.sum(
            y[:, shard * own + tile_split.begin, tile_col], dim=0
        )
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def row_block_beside_whole_rows(x: torch.Tensor) -> torch.Tensor:
    rows, splits, width = x.shape
    y = torch.empty_like(x)
    peaks = torch.empty((splits, rows), dtype=x.dtype, device=x.device)
    out = torch.empty((rows // 4, splits, width), dtype=x.dtype, device=x.device)

    for tile_row, tile_split in hl.tile([rows, splits], block_size=[1, 1]):
        values = x[tile_row.begin, tile_split.begin, :]
        y[tile_row.begin, tile_split.begin, :] = values * 2
        peaks[tile_split.begin, tile_row.begin + hl.arange(1)] = torch.amax(
            values[None, :], dim=1
        )
    for tile_block, tile_split in hl.tile([rows // 4, splits], block_size=[1, 1]):
        block = y[tile_block.begin * 4 + hl.arange(4), tile_split.begin, :]
        peak = torch.amax(peaks[tile_split.begin, :], dim=0)
        out[tile_block.begin, tile_split.begin, :] = torch.sum(block, dim=0) + peak
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def keyed_rows_beside_whole_read(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.shape
    totals = torch.empty((2, width), dtype=x.dtype, device=x.device)
    y = torch.empty_like(x)
    out = torch.empty_like(x)

    for tile_half in hl.tile(2, block_size=1):
        totals[tile_half.begin, :] = x[tile_half.begin, :] + 1
    for tile_row in hl.tile(rows, block_size=1):
        y[tile_row.begin, :] = x[tile_row.begin, :] * 2
    for tile_row in hl.tile(rows, block_size=1):
        # Every task reads all of the first root, and its own row of the second.
        out[tile_row.begin, :] = y[tile_row.begin, :] + torch.sum(totals[:, :], dim=0)
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def join_of_whole_reads(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.shape
    a = torch.empty_like(x)
    b = torch.empty_like(x)
    out = torch.empty_like(x)
    for tile_r in hl.tile(rows, block_size=1):
        a[tile_r.begin, :] = x[tile_r.begin, :] + 1
    for tile_r in hl.tile(rows, block_size=1):
        b[tile_r.begin, :] = x[tile_r.begin, :] * 2
    for tile_r in hl.tile(rows, block_size=1):
        row = x[tile_r.begin, :]
        # Every task reads both producers whole: one wait serves them all.
        whole = torch.sum(a[:, :], dim=0) + torch.sum(b[:, :], dim=0)
        out[tile_r.begin, :] = whole + row
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def source_ordered_reader(
    xc: torch.Tensor,
    xa: torch.Tensor,
    xb: torch.Tensor,
    y: torch.Tensor,
    idx: torch.Tensor,
    b_first: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    c = torch.empty_like(xc)
    a = torch.empty_like(xa)
    b = torch.empty_like(xb)
    out = torch.empty_like(xa)
    for tile_r in hl.tile(xc.size(0), block_size=1):
        c[tile_r.begin, :] = xc[tile_r.begin, :] - 1
    for tile_r in hl.tile(xa.size(0), block_size=1):
        a[tile_r.begin, :] = xa[tile_r.begin, :] + 1
    for tile_r in hl.tile(xb.size(0), block_size=1):
        b[tile_r.begin, :] = xb[tile_r.begin, :] * 2
    for tile_r in hl.tile(xa.size(0), block_size=1):
        # A keyed wait on a's root, a root barrier on b's (a gathered row).
        row = idx[tile_r.begin]
        if b_first:
            gathered = b[row, :]
            out[tile_r.begin, :] = (a[tile_r.begin, :] + gathered) * y[tile_r.begin, :]
        else:
            own = a[tile_r.begin, :]
            out[tile_r.begin, :] = (own + b[row, :]) * y[tile_r.begin, :]
    return c, out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def guarded_dot_chain(
    x: torch.Tensor, w: torch.Tensor, w2: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    rows, k = x.size()
    staged = torch.zeros([rows, w.size(1)], dtype=torch.float16, device=x.device)
    out = torch.empty([rows, w2.size(1)], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows, block_size=16):
        # Every write of the task is under its trailing ``if``.
        if counts[tile_r.begin] > 0:
            acc = hl.zeros([tile_r, w.size(1)], dtype=torch.float32)
            for tile_k in hl.tile(k, block_size=32):
                acc = hl.dot(x[tile_r, tile_k], w[tile_k, :], acc=acc)
            staged[tile_r, :] = acc.to(torch.float16)
    for tile_o in hl.tile(rows, block_size=32):
        out[tile_o, :] = hl.dot(staged[tile_o, :], w2[:, :])
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def zeroed_then_guarded_chain(
    x: torch.Tensor, w: torch.Tensor, w2: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    rows, k = x.size()
    staged = torch.empty([rows, w.size(1)], dtype=torch.float16, device=x.device)
    out = torch.empty([rows, w2.size(1)], dtype=torch.float32, device=x.device)
    for tile_z in hl.tile(rows, block_size=32):
        staged[tile_z, :] = hl.zeros([tile_z, w.size(1)], dtype=torch.float16)
    for tile_r in hl.tile(rows, block_size=16):
        # Writes the zeroed rows again, but only where counts allow.
        if counts[tile_r.begin] > 0:
            acc = hl.zeros([tile_r, w.size(1)], dtype=torch.float32)
            for tile_k in hl.tile(k, block_size=32):
                acc = hl.dot(x[tile_r, tile_k], w[tile_k, :], acc=acc)
            staged[tile_r, :] = acc.to(torch.float16)
    for tile_o in hl.tile(rows, block_size=32):
        out[tile_o, :] = hl.dot(staged[tile_o, :], w2[:, :])
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def scaled_then_guarded_chain(
    x: torch.Tensor, w: torch.Tensor, w2: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    rows, k = x.size()
    scaled = torch.empty_like(x)
    staged = torch.zeros([rows, w.size(1)], dtype=torch.float16, device=x.device)
    out = torch.empty([rows, w2.size(1)], dtype=torch.float32, device=x.device)
    for tile_p in hl.tile(rows, block_size=16):
        scaled[tile_p, :] = x[tile_p, :] * 2
    for tile_r in hl.tile(rows, block_size=16):
        if counts[tile_r.begin] > 0:
            acc = hl.zeros([tile_r, w.size(1)], dtype=torch.float32)
            for tile_k in hl.tile(k, block_size=32):
                acc = hl.dot(scaled[tile_r, tile_k], w[tile_k, :], acc=acc)
            staged[tile_r, :] = acc.to(torch.float16)
    for tile_o in hl.tile(rows, block_size=32):
        out[tile_o, :] = hl.dot(staged[tile_o, :], w2[:, :])
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def scaled_then_self_guarded_chain(
    x: torch.Tensor, w: torch.Tensor, w2: torch.Tensor
) -> torch.Tensor:
    rows, k = x.size()
    scaled = torch.empty_like(x)
    staged = torch.zeros([rows, w.size(1)], dtype=torch.float16, device=x.device)
    out = torch.empty([rows, w2.size(1)], dtype=torch.float32, device=x.device)
    for tile_p in hl.tile(rows, block_size=16):
        scaled[tile_p, :] = x[tile_p, :] * 2
    for tile_r in hl.tile(rows, block_size=16):
        # The guard reads the producer's output. Widening fp16 preserves the
        # comparison to zero and avoids old Inductor allocating a scratch
        # tensor on the fake CUDA device to round the literal.
        if scaled[tile_r.begin, 0].float() > 0:
            acc = hl.zeros([tile_r, w.size(1)], dtype=torch.float32)
            for tile_k in hl.tile(k, block_size=32):
                acc = hl.dot(scaled[tile_r, tile_k], w[tile_k, :], acc=acc)
            staged[tile_r, :] = acc.to(torch.float16)
    for tile_o in hl.tile(rows, block_size=32):
        out[tile_o, :] = hl.dot(staged[tile_o, :], w2[:, :])
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def masked_rows_chain(x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    staged = torch.zeros_like(x)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        hl.store(staged, [tile], x[tile] + 1, extra_mask=keep[tile] != 0)
    for tile in hl.tile(x.size(0)):
        out[tile] = staged[tile] * 2
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def flat_load_after_store(x: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    staged = torch.empty_like(x)
    out = torch.empty((offsets.size(0), 16), dtype=torch.float16, device=x.device)
    for tile in hl.tile(x.size(0)):
        staged[tile] = x[tile] + 1
    for tile in hl.tile(offsets.size(0)):
        # Reads ``staged`` at flat offsets, not through a subscript.
        lanes = hl.load_bfloat16_x16_to_float16(staged, offsets[tile])
        for i in hl.static_range(16):
            out[tile, i] = lanes[i]
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def regrouped_view_of_whole_rows(x: torch.Tensor, shard: hl.constexpr) -> torch.Tensor:
    rows, splits, width = x.shape
    y = torch.empty((2 * rows, splits, width), dtype=x.dtype, device=x.device)
    # The consumer's view regroups the producer's (split, column) axes.
    regrouped = y.view(2 * rows, 2, splits // 2, width)
    out = torch.empty((splits // 2, width), dtype=x.dtype, device=x.device)

    for tile_row, tile_split in hl.tile([rows, splits], block_size=[1, 1]):
        values = x[tile_row.begin, tile_split.begin, :]
        y[tile_row.begin, tile_split.begin, :] = values * 2
        y[tile_row.begin + rows, tile_split.begin, :] = values * 3
    for tile_split in hl.tile(splits // 2, block_size=1):
        out[tile_split.begin, :] = torch.sum(
            regrouped[:, shard, tile_split.begin, :], dim=0
        )
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def direct_nested_continuation(x: torch.Tensor) -> torch.Tensor:
    width = x.size(0)
    tmp = torch.empty_like(x)
    reduced = torch.empty((width // 2,), dtype=x.dtype, device=x.device)
    out = torch.empty_like(reduced)

    for producer_tile in hl.tile(width, block_size=1):
        tmp[producer_tile] = x[producer_tile] + 1
    for reduced_tile in hl.tile(width, block_size=2):
        reduced[reduced_tile.id] = torch.sum(tmp[reduced_tile], dim=-1)
    for output_tile in hl.tile(width // 2, block_size=1):
        out[output_tile] = reduced[output_tile] * 2
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def mixed_radix_continuation(x: torch.Tensor) -> torch.Tensor:
    slots, gate_up_size = x.size()
    intermediate = gate_up_size // 2
    hl.specialize(slots)
    hl.specialize(gate_up_size)
    hl.specialize(intermediate)

    gate_up = torch.empty_like(x)
    activation = torch.empty(
        (slots, intermediate),
        dtype=x.dtype,
        device=x.device,
    )
    flat_x = x.view(slots * gate_up_size)
    flat_gate_up = gate_up.view(slots * gate_up_size)

    for producer_tile in hl.tile(slots * gate_up_size, block_size=16):
        flat_gate_up[producer_tile] = flat_x[producer_tile] + 1.0

    for slot, activation_block in hl.tile(
        [slots, intermediate],
        block_size=[1, 256],
    ):
        gate = gate_up[slot, activation_block].to(torch.float32)
        up = gate_up[slot, activation_block + intermediate].to(torch.float32)
        activation[slot, activation_block] = (gate * torch.sigmoid(gate) * up).to(
            x.dtype
        )
    return activation


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def runtime_bound_store_chain(
    x: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor
) -> torch.Tensor:
    rows, columns = x.size()
    tmp = torch.zeros_like(x)
    out = torch.empty([rows], dtype=x.dtype, device=x.device)
    for producer_tile in hl.tile(rows, block_size=1):
        row = producer_tile.begin
        for column in hl.grid(starts[row], ends[row]):
            tmp[row, column] = x[row, column] * 2
    for consumer_tile in hl.tile(rows, block_size=1):
        out[consumer_tile] = torch.sum(tmp[consumer_tile, :], dim=-1)
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def runtime_bound_loop_chain(
    x: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor
) -> torch.Tensor:
    rows, columns = x.size()
    tmp = torch.empty([rows], dtype=x.dtype, device=x.device)
    out = torch.empty([rows], dtype=x.dtype, device=x.device)
    for producer_tile in hl.tile(rows, block_size=1):
        row = producer_tile.begin
        acc = hl.zeros([1], dtype=torch.float32)
        for column in hl.grid(starts[row], ends[row]):
            acc = acc + x[row, column]
        tmp[producer_tile] = acc
    for consumer_tile in hl.tile(rows, block_size=1):
        out[consumer_tile] = tmp[consumer_tile] * 2
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def guarded_prefix_chain(
    x: torch.Tensor, flags: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, columns = x.size()
    tmp = torch.zeros_like(x)
    out = torch.empty_like(x)
    side = torch.zeros_like(x)
    for tile_c, tile_r in hl.tile([columns, rows], block_size=[64, 1]):
        live = torch.sum((flags[:] > 0).to(torch.int32))
        if tile_r.begin < live:
            tmp[tile_r, tile_c] = x[tile_r, tile_c] + 1
    for tile_r in hl.tile(rows, block_size=4):
        out[tile_r, :] = tmp[tile_r, :] * 2 + tmp[0, :][None, :]
    for tile_s in hl.tile(rows, block_size=2):
        side_live = torch.sum((flags[:] > 0).to(torch.int32))
        if tile_s.begin < side_live:
            side[tile_s, :] = x[tile_s, :] * 3
    return tmp, out, side


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def computed_bound_chain(
    x: torch.Tensor, flags: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, columns = x.size()
    marks = torch.empty_like(flags)
    out = torch.zeros_like(x)
    for tile_f in hl.tile(flags.size(0), block_size=4):
        marks[tile_f] = (flags[tile_f] > 0).to(torch.int32)
    # The bound is this kernel's own result: a whole-root dependency.
    for tile_c, tile_r in hl.tile([columns, rows], block_size=[64, 1]):
        live = torch.sum(marks[:])
        if tile_r.begin < live:
            out[tile_r, tile_c] = x[tile_r, tile_c] + 1
    return marks, out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def overwritten_bound_chain(
    x: torch.Tensor, flags: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, columns = x.size()
    marks = torch.empty_like(flags)
    out = torch.zeros_like(x)
    for tile_f in hl.tile(flags.size(0), block_size=4):
        marks[tile_f] = (flags[tile_f] > 0).to(torch.int32)
    for tile_c, tile_r in hl.tile([columns, rows], block_size=[64, 1]):
        live = torch.sum(marks[:])
        if tile_r.begin < live:
            out[tile_r, tile_c] = x[tile_r, tile_c] + 1
    # A later root overwrites the bound.
    for tile_f in hl.tile(flags.size(0), block_size=4):
        marks[tile_f] = marks[tile_f] * 2
    return marks, out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def guarded_readiness_fanout(
    x: torch.Tensor, flags: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, columns = x.size()
    splits = 4
    tmp = torch.zeros_like(x)
    out = torch.empty((splits, rows, columns), dtype=x.dtype, device=x.device)
    for tile_c, tile_r in hl.tile([columns, rows], block_size=[64, 1]):
        live = torch.sum((flags[:] > 0).to(torch.int32))
        if tile_r.begin < live:
            tmp[tile_r, tile_c] = x[tile_r, tile_c] + 1
    for tile_s, tile_r in hl.tile([splits, rows], block_size=[1, 1]):
        out[tile_s.begin, tile_r, :] = tmp[tile_r, :] * 2 + tile_s.begin
    return tmp, out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def guarded_column_fanin(
    x: torch.Tensor, flags: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """guarded_readiness_fanout's guarded producer read by column tiles over
    every row (two tasks a column): a key (a column tile) takes one arrival per
    row, live or not."""
    rows, columns = x.size()
    tmp = torch.zeros_like(x)
    out = torch.empty((2, rows, columns), dtype=x.dtype, device=x.device)
    for tile_c, tile_r in hl.tile([columns, rows], block_size=[64, 1]):
        live = torch.sum((flags[:] > 0).to(torch.int32))
        if tile_r.begin < live:
            tmp[tile_r, tile_c] = x[tile_r, tile_c] + 1
    for tile_s, tile_c in hl.tile([2, columns], block_size=[1, 64]):
        out[tile_s.begin, :, tile_c] = tmp[:, tile_c] * 2 + tile_s.begin
    return tmp, out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def guarded_wide_column_fanin(
    x: torch.Tensor, flags: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """guarded_column_fanin with more tasks than workers (16-column tiles): a
    column tile's tasks run in every wave, one per row."""
    rows, columns = x.size()
    tmp = torch.zeros_like(x)
    out = torch.empty((2, rows, columns), dtype=x.dtype, device=x.device)
    for tile_c, tile_r in hl.tile([columns, rows], block_size=[16, 1]):
        live = torch.sum((flags[:] > 0).to(torch.int32))
        if tile_r.begin < live:
            tmp[tile_r, tile_c] = x[tile_r, tile_c] + 1
    for tile_s, tile_c in hl.tile([2, columns], block_size=[1, 16]):
        out[tile_s.begin, :, tile_c] = tmp[:, tile_c] * 2 + tile_s.begin
    return tmp, out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def counter_after_barrier(x: torch.Tensor) -> torch.Tensor:
    """Root 1 reads all of root 0 (a root barrier); root 2 reads root 1's tile
    and root 0's tile (each a counter, root 0's ordered by root 1's)."""
    shifted = torch.empty_like(x)
    scaled = torch.empty_like(x)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=64):
        shifted[tile] = x[tile] + 1
    for tile in hl.tile(x.size(0), block_size=64):
        scaled[tile] = x[tile] * shifted[:].sum()
    for tile in hl.tile(x.size(0), block_size=64):
        out[tile] = scaled[tile] + shifted[tile]
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def wide_column_fanin(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A producer with more tasks than workers read by column tiles over every
    row (each column tile's last task in the last row) and by its first row."""
    rows, columns = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty((2, rows, columns), dtype=x.dtype, device=x.device)
    first = torch.empty((columns,), dtype=x.dtype, device=x.device)
    for tile_c, tile_r in hl.tile([columns, rows], block_size=[16, 1]):
        tmp[tile_r, tile_c] = x[tile_r, tile_c] + 1
    for tile_s, tile_c in hl.tile([2, columns], block_size=[1, 16]):
        out[tile_s.begin, :, tile_c] = tmp[:, tile_c] * 2 + tile_s.begin
    for tile_c in hl.tile(columns, block_size=16):
        first[tile_c] = tmp[0, tile_c] + 3
    return out, first


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def chunked_partials(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Each consumer task reads one activation chunk the first root writes (a
    per-task key, a token wait in a pipelined task loop) and a weight tile no
    root writes."""
    batch, k = x.size()
    n = w.size(0)
    act = torch.empty_like(x)
    partials = torch.empty([k // 128, batch, n], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(k, block_size=128):
        act[:, tile_c] = x[:, tile_c] * 2
    for tile_c, tile_n in hl.tile([k, n], block_size=[128, 32]):
        partials[tile_c.id, :, tile_n] = hl.dot(act[:, tile_c], w[tile_n, tile_c].T)
    return partials


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def chunked_gemv(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """chunked_partials for one activation row: the covered chunk is a whole
    vector of its task (no row axis)."""
    k = x.size(0)
    n = w.size(0)
    act = torch.empty_like(x)
    partials = torch.empty([k // 128, n], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(k, block_size=128):
        act[tile_c] = x[tile_c] * 2
    for tile_c, tile_n in hl.tile([k, n], block_size=[128, 32]):
        products = act[tile_c][None, :].to(torch.float32) * w[tile_n, tile_c].to(
            torch.float32
        )
        partials[tile_c.id, tile_n] = torch.sum(products, dim=1)
    return partials


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def gathered_rows(idx: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The consumer gathers weight rows through an index table the first root
    writes: the gather depends on the covered table."""
    r = idx.size(0)
    v, d = w.size()
    rows = torch.empty_like(idx)
    out = torch.empty([r, d], dtype=w.dtype, device=w.device)
    for tile_r in hl.tile(r, block_size=16):
        rows[tile_r] = (idx[tile_r] * 3) % v
    for tile_r, tile_d in hl.tile([r, d], block_size=[16, 64]):
        out[tile_r, tile_d] = w[rows[tile_r], tile_d] * 2
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def overwrite_after_read(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The second root overwrites what the first reads, chunk by chunk (a
    write-after-read wait)."""
    rows, k = x.size()
    out = torch.empty_like(x)
    for tile_c in hl.tile(k, block_size=128):
        out[:, tile_c] = x[:, tile_c] * 2
    for tile_c, tile_r in hl.tile([k, rows], block_size=[128, 16]):
        x[tile_r, tile_c] = y[tile_r, tile_c] + 1
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def contiguous_column_fanin(x: torch.Tensor) -> torch.Tensor:
    """A producer with more tasks than workers whose consumer tiles each read
    one run of consecutive producer tasks (rows run fastest)."""
    rows, columns = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for tile_r, tile_c in hl.tile([rows, columns], block_size=[1, 16]):
        tmp[tile_r, tile_c] = x[tile_r, tile_c] + 1
    for tile_c in hl.tile(columns, block_size=16):
        out[:, tile_c] = tmp[:, tile_c] * 2
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def barrier_after_weight_load(
    x: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    n, k = w.size()
    act = torch.empty_like(x)
    out = torch.empty((n,), dtype=x.dtype, device=x.device)
    for tile_k in hl.tile(k, block_size=64):
        act[tile_k] = x[tile_k] + 1
    for tile_n in hl.tile(n, block_size=16):
        weight = w[tile_n, :]
        out[tile_n] = torch.sum(weight * act[None, :], dim=1)
    return act, out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def counter_read_before_barrier(
    x: torch.Tensor,
    y: torch.Tensor,
    w: torch.Tensor,
    count: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n, k = w.size()
    act = torch.empty_like(x)
    side = torch.empty_like(y)
    mid = torch.empty((n,), dtype=x.dtype, device=x.device)
    out = torch.empty_like(x)
    for tile_k in hl.tile(k, block_size=64):
        act[tile_k] = x[tile_k] + 1
    for tile_k in hl.tile(k, block_size=64):
        side[tile_k] = y[tile_k] * 3
    # Every task reads all of act: a root barrier.
    for tile_n in hl.tile(n, block_size=16):
        mid[tile_n] = torch.sum(w[tile_n, :] * act[None, :], dim=1)
    # act and side through one readiness counter (side's root reaches no
    # barrier), mid through a root barrier (a loop of no static extent).
    for tile_k in hl.tile(k, block_size=64):
        early = act[tile_k] * 2 + side[tile_k]
        early = early + torch.sum(hl.dot(u[tile_k, :], v[:, :]), dim=1)
        total = hl.zeros([tile_k], dtype=torch.float32)
        for g in hl.grid(count[0] // 16):
            total = total + torch.sum(hl.load(mid, [g * 16 + hl.arange(16)]))
        out[tile_k] = early + total
    return act, side, mid, out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def guarded_barrier_consumer(
    x: torch.Tensor, w: torch.Tensor, flags: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, k = w.size()
    act = torch.empty_like(x)
    out = torch.zeros((n,), dtype=x.dtype, device=x.device)
    res = torch.empty_like(out)
    for tile_k in hl.tile(k, block_size=64):
        act[tile_k] = x[tile_k] + 1
    for tile_n in hl.tile(n, block_size=1):
        live = torch.sum((flags[:] > 0).to(torch.int32))
        if tile_n.begin < live:
            weight = w[tile_n, :]
            out[tile_n] = torch.sum(weight * act[None, :], dim=1)
    for tile_m in hl.tile(n, block_size=1):
        res[tile_m] = out[tile_m] * 2
    return act, out, res


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def guarded_scan_gather(
    x: torch.Tensor, flags: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, columns = x.size()
    picked = torch.zeros_like(x)
    out = torch.empty_like(x)
    for tile_c, tile_r in hl.tile([columns, rows], block_size=[64, 1]):
        member = (flags[:] > 0).to(torch.int32)
        rank = hl.cumsum(member, dim=0) - 1
        live = torch.sum(member)
        if tile_r.begin < live:
            hit = (member == 1) & (rank == tile_r.begin)
            src = torch.sum(torch.where(hit, hl.arange(rows), 0))
            picked[tile_r, tile_c] = x[src, tile_c][None, :]
    for tile_r in hl.tile(rows, block_size=4):
        out[tile_r, :] = picked[tile_r, :] * 2 + picked[0, :][None, :]
    return picked, out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def split_merge_chain(x: torch.Tensor) -> torch.Tensor:
    keys, splits = x.size()
    partial = torch.empty_like(x)
    out = torch.empty([keys], dtype=x.dtype, device=x.device)
    for key_tile, split_tile in hl.tile([keys, splits], block_size=[1, 1]):
        partial[key_tile, split_tile] = x[key_tile, split_tile] * 2
    for key_tile in hl.tile(keys, block_size=1):
        out[key_tile] = torch.sum(partial[key_tile, :], dim=-1)
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def conditional_split_merge_chain(
    x: torch.Tensor, active: torch.Tensor, early: hl.constexpr
) -> torch.Tensor:
    keys, rows, splits = x.size()
    partial = torch.empty_like(x)
    lse = torch.empty_like(x)
    out = torch.empty([keys, rows], dtype=x.dtype, device=x.device)
    for key_tile, split_tile in hl.tile([keys, splits], block_size=[1, 1]):
        key = key_tile.begin
        split = split_tile.begin
        partial[key, :, split] = x[key, :, split] * 2
        lse[key, :, split] = x[key, :, split] + 1
    for merge_tile in hl.tile(keys, block_size=1):
        merge_key = merge_tile.begin
        top = lse[merge_key, :, 0]
        for index in hl.static_range(1, splits):
            top = torch.maximum(top, lse[merge_key, :, index])
        acc = hl.zeros([rows], dtype=torch.float32)
        for rank in hl.static_range(early):
            acc = acc + partial[merge_key, :, rank] * (lse[merge_key, :, rank] - top)
        # Every split is read twice; the late ones only under a runtime branch.
        if active[0] > early:
            for late in hl.static_range(early, splits):
                weight = lse[merge_key, :, late] - top
                acc = acc + partial[merge_key, :, late] * weight
        out[merge_key, :] = acc
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def split_merge_then_independent(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    keys, splits = x.size()
    partial = torch.empty_like(x)
    out = torch.empty([keys], dtype=x.dtype, device=x.device)
    side = torch.empty_like(y)
    other = torch.empty_like(z)
    for key_tile, split_tile in hl.tile([keys, splits], block_size=[1, 1]):
        partial[key_tile, split_tile] = x[key_tile, split_tile] * 2
    for key_tile in hl.tile(keys, block_size=1):
        out[key_tile] = torch.sum(partial[key_tile, :], dim=-1)
    for side_tile in hl.tile(y.size(0), block_size=1):
        side[side_tile] = y[side_tile] + 1
    for other_tile in hl.tile(z.size(0), block_size=1):
        other[other_tile] = z[other_tile] - 1
    return out, side, other


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def split_independent_merge(
    x: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    keys, splits = x.size()
    partial = torch.empty_like(x)
    out = torch.empty([keys], dtype=x.dtype, device=x.device)
    other = torch.empty_like(z)
    for key_tile, split_tile in hl.tile([keys, splits], block_size=[1, 1]):
        partial[key_tile, split_tile] = x[key_tile, split_tile] * 2
    for other_tile in hl.tile(z.size(0), block_size=1):
        other[other_tile] = z[other_tile] - 1
    for key_tile in hl.tile(keys, block_size=1):
        out[key_tile] = torch.sum(partial[key_tile, :], dim=-1)
    return out, other


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def specialized_quotient_chain(
    x: torch.Tensor,
    numerator: int,
    denominator: int,
) -> torch.Tensor:
    hl.specialize(numerator)
    hl.specialize(denominator)
    width = numerator // denominator
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)

    for producer_tile in hl.tile(width, block_size=1):
        tmp[producer_tile] = x[producer_tile] + 1
    for consumer_tile in hl.tile(width, block_size=1):
        out[consumer_tile] = tmp[consumer_tile] * 2
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def split_keyed_and_fan_in_consumers(
    x: torch.Tensor, rank: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, splits, width = x.size()
    own = splits // 2
    act = torch.empty([2 * tokens, splits, width], dtype=x.dtype, device=x.device)
    act2 = act.view(2, tokens, splits, width)
    branch = torch.empty_like(x)
    sums = torch.empty([splits, tokens], dtype=torch.float32, device=x.device)
    rows = torch.empty(
        [own, width // 128, 2 * tokens], dtype=torch.float32, device=x.device
    )
    out = torch.empty_like(x)
    for t, s in hl.tile([tokens, splits], block_size=[2, 1]):
        v = x[t, s.begin, :] * 2.0
        branch[t, s.begin, :] = v
        act2[0, t, s.begin, :] = v + 1.0
        act2[1, t, s.begin, :] = v - 1.0
        sums[s.begin, t] = torch.sum(v, dim=-1)
    for s1, k in hl.tile([own, width], block_size=[1, 128]):
        rows[s1.begin, k.id, :] = torch.sum(act[:, rank * own + s1.begin, k], dim=-1)
    for t2, s2 in hl.tile([tokens, splits], block_size=[1, 1]):
        total = torch.sum(sums[:, t2.begin], dim=0)
        out[t2, s2.begin, :] = branch[t2, s2.begin, :] * total
    return rows, out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def fan_in_and_split_keyed_consumers(
    x: torch.Tensor, rank: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, splits, width = x.size()
    own = splits // 2
    act = torch.empty([2 * tokens, splits, width], dtype=x.dtype, device=x.device)
    act2 = act.view(2, tokens, splits, width)
    branch = torch.empty_like(x)
    sums = torch.empty([splits, tokens], dtype=torch.float32, device=x.device)
    rows = torch.empty(
        [own, width // 128, 2 * tokens], dtype=torch.float32, device=x.device
    )
    out = torch.empty_like(x)
    for t, s in hl.tile([tokens, splits], block_size=[2, 1]):
        v = x[t, s.begin, :] * 2.0
        branch[t, s.begin, :] = v
        act2[0, t, s.begin, :] = v + 1.0
        act2[1, t, s.begin, :] = v - 1.0
        sums[s.begin, t] = torch.sum(v, dim=-1)
    for t2, s2 in hl.tile([tokens, splits], block_size=[1, 1]):
        total = torch.sum(sums[:, t2.begin], dim=0)
        out[t2, s2.begin, :] = branch[t2, s2.begin, :] * total
    for s1, k in hl.tile([own, width], block_size=[1, 128]):
        rows[s1.begin, k.id, :] = torch.sum(act[:, rank * own + s1.begin, k], dim=-1)
    return rows, out


def _pinned_task_loops(code: str) -> list[ast.For]:
    """The persistent task loops of ``code`` pinned to one stage."""
    return [
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.For)
        and ast.unparse(node.target) == "virtual_pid"
        and "num_stages=1" in ast.unparse(node.iter)
    ]


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def fixed_index_view_chain(x: torch.Tensor) -> torch.Tensor:
    # Producer tasks write one half (fixed index 0) of a [G, 2, S, W] view; a
    # consumer reads every split of its group's half.
    groups, splits, width = x.size()
    ws = torch.empty([groups, 2 * splits, width], dtype=torch.float32, device=x.device)
    halves = ws.view(groups, 2, splits, width)
    out = torch.empty([groups, width], dtype=torch.float32, device=x.device)
    for g, s in hl.tile([groups, splits], block_size=[1, 1]):
        halves[g, 0, s, :] = x[g, s, :].to(torch.float32) + 1
    for g2 in hl.tile(groups, block_size=1):
        out[g2, :] = torch.sum(halves[g2.begin, 0, :, :], dim=0)[None, :]
    return out


@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
)
def fixed_index_view_halves(x: torch.Tensor) -> torch.Tensor:
    # Producer tasks write both halves of a [G, 2, S, W] view, a store each; a
    # consumer reads every split of its group's second half only.
    groups, splits, width = x.size()
    ws = torch.empty([groups, 2 * splits, width], dtype=torch.float32, device=x.device)
    halves = ws.view(groups, 2, splits, width)
    out = torch.empty([groups, width], dtype=torch.float32, device=x.device)
    for g, s in hl.tile([groups, splits], block_size=[1, 1]):
        halves[g, 0, s, :] = x[g, s, :].to(torch.float32) + 1
        halves[g, 1, s, :] = x[g, s, :].to(torch.float32) + 2
    for g2 in hl.tile(groups, block_size=1):
        out[g2, :] = torch.sum(halves[g2.begin, 1, :, :], dim=0)[None, :]
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _two_roots_reading(scratch: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """``scratch`` written, ``x`` only loaded: read-only unless it overlaps
    ``scratch`` at run time."""
    out = torch.empty_like(scratch)
    mid = torch.empty_like(scratch)
    for tile_m in hl.tile(scratch.size(0)):
        mid[tile_m, :] = scratch[tile_m, :] * 2.0
        scratch[tile_m, :] = mid[tile_m, :]
    for tile_m in hl.tile(scratch.size(0)):
        out[tile_m, :] = x[tile_m, :] + torch.sum(mid[:, :], dim=0)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _peer_sum(
    symm: torch.Tensor,
    x: torch.Tensor,
    group_name: hl.ProcessGroupName,
    unmapped: hl.constexpr,
) -> torch.Tensor:
    """``symm`` only loaded here, but symmetric: peers' kernels write it.
    ``unmapped``: its peer views start past the allocation base."""
    peers = remote_views(symm[1:] if unmapped else symm, group_name)
    mid = torch.empty_like(x)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        mid[tile] = x[tile] * 2
    for tile in hl.tile(x.size(0)):
        acc = mid[tile] + symm[tile]
        if not unmapped:
            for peer in peers:
                acc = acc + peer[tile]
        out[tile] = acc
    return out


@pytest.mark.cpu_only
@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not support barrier operations")
@skipIfRefEager("tile dependencies are built only in compiled mode")
class TestReadOnlyAllocations(TestCase):
    """The allocations ``_hoist_read_only`` may move loads of
    (``_read_only_allocations``), as kernel argument names."""

    def _read_only(self, bound: Any, block: int) -> set[str]:
        names: set[str] = set()
        real = cross_loop_codegen._ReadOnlyHoist.of

        def of(device_function: DeviceFunction, read_only: Any = None) -> Any:
            hoist = real(device_function, read_only)
            if hoist is not None:
                arguments = cross_loop_codegen._argument_allocations(device_function)
                names.update(n for n, a in arguments.items() if a in hoist.read_only)
            return hoist

        with mock.patch.object(cross_loop_codegen._ReadOnlyHoist, "of", of):
            bound.to_triton_code(
                helion.Config(
                    block_sizes=[block, block],
                    cross_loop_pipeline="static",
                    pid_type="persistent_blocked",
                    num_warps=4,
                )
            )
        return names

    def test_an_argument_overlapping_a_written_one_is_not_read_only(self) -> None:
        scratch = torch.randn(64, 128)
        for x, expected in (
            (torch.randn(64, 128), {"x"}),
            (scratch.view_as(scratch), set()),
        ):
            with cuda_metadata_trace():
                bound = cpu_bind(_two_roots_reading, (scratch, x))
                self.assertEqual(self._read_only(bound, 1), expected)

    @skipUnlessCudaBuilt()
    @pytest.mark.usefixtures("fake_group")
    def test_symmetric_memory_is_never_read_only(self) -> None:
        """Mapped peer views, and the local of a group whose views are not
        mapped (``CompilerState.symmetric_locals``), alike."""
        group = dist.group.WORLD.group_name
        for unmapped in (False, True):
            symm = torch.zeros(257 if unmapped else 256)
            with cuda_metadata_trace():
                bound = cpu_bind(_peer_sum, (symm, torch.zeros(256), group, unmapped))
                self.assertEqual(self._read_only(bound, 64), {"x"}, unmapped)
            _peer_sum.reset()


@helion.kernel(static_shapes=True, autotune_effort="none")
def _snippet_then_read(x: torch.Tensor, snippet: hl.constexpr) -> torch.Tensor:
    """The first root writes ``tmp``, with ``snippet`` by an
    ``hl.inline_triton`` snippet given its pointer, else by a store; the second
    reads it."""
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for tile in hl.tile(n, block_size=16):
        if snippet:
            hl.inline_triton(
                "tl.store({0} + {1}, {2})",
                args=(tmp, tile.index, x[tile] + 1),
                output_like=None,
            )
        else:
            tmp[tile] = x[tile] + 1
    for tile in hl.tile(n, block_size=16):
        out[tile] = tmp[tile] * 2
    return out


@pytest.mark.cpu_only
@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not support barrier operations")
@skipIfRefEager("tile dependencies are built only in compiled mode")
class TestOpaqueWritesAcrossRoots(TestCase):
    def test_a_later_root_waits_for_a_snippet_write(self) -> None:
        """A snippet may read and write every tensor it is given, anywhere
        (``memory_effects``): the second root depends on the first for
        ``tmp`` as on a store, and with the snippet spins before it reads it
        (a whole-root wait), not as a continuation of the writer's task."""
        x = torch.randn(256)
        for snippet in (False, True):
            with cuda_metadata_trace():
                bound = cpu_bind(_snippet_then_read, (x, snippet))
                config = {
                    **bound.config_spec.default_config().config,
                    "pid_type": "persistent_blocked",
                    "cross_loop_pipeline": "static",
                }
                code = bound.to_triton_code(helion.Config(**config))
            graph = bound.host_function.device_ir.tile_dependency_graph
            self.assertEqual([sorted(e.tensor_names) for e in graph.edges], [["tmp"]])
            if snippet:
                root = code[code.index("def tile_dependency_root_1(") :]
                self.assertLess(root.index("ld.acquire"), root.index("tl.load(tmp"))


@helion.kernel(static_shapes=True, autotune_effort="none")
def _store_then_coordinate(
    x: torch.Tensor, table: torch.Tensor, i: torch.Tensor
) -> torch.Tensor:
    """The first root stores the rank-zero ``i``; the second reads row ``i``
    of ``table``, which loads ``i`` as a coordinate."""
    (n,) = x.size()
    out = torch.empty_like(x)
    out2 = torch.empty_like(x)
    for tile in hl.tile(n, block_size=16):
        i[()] = 3
        out[tile] = x[tile]
    for tile in hl.tile(n, block_size=16):
        out2[tile] = table[i, tile]
    return out2


@pytest.mark.cpu_only
@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not support barrier operations")
@skipIfRefEager("tile dependencies are built only in compiled mode")
class TestCoordinateReadsAcrossRoots(TestCase):
    def test_a_later_root_waits_for_the_coordinate_it_loads(self) -> None:
        """A rank-zero tensor in a subscript is a read of it at the op
        (``memory_effects``): the second root depends on the first for ``i``
        and waits before it loads it."""
        with cuda_metadata_trace():
            bound = cpu_bind(
                _store_then_coordinate,
                (torch.randn(256), torch.randn(8, 256), torch.tensor(1)),
            )
            config = {
                **bound.config_spec.default_config().config,
                "pid_type": "persistent_blocked",
                "cross_loop_pipeline": "static",
            }
            code = bound.to_triton_code(helion.Config(**config))
        graph = bound.host_function.device_ir.tile_dependency_graph
        self.assertEqual([sorted(e.tensor_names) for e in graph.edges], [["i"]])
        root = code[code.index("def tile_dependency_root_1(") :]
        self.assertLess(root.index("ld.acquire"), root.index("tl.load(i)"))


@helion.kernel(static_shapes=True, autotune_effort="none")
def _store_then_load_from_the_end(x: torch.Tensor, back: hl.constexpr) -> torch.Tensor:
    """Row ``tile.begin - back`` counts from the end for the first ``back`` tiles."""
    rows = x.size(0)
    between = torch.empty_like(x)
    out = torch.empty_like(x)
    for tile in hl.tile(rows, block_size=1):
        between[tile.begin, :] = x[tile.begin, :] + 1
    for tile in hl.tile(rows, block_size=1):
        out[tile.begin, :] = between[tile.begin - back, :] * 2
    return out


@skipIfNotCUDA()
@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not support barrier operations")
@skipIfRefEager("tile dependencies are built only in compiled mode")
@pytest.mark.parametrize("pipeline", ["static", "dynamic"])
@pytest.mark.parametrize("back", [1, 32, 64])
def test_rows_from_the_end_wait_for_their_store(back: int, pipeline: str) -> None:
    """The first ``back`` tiles waited for no store, as their index is below zero."""
    x = torch.randn(64, 4096, device=DEVICE)
    bound = _store_then_load_from_the_end.bind((x, back))
    config = {
        **bound.config_spec.default_config().config,
        "pid_type": "persistent_blocked",
        "cross_loop_pipeline": pipeline,
    }
    out = bound.compile_config(helion.Config(**config))(x, back)
    assert torch.equal(out, (x + 1).roll(back, 0) * 2)


_TOKEN_CONFIG = {
    "pid_type": "persistent_blocked",
    "cross_loop_pipeline": "static",
    "num_stages": 3,
    "num_warps": 4,
}


@pytest.mark.cpu_only
@skipIfNotTriton("Triton's software pipeliner")
@skipIfRefEager("tile dependencies are built only in compiled mode")
class TestTokenWaits(TestCase):
    """Token waits (DESIGN_waitform 2): in a task loop Triton pipelines, each
    covered access depends on its wait's token and nothing else does, checked
    on the final TTGIR (compiled on the CPU for sm_100) by an SSA slice of
    every global access (``token_slices``)."""

    def _accesses(
        self, code: str, args: tuple[torch.Tensor, ...]
    ) -> list[tuple[str, bool, frozenset[str], bool]]:
        with tempfile.TemporaryDirectory() as directory:
            ttgir, arguments = compile_ttgir(
                code, args, pathlib.Path(directory) / "kernel.py"
            )
            return token_slices(
                ttgir, arguments, pathlib.Path(directory) / "kernel.mlir"
            )

    def _code(self, kernel: Any, args: tuple[torch.Tensor, ...], **config: Any) -> str:
        with cuda_metadata_trace():
            bound = cpu_bind(kernel, args)
            return bound.to_triton_code(helion.Config(**{**_TOKEN_CONFIG, **config}))

    def _check(
        self,
        accesses: list[tuple[str, bool, frozenset[str], bool]],
        covered: str,
        others: frozenset[str],
        *,
        writes: bool = False,
    ) -> None:
        """Every read (``writes``: write) of ``covered`` depends on a token;
        no access of only the ``others`` (no root writes them) does."""
        gated = [a for a in accesses if covered in a[2] and a[1] == writes]
        self.assertTrue(gated)
        for name, _, reached, token in gated:
            self.assertTrue(token, (name, reached))
        free = [a for a in accesses if a[2] and a[2] <= others]
        self.assertTrue(free)
        for name, _, reached, token in free:
            self.assertFalse(token, (name, reached))

    def test_only_covered_accesses_wait_for_the_spin(self) -> None:
        x = torch.randn(16, 1024, dtype=torch.bfloat16)
        w = torch.randn(4096, 1024, dtype=torch.bfloat16)
        code = self._code(chunked_partials, (x, w))
        self.assertIn("if tl.program_id(0) >= 0:", code)
        self.assertIn("act + tile_dependency_readiness_wait_sync * 16", code)
        accesses = self._accesses(code, (x, w))
        # The task loop is pipelined: both operands stream as async copies.
        copies = [a for a in accesses if a[0] == "ttg.async_copy_global_to_local"]
        self.assertEqual({next(iter(a[2])) for a in copies}, {"act", "w"})
        self._check(accesses, "act", frozenset({"w", "x"}))
        # The negative control: without the threading the activation copies
        # lose the token (the unsound shape, which the oracle must catch).
        stripped = re.sub(r" \+ tile_dependency_\w+_sync\w* \* 16", "", code)
        self.assertFalse(
            any(a[3] for a in self._accesses(stripped, (x, w)) if a[2] == {"act"})
        )

    def test_hazard_shapes(self) -> None:
        cases = (
            # A whole-vector chunk (no row axis to carry a pid).
            (
                chunked_gemv,
                (torch.randn(1024).bfloat16(), torch.randn(4096, 1024).bfloat16()),
                "act",
                frozenset({"w", "x"}),
                False,
            ),
            # A covered index table feeding a dependent gather.
            (
                gathered_rows,
                (
                    torch.randint(0, 100, (4096,), dtype=torch.int32),
                    torch.randn(512, 256).bfloat16(),
                ),
                "rows",
                frozenset({"idx"}),
                False,
            ),
            # A write after the first root's read.
            (
                overwrite_after_read,
                (torch.randn(64, 4096).bfloat16(), torch.randn(64, 4096).bfloat16()),
                "x",
                frozenset({"y"}),
                True,
            ),
        )
        for kernel, args, covered, others, writes in cases:
            with self.subTest(kernel=kernel.name):
                code = self._code(kernel, args)
                self.assertIn("if tl.program_id(0) >= 0:", code)
                accesses = self._accesses(code, args)
                self._check(accesses, covered, others, writes=writes)
                if kernel is gathered_rows:
                    # The gather reads the weights through the covered table.
                    (gather,) = [a for a in accesses if a[2] == {"rows", "w"}]
                    self.assertTrue(gather[3])

    def test_descriptor_waits_thread_coordinates(self) -> None:
        # A covered tensor a tensor descriptor reaches takes the token at its
        # loads' first coordinate; a backend whose compiler does not pipeline
        # Helion's ranges keeps the plain spin, a direct child of its loop.
        x = torch.randn(16, 1024, dtype=torch.bfloat16)
        w = torch.randn(4096, 1024, dtype=torch.bfloat16)
        code = self._code(chunked_partials, (x, w), indexing="tensor_descriptor")
        self.assertIn("tl.make_tensor_descriptor(act", code)
        self.assertIn("+ tile_dependency_readiness_wait_sync.to(tl.int32)", code)
        self._check(self._accesses(code, (x, w)), "act", frozenset({"w", "x"}))
        if not gluon_api_available():
            self.skipTest("the gluon API is unavailable")
        gemv = helion.kernel(
            chunked_gemv.fn, static_shapes=True, autotune_effort="none", backend="gluon"
        )
        with gluon_cpu_codegen():
            code = gemv._bind_isolated(
                (torch.randn(1024, dtype=torch.bfloat16), w)
            ).to_triton_code(helion.Config(**_TOKEN_CONFIG))
        self.assertIn("while tile_dependency_readiness_wait != ", code)
        self.assertNotIn("if tl.program_id(0) >= 0:", code)


class TestCrossLoopCodegenHelpers(TestCase):
    @pytest.mark.cpu_only
    @skipIfNotTriton("Triton's software pipeliner")
    def test_guarded_spin_pins_its_loop_unpipelined(self) -> None:
        # Triton pipelines a loop without a nested loop of its own, issuing
        # the next task's loads before the body: a wait under an ``if`` (a
        # worker's first-task barrier wait) would no longer order them.
        spin = "while w != e:\n    w = tl.load(s)\n"
        guarded_spin = "if c:\n" + textwrap.indent(spin, "    ")

        def loop(body: str, stages: str = "") -> str:
            return f"for t in tl.range(a, b{stages}):\n" + textwrap.indent(
                body + "x = tl.load(p + t)\n", "    "
            )

        def stages(
            source: str, helpers: dict[str, Any] | None = None, num_stages: int = 2
        ) -> list:
            body = ast.parse(source).body
            pin_spin_loops(body, helpers or {}, frozenset({"w"}), num_stages)
            return [
                next(
                    (
                        ast.unparse(k.value)
                        for k in node.iter.keywords
                        if k.arg == "num_stages"
                    ),
                    None,
                )
                for node in ast.walk(ast.Module(body=body, type_ignores=[]))
                if isinstance(node, ast.For)
                and isinstance(node.iter, ast.Call)
                and ast.unparse(node.iter.func) == "tl.range"
            ]

        self.assertEqual(stages(loop(guarded_spin, ", num_stages=3")), ["1"])
        # A warp-specialized one too: Triton does not specialize it (a wait
        # below its top level) but still pipelines it.
        self.assertEqual(stages(loop(guarded_spin, ", warp_specialize=True")), ["1"])
        # A loop running one stage needs no pin.
        self.assertEqual(stages(loop(guarded_spin), num_stages=1), [None])
        self.assertEqual(stages(loop(guarded_spin, ", num_stages=1")), ["1"])
        # A wait bound from a call spins in the callee.
        self.assertEqual(stages(loop("if c:\n    w = helper_wait(s)\n")), ["1"])
        # A spin directly in the body already keeps Triton off the loop; an
        # inner loop does not (a one-iteration one folds away first, as does
        # an empty static range); a loop without a wait keeps its stages, as
        # does one whose only while loop is not a scheduler wait's.
        self.assertEqual(stages(loop(spin)), [None])
        inner = "for k in tl.range(0, 4, 4):\n    y = tl.load(p + k)\n"
        self.assertEqual(stages(loop(guarded_spin + inner)), ["1", None])
        empty = "for k in tl.static_range(0):\n" + textwrap.indent(spin, "    ")
        self.assertEqual(stages(loop(empty + guarded_spin)), ["1"])
        self.assertEqual(stages(loop("")), [None])
        self.assertEqual(
            stages(loop("if c:\n    while v < e:\n        v += 1\n")), [None]
        )

        # A runtime wait helper spins at its top level: a remote-copy receive
        # wait (a bare call) under an ``if`` counts, one directly in the body
        # keeps Triton off the loop like a spin there, bound or not.
        recv = "helion_dist_utils._wait_and_consume_signal(sig, 1)\n"
        self.assertEqual(stages(loop("if c:\n    " + recv)), ["1"])
        self.assertEqual(stages(loop(recv)), [None])
        peer = "w = helion_dist_utils._wait_at_least(st, 2)\n"
        self.assertEqual(stages(loop(peer + guarded_spin)), [None])

        # A wait inside an outlined helper counts; an inlined helper's spin
        # lands directly in the caller's body, a noinline one's does not.
        def helper(source: str, noinline: bool = False) -> dict[str, Any]:
            return {"h": (tuple(ast.parse(source).body), noinline)}

        self.assertEqual(stages(loop("h(t)\n"), helper(guarded_spin)), ["1"])
        self.assertEqual(stages(loop("h(t)\n"), helper(spin)), [None])
        self.assertEqual(stages(loop("h(t)\n"), helper(spin, True)), ["1"])

    @pytest.mark.cpu_only
    @skipIfNotTriton("Triton's software pipeliner")
    def test_token_wait_pins_no_loop(self) -> None:
        # A token wait's ``if`` pins nothing, nor does its token's constant
        # init; a plain guarded spin still does.
        poll = "tl.inline_asm_elementwise(asm='ld.acquire.gpu.global.u32 $0, [$1];', constraints='=r,l', args=[c], dtype=tl.uint32, is_pure=False, pack=1)"
        sync = "tl.inline_asm_elementwise(asm='bar.warp.sync 0xffffffff; mov.u32 $0, $1;', constraints='=r,r', args=[tl.full([], 0, tl.int32)], dtype=tl.int32, is_pure=False, pack=1)"
        token_if = (
            "s = tl.full([], 0, tl.int32)\n"
            "if tl.program_id(0) >= 0:\n"
            f"    w = {poll}\n"
            f"    while w != e:\n        w = {poll}\n"
            f"    s = {sync}\n"
            "    st = tl.atomic_max(stamp, 1)\n"
        )

        def pinned(source: str, tokens: frozenset[str]) -> bool:
            loop = "for t in tl.range(a, b):\n" + textwrap.indent(
                source + "x = tl.load(p + s * 16 + t)\n", "    "
            )
            body = ast.parse(loop).body
            pin_spin_loops(body, {}, frozenset({"w", "s"}), 2, tokens)
            return "num_stages=1" in ast.unparse(body[0])

        self.assertFalse(pinned(token_if, frozenset({"s"})))
        self.assertTrue(pinned(token_if, frozenset()))

    @pytest.mark.cpu_only
    def test_token_waits_thread_covered_arguments(self) -> None:
        """A run of candidate spins becomes a token ``if`` whose token the
        covered arguments after it add; not when a later load goes through a
        pointer from a table, or a spin in the run is no candidate."""
        poll = "tl.inline_asm_elementwise(asm='ld.acquire.gpu.global.u32 $0, [$1];', constraints='=r,l', args=[c], dtype=tl.uint32, is_pure=False, pack=1)"
        sync = "s = tl.inline_asm_elementwise(asm='bar.warp.sync 0xffffffff; mov.u32 $0, $1;', constraints='=r,r', args=[V], dtype=tl.uint32, is_pure=False, pack=1)"
        run = f"v = {poll}\nwhile v != e:\n    v = {poll}\n{sync.replace('V', 'tl.arange(0, 32)')}\n"
        tail = "x = tl.load(act + o)\ntl.store(act + o, x + y)\n"
        device_function = object.__new__(DeviceFunction)
        device_function._tensor_descriptor_args = {}
        scalar = ast.parse(sync.replace("V", "tl.full([], 0, tl.int32)")).body[0]
        device_function.sync_roles = {
            "v": SyncRole("wait", covers=frozenset({1})),
            "s": SyncRole("wait", covers=frozenset({1}), scalar=scalar),
        }

        def tokened(source: str, names: frozenset[str] = frozenset({"v", "s"})) -> str:
            return ast.unparse(
                cross_loop_codegen._token_waits(
                    device_function,
                    ast.parse(source).body,
                    names,
                    {"act": 1, "w": 2, "table": 3},
                    {},
                    {},
                )
            )

        source = f"y = tl.load(w + o)\n{run}{tail}"
        code = tokened(source)
        self.assertEqual(
            code.split("\n")[:3],
            [
                "y = tl.load(w + o)",
                "s = tl.full([], 0, tl.uint32)",
                "if tl.program_id(0) >= 0:",
            ],
        )
        self.assertIn("x = tl.load(act + s * 16 + o)", code)
        self.assertIn("tl.store(act + s * 16 + o, x + y)", code)
        self.assertTrue(device_function.sync_roles["s"].zero)
        # A wait-only guard's test guards the token's spin.
        guarded = tokened("if m:\n" + textwrap.indent(run, "    ") + tail)
        self.assertIn("s = tl.full([], 0, tl.uint32)\nif m:\n", guarded)
        table = source + "p = tl.load(table + o)\nz = tl.load(p)\n"
        self.assertEqual(tokened(table), ast.unparse(ast.parse(table)))
        partial = tokened(source, frozenset({"s"}))
        self.assertEqual(partial, ast.unparse(ast.parse(source)))

    @pytest.mark.cpu_only
    @skipIfNotTriton("Triton's software pipeliner")
    def test_spin_loop_pass_reads_waits_renames_and_helpers(self) -> None:
        # The kernel body is renamed, registered helper bodies are not: a wait
        # is found under either name, and inside a helper the loop calls.
        device_function = object.__new__(DeviceFunction)
        device_function.sync_roles = {
            "w": SyncRole("wait"),
            "r": SyncRole("release"),
        }
        device_function._variable_renames = {"w": ["w_1"]}
        device_function.config = helion.Config(num_stages=2)
        spin = "if c:\n    while {w} != e:\n        {w} = tl.load(s)\n"
        device_function.triton_outlined_helpers = [
            ("h", (), tuple(ast.parse(spin.format(w="w")).body), False)
        ]

        def pinned(source: str) -> bool:
            body = ast.parse(source).body
            pin_spin_loops_of(body, device_function)
            return "num_stages=1" in ast.unparse(body[0])

        self.assertTrue(pinned("for t in tl.range(a, b):\n    h(t)"))
        renamed = textwrap.indent(spin.format(w="w_1"), "    ")
        self.assertTrue(pinned("for t in tl.range(a, b):\n" + renamed))
        released = textwrap.indent(spin.format(w="r"), "    ")
        self.assertFalse(pinned("for t in tl.range(a, b):\n" + released))
        # Without scheduler waits (a distributed kernel), a remote-copy
        # receive wait under an ``if`` still pins its loop.
        device_function.sync_roles = {}
        receive = (
            "    if c:\n        helion_dist_utils._wait_and_consume_signal(s, 1)\n"
        )
        self.assertTrue(pinned("for t in tl.range(a, b):\n" + receive))

    @pytest.mark.cpu_only
    def test_schedule_waits_moves_only_independent_statements(self) -> None:
        """A wait goes before the first statement needing it; independent loads
        and index math after that statement still move ahead of it unless they
        follow a statement that stays (a name, or memory it may write or order).
        With two waits each statement follows the last one it needs."""
        wait = ast.parse(
            "w = tl.inline_asm_elementwise(asm='x', constraints='=r,l', "
            "args=[state + key], dtype=tl.uint32, is_pure=False, pack=1)"
        ).body
        allocations = {"a": 1, "a_view": 1, "b": 2, "c": 3, "flags": 4, "table": 5}

        def schedule(source: str, renames: dict[str, str] | None = None) -> list:
            body = ast.parse(source).body
            return cross_loop_codegen._schedule_waits(
                body,
                [(wait, frozenset({1}))],
                allocations,
                renames or {},
                frozenset({"state"}),
            )

        def placed(source: str) -> int:
            return schedule(source).index(wait[0])

        self.assertEqual(
            placed("i = pid * 4\nx = tl.load(b + i)\ny = tl.load(a + i)"), 2
        )
        self.assertEqual(placed("x = tl.load(b + 1)\ny = a_view.shape"), 1)
        # Nothing touches what it orders: the wait still runs, last.
        self.assertEqual(placed("i = pid * 4"), 1)
        for stop in (
            "tl.store(b + i, x)",
            "tl.atomic_add(b + i, 1)",
            "helper(b)",
            "d.load([0])",  # a descriptor naming no tensor argument
            "x = tl.load(q + 1)",  # an address naming no tensor argument
            "x = tl.load(pointer=b + 1)",  # an address passed by keyword
            "x = tl.load(tl.load(b + 0).to(tl.pointer_type(tl.float32)) + 1)",
            "x = tl.load(state + 1)",
            "key = 3",  # reassigns what the wait reads
            (
                "z = tl.inline_asm_elementwise(asm='y', constraints='=r', args=[], "
                "dtype=tl.int32, is_pure=False, pack=1)"
            ),
        ):
            self.assertEqual(
                placed(f"i = pid * 4\n{stop}\ny = tl.load(a + i)"), 1, stop
            )

        def moved(between: str, renames: dict[str, str] | None = None) -> bool:
            source = f"i = pid * 4\ny = tl.load(a + i)\n{between}\nz = tl.load(b + i)"
            body = schedule(source, renames)
            z = next(s for s in body if ast.unparse(s).startswith("z = "))
            return body.index(z) < body.index(wait[0])

        for passes in (
            "u = y * 2",
            "tl.store(c + i, y)",  # another tensor
            "v = tl.load(c + i)",
            "v = tl.load(c + i, volatile=True) + y",
            "tl.atomic_add(flags + 0, 1, sem='relaxed')",
            # A barrier orders the CTA's accesses before it: none of b here.
            "tl.store(c + i, y)\ntl.debug_barrier()",
            "for k in tl.range(0, 4):\n    u = y + k",
        ):
            self.assertTrue(moved(passes), passes)
        for stops in (
            "tl.store(b + i, y)",  # the moved load's tensor
            "tl.store(p, tl.load(c + i))",  # an address naming no tensor argument
            "tl.store(tl.load(table + 0).to(tl.pointer_type(tl.float32)) + i, y)",
            "tl.atomic_add(flags + 0, 0, sem='acquire')",  # orders later loads
            "tl.atomic_add(c + i, 1)",  # acq_rel by default
            "helper(c)",
            "tl.store(b + i, y)\ntl.debug_barrier()",
            "i = i + 1",  # redefines what the load reads
        ):
            self.assertFalse(moved(stops), stops)
        # The value a loop leaves is its loop variable after the final rename.
        self.assertFalse(
            moved("for k in tl.range(0, 4):\n    i_1 = i + k", {"i_1": "i"})
        )

        second = ast.parse(
            "w2 = tl.inline_asm_elementwise(asm='x', constraints='=r,l', "
            "args=[state + key2], dtype=tl.uint32, is_pure=False, pack=1)"
        ).body
        body = cross_loop_codegen._schedule_waits(
            ast.parse(
                "x = tl.load(b + 0)\ny = tl.load(a + x)\nz = tl.load(c + 0)\nu = y + z"
            ).body,
            [(wait, frozenset({1})), (second, frozenset({3}))],
            allocations,
            {},
            frozenset({"state"}),
        )
        self.assertEqual(
            [ast.unparse(s).split(" = ")[0] for s in body],
            ["x", "w", "y", "w2", "z", "u"],
        )

    @pytest.mark.cpu_only
    def test_schedule_waits_moves_body_only_waits_into_a_guard(self) -> None:
        """With a trailing write guard (``guard=``), a wait only the guard's body
        needs goes inside it, so a task failing the guard skips it; one the
        head or the guard's test needs stays before the guard, as does a kept
        one (a failing task's publication relies on it)."""
        waits = [
            (
                ast.parse(
                    f"w{k} = tl.inline_asm_elementwise(asm='x', constraints='=r,l', "
                    f"args=[state + {k}], dtype=tl.uint32, is_pure=False, pack=1)"
                ).body,
                frozenset({k}),
            )
            for k in (1, 2, 3)
        ]

        def guarded(test: str, kept: frozenset[int] = frozenset()) -> list[list[str]]:
            body = ast.parse(
                f"x = tl.load(a + i)\nif {test}:\n"
                "    y = tl.load(b + i)\n    tl.store(c + i, x + y)"
            ).body
            guard = body[-1]
            assert isinstance(guard, ast.If)
            scheduled = cross_loop_codegen._schedule_waits(
                body,
                waits,
                {"a": 1, "b": 2, "c": 3},
                {},
                frozenset({"state"}),
                guard=guard,
                kept=kept,
            )
            return [
                [ast.unparse(s).split("\n")[0].split(" = ")[0] for s in statements]
                for statements in (scheduled, guard.body)
            ]

        store = "tl.store(c + i, x + y)"
        self.assertEqual(
            guarded("n > 0"), [["w1", "x", "if n > 0:"], ["w2", "y", "w3", store]]
        )
        self.assertEqual(
            guarded("tl.load(b + 0) > 0"),
            [["w1", "x", "w2", "if tl.load(b + 0) > 0:"], ["y", "w3", store]],
        )
        self.assertEqual(
            guarded("n > 0", kept=frozenset({1})),
            [["w1", "x", "w2", "if n > 0:"], ["y", "w3", store]],
        )

    @pytest.mark.cpu_only
    def test_read_only_loads_cross_only_compiler_waits(self) -> None:
        """A load of read-only memory (``ro``), with its address's pure chain,
        issues before the earliest compiler wait it would follow (a spin, a
        poll's words, a wait-only guard, a run of spins), passing statements
        that order no read-only memory; it never crosses user ordering, the
        PDL wait, a loop, a branch, what its address needs, or its block."""
        hoist = cross_loop_codegen._ReadOnlyHoist(
            frozenset({1}),
            frozenset({"w", "v", "word", "r", "ready"}),
            frozenset({"w", "v", "word"}),
            frozenset({"ready"}),
        )
        allocations = {"ro": 1, "rw": 2, "c": 3}
        asm = "tl.inline_asm_elementwise(asm='{}', constraints='=r,l', args=[{}], dtype=tl.uint32, is_pure=False, pack=1)"
        spin = f"w = {asm.format('ld.acquire', 'state')}\nwhile w != e:\n    w = {asm.format('ld.acquire', 'state')}"

        def heads(source: str, groups: list[str] | None = None) -> list[str]:
            body = ast.parse(source).body
            run = [
                s
                for s in body
                if any(ast.unparse(s).startswith(g) for g in groups or ())
            ]
            out = cross_loop_codegen._hoist_read_only(
                body, hoist, allocations, {}, groups=None if groups is None else [run]
            )
            return [ast.unparse(s).split("\n")[0].split(" = ")[0] for s in out]

        def moved(between: str, load: str = "x = tl.load(ro + i)") -> bool:
            order = heads(f"i = pid * 4\n{spin}\n{between}\n{load}")
            return order.index(load.split(" = ")[0]) < order.index("w")

        self.assertEqual(
            heads(f"{spin}\nj = pid * 4\nx = tl.load(ro + j)"),
            ["j", "x", "w", "while w != e:"],
        )
        for passes in (
            "u = i * 2",
            "y = tl.load(c + i)",  # a plain load
            "tl.store(c + i, 1)",  # a plain store of other memory
            "tl.atomic_add(c + 0, 1, sem='relaxed')",
            "tl.debug_barrier()",  # orders the CTA's own accesses only
            f"v = {asm.format('ld.acquire', 'state + 1')}\nwhile v != e:\n    v = {asm.format('x', 'state + 1')}",
            "word = tl.load(state + 2, volatile=True)",  # a poll's word
            "tl.store(state + 2, word)",  # a poll's rearm store
            "y = tl.load(ro + 1)\nz = y * 2",  # a read-only load's chain
            f"if first:\n    {spin.replace(chr(10), chr(10) + '    ')}",  # wait-only guard
            "acc = _helion_gluon.ksplit_zeros(16, 8, 4)",  # registers only
        ):
            self.assertTrue(moved(passes), passes)
        for stops in (
            "z = " + asm.format("user", "c"),  # user asm
            "helper(c)",
            "tl.atomic_add(c + 0, 0, sem='acquire')",
            "y = tl.load(c + 0, volatile=True)",  # a volatile load of a user tensor
            "tl.extra.cuda.gdc_wait()",  # the PDL wait
            "for k in tl.range(0, 4):\n    u = k",  # a loop
            "if n > 0:\n    tl.store(c + 0, 1)",  # a branch
            "i = tl.load(rw + 0)",  # the address needs written memory
            "q = _helion_gluon.pipe_alloc(c + 0, 2, True, True)",  # on-chip ops
        ):
            self.assertFalse(moved(stops), stops)
        self.assertFalse(moved("u = 0", "x = tl.load(rw + i)"))  # not read-only
        self.assertFalse(moved("u = 0", "x = tl.load(ro + w)"))  # needs the wait
        self.assertFalse(moved("u = 0", "x = tl.load(ro + i, volatile=True)"))
        # It never passes a statement reading or assigning what it assigns.
        self.assertFalse(moved("y = x + 1"))
        self.assertFalse(moved("x = tl.load(rw + 0)"))
        # A run of spins: before its first, not between two.
        run = f"v = {asm.format('x', 'state + 1')}\nwhile v != e:\n    v = {asm.format('x', 'state + 1')}"
        self.assertEqual(
            heads(f"{spin}\n{run}\nx = tl.load(ro + 0)")[:3],
            ["x", "w", "while w != e:"],
        )
        # A load in a branch moves in its block only.
        body = ast.parse(
            f"{spin}\nif n > 0:\n    u = n * 2\n    {spin.replace(chr(10), chr(10) + '    ')}\n    x = tl.load(ro + 0)"
        ).body
        out = cross_loop_codegen._hoist_read_only(body, hoist, allocations, {})
        self.assertEqual(
            [ast.unparse(s).split(" = ")[0] for s in out[:2]],
            ["w", "while w != e:\n    w"],
        )
        self.assertEqual(ast.unparse(out[-1].body[1]).split(" = ")[0], "x")
        # Pipe prologues (``groups``) move as a whole, stopping at a CTA barrier
        # and at other on-chip operations; loads stay where they are.
        prologue = (
            "r = _helion_gluon.pipe_alloc(ro + offs, 2, True, True)\n"
            "_helion_gluon.pipe_put(r, ro + offs)\n_helion_gluon.pipe_commit()"
        )
        groups = ["r = ", "_helion_gluon.pipe_put", "_helion_gluon.pipe_commit"]
        source = f"{spin}\nacc = _helion_gluon.ksplit_zeros(16, 8, 4)\ns = tl.load(rw + 0)\n{{}}{prologue}\nfor k in tl.range(0, 4):\n    u = k"
        self.assertEqual(
            heads(source.format(""), groups)[:4],
            [
                "r",
                "_helion_gluon.pipe_put(r, ro + offs)",
                "_helion_gluon.pipe_commit()",
                "w",
            ],
        )
        for stops in (
            "tl.debug_barrier()\n",
            "q = _helion_gluon.pipe_alloc(c + 0, 2, True, True)\n",
            "t = tl.load_tensor_descriptor(c_desc, [0, 0])\n",  # a TMA copy
            "t = buf.load(layout)\n",  # shared memory
            "ready = _helion_gluon.cluster_ready(bar)\n",  # a dsmem exchange
        ):
            self.assertEqual(heads(source.format(stops), groups)[0], "w", stops)
        poll = "word = tl.load(state + 2, volatile=True)\n"
        self.assertEqual(heads(source.format(poll), groups)[0], "r")
        self.assertEqual(heads(f"{spin}\nx = tl.load(ro + 0)", [])[0], "w")

    @pytest.mark.cpu_only
    def test_volatile_load_stays_ahead_of_an_early_publication(self) -> None:
        # Trailing statements of a task: a store another root orders (``out``),
        # a load of ``flag``, a store no root orders (``side``).  The release may
        # precede the load only when it is not volatile (a word another
        # program writes during the launch).
        allocations = {"out": 0, "flag": 1, "side": 2}
        for volatile, ordered in ((False, 1), (True, 2)):
            body = [
                ast.parse(statement).body[0]
                for statement in (
                    "tl.store(out + offsets, value)",
                    f"word = tl.load(flag + offsets, volatile={volatile})",
                    "tl.store(side + offsets, word)",
                )
            ]
            split = cross_loop_codegen._split_publication(
                body, frozenset({0}), allocations, {}
            )
            self.assertEqual(len(body) if split is None else len(split[0]), ordered)

    @pytest.mark.cpu_only
    def test_batch_waits_polls_a_blocks_spins_together(self) -> None:
        """A block's spins issue every first load at the first spin and reload
        the later unmet counters after each spin; a statement assigning a
        later counter or target starts a new group, and adjacent wait-only
        guards of one test merge."""

        def spin(name: str, counter: str, fence: bool = True) -> str:
            load = (
                f"tl.inline_asm_elementwise(asm='ld.acquire.gpu.global.u32 $0, [$1];', "
                f"constraints='=r,l', args=[{counter}], dtype=tl.uint32, "
                "is_pure=False, pack=1)"
            )
            asm = "tl.inline_asm_elementwise(asm='{} mov.u32 $0, $1;', constraints='=r,r', args=[v], dtype=tl.uint32, is_pure=False, pack=1)"
            lines = [
                f"{name} = {load}",
                f"while {name} != t:\n    {name} = {load}",
                f"{name}_sync = " + asm.format("bar.warp.sync 0xffffffff;"),
            ]
            if fence:
                lines.append(
                    f"{name}_fence = " + asm.format("fence.proxy.async.global;")
                )
            return "\n".join(lines)

        names = {
            f"{w}{suffix}"
            for w in ("a", "b", "c")
            for suffix in ("", "_sync", "_fence")
        }
        df = SimpleNamespace(sync_names=lambda *kinds: names)

        def batched(source: str) -> list[str]:
            body = ast.parse(source).body
            out = cross_loop_codegen._batch_waits(cast("Any", df), body)
            return [ast.unparse(s).split(" = ")[0].split("\n")[0] for s in out]

        self.assertEqual(
            batched(
                f"{spin('a', 's + 0')}\n{spin('b', 's + 32', False)}\nx = tl.load(p)"
            ),
            [
                "a",
                "b",
                "while a != t:",
                "b",  # reloaded while unmet
                "while b != t:",
                "a_sync",
                "a_fence",
                "b_sync",
                "x",
            ],
        )
        # A statement between two spins keeps its place after the first spin,
        # the second spin after it; the second counter polls with the first
        # (its name defined ahead for a dry pass that guards the runs apart).
        self.assertEqual(
            batched(f"{spin('a', 's')}\ny = tl.load(q)\n{spin('b', 's + 32')}"),
            [
                *["b", "a", "b", "while a != t:", "b", "a_sync", "a_fence", "y"],
                *["while b != t:", "b_sync", "b_fence"],
            ],
        )
        # One assigning the second spin's target starts a new group.
        self.assertEqual(
            batched(f"{spin('a', 's')}\nt = 1\n{spin('b', 's + 32')}")[:3],
            ["a", "while a != t:", "a_sync"],
        )
        guarded = [
            "if pid == 0:\n    " + spin(w, "s").replace("\n", "\n    ") for w in "ab"
        ]
        out = cross_loop_codegen._batch_waits(
            cast("Any", df), ast.parse("\n".join(guarded)).body
        )
        self.assertEqual(len(out), 1)
        assert isinstance(out[0], ast.If)
        self.assertEqual(
            [ast.unparse(s).split(" = ")[0].split("\n")[0] for s in out[0].body][:5],
            ["a", "b", "while a != t:", "b", "while b != t:"],
        )
        # A guard of spins and writes (a task's write guard, which the caller
        # gives its failed tasks' arrivals) stays the same object.
        write = ast.parse(f"{guarded[0]}\n    tl.store(o, a)").body
        self.assertIs(
            cross_loop_codegen._batch_waits(cast("Any", df), write)[-1], write[-1]
        )
        # Reassigning a guard's input between two guards starts a new group.
        out = cross_loop_codegen._batch_waits(
            cast("Any", df),
            ast.parse("\n".join([guarded[0], "pid = 1", guarded[1]])).body,
        )
        assert isinstance(out[0], ast.If)
        self.assertNotIn("b", [ast.unparse(s).split(" = ")[0] for s in out[0].body])
        # A guard whose test reads what the first body assigns does not merge.
        feeding = [guarded[0], guarded[1].replace("pid == 0", "a == 0")]
        out = cross_loop_codegen._batch_waits(
            cast("Any", df), ast.parse("\n".join(feeding)).body
        )
        self.assertEqual(len(out), 2)
        # Merged guards evaluate their test once: only a pure test merges (a
        # load after the first spin's acquire may read a newer value).
        for test, merges in (
            ("tl.program_id(0) == 0", True),
            ("tl.load(f) == 0", False),
        ):
            same = [g.replace("pid == 0", test) for g in guarded]
            out = cross_loop_codegen._batch_waits(
                cast("Any", df), ast.parse("\n".join(same)).body
            )
            self.assertEqual(len(out), 1 if merges else 2, test)

    def test_guard_hoisting_preserves_dtype_checks(self) -> None:
        indexing = "pid_0 = virtual_pid\noffset_0 = pid_0\n"
        invariant = (
            "indices = tl.arange(0, 16)\n"
            "member = tl.load(flags + indices)\n"
            "member = tl.cast(member, tl.int32)\n"
            "tl.static_assert(member.dtype == tl.int32)\n"
            "live = tl.sum(member, 0)\n"
            "live = tl.cast(live, tl.int64)\n"
            "tl.static_assert(live.dtype == tl.int64)\n"
        )
        task = (
            "value = tl.load(x + offset_0)\n"
            "value = tl.cast(value, tl.float32)\n"
            "tl.static_assert(value.dtype == tl.float32)\n"
            "tl.store(out + offset_0, value)\n"
        )
        guarded = (
            "predicate = live > offset_0\n"
            "if predicate:\n"
            + "".join(f"    {line}\n" for line in task.splitlines())
            + "else:\n    pass\n"
        )

        def extent(
            source: str, read_only: bool = True
        ) -> cross_loop_codegen._GuardedExtent | None:
            return cross_loop_codegen._guarded_extent(
                ast.parse(source).body,
                slowest=PIDInfo("pid_0", "1", "16", 0),
                block_size=1,
                inner_tasks=1,
                variant_names=frozenset({"virtual_pid"}),
                read_only=frozenset({0}) if read_only else frozenset(),
                allocations={"flags": 0, "flags_desc": 0, "x": 1, "out": 2},
                slabs=frozenset({8}),
            )

        result = extent(indexing + invariant + guarded)
        assert result is not None
        self.assertEqual(result.live_tasks, "live")
        self.assertEqual(result.hoisted_names, ("indices", "member", "live"))
        self.assertEqual(
            _ast_fingerprint(result.hoisted),
            _ast_fingerprint(ast.parse(invariant).body),
        )
        self.assertEqual(
            _ast_fingerprint(result.body),
            _ast_fingerprint(ast.parse(indexing + task).body),
        )
        # Bounds from mutable memory or task-varying loads cannot move.
        self.assertIsNone(extent(indexing + invariant + guarded, read_only=False))
        self.assertIsNone(
            extent(
                indexing
                + invariant.replace("flags + indices", "flags + offset_0")
                + guarded
            )
        )
        # A descriptor load reads its tensor.
        result = extent(
            indexing
            + invariant.replace("tl.load(flags + indices)", "flags_desc.load([0])")
            + guarded
        )
        assert result is not None
        self.assertEqual(result.hoisted_names, ("member", "live"))
        # A task may skip a replicated slab's receive (of ``slabs``), not one of
        # another slab: its CTA's wait for the sends.
        recv = "part = _helion_gluon.cluster_recv(indices, tl.float32, {}, 1)\n"
        self.assertIsNotNone(extent(indexing + invariant + recv.format(8) + guarded))
        self.assertIsNone(extent(indexing + invariant + recv.format(16) + guarded))
        # Narrowing the offset can wrap it, so it no longer denotes the tile begin.
        self.assertIsNone(
            extent(
                indexing
                + "offset_0 = tl.cast(offset_0, tl.int8)\n"
                + "tl.static_assert(offset_0.dtype == tl.int8)\n"
                + invariant
                + guarded
            )
        )
        # Ordinary updates and intervening uses follow the same dataflow rules.
        for reassignment in (
            "live = live + 1\n",
            "other = live\nlive = tl.cast(live, tl.int64)\n",
            "tl.static_assert(live.dtype == tl.int64, 'expected int64')\n",
        ):
            with self.subTest(reassignment=reassignment):
                result = extent(indexing + invariant + reassignment + guarded)
                assert result is not None
                self.assertEqual(
                    _ast_fingerprint(result.hoisted),
                    _ast_fingerprint(ast.parse(invariant + reassignment).body),
                )

    def test_guard_hoisting_preserves_reaching_definitions(self) -> None:
        indexing = "pid_0 = virtual_pid\noffset_0 = pid_0\n"
        invariant = (
            "live = 2\n"
            "earlier = live\n"
            "live = live + 1\n"
            "bound = live\n"
            "live = live + 2\n"
            "tl.static_assert(bound == 3, 'bound keeps the earlier value')\n"
        )
        guarded = (
            "predicate = bound > offset_0\n"
            "if predicate:\n"
            "    out[offset_0] = earlier + live\n"
            "else:\n"
            "    pass\n"
        )

        def extent(source: str) -> cross_loop_codegen._GuardedExtent | None:
            return cross_loop_codegen._guarded_extent(
                ast.parse(source).body,
                slowest=PIDInfo("pid_0", "1", "16", 0),
                block_size=1,
                inner_tasks=1,
                variant_names=frozenset({"virtual_pid"}),
                read_only=frozenset(),
                allocations={},
            )

        def execute(statements: list[ast.stmt], namespace: dict[str, Any]) -> None:
            module = ast.fix_missing_locations(ast.Module(statements, type_ignores=[]))
            exec(compile(module, "<guard-hoisting-test>", "exec"), namespace)

        source = indexing + invariant + guarded
        result = extent(source)
        assert result is not None
        self.assertEqual(result.live_tasks, "bound")
        self.assertEqual(result.hoisted_names, ("live", "earlier", "bound"))
        reference: dict[str, Any] = {
            "out": [0] * 16,
            "tl": SimpleNamespace(static_assert=self.assertTrue),
        }
        transformed: dict[str, Any] = {
            "out": [0] * 16,
            "tl": reference["tl"],
        }
        for pid in range(16):
            reference["virtual_pid"] = pid
            execute(ast.parse(source).body, reference)
        execute(result.hoisted, transformed)
        for pid in range(transformed[result.live_tasks]):
            transformed["virtual_pid"] = pid
            execute(result.body, transformed)
        self.assertEqual(reference["out"], [7] * 3 + [0] * 13)
        self.assertEqual(transformed["out"], reference["out"])

        # A task-dependent reader of an older value cannot move past its update.
        self.assertIsNone(
            extent(source.replace("earlier = live", "earlier = live + offset_0"))
        )
        self.assertIsNone(
            extent(source.replace("live = live + 1", "live = live + offset_0"))
        )
        self.assertIsNone(
            extent(
                source.replace("bound = live", "tl.store(output, live)\nbound = live")
            )
        )

    def test_blackwell_dot_root_stays_in_kernel_scope(self) -> None:
        dot_body = ast.parse("acc = tl.dot(lhs, rhs, acc=acc)\n").body
        scaled_body = ast.parse(
            "acc = tl.dot_scaled(lhs, lhs_scale, 'e4m3', rhs, rhs_scale, 'e4m3')\n"
        ).body
        ordinary_body = ast.parse("value = tl.load(pointer)\n").body

        self.assertTrue(_triton_root_requires_kernel_scope(dot_body, (10, 0)))
        self.assertTrue(_triton_root_requires_kernel_scope(scaled_body, (10, 0)))
        self.assertFalse(_triton_root_requires_kernel_scope(dot_body, (9, 0)))
        self.assertFalse(_triton_root_requires_kernel_scope(ordinary_body, (10, 0)))

    @pytest.mark.cpu_only
    def test_dry_pass_masks_memory_and_guards_waits(self) -> None:
        acquire = (
            "tl.inline_asm_elementwise(asm='ld.acquire.gpu.global.u32 $0, [$1];', "
            "constraints='=r,l', args=[state], dtype=tl.uint32, is_pure=False, pack=1)"
        )
        reciprocal = (
            "tl.inline_asm_elementwise(asm='rcp.approx.ftz.f32 $0, $1;', "
            "constraints='=f,f', args=[value], dtype=tl.float32, is_pure=True, pack=1)"
        )
        body = ast.parse(
            f"flag = {acquire}\n"
            "while flag != 1:\n"
            f"    flag = {acquire}\n"
            "value = tl.load(x + offsets, None).to(tl.float32)\n"
            f"scale = {reciprocal}\n"
            "tl.store(out + offsets, value * scale, mask)\n"
            "tl.atomic_add(state, 1, sem='release')\n"
        ).body
        guards: list[ast.If] = []
        rewritten = _dry_pass_rewrite(body, "live", frozenset(), guards)

        self.assertTrue(_dry_pass_binds(rewritten, guards, set()))
        self.assertEqual(len(guards), 1)
        self.assertEqual(
            ast.unparse(rewritten[1:]),
            "value = tl.load(x + offsets, live, other=0.0).to(tl.float32)\n"
            f"scale = {reciprocal}\n"
            "tl.store(out + offsets, value * scale, mask & live)\n"
            "tl.atomic_add(state, 1, sem='release', mask=live)",
        )
        # The dry pass takes one trip through each loop.
        body = ast.parse(
            "for k in tl.range(0, 2048, BLOCK, num_stages=4):\n"
            "    acc += tl.load(x + k, None)\n"
        ).body
        self.assertEqual(
            ast.unparse(_dry_pass_rewrite(body, "live", frozenset(), [])),
            "for k in tl.range(0, tl.where(live, 2048, tl.minimum(2048, 0 + BLOCK)), "
            "BLOCK, num_stages=4):\n    acc += tl.load(x + k, live, other=0.0)",
        )
        # A value only a skipped descriptor load produces disables the pass.
        body = ast.parse("word = desc.load([0])\ntl.store(out, word)\n").body
        guards = []
        rewritten = _dry_pass_rewrite(body, "live", frozenset(), guards)
        self.assertFalse(_dry_pass_binds(rewritten, guards, set()))
        # So does one a skipped atomic binds on one branch: no path may skip it.
        for source, binds in (
            (
                "if c:\n    v = tl.load(p)\nelse:\n    v = tl.atomic_cas(p, 0, 1)\n",
                False,
            ),
            ("v = tl.load(p)\nif c:\n    v = tl.atomic_cas(p, 0, 1)\n", True),
        ):
            guards = []
            body = ast.parse(source + "tl.store(out, v)\n").body
            rewritten = _dry_pass_rewrite(body, "live", frozenset(), guards)
            self.assertIs(_dry_pass_binds(rewritten, guards, set()), binds)
        # Generated code names the value per branch until the final rename
        # merges them: the check compares the merged names.
        source = (
            "if c:\n    v_1 = tl.load(p)\nelse:\n    v_2 = tl.atomic_cas(p, 0, 1)\n"
            "tl.store(out, v_1)\n"
        )
        guards = []
        rewritten = _dry_pass_rewrite(
            ast.parse(source).body, "live", frozenset(), guards
        )
        self.assertFalse(_dry_pass_binds(rewritten, guards, set(), {"v_2": "v_1"}))
        # A guard reading what another guard binds: Triton does not carry the
        # name past the first guard's ``if``, even if code after both binds it.
        body = ast.parse(
            "if live:\n    x = tl.load(p)\ny = 3\nif live:\n    tl.store(out, x)\nx = 5\n"
        ).body
        guards = [body[0], body[2]]
        self.assertFalse(_dry_pass_binds(body, guards, set()))
        # ``x += v`` reads x too.
        body = ast.parse(
            "if live:\n    x = tl.load(p)\ny = 3\nif live:\n    x += tl.load(q)\n"
        ).body
        self.assertFalse(_dry_pass_binds(body, [body[0], body[2]], set()))
        body = ast.parse("if live:\n    x = tl.load(p)\n    tl.store(out, x)\n").body
        self.assertTrue(_dry_pass_binds(body, [body[0]], set()))

    @pytest.mark.cpu_only
    def test_free_reads_count_only_stores_on_every_path(self) -> None:
        # A store under a nested branch or in a loop body may not happen.
        body = ast.parse(
            "if a:\n"
            "    if b:\n"
            "        state = 0\n"
            "else:\n"
            "    for i in range(n):\n"
            "        state = 0\n"
            "state += 1\n"
        ).body
        self.assertEqual(_free_reads(body), {"a", "b", "n", "range", "state"})
        body = ast.parse(
            "if a:\n    state = 0\nelse:\n    state = 1\nout = state + 1\n"
        ).body
        self.assertEqual(_free_reads(body), {"a"})
        self.assertEqual(_free_reads(body[1:], frozenset({"state"})), set())
        # Branch names the final rename merges count as one name.
        body = ast.parse("if a:\n    s_1 = 0\nelse:\n    s_2 = 1\nout = s_1 + 1\n").body
        self.assertEqual(_free_reads(body), {"a", "s_1"})
        self.assertEqual(_free_reads(body, renames={"s_2": "s_1"}), {"a"})

    def test_dry_pass_runs_helion_reduction_helpers(self) -> None:
        # max/min reductions lower to Helion's NaN-propagating helpers; they only
        # compute, so a root that reduces still gets its warm-up pass.
        body = ast.parse(
            "amax = helion_triton_helpers.max_propagate_nan(value, 0)\n"
            "amin = helion_triton_helpers.min_propagate_nan(value, 0)\n"
            "tl.store(out, amax - amin)\n"
        ).body
        guards: list[ast.If] = []
        rewritten = _dry_pass_rewrite(body, "live", frozenset(), guards)
        self.assertEqual(guards, [])
        self.assertTrue(_dry_pass_binds(rewritten, guards, set()))
        # The signal wait still spins, so it stays skipped.
        body = ast.parse(
            "flag = helion_triton_helpers.triton_wait_signal(addr, 1)\n"
            "tl.store(out, flag)\n"
        ).body
        guards = []
        rewritten = _dry_pass_rewrite(body, "live", frozenset(), guards)
        self.assertFalse(_dry_pass_binds(rewritten, guards, set()))

    @pytest.mark.cpu_only
    def test_fast_math_libdevice_imports_only_compute(self) -> None:
        # Under fast_math the Triton backend calls libdevice's fast_expf and
        # fast_dividef by their imported names; like tl_math.exp they only
        # compute, so neither guards a statement nor counts as a write.
        device_function = object.__new__(DeviceFunction)
        device_function._has_raw_inline = False
        device_function._raw_inline_names = set()
        device_function._module_helper_markers = {}
        device_function._libdevice_helpers = {}
        cast("Any", device_function).codegen = SimpleNamespace(
            device_function=device_function
        )

        def dry_pass(source: str, generated: int) -> str:
            # The compiler emitted the first ``generated`` statements, whose
            # helper calls GenerateASTFromInductor._lift marks.
            body = ast.parse(source).body
            for statement in body[:generated]:
                device_function.mark_generated_module_statement(statement)
            guards: list[ast.If] = []
            rewritten = _dry_pass_rewrite(body, "live", frozenset(), guards)
            self.assertTrue(_dry_pass_binds(rewritten, guards, set()))
            return ast.unparse(rewritten)

        def kind(source: str) -> str:
            call = cast("ast.Call", ast.parse(source, mode="eval").body)
            return cross_loop_codegen._effect_kind(call)

        source = (
            "alpha = fast_expf(m_i - m_ij)\n"
            "p = fast_dividef(1.0, 1.0 + alpha)\n"
            "tl.store(out, p)\n"
        )
        with device_function:
            for statement in ast.parse(source).body[:2]:
                call = cast("ast.Call", cast("ast.Assign", statement).value)
                self.assertEqual(cross_loop_codegen._effect_kind(call), "pure")
                self.assertFalse(cross_loop_codegen._may_write(call))
            self.assertEqual(
                dry_pass(source, 2),
                "alpha = fast_expf(m_i - m_ij)\n"
                "p = fast_dividef(1.0, 1.0 + alpha)\n"
                "tl.store(out, p, mask=live)",
            )
            # A helper of the kernel's own under such a name is still a helper.
            call = cast("ast.Call", ast.parse("fast_expf(x)", mode="eval").body)
            self.assertEqual(
                cross_loop_codegen._dry_pass_call_kind(call, frozenset({"fast_expf"})),
                "helper",
            )
            # A kernel without raw code whose host function takes the names
            # calls them under reserved plain names, which record the
            # function; a name nothing reserved stays unknown.
            for name, function in (
                ("_helion_fast_expf", "fast_expf"),
                ("_helion_libdevice_fast_dividef", "fast_dividef"),
            ):
                device_function._libdevice_helpers[name] = function
            self.assertEqual(
                dry_pass(
                    "alpha = _helion_fast_expf(m_i - m_ij)\n"
                    "p = _helion_libdevice_fast_dividef(1.0, 1.0 + alpha)\n"
                    "tl.store(out, p)\n",
                    2,
                ),
                "alpha = _helion_fast_expf(m_i - m_ij)\n"
                "p = _helion_libdevice_fast_dividef(1.0, 1.0 + alpha)\n"
                "tl.store(out, p, mask=live)",
            )
            self.assertEqual(kind("_helion_fast_expf(x)"), "pure")
            self.assertEqual(kind("_helion_fast_expf_(x)"), "skipped")
            # In a kernel with raw inline Triton code the compiler calls them
            # under reserved names, whose markers record the function. A bare
            # call there, or a raw call spelled like a reserved name, is the
            # raw code's own and may write: the snippet's atomic runs only on
            # the live pass.
            device_function._has_raw_inline = True
            device_function._raw_inline_names = {"fast_expf", "counter"}
            for name in ("_helion_fast_expf", "_helion_libdevice_fast_dividef"):
                device_function._module_helper_markers[name] = _ModuleHelperName(name)
            self.assertEqual(
                dry_pass(
                    "alpha = _helion_fast_expf(m_i - m_ij)\n"
                    "p = _helion_libdevice_fast_dividef(1.0, 1.0 + alpha)\n"
                    "fast_expf: tl.constexpr = tl.atomic_add\n"
                    "fast_expf(counter, 1)\n"
                    "tl.store(out, p)\n",
                    2,
                ),
                "alpha = _helion_fast_expf(m_i - m_ij)\n"
                "p = _helion_libdevice_fast_dividef(1.0, 1.0 + alpha)\n"
                "fast_expf: tl.constexpr = tl.atomic_add\n"
                "if live:\n"
                "    fast_expf(counter, 1)\n"
                "tl.store(out, p, mask=live)",
            )
            self.assertEqual(kind("fast_expf(counter, 1)"), "skipped")
            self.assertEqual(kind("_helion_fast_expf(x)"), "skipped")

    @pytest.mark.cpu_only
    def test_copied_argreduce_wrappers_only_compute(self) -> None:
        # A kernel where ``helion_triton_helpers`` can be another binding
        # calls copies of Helion's argreduce wrappers under reserved names
        # (``_copied_argreduce_helpers``).  The persistent argreduce's copies,
        # which the reservation records, are pure, as Inductor's
        # ``max_with_index`` is; the rolled update's copy, a name nothing
        # reserved as pure, and in a kernel with raw inline Triton code a
        # call without the marker, stay skipped.
        device_function = object.__new__(DeviceFunction)
        device_function._has_raw_inline = False
        device_function._raw_inline_names = set()
        device_function._module_helper_markers = {}
        device_function._libdevice_helpers = {}
        device_function._pure_helpers = {
            "_helion_argreduce_max_with_index",
            "_helion_argreduce_min_with_index_",
        }
        cast("Any", device_function).codegen = SimpleNamespace(
            device_function=device_function
        )

        def kind(source: str) -> str:
            call = cast("ast.Call", ast.parse(source, mode="eval").body)
            return cross_loop_codegen._effect_kind(call)

        with device_function:
            self.assertEqual(kind("_helion_argreduce_max_with_index(v, i, 1)"), "pure")
            self.assertEqual(kind("_helion_argreduce_min_with_index_(v, i, 1)"), "pure")
            self.assertEqual(
                kind("_helion_argreduce_min_with_index(v, i, 1)"), "skipped"
            )
            self.assertEqual(
                kind("_helion_argreduce_maximum_with_index(a, i, b, j)"), "skipped"
            )
            device_function._has_raw_inline = True
            call = cast(
                "ast.Call",
                ast.parse(
                    "_helion_argreduce_max_with_index(v, i, 1)", mode="eval"
                ).body,
            )
            self.assertEqual(cross_loop_codegen._effect_kind(call), "skipped")
            cast("ast.Name", call.func).id = _ModuleHelperName(
                "_helion_argreduce_max_with_index"
            )
            self.assertEqual(cross_loop_codegen._effect_kind(call), "pure")

    def test_opaque_tile_body_clone_is_structurally_identical(self) -> None:
        body = ast.parse("value = value * 2\nout[index] = value\n").body
        cloned = _clone_opaque_statements(body)
        self.assertEqual(_ast_fingerprint(cloned), _ast_fingerprint(body))
        self.assertIsNot(cloned[0], body[0])

    def test_tile_dependency_loop_staging_preserves_computation(self) -> None:
        loop = ast.parse(
            "for k in tl.range(0, 128, 16):\n"
            "    partial = tl.load(pointer + k)\n"
            "    accumulator = accumulator + partial\n"
        ).body[0]
        assert isinstance(loop, ast.For)
        computation = _ast_fingerprint(loop.body)

        first = _clone_opaque_loop_segment(loop, end=ast.parse("64", mode="eval").body)
        second = _clone_opaque_loop_segment(
            loop, begin=ast.parse("64", mode="eval").body
        )
        setattr(loop, TILE_DEPENDENCY_SITE_ID_ATTR, 7)
        staged = _clone_opaque_statements_with_loop_segments(
            [loop],
            site_id=7,
            split_iteration_offsets=(4,),
            segment_waits=(
                tuple(ast.parse("first_ready = tl.load(counter)\n").body),
                tuple(ast.parse("second_ready = tl.load(counter + 1)\n").body),
            ),
        )

        self.assertEqual(_ast_fingerprint(first.body), computation)
        self.assertEqual(_ast_fingerprint(second.body), computation)
        self.assertIsInstance(staged[1], ast.For)
        self.assertIsInstance(staged[3], ast.For)
        self.assertEqual(_ast_fingerprint(staged[1].body), computation)
        self.assertEqual(_ast_fingerprint(staged[3].body), computation)
        self.assertEqual(ast.unparse(staged[0]), "first_ready = tl.load(counter)")
        self.assertEqual(ast.unparse(staged[2]), "second_ready = tl.load(counter + 1)")

    def test_opaque_tile_body_can_be_outlined_without_rewriting(self) -> None:
        device_function = object.__new__(DeviceFunction)
        device_function.ring = None
        device_function._raw_inline_names = set()
        device_function.dsmem = {}
        device_function.arguments = []
        device_function.wrapper_only_params = []
        device_function.preamble = []
        cast("Any", device_function).namespace = SimpleNamespace(
            create_name=lambda name, _value: name
        )
        device_function.triton_outlined_helpers = []
        device_function.triton_outlined_helper_constexprs = {}
        device_function._variable_renames = {}
        device_function.sync_roles = {}
        device_function.dce_vars = []
        cast("Any", device_function).codegen = SimpleNamespace(module_statements=[])
        cast("Any", device_function).helper_manager = SimpleNamespace(
            codegen_helper_functions=list
        )
        body = ast.parse("value = tl.load(pointer)\ntl.store(output, value)\n").body
        computation = _ast_fingerprint(body)
        environment = SimpleNamespace(backend_name="triton", backend=TritonBackend())
        with mock.patch.object(CompileEnvironment, "current", return_value=environment):
            for scheduler in (False, True):
                for warp_specialize in (False, True):
                    with self.subTest(
                        scheduler=scheduler, warp_specialize=warp_specialize
                    ):
                        device_function.triton_outlined_helpers = []
                        device_function.config = helion.Config(
                            range_warp_specializes=[None, warp_specialize]
                        )
                        if scheduler:
                            call = _outline_cross_loop_region(
                                device_function,
                                name_hint="opaque_tile",
                                body=body,
                                noinline=True,
                            )
                            self.assertEqual(ast.unparse(call), "opaque_tile()")
                        else:
                            helper_name, arguments = (
                                device_function.register_triton_outlined_helper(
                                    "opaque_tile", body, noinline=True
                                )
                            )
                            self.assertEqual(helper_name, "opaque_tile")
                            self.assertEqual(arguments, ())
                        helper = device_function.codegen_helper_functions()[0]
                        self.assertIsInstance(helper, ast.FunctionDef)
                        assert isinstance(helper, ast.FunctionDef)
                        self.assertEqual(_ast_fingerprint(helper.body), computation)
                        self.assertEqual(helper.args.args, [])
                        self.assertEqual(
                            ast.unparse(helper.decorator_list[0]),
                            "triton.jit"
                            if scheduler and warp_specialize
                            else "triton.jit(noinline=True)",
                        )

    def test_outlined_tile_body_captures_compiler_preamble_values(self) -> None:
        device_function = object.__new__(DeviceFunction)
        device_function.ring = None
        device_function._raw_inline_names = set()
        device_function.arguments = []
        device_function.wrapper_only_params = []
        device_function.preamble = cast(
            "list[ast.AST]",
            ast.parse(
                "weight_desc = tl.make_tensor_descriptor(weight, [size], [1], [16])\n"
            ).body,
        )
        cast("Any", device_function).namespace = SimpleNamespace(
            create_name=lambda name, _value: name
        )
        device_function.triton_outlined_helpers = []
        device_function.triton_outlined_helper_constexprs = {}
        device_function._variable_renames = {}
        device_function.sync_roles = {}
        device_function.dce_vars = []
        cast("Any", device_function).codegen = SimpleNamespace(module_statements=[])
        cast("Any", device_function).helper_manager = SimpleNamespace(
            codegen_helper_functions=list
        )
        body = ast.parse("value = weight_desc.load([offset])\n").body
        environment = SimpleNamespace(backend_name="triton", backend=TritonBackend())

        with mock.patch.object(CompileEnvironment, "current", return_value=environment):
            helper_name, arguments = device_function.register_triton_outlined_helper(
                "descriptor_tile", body
            )
            helper = device_function.codegen_helper_functions()[0]

        self.assertEqual(helper_name, "descriptor_tile")
        self.assertEqual(arguments, ("weight_desc",))
        self.assertIsInstance(helper, ast.FunctionDef)
        assert isinstance(helper, ast.FunctionDef)
        self.assertEqual(
            [argument.arg for argument in helper.args.args], ["weight_desc"]
        )

    @pytest.mark.cpu_only
    @skipIfNotTriton("outlined tile bodies are Triton helpers")
    def test_outlined_tile_body_keeps_a_pass_where_its_dead_code_goes(self) -> None:
        device_function = object.__new__(DeviceFunction)
        device_function._raw_inline_names = set()
        device_function.arguments = []
        device_function.wrapper_only_params = []
        device_function.preamble = []
        cast("Any", device_function).namespace = SimpleNamespace(
            create_name=lambda name, _value: name
        )
        device_function.triton_outlined_helper_constexprs = {}
        device_function._variable_renames = {}
        device_function.sync_roles = {}
        device_function.merged_values = {}
        device_function.dce_vars = ["unused"]
        cast("Any", device_function).tile_strategy = SimpleNamespace(strategies=[])
        device_function.has_snippet_beyond_arithmetic = False
        cast("Any", device_function).codegen = SimpleNamespace(
            module_statements=[], device_function=device_function
        )
        cast("Any", device_function).helper_manager = SimpleNamespace(
            codegen_helper_functions=list
        )
        environment = SimpleNamespace(
            backend_name="triton", backend=TritonBackend(), tunable_values={}
        )
        with mock.patch.object(CompileEnvironment, "current", return_value=environment):
            for source, kept in (
                # A loop whose only statement goes keeps a pass under it.
                (
                    "for k in range(4):\n    unused = k\ntl.store(output, 1)\n",
                    "for k in range(4):\n    pass\ntl.store(output, 1)",
                ),
                # A body that goes entirely leaves a pass.
                ("unused = 1\n", "pass"),
            ):
                with self.subTest(source=source):
                    device_function.triton_outlined_helpers = []
                    device_function.register_triton_outlined_helper(
                        "dead_tile", ast.parse(source).body
                    )
                    helper = device_function.codegen_helper_functions()[0]
                    assert isinstance(helper, ast.FunctionDef)
                    self.assertEqual(ast.unparse(helper.body), kept)


@helion.kernel(static_shapes=True, autotune_effort="none")
def guarded_row_pair(
    x: torch.Tensor, flags1: torch.Tensor, flags2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, cols = x.size()
    out1 = torch.zeros_like(x)
    out2 = torch.zeros_like(x)
    total = torch.zeros([cols], dtype=x.dtype, device=x.device)
    for tile_r in hl.tile(rows, block_size=1):
        live = torch.sum((flags1[:] > 0).to(torch.int32))
        if tile_r.begin < live:
            out1[tile_r, :] = x[tile_r, :] + 1
    for tile_r in hl.tile(rows, block_size=1):
        live2 = torch.sum((flags2[:] > 0).to(torch.int32))
        if tile_r.begin < live2:
            out2[tile_r, :] = x[tile_r, :] * 2
    for tile_c in hl.tile(cols, block_size=1):
        total[tile_c] = torch.sum(out2[:, tile_c], dim=0)
    return out1, out2, total


@onlyBackends(["triton", "cute"])
@skipIfTileIR("implicit tile-dependency lowering is unavailable on TileIR")
class TestCrossLoopBarrierPipeline(RefEagerTestBase, TestCase):
    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_default_pipeline_orders_roots_with_a_grid_barrier(self) -> None:
        x = torch.arange(2 * 96, device=DEVICE, dtype=torch.float32).reshape(2, 96)
        row = torch.arange(64, device=DEVICE, dtype=torch.float32).reshape(1, 64)
        wide = torch.arange(4096, device=DEVICE, dtype=torch.float32).reshape(1, 4096)
        flat = torch.arange(128, device=DEVICE, dtype=torch.float32)
        views = torch.arange(32 * 128, device=DEVICE, dtype=torch.float32)
        views = views.reshape(32, 128)
        cases = (
            (nested_store_chain, (x[:, :64],), [], (x[:, :64] + 1) * 2),
            (nested_load_store_chain, (wide,), [1, 16], (wide + 1) * 2 + 3),
            (cartesian_affine_chain, (x[:, :64],), [1, 16, 1, 32], (x[:, :64] + 1) * 2),
            (
                three_way_affine_chain,
                (x,),
                [1, 16, 1, 16],
                (x[:, :32] + x[:, 32:64] + x[:, 64:]) + 3,
            ),
            (
                multi_producer_join,
                (flat, flat + 3),
                [16, 16, 16],
                flat + 1 + (flat + 3) * 2,
            ),
            (singleton_root_join, (row,), [1, 16, 1, 16], torch.sum(row * 2, dim=-1)),
            (
                streamed_singleton_reduction,
                (wide,),
                [1, 16],
                torch.sum(wide + 1, dim=-1) + wide[:, 0] + 1,
            ),
            (size_one_view_chain, (views,), [4, 1, 4, 32], ((views + 1) * 2)[None]),
        )
        for kernel, args, block_sizes, expected in cases:
            with self.subTest(kernel=kernel.name):
                code, out = code_and_output(
                    kernel,
                    args,
                    block_sizes=block_sizes,
                    pid_type="persistent_blocked",
                    num_sm_multiplier=1,
                    num_warps=1,
                )
                torch.testing.assert_close(out, expected)
                self.assertIn("grid_barrier(", code)
                self.assertNotIn("tile_dependency_", code)

    @onlyOn(["cuda", "xpu"])
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_zero_task_roots_do_not_allocate_task_events(self) -> None:
        x = torch.empty((0, 64), device=DEVICE, dtype=torch.float32)
        code, out = code_and_output(
            cartesian_affine_chain,
            (x,),
            block_sizes=[1, 16, 1, 32],
            pid_type="persistent_blocked",
            num_sm_multiplier=1,
            num_warps=1,
        )

        self.assertEqual(out.shape, x.shape)
        self.assertNotIn("tile_dependency_", code)


@skipIfNotTriton("static/dynamic cross-loop pipelines are Triton-only codegen")
class TestCrossLoopCodegen(RefEagerTestBase, TestCase):
    def assertUsesExactReadiness(self, code: str) -> None:
        self.assertTrue(
            "tile_dependency_continuation_previous" in code
            or "tile_dependency_readiness_wait" in code,
            "expected a final-arrival continuation or an exact readiness wait",
        )

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_nested_producer_iterations_publish_readiness(self) -> None:
        x = torch.arange(2 * 64, device=DEVICE, dtype=torch.float32).reshape(2, 64)
        for name, extra_config, expected_range_option in (
            ("default", {"num_warps": 1}, None),
            (
                "pipelined",
                {"num_warps": 4, "range_num_stages": [0, 4, 0]},
                "num_stages=4",
            ),
            (
                "unrolled",
                {"num_warps": 4, "range_unroll_factors": [0, 2, 0]},
                "loop_unroll_factor=2",
            ),
        ):
            with self.subTest(name=name):
                code, out = code_and_output(
                    nested_store_chain,
                    (x,),
                    pid_type="persistent_blocked",
                    cross_loop_pipeline="static",
                    num_sm_multiplier=1,
                    **extra_config,
                )

                torch.testing.assert_close(out, (x + 1) * 2)
                self.assertIn("tile_dependency_readiness_wait", code)
                self.assertNotIn("tile_dependency_root_barrier", code)
                if expected_range_option is not None:
                    self.assertIn(expected_range_option, code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_dynamic_pipeline_preserves_nested_readiness(self) -> None:
        x = torch.arange(4096, device=DEVICE, dtype=torch.float32).reshape(1, 4096)
        code, out = code_and_output(
            nested_load_store_chain,
            (x,),
            block_sizes=[1, 16],
            pid_type="persistent_blocked",
            cross_loop_pipeline="dynamic",
            num_sm_multiplier=1,
            num_warps=1,
        )

        torch.testing.assert_close(out, (x + 1) * 2 + 3)
        self.assertIn("tile_dependency_raw_dispatch_ticket", code)
        self.assertIn("tile_dependency_nested_loop_wait", code)
        self.assertIn("tile_dependency_readiness_wait", code)
        self.assertNotIn("_minimum_resident_programs=", code)
        self.assertNotIn("launch_pdl", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    @skipIfCudaCapabilityLessThan((9, 0), reason="PDL needs sm90")
    @skipIfTileIR("checks PTX that TileIR does not emit")
    def test_pdl_launch_waits_before_state_reads(self) -> None:
        x = torch.arange(4096, device=DEVICE, dtype=torch.float32).reshape(1, 4096)
        config = {
            "block_sizes": [1, 16],
            "pid_type": "persistent_blocked",
            "cross_loop_pipeline": "dynamic",
            "num_sm_multiplier": 1,
            "num_warps": 1,
        }
        code, out = code_and_output(pdl_store_chain, (x,), **config)

        torch.testing.assert_close(out, (x + 1) * 2)
        torch.testing.assert_close(pdl_store_chain(x), (x + 1) * 2)
        self.assertIn("launch_pdl=True", code)
        kernel = code[code.index("def _helion_") : code.index("\ndef pdl_store")]
        statements = [
            line.strip()
            for line in kernel.splitlines()[1:]
            if line.strip() and not line.strip().startswith("#")
        ]
        self.assertEqual(statements[0], "tl.extra.cuda.gdc_wait()")
        self.assertEqual(statements[-1], "tl.extra.cuda.gdc_launch_dependents()")
        with self.assertRaises(helion.exc.PdlStateWithoutWait):
            code_and_output(pdl_unwaited_chain, (x,), **config)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_dynamic_pipeline_precompiles_without_launcher_state(self) -> None:
        x = torch.zeros(1, 4096, device=DEVICE)
        bound = nested_load_store_chain.bind((x,))
        config = helion.Config(
            block_sizes=[1, 16],
            pid_type="persistent_blocked",
            cross_loop_pipeline="dynamic",
            num_sm_multiplier=1,
            num_warps=1,
        )
        compiled = bound.compile_config(config)
        # The precompiler gets placeholders for the launcher-owned state
        # (``_triton_compile`` returns the error that kept it from compiling).
        self.assertIsNone(_triton_compile(compiled, (x,), config, bound))

    @skipIfRefEager("compile-only launcher arguments have no eager reference")
    def test_compile_only_launch_args_mirror_launcher_state(self) -> None:
        x = torch.zeros(4)
        self.assertEqual(
            compile_only_launch_args(3, num_warps=4, _minimum_resident_programs=2),
            ((3,), {"num_warps": 4}),
        )
        args, kwargs = compile_only_launch_args(
            x,
            num_warps=4,
            _remote_barrier_signal_slots_per_program=1,
            _remote_copy_scratch_specs=((x.half(), 8),),
            _persistent_state_specs=(
                (x, 2, torch.uint32, False),
                (x, 3, torch.uint64, True),
            ),
            _persistent_state_process_group_name="group",
        )
        self.assertEqual(
            [arg.dtype for arg in args[1:]],
            [torch.int64, torch.float16, torch.uint32, torch.uint64, torch.int64],
        )
        self.assertEqual(kwargs, {"num_warps": 4})
        # Every tensor passed as a descriptor: the state specs name the device.
        args, _ = compile_only_launch_args(
            "descriptor", _persistent_state_specs=((x, 2, torch.uint32, False),)
        )
        self.assertEqual(args[1].device, x.device)

    @skipIfNotCUDA()
    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_dynamic_pipeline_with_host_tensor_descriptors(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def two_stage(x: torch.Tensor) -> torch.Tensor:
            tmp = torch.empty_like(x)
            out = torch.empty_like(x)
            for producer_m in hl.tile(x.size(0), block_size=32):
                for producer_n in hl.tile(x.size(1), block_size=32):
                    tmp[producer_m, producer_n] = x[producer_m, producer_n] + 1
            for consumer_m, consumer_n in hl.tile(x.size(), block_size=[32, 32]):
                out[consumer_m, consumer_n] = tmp[consumer_m, consumer_n] * 2
            return out

        x = torch.arange(64 * 128, device=DEVICE, dtype=torch.float32).reshape(64, 128)
        for host_descriptors in (False, True):
            if host_descriptors and not supports_host_tensor_descriptor():
                continue
            with self.subTest(host_descriptors=host_descriptors):
                code, out = code_and_output(
                    two_stage,
                    (x,),
                    pid_type="persistent_blocked",
                    cross_loop_pipeline="dynamic",
                    num_sm_multiplier=1,
                    num_warps=1,
                    range_num_stages=[0, 4, 0],
                    indexing="tensor_descriptor",
                    host_tensor_descriptors=host_descriptors,
                )

                torch.testing.assert_close(out, (x + 1) * 2)
                if host_descriptors:
                    self.assertIn("_helion_tensor_descriptor(", code)
                    self.assertNotIn("tl.make_tensor_descriptor", code)
                    self.assertIn("num_stages=4", code)
                else:
                    self.assertIn("tl.make_tensor_descriptor", code)
                    self.assertNotIn("num_stages=4", code)
                self.assertIn("tile_dependency_raw_dispatch_ticket", code)
                self.assertIn("tile_dependency_root_0_scheduled_task", code)
                self.assertNotIn("tile_dependency_root_barrier", code)
                # The TMA store of tmp must complete before its release, and the
                # consumer's TMA load of tmp must follow a proxy fence.
                self.assertIn(
                    "cp.async.bulk.wait_group 0; fence.proxy.async.global", code
                )
                self.assertIn("async_load_fence", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_task_publishes_before_stores_no_other_root_orders(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def side_output(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            a = torch.empty_like(x)
            side = torch.empty_like(x)
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile(x.size(), block_size=[32, 32]):
                a[tile_m, tile_n] = x[tile_m, tile_n] + 1
                side[tile_m, tile_n] = x[tile_m, tile_n] * 3
            for tile_m, tile_n in hl.tile(x.size(), block_size=[32, 32]):
                out[tile_m, tile_n] = a[tile_m, tile_n] * 2
            return out, side

        @helion.kernel(static_shapes=True, autotune_effort="none")
        def side_read(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            a = torch.empty_like(x)
            side = torch.empty_like(x)
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile(x.size(), block_size=[32, 32]):
                a[tile_m, tile_n] = x[tile_m, tile_n] + 1
                side[tile_m, tile_n] = x[tile_m, tile_n] * 3
            for tile_m, tile_n in hl.tile(x.size(), block_size=[32, 32]):
                out[tile_m, tile_n] = a[tile_m, tile_n] * 2 + side[tile_m, tile_n]
            return out, side

        x = torch.arange(64 * 128, device=DEVICE, dtype=torch.float32).reshape(64, 128)
        for kernel, read_side in ((side_output, False), (side_read, True)):
            with mock.patch.object(
                cross_loop_scheduler,
                "choose_final_arrival_continuations",
                return_value=(),
            ):
                code, (out, side) = code_and_output(
                    kernel,
                    (x,),
                    pid_type="persistent_blocked",
                    cross_loop_pipeline="dynamic",
                    num_sm_multiplier=1,
                    num_warps=4,
                    indexing="pointer",
                )
            torch.testing.assert_close(out, (x + 1) * 2 + (x * 3 if read_side else 0))
            torch.testing.assert_close(side, x * 3)
            # The first root's task: its completion precedes its store to
            # ``side`` only when no later root reads ``side``.
            task = ast.unparse(_generated_function(code, "tile_dependency_root_0"))
            self.assertEqual("sem='release'" in task, not read_side)
            if not read_side:
                self.assertLess(
                    task.index("sem='release'"), task.index("tl.store(side + ")
                )
                self.assertLess(
                    task.index("tl.store(a + "), task.index("sem='release'")
                )

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_task_publishes_after_its_reads_another_root_overwrites(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def war_tail(
            x: torch.Tensor, a: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            b = torch.empty_like(x)
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile(x.size(), block_size=[32, 32]):
                b[tile_m, tile_n] = x[tile_m, tile_n] * 2
                out[tile_m, tile_n] = x[tile_m, tile_n] + a[tile_m, tile_n]
            for tile_m, tile_n in hl.tile(x.size(), block_size=[32, 32]):
                a[tile_m, tile_n] = b[tile_m, tile_n] + 1
            return out, a

        x = torch.arange(64 * 128, device=DEVICE, dtype=torch.float32).reshape(64, 128)
        a = torch.full_like(x, 5.0)
        with mock.patch.object(
            cross_loop_scheduler,
            "choose_final_arrival_continuations",
            return_value=(),
        ):
            code, (out, a_out) = code_and_output(
                war_tail,
                (x, a.clone()),
                pid_type="persistent_blocked",
                cross_loop_pipeline="dynamic",
                num_sm_multiplier=1,
                num_warps=4,
                indexing="pointer",
            )
        torch.testing.assert_close(out, x + 5)
        torch.testing.assert_close(a_out, x * 2 + 1)
        task = ast.unparse(_generated_function(code, "tile_dependency_root_0"))
        # The second root overwrites ``a``: the first root's completion follows
        # its read of ``a`` (published earlier, the second root's stores could
        # land before that read).
        self.assertIn("tl.load(a + ", task)
        self.assertIn("sem='release'", task)
        self.assertLess(task.index("tl.load(a + "), task.index("sem='release'"))

    @skipIfNotCUDA()
    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_middle_root_tma_store_drains_every_release(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def three_stage(x: torch.Tensor) -> torch.Tensor:
            a = torch.empty_like(x)
            b = torch.empty_like(x)
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile(x.size(), block_size=[32, 32]):
                a[tile_m, tile_n] = x[tile_m, tile_n] + 1
            for tile_m, tile_n in hl.tile(x.size(), block_size=[32, 32]):
                b[tile_m, tile_n] = a[tile_m, tile_n] * 2
            for tile_m, tile_n in hl.tile(x.size(), block_size=[32, 32]):
                out[tile_m, tile_n] = b[tile_m, tile_n] + 3
            return out

        x = torch.arange(64 * 128, device=DEVICE, dtype=torch.float32).reshape(64, 128)
        # Continuations with fan-in 1 publish without atomics; keep every edge
        # on the release path this test inspects.
        with mock.patch.object(
            cross_loop_scheduler,
            "choose_final_arrival_continuations",
            return_value=(),
        ):
            code, out = code_and_output(
                three_stage,
                (x,),
                pid_type="persistent_blocked",
                cross_loop_pipeline="dynamic",
                num_sm_multiplier=1,
                num_warps=4,
                # Only the store of b is a TMA store; every load uses pointers.
                indexing=[
                    "pointer",
                    "pointer",
                    "pointer",
                    "tensor_descriptor",
                    "pointer",
                    "pointer",
                ],
            )

        torch.testing.assert_close(out, (x + 1) * 2 + 3)
        self.assertIn(".store(", code)
        lines = code.splitlines()
        releases = [
            i
            for i, line in enumerate(lines)
            if "sem='release'" in line or "sem='acq_rel'" in line
        ]
        self.assertTrue(releases)
        # Walking back from each release must reach a drain before any store.
        for i in releases:
            for line in reversed(lines[:i]):
                if "cp.async.bulk.wait_group 0;" in line:
                    break
                self.assertFalse(
                    ".store(" in line or line.lstrip().startswith("def "),
                    msg=f"release without a TMA drain: {lines[i].strip()}",
                )

        # Without a TMA access there is nothing to drain or fence.
        code, out = code_and_output(
            three_stage,
            (x,),
            pid_type="persistent_blocked",
            cross_loop_pipeline="dynamic",
            num_sm_multiplier=1,
            num_warps=4,
            indexing="pointer",
        )
        torch.testing.assert_close(out, (x + 1) * 2 + 3)
        self.assertNotIn("fence.proxy.async", code)

    @skipIfNotCUDA()
    @skipIfTileIR("TileIR emits no proxy fences")
    @skipIfCudaCapabilityLessThan((9, 0), reason="TMA needs sm90+")
    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_proxy_fence_only_where_tma_touches_a_written_allocation(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def three_stage(x: torch.Tensor) -> torch.Tensor:
            a = torch.empty_like(x)
            b = torch.empty_like(x)
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile(x.size(), block_size=[32, 32]):
                a[tile_m, tile_n] = x[tile_m, tile_n] + 1
            for tile_m, tile_n in hl.tile(x.size(), block_size=[32, 32]):
                b[tile_m, tile_n] = a[tile_m, tile_n] * 2
            for tile_m, tile_n in hl.tile(x.size(), block_size=[32, 32]):
                out[tile_m, tile_n] = b[tile_m, tile_n] + 3
            return out

        x = torch.arange(64 * 128, device=DEVICE, dtype=torch.float32).reshape(64, 128)
        with mock.patch.object(
            cross_loop_scheduler, "choose_final_arrival_continuations", return_value=()
        ):
            code, out = code_and_output(
                three_stage,
                (x,),
                pid_type="persistent_blocked",
                cross_loop_pipeline="dynamic",
                num_sm_multiplier=1,
                num_warps=4,
                # Only b is TMA-stored: b is written and async-accessed, a is
                # written and read through pointers only.
                indexing=[
                    "pointer",
                    "pointer",
                    "pointer",
                    "tensor_descriptor",
                    "pointer",
                    "pointer",
                ],
            )
        torch.testing.assert_close(out, (x + 1) * 2 + 3)
        drains = [
            line for line in code.splitlines() if "cp.async.bulk.wait_group 0;" in line
        ]
        fenced = [line for line in drains if "fence.proxy.async.global" in line]
        # The release ordering b keeps its proxy fence; the one ordering only a
        # still completes the bulk group but needs none.
        self.assertTrue(fenced, msg="\n".join(drains))
        self.assertLess(len(fenced), len(drains), msg="\n".join(drains))

    @skipIfNotCUDA()
    @skipIfTileIR("TileIR emits no proxy fences")
    @skipIfCudaCapabilityLessThan((9, 0), reason="TMA needs sm90+")
    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_proxy_fences_kept_when_tma_read_input_overlaps_written_one(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def two_stage(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            a = torch.empty_like(x)
            for tile_m, tile_n in hl.tile(x.size(), block_size=[32, 32]):
                a[tile_m, tile_n] = x[tile_m, tile_n] * 2
            for tile_m, tile_n in hl.tile(x.size(), block_size=[32, 32]):
                out[tile_m, tile_n] = a[tile_m, tile_n] + 1
            return out

        def drains(*args: torch.Tensor) -> tuple[list[str], torch.Tensor]:
            code, out = code_and_output(
                two_stage,
                args,
                pid_type="persistent_blocked",
                cross_loop_pipeline="dynamic",
                num_sm_multiplier=1,
                num_warps=4,
                # x is TMA-read and never written; out is written with plain stores.
                indexing=["tensor_descriptor", "pointer", "pointer", "pointer"],
            )
            lines = code.splitlines()
            drained = [line for line in lines if "cp.async.bulk.wait_group 0;" in line]
            return drained, out

        x = torch.arange(64 * 128, device=DEVICE, dtype=torch.float32).reshape(64, 128)
        separate, out = drains(x, torch.empty_like(x))
        torch.testing.assert_close(out, x * 2 + 1)
        # No allocation is both TMA-accessed and written: no drain fences.
        self.assertTrue(separate)
        self.assertFalse(
            [line for line in separate if "fence.proxy.async.global" in line]
        )
        # Passed as out too, x is one allocation with out, TMA-read and
        # written: the drains, which order it, keep their fences.
        y = x.clone()
        overlapping, out = drains(y, y)
        torch.testing.assert_close(out, x * 2 + 1)
        self.assertTrue(overlapping)
        self.assertTrue(all("fence.proxy.async.global" in line for line in overlapping))

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_completion_relation_covers_conditional_indirect_payload(self) -> None:
        x = torch.arange(
            2 * 4 * 32,
            device=DEVICE,
            dtype=torch.float32,
        ).reshape(2, 4, 32)
        active_children = torch.tensor([4, 2], device=DEVICE, dtype=torch.int32)
        code, out = code_and_output(
            conditional_payload_completion_chain,
            (x, active_children),
            pid_type="persistent_blocked",
            cross_loop_pipeline="dynamic",
            num_sm_multiplier=1,
            num_warps=1,
        )

        expected = torch.stack(
            (torch.sum(x[0, :4], dim=0) + 4, torch.sum(x[1, :2], dim=0) + 2)
        )
        torch.testing.assert_close(out, expected)
        self.assertIn("tile_dependency_nested_loop_wait", code)
        self.assertNotIn("tile_dependency_readiness_wait", code)
        self.assertNotIn("tile_dependency_root_barrier", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_nested_completion_does_not_cover_later_parent_payload(self) -> None:
        x = torch.arange(2 * 32, device=DEVICE, dtype=torch.float32).reshape(2, 32)
        code, out = code_and_output(
            nested_early_completion_chain,
            (x,),
            pid_type="persistent_blocked",
            cross_loop_pipeline="dynamic",
            num_sm_multiplier=1,
            num_warps=1,
        )

        torch.testing.assert_close(out, x + 1)
        self.assertIn("tile_dependency_nested_loop_wait", code)
        # The later parent payload needs its own root-task readiness event; it
        # cannot be covered by the earlier nested completion publication.
        self.assertIn("tile_dependency_readiness_wait", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_dynamic_dispatch_uses_the_selected_local_order(self) -> None:
        x = torch.arange(4 * 64, device=DEVICE, dtype=torch.float32).reshape(4, 64)
        original_build = cross_loop_codegen.build_static_pipeline_plan

        def build_with_transposed_producer_order(**kwargs: Any):
            plan = original_build(**kwargs)
            orders = list(plan.execution_orders)
            domain = orders[0].tasks_by_ordinal.target_domain
            replacement = DenseTaskOrder.from_pid(
                domain, tuple(reversed(domain.axis_order))
            )
            assert replacement is not None
            orders[0] = replacement
            return dataclasses.replace(plan, execution_orders=tuple(orders))

        with mock.patch.object(
            cross_loop_codegen,
            "build_static_pipeline_plan",
            side_effect=build_with_transposed_producer_order,
        ):
            code, out = code_and_output(
                cartesian_affine_chain,
                (x,),
                block_sizes=[1, 16, 1, 32],
                pid_type="persistent_blocked",
                cross_loop_pipeline="dynamic",
                num_sm_multiplier=1,
                num_warps=1,
            )

        torch.testing.assert_close(out, (x + 1) * 2)
        self.assertIn("tile_dependency_dispatch_ticket", code)
        self.assertIn("tile_dependency_scheduled_pid_task", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_dynamic_kernel_scope_prefix_outlines_safe_suffix(self) -> None:
        x = torch.arange(4 * 64, device=DEVICE, dtype=torch.float32).reshape(4, 64)
        call_index = 0

        def first_root_requires_kernel_scope(*_args: object) -> bool:
            nonlocal call_index
            result = call_index % 2 == 0
            call_index += 1
            return result

        with (
            mock.patch.object(
                cross_loop_scheduler,
                "choose_final_arrival_continuations",
                return_value=(),
            ),
            mock.patch.object(
                cross_loop_codegen,
                "_triton_root_requires_kernel_scope",
                side_effect=first_root_requires_kernel_scope,
            ),
        ):
            code, out = code_and_output(
                cartesian_affine_chain,
                (x,),
                block_sizes=[1, 16, 1, 32],
                pid_type="persistent_blocked",
                cross_loop_pipeline="dynamic",
                num_sm_multiplier=1,
                num_warps=1,
            )

        torch.testing.assert_close(out, (x + 1) * 2)
        marker = "@triton.jit(noinline=True)\ndef tile_dependency_packet_dispatch"
        self.assertIn(marker, code)
        helper = code[
            code.index(marker) : code.index(
                "\n@triton.jit", code.index(marker) + len(marker)
            )
        ]
        self.assertIn("tile_dependency_root_1_scheduled_task", helper)
        self.assertNotIn("tile_dependency_root_0_scheduled_task", helper)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_dynamic_waiting_root_runs_a_dry_pass(self) -> None:
        width = 32 * torch.cuda.get_device_properties(DEVICE).multi_processor_count
        x = torch.arange(width, device=DEVICE, dtype=torch.float32).reshape(1, width)
        code, out = code_and_output(
            singleton_gate_chain,
            (x,),
            block_sizes=[1, 16, 1, 16],
            pid_type="persistent_blocked",
            cross_loop_pipeline="dynamic",
            num_sm_multiplier=1,
            num_warps=1,
        )

        torch.testing.assert_close(out, (x + 1) * (x + 1).sum(-1, keepdim=True))
        # The waiting gate first runs once with memory masked and zero-filled.
        self.assertIn(
            "for tile_dependency_dry_pass in "
            "tl.range(tile_dependency_dispatch_ticket_1 // 1073741824, 2, 1, "
            "num_stages=1):",
            code,
        )
        self.assertIn("other=0.0", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_exact_nested_keys_wait_inside_each_loop_iteration(self) -> None:
        x = torch.arange(4096, device=DEVICE, dtype=torch.float32).reshape(1, 4096)

        with mock.patch.object(
            cross_loop_scheduler,
            "_compact_nested_loop_counters_for_schedule",
            side_effect=lambda _graph, _schedule, exact, *_args, **_kwargs: exact,
        ):
            code, out = code_and_output(
                nested_load_store_chain,
                (x,),
                block_sizes=[1, 16],
                pid_type="persistent_blocked",
                cross_loop_pipeline="static",
                num_sm_multiplier=1,
                num_warps=1,
            )

        torch.testing.assert_close(out, (x + 1) * 2 + 3)
        tree = ast.parse(code)
        parents = {
            child: parent
            for parent in ast.walk(tree)
            for child in ast.iter_child_nodes(parent)
        }
        wait = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name)
                and target.id.startswith("tile_dependency_nested_loop_wait")
                for target in node.targets
            )
        )
        parent = parents.get(wait)
        while parent is not None and not isinstance(parent, ast.For):
            parent = parents.get(parent)
        self.assertIsInstance(parent, ast.For)
        assert isinstance(parent, ast.For) and isinstance(parent.target, ast.Name)
        self.assertIn(
            parent.target.id,
            {node.id for node in ast.walk(wait.value) if isinstance(node, ast.Name)},
        )

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_partial_constant_nested_key_uses_membership_guard(self) -> None:
        x = torch.arange(4096, device=DEVICE, dtype=torch.float32).reshape(1, 4096)
        original_build = cross_loop_codegen.build_static_pipeline_plan

        def build_with_partial_constant_nested_key(**kwargs: Any):
            plan = original_build(**kwargs)
            replacement = None
            replaced_counters = []
            for counter in plan.readiness_counters:
                consumers = []
                for consumer in counter.consumers:
                    relation = consumer.keys_by_consumer
                    nested_axes = cross_loop_scheduler.nested_logical_axes(
                        plan.root_domains[consumer.consumer_root],
                        relation.source_domain,
                    )
                    if replacement is not None or len(nested_axes) != 1:
                        consumers.append(consumer)
                        continue
                    (nested_axis,) = nested_axes
                    source_bounds = tuple(
                        (
                            axis,
                            1 if axis == nested_axis else 0,
                            relation.source_domain.axis_count_expressions[axis],
                            1,
                        )
                        for axis in relation.source_domain.axis_order
                    )
                    replacement = CoordinateRelation(
                        relation.source_domain,
                        relation.target_domain,
                        (
                            _CoordinateRelationPiece(
                                source_bounds,
                                tuple(
                                    (axis, 0, 1, 1)
                                    for axis in relation.target_domain.axis_order
                                ),
                            ),
                        ),
                    )
                    consumers.append(
                        dataclasses.replace(
                            consumer,
                            incidence=Incidence._from_constructed(
                                consumer.incidence.items_by_key,
                                keys_by_item=replacement,
                                count_by_key=consumer.incidence.count_by_key,
                                grouped_items=consumer.incidence.grouped_items,
                            ),
                        )
                    )
                replaced_counters.append(
                    dataclasses.replace(counter, consumers=tuple(consumers))
                )
            self.assertIsNotNone(replacement)
            return dataclasses.replace(
                plan,
                readiness_counters=tuple(replaced_counters),
            )

        with mock.patch.object(
            cross_loop_codegen,
            "build_static_pipeline_plan",
            side_effect=build_with_partial_constant_nested_key,
        ):
            bound = nested_load_store_chain.bind((x,))
            code = bound.to_triton_code(
                helion.Config(
                    block_sizes=[1, 16],
                    pid_type="persistent_blocked",
                    cross_loop_pipeline="static",
                    num_sm_multiplier=1,
                    num_warps=1,
                )
            )

        tree = ast.parse(code)
        parents = {
            child: parent
            for parent in ast.walk(tree)
            for child in ast.iter_child_nodes(parent)
        }
        waits = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name)
                and target.id.startswith("tile_dependency_nested_loop_wait")
                for target in node.targets
            )
        ]
        self.assertTrue(waits)

        def has_if_ancestor(node: ast.AST) -> bool:
            while node in parents:
                node = parents[node]
                if isinstance(node, ast.If):
                    return True
            return False

        self.assertTrue(all(has_if_ancestor(wait) for wait in waits))

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_consumers_reading_different_axes_whole_each_keep_a_counter(
        self,
    ) -> None:
        # Two later roots read root 0's tasks through one producer-keyed event:
        # one every token of a split, the other every split of a token.  No key
        # serves both, so each gets its own coarse counter (in either source
        # order) instead of both falling back to root barriers.
        x = torch.randn(8, 16, 512, device=DEVICE)
        v = x * 2.0
        act = torch.cat([v + 1.0, v - 1.0])
        for kernel in (
            split_keyed_and_fan_in_consumers,
            fan_in_and_split_keyed_consumers,
        ):
            with self.subTest(kernel=kernel.name):
                code, (rows, out) = code_and_output(
                    kernel,
                    (x, 1),
                    pid_type="persistent_blocked",
                    cross_loop_pipeline="static",
                    num_warps=4,
                    num_stages=1,
                )
                torch.testing.assert_close(
                    rows, act[:, 8:].reshape(16, 8, 4, 128).sum(-1).permute(1, 2, 0)
                )
                torch.testing.assert_close(
                    out, v * v.sum((1, 2))[:, None, None], rtol=1e-4, atol=1e-3
                )
                self.assertIn("tile_dependency_readiness_wait_1", code)
                self.assertNotIn("tile_dependency_root_barrier_wait", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_fixed_view_index_keeps_consumer_keys(self) -> None:
        # The fixed index on a view dimension constrains no producer task: the
        # consumer still waits on its own group's tasks, not on a root barrier.
        x = torch.randn(4, 19, 64, device=DEVICE)
        code, out = code_and_output(
            fixed_index_view_chain,
            (x,),
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_warps=4,
            num_stages=1,
        )
        torch.testing.assert_close(out, (x + 1).sum(1))
        # One counter a group, which its 19 split tasks arrive on.
        self.assertIn("tl.cast(19, tl.uint32)", code)
        self.assertNotIn("root_barrier", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_fixed_view_index_disjoint_store(self) -> None:
        # The first half's store is apart from the consumer's fixed index (the
        # region check records no dependency for it); the second half's still
        # keys the consumer.
        x = torch.randn(4, 19, 64, device=DEVICE)
        code, out = code_and_output(
            fixed_index_view_halves,
            (x,),
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_warps=4,
            num_stages=1,
        )
        torch.testing.assert_close(out, (x + 2).sum(1))
        self.assertIn("tl.cast(19, tl.uint32)", code)
        self.assertNotIn("root_barrier", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_root_arrival_rides_last_task_arrivals(self) -> None:
        # Root 0 publishes a one-key counter (to root 1) and, forced here, a
        # root barrier (to root 2): a worker holds the key's arrivals to its
        # last task (the key's last position is the root's), and its barrier
        # arrival joins that one release instead of a second after the loop.
        x = torch.arange(4096, device=DEVICE, dtype=torch.float32).reshape(1, 4096)
        original_build = cross_loop_codegen.build_static_pipeline_plan

        def build_with_extra_root_barrier(**kwargs: Any):
            plan = original_build(**kwargs)
            return dataclasses.replace(
                plan,
                root_barrier_edges=plan.root_barrier_edges | frozenset(((0, 2),)),
            )

        with mock.patch.object(
            cross_loop_codegen,
            "build_static_pipeline_plan",
            side_effect=build_with_extra_root_barrier,
        ):
            config = {
                "block_sizes": [1, 16],
                "pid_type": "persistent_blocked",
                "cross_loop_pipeline": "static",
                "num_sm_multiplier": 1,
                "num_warps": 1,
            }
            code, out = code_and_output(nested_load_store_chain, (x,), **config)
            # An extra or missing arrival leaves the counter off for later launches.
            for _ in range(20):
                out = output_only(nested_load_store_chain, (x,), **config)
                torch.testing.assert_close(out, (x + 1) * 2 + 3)

        self.assertIn("tile_dependency_root_barrier_wait", code)

        def release_atomics(function: ast.FunctionDef) -> list[ast.Call]:
            return [
                node
                for node in ast.walk(function)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr.startswith("atomic_")
            ]

        self.assertEqual(
            release_atomics(
                _generated_function(code, "tile_dependency_root_0_scheduled_task")
            ),
            [],
        )
        launch = _generated_function(code, "_helion_nested_load_store_chain")
        # Every held key at once, or some: each with the barrier's lane.
        held = release_atomics(launch)
        self.assertEqual(len(held), 2)
        self.assertTrue(
            all("tl.where" in ast.unparse(atomic.args[0]) for atomic in held)
        )
        # Only a worker's last task holds the barrier arrival (256 tasks, one
        # per 16 columns).
        workers = torch.cuda.get_device_properties(DEVICE).multi_processor_count
        self.assertIn(f"virtual_pid + {workers} >= 256", ast.unparse(launch))
        self.assertIn("tile_dependency_held_lane == 1, 1, 0", ast.unparse(launch))

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_kernel_scope_root_arrival_rides_last_task_arrivals(self) -> None:
        # As above with root 0 at kernel scope (as a Blackwell dot root): a
        # root whose barrier arrival rides its tasks' atomics takes no write
        # guard, so its arrival still joins the one held release.
        x = torch.arange(4096, device=DEVICE, dtype=torch.float32).reshape(1, 4096)
        original_build = cross_loop_codegen.build_static_pipeline_plan

        def build_with_extra_root_barrier(**kwargs: Any):
            plan = original_build(**kwargs)
            return dataclasses.replace(
                plan,
                root_barrier_edges=plan.root_barrier_edges | frozenset(((0, 2),)),
            )

        def stores_first(body: list[ast.stmt], *_args: object) -> bool:
            return any("tl.store(first" in ast.unparse(node) for node in body)

        with (
            mock.patch.object(
                cross_loop_codegen,
                "build_static_pipeline_plan",
                side_effect=build_with_extra_root_barrier,
            ),
            mock.patch.object(
                cross_loop_codegen,
                "_triton_root_requires_kernel_scope",
                side_effect=stores_first,
            ),
        ):
            config = {
                "block_sizes": [1, 16],
                "pid_type": "persistent_blocked",
                "cross_loop_pipeline": "static",
                "num_sm_multiplier": 1,
                "num_warps": 1,
            }
            code, out = code_and_output(nested_load_store_chain, (x,), **config)
            for _ in range(20):
                out = output_only(nested_load_store_chain, (x,), **config)
                torch.testing.assert_close(out, (x + 1) * 2 + 3)

        self.assertIn("tile_dependency_root_barrier_wait", code)
        self.assertNotIn("def tile_dependency_root_0", code)
        launch = _generated_function(code, "_helion_nested_load_store_chain")
        atomics = [
            ast.unparse(node)
            for node in ast.walk(launch)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr.startswith("atomic_")
        ]
        # Every held key at once, or some, each with the barrier's lane: no
        # atomic of the barrier's own, and none relaxed.
        self.assertEqual(len(atomics), 2)
        self.assertTrue(all("tile_dependency_held" in atomic for atomic in atomics))
        self.assertTrue(all("sem='release'" in atomic for atomic in atomics))
        self.assertIn("tile_dependency_held_lane == 1, 1, 0", ast.unparse(launch))

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_single_trip_root_barrier_publisher_can_inline(self) -> None:
        x = torch.arange(4096, device=DEVICE, dtype=torch.float32).reshape(1, 4096)
        original_build = cross_loop_codegen.build_static_pipeline_plan

        def build_with_middle_root_barrier(**kwargs: Any):
            plan = original_build(**kwargs)
            return dataclasses.replace(
                plan,
                readiness_counters=tuple(
                    counter
                    for counter in plan.readiness_counters
                    if all(
                        producer.producer_root != 1 for producer in counter.producers
                    )
                ),
                root_barrier_edges=plan.root_barrier_edges | frozenset(((1, 2),)),
            )

        with mock.patch.object(
            cross_loop_codegen,
            "build_static_pipeline_plan",
            side_effect=build_with_middle_root_barrier,
        ):
            code, out = code_and_output(
                nested_load_store_chain,
                (x,),
                block_sizes=[1, 16],
                pid_type="persistent_blocked",
                cross_loop_pipeline="static",
                num_sm_multiplier=1,
                num_warps=1,
            )

        torch.testing.assert_close(out, (x + 1) * 2 + 3)
        self.assertIn("tile_dependency_root_barrier_wait", code)
        wrapper = _generated_function(code, "tile_dependency_root_1_scheduled_task")
        self.assertTrue(
            all(
                not isinstance(decorator, ast.Call)
                for decorator in wrapper.decorator_list
            )
        )
        self.assertFalse(
            any(
                isinstance(node, ast.Name)
                and node.id.startswith("tile_dependency_root_barrier")
                for node in ast.walk(wrapper)
            )
        )
        kernel = _generated_function(code, "_helion_nested_load_store_chain")
        dispatch = next(
            node
            for node in ast.walk(kernel)
            if isinstance(node, ast.Call)
            and _call_name(node) == "tile_dependency_root_1_scheduled_task"
        )
        publication = next(
            node
            for node in ast.walk(kernel)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr.startswith("atomic_")
            and any(
                keyword.arg == "sem"
                and isinstance(keyword.value, ast.Constant)
                and keyword.value.value == "release"
                for keyword in node.keywords
            )
        )
        # Root 2 waits on root 1's barrier inside each of its tasks (its waits
        # are scoped to the first access of what they order).
        consumer = _generated_function(code, "tile_dependency_root_2")
        self.assertTrue(
            any(
                isinstance(node, ast.Name)
                and node.id.startswith("tile_dependency_root_barrier_wait")
                for node in ast.walk(consumer)
            )
        )
        consumer_dispatch = next(
            node
            for node in ast.walk(kernel)
            if isinstance(node, ast.Call)
            and _call_name(node) == "tile_dependency_root_2"
        )
        self.assertLess(dispatch.lineno, publication.lineno)
        self.assertLess(publication.lineno, consumer_dispatch.lineno)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_broadcast_index_subscripts_keep_a_counter(self) -> None:
        """A broadcast ``tile.index`` indexes as ``tile.index`` does (unsqueeze
        keeps its values), so the consumer's column tile keys a readiness counter
        instead of a barrier on every producer task."""
        x = torch.arange(8 * 64, device=DEVICE, dtype=torch.float32).reshape(8, 64)
        for pipeline in ("static", "dynamic"):
            with self.subTest(pipeline=pipeline):
                with self.assertLogs("helion.megakernel", "INFO") as logs:
                    code, out = code_and_output(
                        broadcast_index_consumer,
                        (x,),
                        pid_type="persistent_blocked",
                        cross_loop_pipeline=pipeline,
                        num_sm_multiplier=1,
                        num_warps=1,
                    )
                torch.testing.assert_close(out, (x + 1) * 2)
                report = "\n".join(logs.output)
                self.assertIn("root 0 -> root 1 (tmp): counter of 4 keys", report)
                self.assertNotIn("tile_dependency_root_barrier_wait", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_two_axis_nested_loop_falls_back_to_root_barrier(self) -> None:
        x = torch.arange(32 * 32, device=DEVICE, dtype=torch.float32).reshape(32, 32)
        for pipeline in ("static", "dynamic"):
            with self.subTest(pipeline=pipeline):
                with self.assertLogs("helion.megakernel", "INFO") as logs:
                    for launch in range(2):
                        code, out = code_and_output(
                            nested_two_axis_consumer,
                            (x + launch,),
                            block_sizes=[8, 8],
                            pid_type="persistent_blocked",
                            cross_loop_pipeline=pipeline,
                            num_sm_multiplier=1,
                            num_warps=1,
                        )
                        torch.testing.assert_close(out, ((x + launch) + 1) * 2)
                report = "\n".join(logs.output)
                # The barrier, the store and load it orders, and why.
                self.assertIn("waits for every task of root 0", report)
                self.assertIn("tmp stored at line", report)
                self.assertIn("tmp loaded at line", report)
                self.assertIn("the nested loop's wait has no supported counter", report)
                self.assertIn("root 0 -> root 1 (tmp): root barrier", report)
                # A `# root:` comment above a root's loop labels it.
                self.assertIn("root 0 · producer [lines:", report)
                self.assertIn("root 1 [lines:", report)
                # The schedule names the programs the launch runs (dynamic: a
                # program per task).
                launch = next(
                    node
                    for node in ast.walk(ast.parse(code))
                    if isinstance(node, ast.Call) and _call_name(node) == "_launcher"
                )
                grid = launch.args[1]
                assert isinstance(grid, ast.Tuple)
                if pipeline == "dynamic":
                    self.assertIn(
                        f"roots on {ast.unparse(grid.elts[0])} programs, dynamic "
                        "dispatch (a program per task)",
                        report,
                    )
                self.assertNotIn("tile_dependency_nested_loop_wait", code)
                self.assertIn("tile_dependency_root_barrier_wait", code)
                self.assertEqual(
                    "tile_dependency_raw_dispatch_ticket" in code,
                    pipeline == "dynamic",
                )

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_cartesian_unequal_tiles_choose_proven_synchronization(self) -> None:
        for batch, width, producer_width, consumer_width in (
            (2, 64, 16, 32),
            (4, 64, 16, 32),
            (2, 64, 32, 16),
        ):
            with self.subTest(
                batch=batch,
                width=width,
                producer_width=producer_width,
                consumer_width=consumer_width,
            ):
                x = torch.arange(
                    batch * width,
                    device=DEVICE,
                    dtype=torch.float32,
                ).reshape(batch, width)
                for launch in range(2):
                    code, out = code_and_output(
                        cartesian_affine_chain,
                        (x + launch,),
                        block_sizes=[1, producer_width, 1, consumer_width],
                        pid_type="persistent_blocked",
                        cross_loop_pipeline="static",
                        num_sm_multiplier=1,
                        num_warps=1,
                    )
                    torch.testing.assert_close(out, ((x + launch) + 1) * 2)
                self.assertNotIn("tile_dependency_task_wait", code)
                # A consumer tile inside a producer tile waits for that one task
                # (key c // 2 when the producer's are twice as wide).
                self.assertNotIn("tile_dependency_root_barrier", code)
                self.assertUsesExactReadiness(code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_continuation_accepts_non_power_of_two_fanin(self) -> None:
        x = torch.arange(2 * 96, device=DEVICE, dtype=torch.float32).reshape(2, 96)
        for launch in range(2):
            code, out = code_and_output(
                three_way_affine_chain,
                (x + launch,),
                block_sizes=[1, 16, 1, 16],
                pid_type="persistent_blocked",
                cross_loop_pipeline="static",
                num_sm_multiplier=1,
                num_warps=1,
            )
            expected_input = x + launch + 1
            expected = (
                expected_input[:, :32]
                + expected_input[:, 32:64]
                + expected_input[:, 64:]
            )
            torch.testing.assert_close(out, expected)
        self.assertIn("tile_dependency_continuation_previous", code)
        self.assertIn("* tl.cast(3, tl.uint32) - 1", code)
        self.assertNotIn("tile_dependency_root_barrier", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_readiness_counter_supports_chaining(self) -> None:
        x = torch.arange(8 * 4, device=DEVICE, dtype=torch.float32).reshape(8, 4)
        for pipeline in ("static", "dynamic"):
            with self.subTest(pipeline=pipeline):
                for launch in range(2):
                    code, out = code_and_output(
                        readiness_counter_chain,
                        (x + launch,),
                        pid_type="persistent_blocked",
                        cross_loop_pipeline=pipeline,
                        num_sm_multiplier=1,
                        num_warps=1,
                    )
                    torch.testing.assert_close(
                        out, torch.sum(x + launch + 1).reshape(1)
                    )
                continuation_lines = [
                    line
                    for line in code.splitlines()
                    if "tile_dependency_continuation_previous" in line
                    and "tl.atomic_add" in line
                ]
                self.assertGreaterEqual(len(continuation_lines), 1)
                self.assertLessEqual(len(continuation_lines), 2)
                for line in continuation_lines:
                    self.assertIn(f"* {_CROSS_LOOP_COUNTER_ALIGNMENT_WORDS}", line)
                if len(continuation_lines) == 2:
                    self.assertIn(
                        f"+ {16 * _CROSS_LOOP_COUNTER_ALIGNMENT_WORDS} +",
                        continuation_lines[1],
                    )
                else:
                    self.assertIn("tile_dependency_readiness_wait", code)
                self.assertNotIn("tile_dependency_task_wait", code)
                self.assertIn("tile_dependency_root_barrier_wait", code)
                self.assertIn("ld.acquire.gpu.global.u32", code)
                self.assertNotIn("ld.acquire.gpu.global.u64", code)
                self.assertNotIn("tl.atomic_max", code)
                self.assertEqual(
                    "tile_dependency_raw_dispatch_ticket" in code,
                    pipeline == "dynamic",
                )

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_megakernel_timeline_records_every_task(self) -> None:
        x = torch.arange(8 * 4, device=DEVICE, dtype=torch.float32).reshape(8, 4)
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.dict(timeline._buffers, clear=True),
        ):
            for pipeline in ("static", "dynamic"):
                kernel = helion.kernel(
                    readiness_counter_chain.fn,
                    static_shapes=True,
                    autotune_effort="none",
                    megakernel_timeline=os.path.join(directory, pipeline),
                )
                for launch in range(3):
                    code, out = code_and_output(
                        kernel,
                        (x + launch,),
                        pid_type="persistent_blocked",
                        cross_loop_pipeline=pipeline,
                        num_sm_multiplier=1,
                        num_warps=1,
                    )
                    torch.testing.assert_close(
                        out, torch.sum(x + launch + 1).reshape(1)
                    )
                # Root 3 waits for the chain: a ready stamp (a task word's
                # third) follows its spin.
                self.assertRegex(code, r"\* 4 \+ 2\), tl\.inline_asm_elementwise\(")
            # A config that compiles no megakernel records nothing, and says so.
            with self.assertLogs("helion.runtime.timeline", "INFO"):
                code, _ = code_and_output(
                    kernel,
                    (x,),
                    pid_type="persistent_blocked",
                    cross_loop_pipeline="barrier",
                )
            self.assertNotIn("tile_dependency_timeline", code)
            # A kernel without cross-loop dependencies has nothing to record.
            ordinary = helion.kernel(
                single_root_add.fn,
                static_shapes=True,
                autotune_effort="none",
                megakernel_timeline=os.path.join(directory, "ordinary"),
            )
            with self.assertNoLogs("helion.runtime.timeline", "INFO"):
                code, out = code_and_output(ordinary, (x,))
            torch.testing.assert_close(out, x + 1)
            written = check_written(self, launches=3)
            self.assertEqual(
                [os.path.basename(path) for path, _ in written],
                [
                    f"{pipeline}.readiness_counter_chain.0."
                    f"cuda{x.device.index or 0}.pid{os.getpid()}.txt"
                    for pipeline in ("dynamic", "static")
                ],
            )
            for _path, recorded in written:
                tasks = sum(count for count, _name in recorded.roots.values())
                self.assertEqual(tasks, 32 + 16 + 4 + 1)
                for launch in recorded.launches:
                    # Root 3 waits for root 2: it is ready no earlier than root
                    # 2's tasks start (an unstamped ready would read as its start).
                    self.assertGreaterEqual(
                        min(t.ready for t in launch.tasks if t.root == 3),
                        max(t.start for t in launch.tasks if t.root == 2),
                    )
                    # Roots 1 and 2 run as continuations, each inside the task
                    # whose arrival completed it.
                    for child, parent in ((1, 0), (2, 1)):
                        for task in (t for t in launch.tasks if t.root == child):
                            self.assertTrue(
                                any(
                                    p.worker == task.worker
                                    and p.start <= task.start <= task.end <= p.end
                                    for p in launch.tasks
                                    if p.root == parent
                                )
                            )

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_partial_tiles_keep_exact_task_readiness(self) -> None:
        x = torch.arange(140, device=DEVICE, dtype=torch.float32).reshape(2, 70)
        code, out = code_and_output(
            cartesian_affine_chain,
            (x,),
            block_sizes=[1, 16, 1, 32],
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=1,
        )

        torch.testing.assert_close(out, (x + 1) * 2)
        # The 32-wide consumer's last tile reads past the 5 producer tiles of
        # its row; clipped, it waits for the row's producers.
        self.assertIn("tile_dependency_readiness_wait", code)
        self.assertNotIn("tile_dependency_root_barrier", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_static_root_loops_use_range_config(self) -> None:
        x = torch.arange(140, device=DEVICE, dtype=torch.float32).reshape(2, 70)
        code, out = code_and_output(
            cartesian_affine_chain,
            (x,),
            block_sizes=[1, 16, 1, 32],
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=1,
            range_unroll_factors=[2, 3],
        )

        torch.testing.assert_close(out, (x + 1) * 2)
        roots = [line for line in code.splitlines() if "for virtual_pid in" in line]
        self.assertEqual(len(roots), 2)
        self.assertIn("loop_unroll_factor=2", roots[0])
        self.assertIn("loop_unroll_factor=3", roots[1])

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    @skipIfCudaCapabilityLessThan((10, 0), reason="warp specialization needs sm100")
    def test_static_root_loops_warp_specialize_each_root(self) -> None:
        x = torch.arange(140, device=DEVICE, dtype=torch.float32).reshape(2, 70)
        code, out = code_and_output(
            cartesian_affine_chain,
            (x,),
            block_sizes=[1, 16, 1, 32],
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=4,
            range_warp_specializes=[True, True],
        )

        torch.testing.assert_close(out, (x + 1) * 2)
        roots = [line for line in code.splitlines() if "for virtual_pid in" in line]
        self.assertEqual(len(roots), 2)
        self.assertTrue(all("warp_specialize=True" in root for root in roots))

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_static_roots_start_after_earlier_roots(self) -> None:
        static = {
            "pid_type": "persistent_blocked",
            "cross_loop_pipeline": "static",
            "num_sm_multiplier": 1,
        }
        x = torch.arange(140, device=DEVICE, dtype=torch.float32).reshape(2, 70)
        for launch in range(2):
            code, out = code_and_output(
                cartesian_affine_chain,
                (x + launch,),
                block_sizes=[1, 16, 1, 32],
                num_warps=1,
                **static,
            )
            torch.testing.assert_close(out, (x + launch + 1) * 2)
        # The second root's lanes start after the first root's 2 x 5 tasks.
        roots = [line for line in code.splitlines() if "for virtual_pid in" in line]
        self.assertEqual(len(roots), 2)
        self.assertNotIn("%", roots[0])
        workers = helion.runtime.get_num_sm(DEVICE)
        first_idle = 10 % workers
        if first_idle and first_idle + 6 <= workers:
            # The second root's 2 x 3 tasks fit on the workers the first root
            # leaves idle, so its lanes start there.
            self.assertIn(
                f"(tl.program_id(0) + {workers - first_idle}) % {workers}", roots[1]
            )
        else:
            # Its lanes start a wave: the first root fills whole waves, or the
            # second would wrap onto busy workers.
            self.assertNotIn("%", roots[1])
        # Guarded roots move later roots by their runtime live counts.
        x = torch.randn((32, 256), device=DEVICE, dtype=torch.float32)
        for live in (0, 1, 5, 16):
            flags = (torch.arange(16, device=DEVICE) < live).to(torch.int32)
            _, (tmp, out, side) = code_and_output(
                guarded_prefix_chain, (x, flags), num_warps=4, **static
            )
            expected = torch.zeros_like(x)
            expected[:live] = x[:live] + 1
            torch.testing.assert_close(tmp, expected)
            torch.testing.assert_close(out, expected * 2 + expected[0][None, :])
            side_rows = (live + 1) // 2 * 2
            torch.testing.assert_close(side[:side_rows], x[:side_rows] * 3)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_partial_prefix_uses_exact_readiness(self) -> None:
        x = torch.arange(96, device=DEVICE, dtype=torch.float32)
        for launch in range(2):
            code, (tmp, out) = code_and_output(
                partial_prefix_continuation,
                (x + launch,),
                block_sizes=[16, 32],
                pid_type="persistent_blocked",
                cross_loop_pipeline="static",
                num_sm_multiplier=1,
                num_warps=1,
            )
            torch.testing.assert_close(tmp, x + launch + 1)
            torch.testing.assert_close(out, (x[:64] + launch + 1) * 2)
        self.assertUsesExactReadiness(code)
        self.assertIn("tl.cast(2, tl.uint32)", code)
        self.assertNotIn("tile_dependency_root_barrier", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_mixed_radix_dependency_uses_counter_continuation(self) -> None:
        # Keep the producer within one resident wave so final-arrival
        # continuation dominance is exact.
        x = torch.randn((2, 512), device=DEVICE, dtype=torch.float32)
        for launch in range(2):
            code, out = code_and_output(
                mixed_radix_continuation,
                (x + launch,),
                pid_type="persistent_blocked",
                cross_loop_pipeline="static",
                num_sm_multiplier=1,
                num_warps=1,
            )
            gate_up = x + launch + 1
            gate, up = gate_up.chunk(2, dim=1)
            torch.testing.assert_close(out, gate * torch.sigmoid(gate) * up)
        self.assertIn("tile_dependency_continuation_previous", code)
        self.assertIn("tl.cast(32, tl.uint32) - 1", code)
        self.assertNotIn("tile_dependency_root_barrier", code)
        self.assertLessEqual(code.count("tl.where"), 2)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_runtime_bound_inner_loop_store_is_ordered(self) -> None:
        x = torch.randn((8, 16), device=DEVICE, dtype=torch.float32)
        starts = torch.tensor([0, 1, 5, 0, 3, 8, 2, 4], device=DEVICE)
        ends = torch.tensor([0, 2, 9, 16, 3, 15, 16, 11], device=DEVICE)
        code, out = code_and_output(
            runtime_bound_store_chain,
            (x, starts, ends),
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=1,
        )
        columns = torch.arange(16, device=DEVICE)
        mask = (columns[None, :] >= starts[:, None]) & (
            columns[None, :] < ends[:, None]
        )
        torch.testing.assert_close(out, torch.sum(x * mask, dim=1) * 2)
        # The store's site has no geometry, so the edge falls back to a barrier.
        self.assertIn("tile_dependency_root_barrier", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_runtime_bound_inner_loop_keeps_exact_readiness(self) -> None:
        x = torch.randn((8, 16), device=DEVICE, dtype=torch.float32)
        starts = torch.tensor([0, 1, 5, 0, 3, 8, 2, 4], device=DEVICE)
        ends = torch.tensor([0, 2, 9, 16, 3, 15, 16, 11], device=DEVICE)
        code, out = code_and_output(
            runtime_bound_loop_chain,
            (x, starts, ends),
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=1,
        )
        columns = torch.arange(16, device=DEVICE)
        mask = (columns[None, :] >= starts[:, None]) & (
            columns[None, :] < ends[:, None]
        )
        torch.testing.assert_close(out, torch.sum(x * mask, dim=1) * 2)
        self.assertNotIn("tile_dependency_root_barrier", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_invariant_guard_bounds_the_static_task_loop(self) -> None:
        x = torch.randn((32, 256), device=DEVICE, dtype=torch.float32)
        for live in (0, 1, 5, 16):
            flags = (torch.arange(16, device=DEVICE) < live).to(torch.int32)
            code, (tmp, out, side) = code_and_output(
                guarded_prefix_chain,
                (x, flags),
                pid_type="persistent_blocked",
                cross_loop_pipeline="static",
                num_sm_multiplier=1,
                num_warps=4,
            )
            expected = torch.zeros_like(x)
            expected[:live] = x[:live] + 1
            torch.testing.assert_close(tmp, expected)
            torch.testing.assert_close(out, expected * 2 + expected[0][None, :])
            side_rows = (live + 1) // 2 * 2
            expected_side = torch.zeros_like(x)
            expected_side[:side_rows] = x[:side_rows] * 3
            torch.testing.assert_close(side, expected_side)
        kernel = _generated_function(code, "_helion_guarded_prefix_chain")
        # The invariant bound is hoisted and caps the loop; tasks keep no guard.
        # The last root rebases its PID first and tiles the bound by 2.  (With
        # fewer SMs than the first root's tasks, a later root's start rotates by
        # the live count too: only the loops' stops count.)
        prologue = ast.unparse(kernel).split("for virtual_pid")[0]
        bounded = [
            node
            for node in ast.walk(kernel)
            if isinstance(node, ast.For)
            and ast.unparse(node.target) == "virtual_pid"
            and isinstance(node.iter, ast.Call)
            and "tile_dependency_live_tasks" in ast.unparse(node.iter.args[1])
        ]
        self.assertEqual(len(bounded), 2)
        self.assertIn("tl.cdiv(side_live, 2)", ast.unparse(kernel))
        self.assertIn("redux.sync.min.s32", prologue)
        self.assertIn("tl.sum(", prologue)
        root = _generated_function(code, "tile_dependency_root_0")
        self.assertFalse(any(isinstance(node, ast.If) for node in ast.walk(root)))
        self.assertNotIn("flags", ast.unparse(root))

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_computed_bound_waits_before_its_hoisted_load(self) -> None:
        x = torch.randn((16, 256), device=DEVICE, dtype=torch.float32)
        for kernel in (computed_bound_chain, overwritten_bound_chain):
            for live in (0, 5, 16):
                flags = (torch.arange(16, device=DEVICE) < live).to(torch.int32)
                code, (marks, out) = code_and_output(
                    kernel,
                    (x, flags),
                    pid_type="persistent_blocked",
                    cross_loop_pipeline="static",
                    num_sm_multiplier=1,
                    num_warps=4,
                )
                expected = torch.zeros_like(x)
                expected[:live] = x[:live] + 1
                torch.testing.assert_close(out, expected)
            launch = ast.unparse(_generated_function(code, f"_helion_{kernel.name}"))
            bounded = "tile_dependency_live_tasks" in launch
            if kernel is overwritten_bound_chain:
                # A later root writes the bound: each task reads it.
                self.assertFalse(bounded)
                continue
            # The bound caps the loop, read after the wait on its writers.
            self.assertTrue(bounded)
            wait = min(
                launch.find(name)
                for name in (
                    "tile_dependency_root_barrier_wait",
                    "tile_dependency_readiness_wait",
                )
                if name in launch
            )
            self.assertLess(wait, launch.index("redux.sync.min.s32"))

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_guard_skipped_tasks_publish_local_readiness(self) -> None:
        x = torch.randn((16, 256), device=DEVICE, dtype=torch.float32)
        for live in (0, 1, 5, 16):
            flags = (torch.arange(16, device=DEVICE) < live).to(torch.int32)
            code, (tmp, out) = code_and_output(
                guarded_readiness_fanout,
                (x, flags),
                pid_type="persistent_blocked",
                cross_loop_pipeline="static",
                num_sm_multiplier=1,
                num_warps=4,
            )
            expected = torch.zeros_like(x)
            expected[:live] = x[:live] + 1
            splits = torch.arange(4, device=DEVICE, dtype=x.dtype)[:, None, None]
            torch.testing.assert_close(tmp, expected)
            torch.testing.assert_close(out, expected[None] * 2 + splits)
        # Each row's four split tasks wait on its four column tiles, live or not.
        self.assertIn("tile_dependency_readiness_wait", code)
        self.assertNotIn("tile_dependency_root_barrier", code)
        # A row's key moves with the guarded axis: the skipped tasks arrive as
        # one vector per worker, not one loop iteration each, and relaxed (a
        # skipped task writes nothing; no counter here carries other roots).
        self.assertIn("tile_dependency_skipped_tasks", code)
        self.assertNotIn("tile_dependency_skipped_task ", code)
        (skipped,) = [
            line
            for line in code.splitlines()
            if "atomic_add" in line and "tile_dependency_skipped_tasks" in line
        ]
        self.assertIn("sem='relaxed'", skipped)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    @skipIfTileIR("TileIR rejects implicit cross-loop dependencies")
    def test_guard_skipped_arrivals_of_every_tile_alike_are_one_add(self) -> None:
        x = torch.randn((16, 256), device=DEVICE, dtype=torch.float32)
        for live in (0, 1, 5, 16):
            flags = (torch.arange(16, device=DEVICE) < live).to(torch.int32)
            code, (tmp, out) = code_and_output(
                guarded_column_fanin,
                (x, flags),
                pid_type="persistent_blocked",
                cross_loop_pipeline="static",
                num_sm_multiplier=1,
                num_warps=4,
            )
            expected = torch.zeros_like(x)
            expected[:live] = x[:live] + 1
            torch.testing.assert_close(tmp, expected)
            halves = torch.arange(2, device=DEVICE, dtype=x.dtype)[:, None, None]
            torch.testing.assert_close(out, expected[None] * 2 + halves)
        # Every row tile arrives on the column keys alike: one worker adds each
        # key's skipped rows once, relaxed.
        launch = ast.unparse(_generated_function(code, "_helion_guarded_column_fanin"))
        self.assertIn("tile_dependency_skipped_keys", launch)
        (skipped,) = [
            line
            for line in launch.splitlines()
            if "atomic_add" in line and "tile_dependency_skipped_keys" in line
        ]
        self.assertIn("sem='relaxed'", skipped)
        self.assertNotIn(
            "tile_dependency_skipped_task", launch.replace("skipped_keys", "")
        )
        self.assertIn(
            "((64 - tl.minimum(tile_dependency_live_tasks, 64)) // 4)", launch
        )

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    @skipIfTileIR("TileIR rejects implicit cross-loop dependencies")
    def test_worker_holds_arrivals_until_past_each_keys_last_task(self) -> None:
        # 32 column tiles x 64 rows: a column tile's tasks run in every wave and
        # its last in the last row, so a worker holds its arrivals and releases
        # them once at the end of its loop (live rows end it early).
        x = torch.randn((64, 512), device=DEVICE, dtype=torch.float32)
        config = {
            "pid_type": "persistent_blocked",
            "cross_loop_pipeline": "static",
            "num_sm_multiplier": 1,
            "num_warps": 4,
        }
        for live in (0, 5, 64):
            flags = (torch.arange(64, device=DEVICE) < live).to(torch.int32)
            code, (tmp, out) = code_and_output(
                guarded_wide_column_fanin, (x, flags), **config
            )
            expected = torch.zeros_like(x)
            expected[:live] = x[:live] + 1
            halves = torch.arange(2, device=DEVICE, dtype=x.dtype)[:, None, None]
            # A count off by one leaves the counters off for later launches.
            for _ in range(10):
                tmp, out = output_only(guarded_wide_column_fanin, (x, flags), **config)
                torch.testing.assert_close(tmp, expected)
                torch.testing.assert_close(out, expected[None] * 2 + halves)
        launch = ast.unparse(
            _generated_function(code, "_helion_guarded_wide_column_fanin")
        )
        self.assertIn("tile_dependency_held", launch)
        # Column tile c's last task is row 63's: 32 * 63 + c.
        self.assertIn("+ 2016", launch)
        self.assertEqual(
            [
                node
                for node in ast.walk(
                    _generated_function(code, "tile_dependency_root_0_scheduled_task")
                )
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr.startswith("atomic_")
            ],
            [],
        )

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    @skipIfNotTriton("token waits are Triton's")
    def test_token_waits_order_covered_accesses_over_launches(self) -> None:
        # A pipelined task loop's per-task waits as token waits: back to back
        # (each launch's counters carry the epoch), the covered reads see the
        # first root's writes and the overwrite follows its read.
        x = torch.randn(16, 1024, device=DEVICE, dtype=torch.bfloat16)
        w = torch.randn(4096, 1024, device=DEVICE, dtype=torch.bfloat16)
        expected = torch.einsum(
            "bck,nck->cbn",
            (x.float() * 2).view(16, 8, 128),
            w.float().view(4096, 8, 128),
        )
        code, out = code_and_output(chunked_partials, (x, w), **_TOKEN_CONFIG)
        self.assertIn("if tl.program_id(0) >= 0:", code)
        for _ in range(3):
            torch.testing.assert_close(out, expected, rtol=1e-2, atol=5e-2)
            out = output_only(chunked_partials, (x, w), **_TOKEN_CONFIG)
        y = torch.randn(64, 4096, device=DEVICE, dtype=torch.bfloat16)
        for launch in range(3):
            source = torch.randn(64, 4096, device=DEVICE, dtype=torch.bfloat16)
            buffer = source.clone()
            if launch == 0:
                code, out = code_and_output(
                    overwrite_after_read, (buffer, y), **_TOKEN_CONFIG
                )
                self.assertIn("if tl.program_id(0) >= 0:", code)
            else:
                out = output_only(overwrite_after_read, (buffer, y), **_TOKEN_CONFIG)
            torch.testing.assert_close(out, source * 2)
            torch.testing.assert_close(buffer, y + 1)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    @skipIfTileIR("TileIR rejects implicit cross-loop dependencies")
    def test_keys_ending_before_the_next_task_are_not_held(self) -> None:
        # Column tile c's 64 row tasks are consecutive, so each key ends before
        # any worker's next task: nothing is held, and every task releases its
        # own arrival.  (No continuation: the consumer waits on the counter.)
        x = torch.randn((64, 512), device=DEVICE, dtype=torch.float32)
        config = {
            "pid_type": "persistent_blocked",
            "cross_loop_pipeline": "static",
            "num_sm_multiplier": 1,
            "num_warps": 4,
        }
        with mock.patch.object(
            cross_loop_scheduler, "choose_final_arrival_continuations", return_value=()
        ):
            code, _ = code_and_output(contiguous_column_fanin, (x,), **config)
            for _ in range(10):
                out = output_only(contiguous_column_fanin, (x,), **config)
                torch.testing.assert_close(out, (x + 1) * 2)
        self.assertIn("tile_dependency_readiness_wait", code)
        self.assertNotIn("tile_dependency_held", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    @skipIfTileIR("TileIR rejects implicit cross-loop dependencies")
    def test_a_counter_orders_what_its_producer_waited_for(self) -> None:
        # Root 1 waits on root 0's barrier before releasing its counter, so
        # root 2's wait on that counter orders root 0 too: root 2 waits on no
        # counter of root 0's, and root 0 publishes none.
        x = torch.randn(1024, device=DEVICE, dtype=torch.float32)
        original_build = cross_loop_codegen.build_static_pipeline_plan
        plans = []

        def record(**kwargs: Any):
            plans.append(original_build(**kwargs))
            return plans[-1]

        config = {
            "pid_type": "persistent_blocked",
            "cross_loop_pipeline": "static",
            "num_sm_multiplier": 1,
            "num_warps": 4,
        }
        with mock.patch.object(
            cross_loop_codegen, "build_static_pipeline_plan", side_effect=record
        ):
            code_and_output(counter_after_barrier, (x,), **config)
        shifted = x + 1
        for _ in range(10):
            out = output_only(counter_after_barrier, (x,), **config)
            torch.testing.assert_close(
                out, x * shifted.sum() + shifted, rtol=1e-4, atol=1e-3
            )
        for plan in plans:
            self.assertIn((0, 1), plan.root_barrier_edges)
            ((producer,),) = [counter.producers for counter in plan.readiness_counters]
            self.assertEqual(producer.producer_root, 1)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    @skipIfTileIR("TileIR rejects implicit cross-loop dependencies")
    def test_held_arrivals_carry_the_root_barrier_arrival(self) -> None:
        # Root 0 publishes two counters (column tiles, held to the last wave;
        # the first row's, released in the first) and, forced here, a root
        # barrier to root 2: one lane more, released with the worker's last
        # task.
        x = torch.randn((64, 512), device=DEVICE, dtype=torch.float32)
        original_build = cross_loop_codegen.build_static_pipeline_plan

        def build_with_extra_root_barrier(**kwargs: Any):
            plan = original_build(**kwargs)
            return dataclasses.replace(
                plan,
                root_barrier_edges=plan.root_barrier_edges | frozenset(((0, 2),)),
            )

        config = {
            "pid_type": "persistent_blocked",
            "cross_loop_pipeline": "static",
            "num_sm_multiplier": 1,
            "num_warps": 4,
        }
        with mock.patch.object(
            cross_loop_codegen,
            "build_static_pipeline_plan",
            side_effect=build_with_extra_root_barrier,
        ):
            code, _ = code_and_output(wide_column_fanin, (x,), **config)
            halves = torch.arange(2, device=DEVICE, dtype=x.dtype)[:, None, None]
            for _ in range(10):
                out, first = output_only(wide_column_fanin, (x,), **config)
                torch.testing.assert_close(out, (x[None] + 1) * 2 + halves)
                torch.testing.assert_close(first, x[0] + 4)
        self.assertIn("tile_dependency_root_barrier_wait", code)
        launch = ast.unparse(_generated_function(code, "_helion_wide_column_fanin"))
        self.assertIn("tile_dependency_held_lane == 64, 1, 0", launch)
        atomics = [
            ast.unparse(node)
            for node in ast.walk(ast.parse(launch))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "atomic_add"
        ]
        # The barrier's counter is a lane of the held release (twice: every
        # held key at once, or some), not an atomic of its own.
        self.assertEqual(len(atomics), 2)
        self.assertTrue(all("tile_dependency_held" in atomic for atomic in atomics))

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    @skipIfCudaCapabilityLessThan((10, 0), reason="warp specialization needs sm100")
    def test_warp_specialized_consumer_waits_on_a_readiness_token(self) -> None:
        x = torch.randn((16, 256), device=DEVICE, dtype=torch.float32)
        for live in (0, 5, 16):
            flags = (torch.arange(16, device=DEVICE) < live).to(torch.int32)
            code, (tmp, out) = code_and_output(
                guarded_readiness_fanout,
                (x, flags),
                pid_type="persistent_blocked",
                cross_loop_pipeline="static",
                num_sm_multiplier=1,
                num_warps=4,
                range_warp_specializes=[None, True],
            )
            expected = torch.zeros_like(x)
            expected[:live] = x[:live] + 1
            splits = torch.arange(4, device=DEVICE, dtype=x.dtype)[:, None, None]
            torch.testing.assert_close(out, expected[None] * 2 + splits)
        # The wait is one asm spin, not a while loop, and its zero token feeds
        # the covered reads only, so the other loads need not wait for it.
        task = ast.unparse(
            _generated_function(code, "tile_dependency_root_1_scheduled_task")
        )
        root = ast.unparse(_generated_function(code, "tile_dependency_root_1"))
        self.assertIn("READY_WAIT", task)
        self.assertNotIn("while ", task)
        self.assertIn("tmp + tile_dependency_readiness_token * 16", root)
        self.assertNotIn("virtual_pid + tile_dependency_readiness_token", root)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_guarded_consumer_scopes_root_barrier(self) -> None:
        # Fewer guarded tasks than workers: members run the barrier wait in
        # each task, a member with no live task waits before its skipped-task
        # arrivals, and non-members never wait.
        x = torch.randn((4096,), device=DEVICE, dtype=torch.float32)
        w = torch.randn((32, 4096), device=DEVICE, dtype=torch.float32)
        for live in (0, 3, 32):
            with self.subTest(live=live):
                flags = (torch.arange(32, device=DEVICE) < live).to(torch.int32)
                code, (act, out, res) = code_and_output(
                    guarded_barrier_consumer,
                    (x, w, flags),
                    pid_type="persistent_blocked",
                    cross_loop_pipeline="static",
                    num_sm_multiplier=1,
                    num_warps=4,
                )
                expected = (w * (x + 1)[None, :]).sum(1)
                expected[live:] = 0
                torch.testing.assert_close(act, x + 1)
                torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-3)
                torch.testing.assert_close(res, expected * 2, rtol=1e-4, atol=1e-3)
        task = ast.unparse(_generated_function(code, "tile_dependency_root_1"))
        self.assertIn("tile_dependency_root_barrier_wait", task)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_root_barrier_wait_follows_independent_loads(self) -> None:
        x = torch.randn((256,), device=DEVICE, dtype=torch.float32)
        w = torch.randn((64, 256), device=DEVICE, dtype=torch.float32)
        code, (act, out) = code_and_output(
            barrier_after_weight_load,
            (x, w),
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=4,
        )
        torch.testing.assert_close(act, x + 1)
        torch.testing.assert_close(out, (w * (x + 1)[None, :]).sum(1))
        # The consumer's tasks load the weight, then wait on the producer's
        # barrier, then read what it wrote.
        task = "\n".join(
            ast.unparse(fn)
            for fn in ast.parse(code).body
            if isinstance(fn, ast.FunctionDef)
            and fn.name.startswith("tile_dependency_root_1")
        ) or ast.unparse(_generated_function(code, "_helion_barrier_after_weight_load"))
        weight, wait, read = (
            task.index("tl.load(w "),
            task.index("tile_dependency_root_barrier_wait"),
            task.index("tl.load(act "),
        )
        self.assertLess(weight, wait)
        self.assertLess(wait, read)
        # The barrier stays complete for the launch: a worker's first task waits.
        guards = [
            node
            for node in ast.walk(ast.parse(task))
            if isinstance(node, ast.If)
            and "virtual_pid ==" in ast.unparse(node.test)
            and "tile_dependency_root_barrier_wait" in ast.unparse(node)
        ]
        self.assertEqual(len(guards), 1)

    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan((10, 0), reason="kernel-scope dot roots need sm100")
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_counter_ordered_read_precedes_root_barrier_wait(self) -> None:
        # The last root reads act through a readiness counter and mid through
        # mid's root barrier, which act's root reaches through its own barrier.
        # The barrier covers act transitively, but the counter's wait orders
        # act's reads: the barrier wait follows them, up to mid's first read.
        x = torch.randn((256,), device=DEVICE, dtype=torch.float32)
        y = torch.randn((256,), device=DEVICE, dtype=torch.float32)
        w = torch.randn((64, 256), device=DEVICE, dtype=torch.float32)
        count = torch.tensor([64], device=DEVICE, dtype=torch.int32)
        u = torch.randn((256, 16), device=DEVICE, dtype=torch.bfloat16)
        v = torch.randn((16, 16), device=DEVICE, dtype=torch.bfloat16)
        code, (act, side, mid, out) = code_and_output(
            counter_read_before_barrier,
            (x, y, w, count, u, v),
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=4,
        )
        expected_mid = (w * (x + 1)[None, :]).sum(1)
        torch.testing.assert_close(act, x + 1)
        torch.testing.assert_close(side, y * 3)
        torch.testing.assert_close(mid, expected_mid, rtol=1e-4, atol=1e-3)
        expected = (x + 1) * 2 + y * 3 + (u.float() @ v.float()).sum(1)
        torch.testing.assert_close(
            out, expected + expected_mid.sum(), rtol=1e-3, atol=1e-2
        )
        kernel = ast.unparse(
            _generated_function(code, "_helion_counter_read_before_barrier")
        )
        # The last root's reads are the last of act and mid in the kernel.
        read = kernel.rindex("tl.load(act ")
        barrier_read = kernel.rindex("tl.load(mid ")
        readiness = kernel.rindex("tile_dependency_readiness_wait", 0, read)
        barrier = kernel.rindex("tile_dependency_root_barrier_wait", 0, barrier_read)
        self.assertLess(readiness, read)
        self.assertLess(read, barrier)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_pipelined_task_loop_waits_for_the_barrier_first(self) -> None:
        # Triton pipelines a multi-stage task loop, issuing a task's loads
        # before a wait in that task: each worker waits before its loop.
        x = torch.randn((256,), device=DEVICE, dtype=torch.float32)
        w = torch.randn((64, 256), device=DEVICE, dtype=torch.float32)
        code, (act, out) = code_and_output(
            barrier_after_weight_load,
            (x, w),
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=4,
            num_stages=2,
        )
        torch.testing.assert_close(act, x + 1)
        torch.testing.assert_close(out, (w * (x + 1)[None, :]).sum(1))
        kernel = ast.unparse(
            _generated_function(code, "_helion_barrier_after_weight_load")
        )
        self.assertNotRegex(
            code, r"if virtual_pid == [^\n]*:\n\s*tile_dependency_root_barrier_wait"
        )
        consumer = kernel.rindex("for virtual_pid in tl.range(")
        self.assertIn("tile_dependency_root_barrier_wait", kernel[:consumer])
        # The consumer's loop keeps its stages (Triton prefetches across tasks).
        self.assertNotIn("num_stages=1", kernel[consumer:].split("\n", 1)[0])

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_invariant_scan_is_hoisted_with_the_guard(self) -> None:
        x = torch.randn((16, 256), device=DEVICE, dtype=torch.float32)
        for live in (0, 3, 16):
            flags = (torch.randperm(16, device=DEVICE) < live).to(torch.int32)
            code, (picked, out) = code_and_output(
                guarded_scan_gather,
                (x, flags),
                pid_type="persistent_blocked",
                cross_loop_pipeline="static",
                num_sm_multiplier=1,
                num_warps=4,
            )
            expected = torch.zeros_like(x)
            expected[:live] = x[flags.nonzero().flatten()]
            torch.testing.assert_close(picked, expected)
            torch.testing.assert_close(out, expected * 2 + expected[0][None, :])
        kernel = _generated_function(code, "_helion_guarded_scan_gather")
        # The scan feeds the bound, so it is hoisted with it and tasks keep no copy.
        prologue = ast.unparse(kernel).split("for virtual_pid")[0]
        self.assertIn("tl.associative_scan(", prologue)
        root = _generated_function(code, "tile_dependency_root_0")
        self.assertNotIn("tl.associative_scan", ast.unparse(root))

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_one_wave_producer_keeps_configured_order(self) -> None:
        workers = torch.cuda.get_device_properties(DEVICE).multi_processor_count
        if workers % 2:
            self.skipTest("needs an even SM count")
        for splits, reordered in ((workers // 2, False), (workers, True)):
            with self.subTest(splits=splits):
                x = torch.randn((2, splits), device=DEVICE, dtype=torch.float32)
                code, out = code_and_output(
                    split_merge_chain,
                    (x,),
                    pid_type="persistent_blocked",
                    cross_loop_pipeline="static",
                    num_sm_multiplier=1,
                    num_warps=1,
                )
                torch.testing.assert_close(out, torch.sum(x * 2, dim=1))
                self.assertIn("tile_dependency_continuation_previous", code)
                self.assertEqual(
                    "tile_dependency_scheduled_pid_task" in code, reordered
                )

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_conditional_rereads_keep_final_arrival_continuation(self) -> None:
        x = torch.randn((4, 8, 8), device=DEVICE, dtype=torch.float32)
        lse = x + 1
        terms = x * 2 * (lse - lse.amax(dim=-1, keepdim=True))
        for active in (8, 5):
            with self.subTest(active=active):
                code, out = code_and_output(
                    conditional_split_merge_chain,
                    (x, torch.tensor([active], device=DEVICE), 5),
                    pid_type="persistent_blocked",
                    cross_loop_pipeline="static",
                    num_sm_multiplier=1,
                    num_warps=1,
                )
                live = terms if active > 5 else terms[..., :5]
                torch.testing.assert_close(out, live.sum(dim=-1))
                self.assertIn("tile_dependency_continuation_previous", code)
                self.assertNotIn("tile_dependency_root_barrier", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_trailing_root_starts_after_the_live_tasks_before_it(self) -> None:
        workers = torch.cuda.get_device_properties(DEVICE).multi_processor_count
        rows = 2 * workers
        x = torch.randn((rows, 64), device=DEVICE, dtype=torch.float32)
        index = torch.arange(rows, device=DEVICE)
        for live, live2 in ((0, 0), (5, rows), (rows, 3), (workers + 7, workers - 1)):
            with self.subTest(live=live, live2=live2):
                code, (out1, out2, total) = code_and_output(
                    guarded_row_pair,
                    (
                        x,
                        (index < live).to(torch.int32),
                        (index < live2).to(torch.int32),
                    ),
                    pid_type="persistent_blocked",
                    cross_loop_pipeline="static",
                    num_sm_multiplier=1,
                    num_warps=1,
                )
                torch.testing.assert_close(
                    out1, torch.where(index[:, None] < live, x + 1, 0)
                )
                expected2 = torch.where(index[:, None] < live2, x * 2, 0)
                torch.testing.assert_close(out2, expected2)
                # (A tree reduction over up to 2 x SMs rows, in another order.)
                torch.testing.assert_close(
                    total, expected2.sum(0), rtol=1e-5, atol=1e-4
                )
        # The second root's lanes start past the first root's live tasks.
        self.assertIn(
            f"({rows} - tl.minimum(tile_dependency_live_tasks, {rows}))", code
        )

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_trailing_independent_roots_pack_behind_previous_root(self) -> None:
        workers = torch.cuda.get_device_properties(DEVICE).multi_processor_count
        x = torch.randn((2, 3), device=DEVICE, dtype=torch.float32)
        y = torch.randn((workers - 1,), device=DEVICE, dtype=torch.float32)
        z = torch.randn((5,), device=DEVICE, dtype=torch.float32)
        config = {
            "pid_type": "persistent_blocked",
            "cross_loop_pipeline": "static",
            "num_sm_multiplier": 1,
            "num_warps": 1,
        }
        code, (out, side, other) = code_and_output(
            split_merge_then_independent, (x, y, z), **config
        )
        torch.testing.assert_close(out, torch.sum(x * 2, dim=1))
        torch.testing.assert_close(side, y + 1)
        torch.testing.assert_close(other, z - 1)
        self.assertIn("tile_dependency_continuation_previous", code)
        # y starts after the six producer tasks and wraps; z packs behind y.
        self.assertIn(f"% {workers} - 0 + 6, {workers + 5}, {workers})", code)
        end = workers + 10
        self.assertIn(f"% {workers} - 0 + {workers + 5}, {end}, {workers})", code)
        # An edge-free root before a synchronized one keeps its own wave; its
        # lanes start after the first root's six tasks.
        code, (out, other) = code_and_output(split_independent_merge, (x, z), **config)
        torch.testing.assert_close(out, torch.sum(x * 2, dim=1))
        torch.testing.assert_close(other, z - 1)
        lanes = f"(tl.program_id(0) + {workers - 6}) % {workers}"
        self.assertIn(f"{lanes} - 0 + {workers}, {workers + 5},", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_partial_in_place_preserves_unowned_reaching_definition(self) -> None:
        x = torch.arange(96, device=DEVICE, dtype=torch.float32)
        for launch in range(2):
            code, out = code_and_output(
                partial_prefix_in_place_chain,
                (x + launch,),
                block_sizes=[16, 32, 16],
                pid_type="persistent_blocked",
                cross_loop_pipeline="static",
                num_sm_multiplier=1,
                num_warps=1,
            )
            expected = x + launch + 1
            expected = torch.cat((expected[:64] * 2, expected[64:]))
            torch.testing.assert_close(out, expected)
        self.assertUsesExactReadiness(code)
        self.assertIn("tile_dependency_readiness_wait", code)
        self.assertNotIn("tile_dependency_root_barrier", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_multi_producer_join_uses_one_readiness_counter(self) -> None:
        x = torch.arange(128, device=DEVICE, dtype=torch.float32)
        y = torch.arange(128, device=DEVICE, dtype=torch.float32) + 3
        for launch in range(2):
            code, out = code_and_output(
                multi_producer_join,
                (x + launch, y + launch),
                block_sizes=[16, 16, 16],
                pid_type="persistent_blocked",
                cross_loop_pipeline="static",
                num_sm_multiplier=1,
                num_warps=1,
            )
            torch.testing.assert_close(out, x + launch + 1 + (y + launch) * 2)
        self.assertIn("tile_dependency_continuation_previous", code)
        self.assertIn("tl.cast(2, tl.uint32) - 1", code)
        self.assertNotIn("tile_dependency_root_barrier", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_repeated_join_waits_on_a_coalesced_key_per_allocation(self) -> None:
        # Each consumer task waits for its head's key once per allocation it
        # reads (the 4 tasks of its row of left, then the 1 of right).
        x = torch.arange(8 * 4, device=DEVICE, dtype=torch.float32).reshape(8, 4)
        y = torch.arange(8, device=DEVICE, dtype=torch.float32)
        code, out = code_and_output(
            coalesced_multi_producer_join,
            (x, y),
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=1,
        )

        expected = torch.stack([x + 1 + (y * 2)[:, None] + split for split in range(4)])
        torch.testing.assert_close(out, expected)
        self.assertIn("tile_dependency_readiness_wait", code)
        self.assertIn("tl.cast(4, tl.uint32)", code)
        self.assertIn("tl.cast(1, tl.uint32)", code)
        self.assertNotIn("tl.cast(5, tl.uint32)", code)
        wait_lines = [
            line
            for line in code.splitlines()
            if "tile_dependency_readiness_wait =" in line
        ]
        publication_lines = [
            line
            for line in code.splitlines()
            if "tl.atomic_add(tile_dependency_state" in line
        ]
        self.assertTrue(wait_lines)
        self.assertTrue(publication_lines)
        for line in wait_lines:
            self.assertIn(f"* {_CROSS_LOOP_COUNTER_ALIGNMENT_WORDS}]", line)
        for line in publication_lines:
            self.assertIn(f"* {_CROSS_LOOP_COUNTER_ALIGNMENT_WORDS}, 1", line)
        self.assertNotIn("tile_dependency_root_barrier", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_single_producer_fanout_waits_once_per_ready_group(self) -> None:
        x = torch.arange(8 * 4, device=DEVICE, dtype=torch.float32).reshape(8, 4)
        code, out = code_and_output(
            coalesced_single_producer_fanout,
            (x,),
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=1,
        )

        expected = torch.stack([x + 1 + split for split in range(4)])
        torch.testing.assert_close(out, expected)
        self.assertIn("tile_dependency_readiness_wait", code)
        self.assertIn("tl.cast(4, tl.uint32)", code)
        self.assertNotIn("tile_dependency_root_barrier", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_arrivals_of_one_task_share_one_atomic(self) -> None:
        # Each split task arrives on its row's scale counter and on the scaled
        # root's counter: one atomic over both counters, not a release atomic
        # each (the second would wait for the first one's acknowledgment).
        x = torch.randn(8, 4, 64, device=DEVICE, dtype=torch.float32)
        expected = x * 2 * ((x * 2).sum(dim=(1, 2)) + 1)[:, None, None]
        for pipeline in ("static", "dynamic"):
            code, out = code_and_output(
                split_norm_then_scale,
                (x,),
                pid_type="persistent_blocked",
                cross_loop_pipeline=pipeline,
                num_sm_multiplier=1,
                num_warps=1,
            )
            torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-3)
            self.assertIn(
                "tile_dependency_arrival_previous = tl.atomic_add(tl.where(",
                code,
                pipeline,
            )

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_inline_continuation_publishes_after_its_task(self) -> None:
        # Each row task of the second loop runs inline on its producer's arrival
        # and then arrives on two counters (the pair and quad consumers): its
        # shared atomic must follow its own task, not the producer's arrivals.
        x = torch.randn(64, 4096, device=DEVICE, dtype=torch.float32)
        v = x + 1
        expected = torch.sin(v) * torch.cos(v) + torch.exp(torch.sin(v * 3)) * 2 + 1
        for _ in range(5):
            code, out = code_and_output(
                inline_then_two_rows,
                (x,),
                pid_type="persistent_blocked",
                cross_loop_pipeline="static",
                num_sm_multiplier=1,
                num_warps=4,
            )
            torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)
        scheduled = code[code.index("def tile_dependency_root_0_scheduled_task") :]
        self.assertLess(
            scheduled.index("tile_dependency_root_1("),
            scheduled.index("tile_dependency_arrival_previous = tl.atomic_add("),
        )

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_fan_in_one_nested_continuation_needs_no_counter(self) -> None:
        x = torch.arange(8, device=DEVICE, dtype=torch.float32)
        code, out = code_and_output(
            direct_nested_continuation,
            (x,),
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=1,
        )

        torch.testing.assert_close(out, (x + 1).reshape(4, 2).sum(dim=-1) * 2)
        self.assertIn("tl.cast(2, tl.uint32) - 1", code)
        self.assertNotIn("tl.cast(1, tl.uint32) - 1", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_l2_remapped_roots_use_logical_task_readiness(self) -> None:
        for batch in (3, 4):
            with self.subTest(batch=batch):
                x = torch.arange(
                    batch * 64, device=DEVICE, dtype=torch.float32
                ).reshape(batch, 64)
                code, out = code_and_output(
                    cartesian_affine_chain,
                    (x,),
                    block_sizes=[1, 16, 1, 32],
                    l2_groupings=[2, 2],
                    pid_type="persistent_blocked",
                    cross_loop_pipeline="static",
                    num_sm_multiplier=1,
                    num_warps=1,
                )

                torch.testing.assert_close(out, (x + 1) * 2)
                self.assertNotIn("tile_dependency_task_wait", code)
                self.assertUsesExactReadiness(code)
                self.assertNotIn("tile_dependency_root_barrier", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_size_one_view_uses_task_readiness(self) -> None:
        x = torch.arange(32 * 128, device=DEVICE, dtype=torch.float32).reshape(32, 128)
        code, out = code_and_output(
            size_one_view_chain,
            (x,),
            block_sizes=[4, 1, 4, 32],
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=1,
        )

        torch.testing.assert_close(out, ((x + 1) * 2).unsqueeze(0))
        self.assertIn("tile_dependency_readiness_wait", code)
        self.assertNotIn("tile_dependency_root_barrier", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_computed_index_keeps_other_dims_exact(self) -> None:
        x = torch.arange(8 * 64, device=DEVICE, dtype=torch.float32).reshape(8, 64)
        code, out = code_and_output(
            computed_index_view_chain,
            (x,),
            block_sizes=[],
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=1,
        )

        torch.testing.assert_close(out, (x + 1) * 2)
        # The computed group index covers its whole dimension; the rows stay
        # exact through the other view, so each row's reader follows its four
        # writers alone.
        self.assertIn("tile_dependency_continuation", code)
        self.assertNotIn("tile_dependency_root_barrier", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_overshooting_tile_keeps_exact_readiness(self) -> None:
        x = torch.arange(3 * 128, device=DEVICE, dtype=torch.float32).reshape(3, 128)
        code, out = code_and_output(
            overshooting_tile_chain,
            (x,),
            # The writer's single row tile overshoots the three rows.
            block_sizes=[4, 32, 1, 32],
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=1,
        )

        torch.testing.assert_close(out, (x + 1) * 2)
        self.assertIn("tile_dependency_readiness_wait", code)
        self.assertNotIn("tile_dependency_root_barrier", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_whole_axis_read_of_a_shard_waits_per_split(self) -> None:
        # The consumer reads every row of one of its shard's splits: no single
        # (row, split) key serves it, so it waits on its split's key, which all
        # of the split's rows publish, instead of a whole-root barrier.
        x = torch.arange(8 * 4 * 64, device=DEVICE, dtype=torch.float32).reshape(
            8, 4, 64
        )
        for pipeline in ("static", "dynamic"):
            code, out = code_and_output(
                shard_of_whole_rows,
                (x, 1),
                pid_type="persistent_blocked",
                cross_loop_pipeline=pipeline,
                num_sm_multiplier=1,
                num_warps=1,
            )
            torch.testing.assert_close(out, (x * 5).sum(dim=0)[2:])
            self.assertIn("tl.cast(8, tl.uint32)", code, pipeline)
            self.assertNotIn("tile_dependency_root_barrier", code, pipeline)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_row_block_beside_whole_rows_waits_per_split(self) -> None:
        # The consumer reads a block of four rows of its split and every row's
        # peak: projecting the rows out of the block's (row // 4) items leaves
        # one key per split, which all of the split's rows publish.
        x = torch.arange(8 * 4 * 64, device=DEVICE, dtype=torch.float32).reshape(
            8, 4, 64
        )
        expected = (x * 2).reshape(2, 4, 4, 64).sum(dim=1) + x.amax(dim=(0, 2))[
            None, :, None
        ]
        for pipeline in ("static", "dynamic"):
            code, out = code_and_output(
                row_block_beside_whole_rows,
                (x,),
                pid_type="persistent_blocked",
                cross_loop_pipeline=pipeline,
                num_sm_multiplier=1,
                num_warps=1,
            )
            torch.testing.assert_close(out, expected)
            self.assertIn("tl.cast(8, tl.uint32)", code, pipeline)
            self.assertNotIn("tile_dependency_root_barrier", code, pipeline)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_whole_read_root_keeps_other_producers_keyed(self) -> None:
        # Every consumer task waits on all of the first root (a barrier), but
        # that must not coarsen its per-row wait on the second root.
        x = torch.arange(8 * 64, device=DEVICE, dtype=torch.float32).reshape(8, 64)
        for pipeline in ("static", "dynamic"):
            code, out = code_and_output(
                keyed_rows_beside_whole_read,
                (x,),
                pid_type="persistent_blocked",
                cross_loop_pipeline=pipeline,
                num_sm_multiplier=1,
                num_warps=1,
            )
            torch.testing.assert_close(out, x * 2 + (x[:2] + 1).sum(dim=0))
            self.assertIn("tile_dependency_readiness_wait", code, pipeline)
            barrier_waits = [
                line
                for line in code.splitlines()
                if "root_barrier_wait" in line and " != " in line
            ]
            self.assertTrue(barrier_waits, pipeline)
            # Only the two-task root is waited on whole.
            for line in barrier_waits:
                self.assertIn("tl.cast(2, tl.uint32)", line, pipeline)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_task_invariant_wait_runs_once_per_worker(self) -> None:
        workers = torch.cuda.get_device_properties(DEVICE).multi_processor_count
        for rows, pipeline in (
            (8, "static"),
            (2 * workers, "static"),
            (8, "dynamic"),
        ):
            x = torch.randn((rows, 8), device=DEVICE, dtype=torch.float32)
            expected = (x + 1).sum(dim=0) + (x * 2).sum(dim=0) + x
            code, out = code_and_output(
                join_of_whole_reads,
                (x,),
                pid_type="persistent_blocked",
                cross_loop_pipeline=pipeline,
                num_sm_multiplier=1,
                num_warps=1,
            )
            torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)
            # Every join task reads each producer whole: all-to-all, one root
            # barrier per producer.
            self.assertNotIn("tile_dependency_readiness_wait", code, pipeline)
            self.assertIn("tile_dependency_root_barrier_wait", code, pipeline)
            if pipeline == "static":
                # Each wait runs once a worker, in its first task, at the
                # first read of what it orders (after the loads it does not).
                body = ast.unparse(_generated_function(code, "tile_dependency_root_2"))
                first = body.index("tile_dependency_root_barrier_wait =")
                self.assertLess(body.index("tl.load(x"), first)
                self.assertLess(body.index("if virtual_pid =="), first)
                self.assertLess(
                    body.index("tl.load(a"),
                    body.index("while tile_dependency_root_barrier_wait_1"),
                )

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_scoped_waits_follow_source_order(self) -> None:
        # Packed on the launch's W workers: c's root on workers [0, 16); a's
        # (W - 8 tasks) wraps to [0, W - 8), behind c's tasks; b's root (8
        # tasks) packs onto [W - 8, W), concurrent with both and independent.
        # The static schedule fixes where tasks run, not how long they take,
        # so the reader waits in the order its body reads a and b.
        workers = torch.cuda.get_device_properties(DEVICE).multi_processor_count
        xc = torch.randn((16, 64), device=DEVICE, dtype=torch.float32)
        xa = torch.randn((workers - 8, 64), device=DEVICE, dtype=torch.float32)
        xb = torch.randn((8, 64), device=DEVICE, dtype=torch.float32)
        y = torch.randn((workers - 8, 64), device=DEVICE, dtype=torch.float32)
        idx = torch.randint(0, 8, (workers - 8,), device=DEVICE, dtype=torch.int32)
        expected = ((xa + 1) + (xb * 2)[idx.long()]) * y
        for b_first in (False, True):
            with mock.patch.object(
                cross_loop_scheduler,
                "choose_final_arrival_continuations",
                return_value=(),
            ):
                code, (c, out) = code_and_output(
                    source_ordered_reader,
                    (xc, xa, xb, y, idx, b_first),
                    pid_type="persistent_blocked",
                    cross_loop_pipeline="static",
                    num_sm_multiplier=1,
                    num_warps=1,
                )
            torch.testing.assert_close(c, xc - 1)
            torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)
            root = ast.unparse(_generated_function(code, "tile_dependency_root_3"))
            wait_a = root.index("while tile_dependency_readiness_wait")
            wait_b = root.index("while tile_dependency_root_barrier_wait")
            if b_first:
                self.assertLess(wait_b, wait_a)
            else:
                self.assertLess(wait_a, wait_b)
            self.assertLess(wait_a, root.index("tl.load(a"))

    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan((10, 0), reason="dot roots stay in kernel scope")
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_guarded_task_publishes_relaxed_when_it_writes_nothing(self) -> None:
        x = torch.randint(-2, 3, (128, 64), device=DEVICE).half()
        w = torch.randint(-2, 3, (64, 32), device=DEVICE).half()
        w2 = torch.randint(-2, 3, (32, 32), device=DEVICE).half()
        for pattern in ([1, 0, 2, 0, 1, 1, 0, 0], [0] * 8, [1] * 8):
            counts = torch.tensor(pattern, device=DEVICE, dtype=torch.int32)
            counts = counts.repeat_interleave(16)
            staged = torch.where(counts[:, None] > 0, (x.float() @ w.float()).half(), 0)
            for pipeline in ("static", "dynamic"):
                code, out = code_and_output(
                    guarded_dot_chain,
                    (x, w, w2, counts),
                    pid_type="persistent_blocked",
                    cross_loop_pipeline=pipeline,
                    num_sm_multiplier=1,
                    num_warps=4,
                )
                torch.testing.assert_close(out, staged.float() @ w2.float())
                arrivals = [
                    line.strip()
                    for line in code.splitlines()
                    if "tl.atomic_add(tile_dependency_state" in line
                ]
                # A task that writes publishes with release; one that skips
                # its writes publishes relaxed (no fence on its writes).
                self.assertTrue(any("sem='release'" in a for a in arrivals))
                self.assertTrue(any("sem='relaxed'" in a for a in arrivals))

    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan((10, 0), reason="dot roots stay in kernel scope")
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_guarded_task_releases_when_it_supersedes_a_write(self) -> None:
        # The guarded root's stores supersede the zero fill: its consumer relies
        # on the guarded task's release for the zero fill too, so a task that
        # skips its writes still publishes with release.
        x = torch.randint(-2, 3, (128, 64), device=DEVICE).half()
        w = torch.randint(-2, 3, (64, 32), device=DEVICE).half()
        w2 = torch.randint(-2, 3, (32, 32), device=DEVICE).half()
        counts = torch.tensor([1, 0, 2, 0, 1, 1, 0, 0], device=DEVICE)
        counts = counts.to(torch.int32).repeat_interleave(16)
        staged = torch.where(counts[:, None] > 0, (x.float() @ w.float()).half(), 0)
        for pipeline in ("static", "dynamic"):
            code, out = code_and_output(
                zeroed_then_guarded_chain,
                (x, w, w2, counts),
                pid_type="persistent_blocked",
                cross_loop_pipeline=pipeline,
                num_sm_multiplier=1,
                num_warps=4,
            )
            torch.testing.assert_close(out, staged.float() @ w2.float())
            arrivals = [
                line
                for line in code.splitlines()
                if "tl.atomic_add(tile_dependency_state" in line
            ]
            self.assertTrue(arrivals, pipeline)
            self.assertFalse(any("sem='relaxed'" in a for a in arrivals), pipeline)

    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan((10, 0), reason="dot roots stay in kernel scope")
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_guarded_task_waits_after_its_guard(self) -> None:
        # A task whose guard fails writes nothing and reads nothing the wait
        # on ``scaled`` protects, so the wait follows the guard; a guard that
        # reads ``scaled`` keeps the wait before it, as does a guarded root
        # whose writes supersede the zero fill (its consumer relies on it).
        x = torch.randint(-2, 3, (128, 64), device=DEVICE).half()
        w = torch.randint(-2, 3, (64, 32), device=DEVICE).half()
        w2 = torch.randint(-2, 3, (32, 32), device=DEVICE).half()
        counts = torch.tensor([1, 0, 2, 0, 1, 1, 0, 0], device=DEVICE)
        counts = counts.to(torch.int32).repeat_interleave(16)
        rows_live = (x[::16, 0] * 2 > 0).repeat_interleave(16)
        for kernel, args, live, scale, after_guard in (
            (scaled_then_guarded_chain, (x, w, w2, counts), counts > 0, 2, True),
            (scaled_then_self_guarded_chain, (x, w, w2), rows_live, 2, False),
            (zeroed_then_guarded_chain, (x, w, w2, counts), counts > 0, 1, False),
        ):
            product = (x.float() * scale @ w.float()).half()
            staged = torch.where(live[:, None], product, 0)
            for pipeline in ("static", "dynamic"):
                code, out = code_and_output(
                    kernel,
                    args,
                    pid_type="persistent_blocked",
                    cross_loop_pipeline=pipeline,
                    num_sm_multiplier=1,
                    num_warps=4,
                )
                torch.testing.assert_close(out, staged.float() @ w2.float())
                (guard,) = [
                    node
                    for node in ast.walk(ast.parse(code))
                    if isinstance(node, ast.If)
                    and isinstance(node.test, ast.Name)
                    and not node.test.id.startswith("tile_dependency")
                    and "acc =" in ast.unparse(node)
                ]
                waits = "tile_dependency_readiness_wait" in ast.unparse(guard)
                self.assertEqual(waits, after_guard, (kernel.name, pipeline))

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_masked_store_keeps_task_dependencies(self) -> None:
        # A masked store writes a subset of its tile: the consumer still waits
        # per task, not for the whole producer root.
        x = torch.arange(1024, device=DEVICE, dtype=torch.float32)
        keep = torch.randint(0, 2, (1024,), device=DEVICE, dtype=torch.int32)
        for pipeline in ("static", "dynamic"):
            code, out = code_and_output(
                masked_rows_chain,
                (x, keep),
                block_sizes=[64, 16],
                pid_type="persistent_blocked",
                cross_loop_pipeline=pipeline,
                num_sm_multiplier=1,
                num_warps=1,
            )
            torch.testing.assert_close(out, torch.where(keep != 0, (x + 1) * 2, 0))
            self.assertIn("tile_dependency_readiness_wait", code, pipeline)
            self.assertNotIn("tile_dependency_root_barrier", code, pipeline)

    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan(
        (10, 0), reason="Packed BF16 conversion requires Blackwell"
    )
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_flat_load_waits_for_its_writer(self) -> None:
        # A flat load's footprint is its whole tensor: it waits for every task
        # of the root that writes it.
        x = torch.randn(4096, device=DEVICE, dtype=torch.bfloat16)
        offsets = torch.randperm(256, device=DEVICE)
        code, out = code_and_output(
            flat_load_after_store,
            (x, offsets),
            block_sizes=[64, 4],
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=1,
        )
        expected = (x + 1).view(256, 16)[offsets].to(torch.float16)
        torch.testing.assert_close(out, expected)
        self.assertIn("tile_dependency_root_barrier_wait", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_regrouped_view_read_waits_per_split(self) -> None:
        # Producer and consumer index different views of one buffer, and each
        # consumer task reads a strided box (every row of one split): on the
        # axes both views share, it still reads one producer split.
        x = torch.arange(8 * 8 * 64, device=DEVICE, dtype=torch.float32).reshape(
            8, 8, 64
        )
        for pipeline in ("static", "dynamic"):
            code, out = code_and_output(
                regrouped_view_of_whole_rows,
                (x, 1),
                pid_type="persistent_blocked",
                cross_loop_pipeline=pipeline,
                num_sm_multiplier=1,
                num_warps=1,
            )
            torch.testing.assert_close(out, (x * 5).sum(dim=0)[4:])
            self.assertIn("tl.cast(8, tl.uint32)", code, pipeline)
            self.assertNotIn("tile_dependency_root_barrier", code, pipeline)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_nonzero_grid_start_uses_root_barrier(self) -> None:
        x = torch.arange(4096, device=DEVICE, dtype=torch.float32)
        bound = offset_affine_chain.bind((x,))
        assert bound.host_function is not None
        dependency_graph = bound.host_function.device_ir.tile_dependency_graph
        assert dependency_graph is not None

        code, out = code_and_output(
            offset_affine_chain,
            (x,),
            block_sizes=[16, 16],
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=1,
        )

        torch.testing.assert_close(out, (x[32:] + 1) * 2)
        self.assertIn("tile_dependency_root_barrier", code)
        worker_count = torch.cuda.get_device_properties(x.device).multi_processor_count
        padded_second_root_base = -(-254 // worker_count) * worker_count
        root = _generated_function(code, "tile_dependency_root_1")
        pid_assignment = next(
            node
            for node in root.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "pid_shared"
                for target in node.targets
            )
        )
        self.assertIn(
            "virtual_pid",
            {
                node.id
                for node in ast.walk(pid_assignment.value)
                if isinstance(node, ast.Name)
            },
        )
        constants = {
            node.value
            for node in ast.walk(pid_assignment.value)
            if isinstance(node, ast.Constant) and isinstance(node.value, int)
        }
        self.assertIn(254, constants)
        self.assertIn(padded_second_root_base, constants)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_specialized_quotient_retains_static_task_geometry(self) -> None:
        x = torch.arange(4, device=DEVICE, dtype=torch.float32)
        codes: list[str] = []
        cache_keys: list[str | None] = []
        cubin_hashes: set[str] = set()
        bounds = []
        config = helion.Config(
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=1,
        )
        for numerator, denominator in ((8, 2), (12, 3)):
            code, out = code_and_output(
                specialized_quotient_chain,
                (x, numerator, denominator),
                **config.config,
            )
            bound = specialized_quotient_chain.bind((x, numerator, denominator))
            self.assertEqual(len(bound._compile_cache), 1)
            normalized = bound._normalized_config_copy(config)
            compiled = bound._compile_cache[normalized]
            triton_kernel = compiled.__globals__[f"_helion_{bound.kernel.name}"]
            cubin_hashes.update(
                compiled_kernel.hash
                for cache_tuple in triton_kernel.device_caches.values()
                for compiled_kernel in cache_tuple[0].values()
                if getattr(compiled_kernel, "hash", None) is not None
            )
            codes.append(code)
            cache_keys.append(bound.backend_cache_key(config))
            bounds.append(bound)
            torch.testing.assert_close(out, (x + 1) * 2)
            self.assertIn("tile_dependency_continuation_task", code)
            self.assertNotIn("tile_dependency_root_barrier", code)

        self.assertIsNot(bounds[0], bounds[1])
        self.assertEqual(codes[0], codes[1])
        self.assertIsNotNone(cache_keys[0])
        self.assertEqual(cache_keys[0], cache_keys[1])
        self.assertEqual(len(cubin_hashes), 1)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_exact_readiness_follows_each_roots_pid_order(self) -> None:
        # Exercise exact readiness across distinct configured PID orders. The
        # worker count may select either continuation or counter lowering.
        x = torch.arange(4 * 256, device=DEVICE, dtype=torch.float32).reshape(4, 256)
        code, out = code_and_output(
            cartesian_affine_chain,
            (x,),
            block_sizes=[1, 16, 1, 32],
            loop_orders=[[1, 0], [0, 1]],
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=1,
        )

        torch.testing.assert_close(out, (x + 1) * 2)
        self.assertUsesExactReadiness(code)
        self.assertNotIn("tile_dependency_root_barrier", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_cartesian_join_combines_both_producers(self) -> None:
        x = torch.arange(128, device=DEVICE, dtype=torch.float32).reshape(2, 64)
        code, out = code_and_output(
            cartesian_affine_join,
            (x,),
            block_sizes=[1, 16, 1, 16, 1, 32],
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=1,
        )

        torch.testing.assert_close(out, x * 2)
        self.assertNotIn("tile_dependency_root_barrier", code)
        self.assertUsesExactReadiness(code)
        self.assertIn("tl.cast(4, tl.uint32)", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_singleton_root_waits_for_multiple_producers(self) -> None:
        x = torch.arange(64, device=DEVICE, dtype=torch.float32).reshape(1, 64)
        code, out = code_and_output(
            singleton_root_join,
            (x,),
            block_sizes=[1, 16, 1, 16],
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=1,
        )

        torch.testing.assert_close(out, torch.sum(x * 2, dim=-1))
        # The one task reads both producers whole: a root barrier on each (4
        # tasks), each waited for at its own first read.
        self.assertNotIn("tile_dependency_readiness_wait", code)
        root = ast.unparse(_generated_function(code, "tile_dependency_root_2"))
        self.assertEqual(root.count("while tile_dependency_root_barrier_wait"), 2)
        self.assertIn("tl.cast(4, tl.uint32)", root)
        self.assertLess(
            root.index("tl.load(left"),
            root.index("while tile_dependency_root_barrier_wait_1"),
        )

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_singleton_stream_uses_nested_split_nested_loop_at_readiness(self) -> None:
        for batch in (1, 2):
            with self.subTest(batch=batch):
                x = torch.arange(
                    batch * 4096, device=DEVICE, dtype=torch.float32
                ).reshape(batch, 4096)
                code, out = code_and_output(
                    streamed_singleton_reduction,
                    (x,),
                    block_sizes=[1, 16],
                    pid_type="persistent_blocked",
                    cross_loop_pipeline="static",
                    num_sm_multiplier=1,
                    num_warps=1,
                )

                torch.testing.assert_close(out, torch.sum(x + 1, dim=-1) + x[:, 0] + 1)
                self.assertIn("tile_dependency_nested_loop_wait", code)
                self.assertNotIn("tile_dependency_root_barrier", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_real_planner_declines_unproved_resident_nested_interleave(self) -> None:
        x = torch.arange(8192, device=DEVICE, dtype=torch.float32).reshape(1, 8192)
        code, out = code_and_output(
            streamed_singleton_reduction,
            (x,),
            block_sizes=[1, 16],
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=2,
            num_warps=1,
        )

        torch.testing.assert_close(out, torch.sum(x + 1, dim=-1) + x[:, 0] + 1)
        kernel = _generated_function(code, "_helion_streamed_singleton_reduction")
        scheduled_calls = [
            _call_name(call)
            for call in sorted(
                (
                    node
                    for node in ast.walk(kernel)
                    if isinstance(node, ast.Call)
                    and (_call_name(node) or "").endswith("_scheduled_task")
                ),
                key=lambda node: (node.lineno, node.col_offset),
            )
        ]
        # A CTA-level rank cannot justify admitting a resident nested waiter
        # before a later producer wave.  Until the scheduler models internal
        # checkpoints for arbitrary resident roots, retain the baseline order.
        self.assertEqual(
            scheduled_calls,
            [
                "tile_dependency_root_0_scheduled_task",
                "tile_dependency_root_1_scheduled_task",
            ],
        )

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_fixed_block_size_dense_span_is_task_ready(self) -> None:
        x = torch.arange(256, device=DEVICE, dtype=torch.float32)
        code, out = code_and_output(
            fixed_block_dense_span_chain,
            (x,),
            block_sizes=[],
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=1,
        )

        torch.testing.assert_close(out, (x + 1) * 2)
        # arange(16) traces as a constant; block_size=1 keeps a symbolic var.
        self.assertNotIn("tile_dependency_root_barrier", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_nested_wait_does_not_cover_an_earlier_access(self) -> None:
        x = torch.arange(4096, device=DEVICE, dtype=torch.float32).reshape(1, 4096)
        code, out = code_and_output(
            prewait_singleton_reduction,
            (x,),
            block_sizes=[1, 16],
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=1,
        )

        torch.testing.assert_close(out, torch.sum(x + 1, dim=-1) + x[:, 0] + 1)
        # The early read keeps its own wait (one key; the root's one task waits
        # in the task, before the read), and the nested wait, which orders
        # producer tasks the early wait does not, follows it.
        self.assertNotIn("tile_dependency_root_barrier", code)
        root = ast.unparse(_generated_function(code, "tile_dependency_root_1"))
        self.assertLess(
            root.index("while tile_dependency_readiness_wait"),
            root.index("first = "),
        )
        self.assertLess(
            root.index("first = "),
            root.index("while tile_dependency_nested_loop_wait"),
        )

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_multiple_nested_loops_share_one_scheduled_root_task(self) -> None:
        x = torch.arange(4096, device=DEVICE, dtype=torch.float32).reshape(1, 4096)
        code, out = code_and_output(
            streamed_sibling_reductions,
            (x,),
            block_sizes=[1, 16, 1, 16],
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=1,
        )

        torch.testing.assert_close(
            out,
            torch.sum(x + 1, dim=-1) + torch.sum(x * 2, dim=-1),
        )
        self.assertGreaterEqual(code.count("tile_dependency_nested_loop_wait"), 2)
        self.assertNotIn("tile_dependency_root_barrier_wait", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_task_events_are_capture_safe(self) -> None:
        for pipeline in ("static", "dynamic"):
            with self.subTest(pipeline=pipeline):
                x = torch.arange(128, device=DEVICE, dtype=torch.float32).reshape(2, 64)
                bound = cartesian_affine_chain.bind((x,))
                config = helion.Config(
                    block_sizes=[1, 16, 1, 32],
                    pid_type="persistent_blocked",
                    cross_loop_pipeline=pipeline,
                    num_sm_multiplier=4,
                    num_warps=8,
                )
                code = bound.to_triton_code(config)
                self.assertNotIn("launch_cooperative_grid=True", code)
                compiled = bound.compile_config(config)
                compiled(x)
                torch.cuda.synchronize()

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = compiled(x)
                for value in (3.0, 7.0, -2.0):
                    x.fill_(value)
                    graph.replay()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(captured, (x + 1) * 2)

    # Six static-pipeline schedules, each proved and generated twice by
    # code_and_output, spend ~30s in host codegen on an idle machine (slow);
    # CI's four workers per GPU push that past the default 60s timeout, and
    # pytest-timeout then kills the worker.
    @pytest.mark.slow
    @pytest.mark.timeout(300)
    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_grouped_schedule_requires_the_proven_access_order(self) -> None:
        torch.manual_seed(0)
        block_sizes = [1, 16, 1, 16]

        for batch, intermediate, group_size, reverse_groups in (
            (1, 128, 32, False),
            (1, 128, 32, True),
            (2, 128, 32, False),
            (4, 128, 32, False),
            (2, 96, 32, False),
            (2, 128, 64, False),
        ):
            with self.subTest(
                batch=batch,
                intermediate=intermediate,
                group_size=group_size,
                reverse_groups=reverse_groups,
            ):
                # Positive inputs avoid cancellation-dominated relative error;
                # this test is intended to catch readiness failures.
                x = torch.rand((batch, 64), device=DEVICE, dtype=torch.float16)
                w13 = torch.rand(
                    (64, 2 * intermediate), device=DEVICE, dtype=torch.float16
                )
                w2 = torch.rand((intermediate, 64), device=DEVICE, dtype=torch.float16)
                kernel_args = (
                    x,
                    w13,
                    w2,
                    group_size,
                    hl.constexpr(reverse_groups),
                )
                if batch == 1 and not reverse_groups:
                    bound = grouped_affine_chain.bind(kernel_args)
                    assert bound.host_function is not None
                    dependency_graph = (
                        bound.host_function.device_ir.tile_dependency_graph
                    )
                    assert dependency_graph is not None
                    self.assertTrue(
                        all(
                            access.root in (0, 1, 2)
                            for access in dependency_graph.accesses
                        )
                    )
                    downstream_edges = tuple(
                        edge
                        for edge in dependency_graph.edges
                        if edge.producer_root == 1 and edge.consumer_root == 2
                    )
                    self.assertEqual(len(downstream_edges), 2)
                    nested_site_ids = {
                        site.site_id
                        for edge in downstream_edges
                        for dependency in edge.access_dependencies
                        for site_id in dependency_graph.site_ids_by_access[
                            dependency.consumer_access_id
                        ]
                        for site in (dependency_graph.execution_sites[site_id],)
                        if not site.is_root
                    }
                    self.assertEqual(len(nested_site_ids), 1)
                code, out = code_and_output(
                    grouped_affine_chain,
                    kernel_args,
                    block_sizes=block_sizes,
                    pid_type="persistent_blocked",
                    cross_loop_pipeline="static",
                    num_sm_multiplier=1,
                    num_warps=4,
                    num_stages=2,
                )

                gate_up = (x.float() @ w13.float()).half()
                gate, up = gate_up.chunk(2, dim=-1)
                groups = intermediate // group_size
                if reverse_groups:
                    gate = (
                        gate.reshape(batch, groups, group_size)
                        .flip(1)
                        .reshape(batch, intermediate)
                    )
                    up = (
                        up.reshape(batch, groups, group_size)
                        .flip(1)
                        .reshape(batch, intermediate)
                    )
                activated = gate.float() * up.float()
                scale = (
                    activated.abs().reshape(batch, groups, group_size).amax(dim=-1) + 1
                )
                activation = activated.half()
                expected = (
                    activation.float().reshape(batch, groups, group_size)
                    * scale[:, :, None]
                ).reshape(batch, intermediate) @ w2.float()
                torch.testing.assert_close(out, expected, rtol=3e-2, atol=3e-2)
                if "tile_dependency_readiness_wait =" in code:
                    # A task loop holding a guarded scheduler wait: Triton must
                    # not pipeline it across the wait (at one stage nothing is
                    # pinned: the guarded-spin unit test).  Where the keys are
                    # exact, the last producer runs the consumer: no wait.
                    self.assertTrue(_pinned_task_loops(code))

                if reverse_groups:
                    self.assertIn("tile_dependency_root_barrier", code)
                else:
                    self.assertNotIn("tile_dependency_root_barrier", code)
                    self.assertTrue(
                        "tile_dependency_continuation_previous" in code
                        or "tile_dependency_readiness_wait" in code
                    )
                    self.assertIn("tile_dependency_nested_loop_wait", code)

    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_static_pipeline_uses_exact_nested_loop_wait(self) -> None:
        torch.manual_seed(0)
        x = torch.rand((1, 64), device=DEVICE, dtype=torch.float16)
        w13 = torch.rand((64, 256), device=DEVICE, dtype=torch.float16)
        w2 = torch.rand((128, 64), device=DEVICE, dtype=torch.float16)
        kernel_args = (x, w13, w2, 32, hl.constexpr(False))
        bound = grouped_affine_chain.bind(kernel_args)
        self.assertNotIn(
            "cross_loop_num_workers",
            bound.config_spec.user_defined_tunables,
        )
        invalid_config = dict(bound.config_spec.default_config())
        invalid_config["cross_loop_num_workers"] = 3
        with self.assertRaisesRegex(helion.exc.InvalidConfig, "Invalid config keys"):
            bound.config_spec.normalize(invalid_config)

        code, out = code_and_output(
            grouped_affine_chain,
            kernel_args,
            block_sizes=[1, 16, 1, 16],
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=4,
            num_stages=2,
        )

        gate_up = (x.float() @ w13.float()).half()
        gate, up = gate_up.chunk(2, dim=-1)
        activated = gate.float() * up.float()
        scale = activated.abs().reshape(1, 4, 32).amax(dim=-1) + 1
        expected = (
            activated.half().float().reshape(1, 4, 32) * scale[:, :, None]
        ).reshape(1, 128) @ w2.float()
        torch.testing.assert_close(out, expected, rtol=3e-2, atol=3e-2)
        self.assertNotIn("tile_dependency_root_barrier", code)
        self.assertUsesExactReadiness(code)
        self.assertIn("tile_dependency_nested_loop_wait", code)


def _live(rows: int, live: int) -> torch.Tensor:
    return (torch.arange(rows) < live).to(torch.int32)


def _half(*shape: int) -> torch.Tensor:
    return torch.randn(shape).half()


_BOUNDS = (
    torch.tensor([0, 1, 5, 0, 3, 8, 2, 4]),
    torch.tensor([0, 2, 9, 16, 3, 15, 16, 11]),
)
# CPU arguments for the oracle: the kernels of one tensor by its rank (1-D
# and 3-D listed, the rest 2-D), every other kernel its own.
_ORACLE_RANK = {
    "counter_after_barrier": 1,
    "direct_nested_continuation": 1,
    "fixed_block_dense_span_chain": 1,
    "offset_affine_chain": 1,
    "partial_prefix_continuation": 1,
    "partial_prefix_in_place_chain": 1,
    "single_root_add": 1,
    "fixed_index_view_chain": 3,
    "fixed_index_view_halves": 3,
    "row_block_beside_whole_rows": 3,
    "split_norm_then_scale": 3,
}
_ORACLE_ARGS = {
    "barrier_after_weight_load": lambda: (torch.randn(256), torch.randn(64, 256)),
    "chunked_gemv": lambda: (
        torch.randn(256).bfloat16(),
        torch.randn(64, 256).bfloat16(),
    ),
    "chunked_partials": lambda: (
        torch.randn(16, 256).bfloat16(),
        torch.randn(64, 256).bfloat16(),
    ),
    "gathered_rows": lambda: (
        torch.randint(0, 100, (64,), dtype=torch.int32),
        torch.randn(32, 128).bfloat16(),
    ),
    "overwrite_after_read": lambda: (
        torch.randn(32, 256).bfloat16(),
        torch.randn(32, 256).bfloat16(),
    ),
    "_two_roots_reading": lambda: (torch.randn(64, 128), torch.randn(64, 128)),
    "_snippet_then_read": lambda: (torch.randn(256), True),
    "_store_then_load_from_the_end": lambda: (torch.randn(64, 128), 32),
    "_store_then_coordinate": lambda: (
        torch.randn(256),
        torch.randn(8, 256),
        torch.tensor(1),
    ),
    "coalesced_multi_producer_join": lambda: (torch.randn(8, 4), torch.randn(8)),
    "computed_bound_chain": lambda: (torch.randn(16, 256), _live(16, 5)),
    "conditional_payload_completion_chain": lambda: (
        torch.randn(2, 4, 32),
        torch.tensor([4, 2], dtype=torch.int32),
    ),
    "conditional_split_merge_chain": lambda: (torch.randn(2, 3, 8), _live(1, 1) * 5, 5),
    "counter_read_before_barrier": lambda: (
        torch.randn(256),
        torch.randn(256),
        torch.randn(64, 256),
        torch.tensor([64], dtype=torch.int32),
        torch.randn(256, 16).bfloat16(),
        torch.randn(16, 16).bfloat16(),
    ),
    "fan_in_and_split_keyed_consumers": lambda: (torch.randn(4, 2, 256), 1),
    "flat_load_after_store": lambda: (
        torch.randn(4096).bfloat16(),
        torch.randperm(256),
    ),
    "grouped_affine_chain": lambda: (
        _half(2, 64),
        _half(64, 256),
        _half(128, 64),
        32,
        False,
    ),
    "guarded_column_fanin": lambda: (torch.randn(16, 128), _live(16, 5)),
    "guarded_wide_column_fanin": lambda: (torch.randn(16, 64), _live(16, 5)),
    "guarded_barrier_consumer": lambda: (
        torch.randn(256),
        torch.randn(32, 256),
        _live(32, 5),
    ),
    "guarded_dot_chain": lambda: (
        _half(128, 64),
        _half(64, 32),
        _half(32, 32),
        _live(128, 40),
    ),
    "guarded_prefix_chain": lambda: (torch.randn(16, 64), _live(16, 5)),
    "guarded_readiness_fanout": lambda: (torch.randn(16, 64), _live(16, 5)),
    "guarded_row_pair": lambda: (torch.randn(40, 64), _live(40, 5), _live(40, 30)),
    "guarded_scan_gather": lambda: (torch.randn(16, 64), _live(16, 3)),
    "masked_rows_chain": lambda: (torch.randn(1024), _live(1024, 300)),
    "multi_producer_join": lambda: (torch.randn(128), torch.randn(128)),
    "overwritten_bound_chain": lambda: (torch.randn(16, 256), _live(16, 5)),
    "regrouped_view_of_whole_rows": lambda: (torch.randn(2, 16, 16), 1),
    "runtime_bound_loop_chain": lambda: (torch.randn(8, 16), *_BOUNDS),
    "runtime_bound_store_chain": lambda: (torch.randn(8, 16), *_BOUNDS),
    "scaled_then_guarded_chain": lambda: (
        _half(128, 64),
        _half(64, 32),
        _half(32, 32),
        _live(128, 40),
    ),
    "scaled_then_self_guarded_chain": lambda: (
        _half(128, 64),
        _half(64, 32),
        _half(32, 32),
    ),
    "shard_of_whole_rows": lambda: (torch.randn(2, 8, 16), 1),
    "source_ordered_reader": lambda: (
        torch.randn(16, 64),
        torch.randn(140, 64),
        torch.randn(8, 64),
        torch.randn(140, 64),
        torch.randint(0, 8, (140,), dtype=torch.int32),
        False,
    ),
    "specialized_quotient_chain": lambda: (torch.arange(4.0), 8, 2),
    "split_independent_merge": lambda: (torch.randn(2, 3), torch.randn(5)),
    "split_keyed_and_fan_in_consumers": lambda: (torch.randn(4, 2, 256), 1),
    "split_merge_then_independent": lambda: (
        torch.randn(2, 3),
        torch.randn(147),
        torch.randn(5),
    ),
    "zeroed_then_guarded_chain": lambda: (
        _half(128, 64),
        _half(64, 32),
        _half(32, 32),
        _live(128, 40),
    ),
}
_ORACLE_SHAPES = {1: (200,), 2: (48, 80), 3: (8, 6, 80)}
# Kernels that allocate or unroll by input sizes bind only at static shapes.
_ORACLE_STATIC_ONLY = {
    "chunked_gemv",
    "chunked_partials",
    "conditional_split_merge_chain",
    "guarded_dot_chain",
    "guarded_scan_gather",
    "scaled_then_guarded_chain",
    "scaled_then_self_guarded_chain",
    "zeroed_then_guarded_chain",
}
# What the oracle cannot check today: task counts without a closed form at
# dynamic shapes (no root domain), loops with runtime bounds (no site
# domain), a flat load's data-dependent offsets, a kernel without dependencies.
_ORACLE_UNCHECKED = {
    "no domain for roots": {
        "computed_index_view_chain/dynamic",
        "grouped_affine_chain/dynamic",
        "offset_affine_chain/dynamic",
        "partial_prefix_continuation/dynamic",
        "partial_prefix_in_place_chain/dynamic",
        "readiness_counter_chain/dynamic",
        "three_way_affine_chain/dynamic",
    },
    "no domain for site": {
        "counter_read_before_barrier/static",
        "counter_read_before_barrier/dynamic",
        "runtime_bound_loop_chain/static",
        "runtime_bound_store_chain/static",
        "runtime_bound_store_chain/dynamic",
    },
    "data-dependent": {"flat_load_after_store/static"},
    "no tile dependency graph": {"single_root_add/static", "single_root_add/dynamic"},
}

# The relations a case does not get exact: (exact, superset, failed); a failed
# relation is all to all.  Every other case gets every relation exact.
_ORACLE_INEXACT = {
    # The payload read's child index is what the while loop carries (data).
    "conditional_payload_completion_chain/dynamic": (1, 1, 0),
    "conditional_payload_completion_chain/static": (1, 1, 0),
    "counter_read_before_barrier/dynamic": (3, 0, 1),
    "counter_read_before_barrier/static": (3, 0, 1),
    "fan_in_and_split_keyed_consumers/dynamic": (2, 0, 2),
    "fixed_index_view_chain/dynamic/8x6x80": (0, 0, 1),
    "fixed_index_view_halves/dynamic/8x6x80": (0, 0, 2),
    "flat_load_after_store/dynamic": (0, 1, 0),
    "flat_load_after_store/static": (0, 1, 0),
    "masked_rows_chain/dynamic": (0, 1, 0),
    "masked_rows_chain/static": (0, 1, 0),
    "mixed_radix_continuation/dynamic/48x80": (1, 1, 0),
    "mixed_radix_continuation/static/40x72": (0, 2, 0),
    "mixed_radix_continuation/static/48x80": (1, 1, 0),
    "offset_affine_chain/static/200": (0, 0, 1),
    "overwrite_after_read/dynamic": (0, 0, 1),
    "regrouped_view_of_whole_rows/dynamic": (0, 0, 2),
    "runtime_bound_store_chain/dynamic": (0, 0, 1),
    "runtime_bound_store_chain/static": (0, 0, 1),
    "source_ordered_reader/dynamic": (1, 1, 0),
    "source_ordered_reader/static": (1, 1, 0),
    "split_keyed_and_fan_in_consumers/dynamic": (2, 0, 2),
    "three_way_affine_chain/static/40x72": (2, 1, 0),
    # A snippet may write anywhere in tmp: no keyed form.
    "_snippet_then_read/dynamic": (0, 0, 1),
    "_snippet_then_read/static": (0, 0, 1),
    # A scalar that counts from the end where it is negative: no keyed form.
    "_store_then_load_from_the_end/dynamic": (0, 0, 1),
    "_store_then_load_from_the_end/static": (0, 0, 1),
    # A coordinate is read whole: no keyed form.
    "_store_then_coordinate/dynamic": (0, 0, 1),
    "_store_then_coordinate/static": (0, 0, 1),
}


def _binds_a_process_group(kernel: helion.Kernel) -> bool:
    """A distributed kernel: the oracle enumerates one rank's accesses."""
    parameters = inspect.signature(kernel.fn, eval_str=True).parameters.values()
    return any(parameter.annotation is hl.ProcessGroupName for parameter in parameters)


def _oracle_cases() -> list[tuple[str, bool, tuple[int, ...] | None]]:
    """Every chain kernel at static and dynamic shapes; the 2-D kernels of one
    tensor also at a shape their 16-blocks do not divide."""
    cases = []
    for name, value in sorted(globals().items()):
        if not isinstance(value, helion.Kernel) or _binds_a_process_group(value):
            continue
        shape = (
            None if name in _ORACLE_ARGS else _ORACLE_SHAPES[_ORACLE_RANK.get(name, 2)]
        )
        cases.append((name, True, shape))
        if name not in _ORACLE_STATIC_ONLY:
            cases.append((name, False, shape))
        # computed_index_view_chain splits its width into 16-element groups.
        if (
            shape is not None
            and len(shape) == 2
            and name != "computed_index_view_chain"
        ):
            cases.append((name, True, (40, 72)))
    return cases


@pytest.mark.cpu_only
@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR rejects implicit cross-loop dependencies")
@skipIfRefEager("tile dependencies are built only in compiled mode")
# Kernel x shape mode: each kernel is one dependency pattern; dynamic shapes
# take the symbolic paths, the non-divisible shape the clipped tiles.
@pytest.mark.parametrize("name,static,shape", _oracle_cases())
def test_relations_contain_the_truth(
    name: str, static: bool, shape: tuple[int, ...] | None
) -> None:
    kernel = helion.kernel(
        globals()[name].fn, static_shapes=static, autotune_effort="none"
    )
    args = (torch.randn(shape),) if shape is not None else _ORACLE_ARGS[name]()
    with cuda_metadata_trace():
        report = tile_dependency_oracle.check(
            kernel, args, tile_dependency_oracle.uniform_config(kernel, args)
        )
    key = f"{name}/{'static' if static else 'dynamic'}"
    reasons = tuple(r for r, keys in _ORACLE_UNCHECKED.items() if key in keys)
    report.assert_sound(unchecked=reasons)
    assert report.ordered > 0 or reasons, report
    if shape is not None:
        key += "/" + "x".join(map(str, shape))
    expected = _ORACLE_INEXACT.get(key, (report.exact, 0, 0))
    assert report.precision == expected, (key, report.precision)
    if static:
        # The scheduler's ladder only adds pairs: coarser rungs stay sound.
        for rung in (1, 2):
            with tile_dependency_oracle.coarsened(rung), cuda_metadata_trace():
                coarse = tile_dependency_oracle.check(
                    kernel, args, tile_dependency_oracle.uniform_config(kernel, args)
                )
            coarse.assert_sound(unchecked=reasons)


@pytest.mark.cpu_only
@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR rejects implicit cross-loop dependencies")
@skipIfRefEager("persistent tile-dependency codegen is unavailable")
@pytest.mark.parametrize("pipeline", ["static", "dynamic"])
@pytest.mark.parametrize(
    "name,waits_after_guard",
    [("scaled_then_guarded_chain", True), ("zeroed_then_guarded_chain", False)],
)
def test_a_killing_guarded_task_waits_before_its_guard(
    name: str, waits_after_guard: bool, pipeline: str
) -> None:
    """The guarded rewrite of zeroed_then_guarded_chain kills the zero fill for
    its reader (whose only edge is then from the guarded root), so the guarded
    task waits for the fill before its guard and publishes after it whether or
    not the guard holds.  scaled_then_guarded_chain's guard protects every
    read of the producer, so its wait may follow the guard."""
    kernel = globals()[name]
    args = _ORACLE_ARGS[name]()
    with cuda_metadata_trace():
        bound = kernel.bind(args)
        edges = bound.host_function.device_ir.tile_dependency_graph.edges
        config = {
            **bound.config_spec.default_config().config,
            "pid_type": "persistent_blocked",
            "cross_loop_pipeline": pipeline,
            "num_sm_multiplier": 1,
            "num_warps": 4,
        }
        code = bound.to_triton_code(helion.Config(**config))
    assert {(edge.producer_root, edge.consumer_root) for edge in edges} == {
        (0, 1),
        (1, 2),
    }
    tree = ast.parse(code)
    parents = {
        child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
    }
    (guard,) = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and not node.test.id.startswith("tile_dependency")
        and "acc =" in ast.unparse(node)
    ]
    # The statements before the guard on its path from its function.
    before, node = [], guard
    while not isinstance(node, ast.FunctionDef):
        parent = parents[node]
        body = next(
            b
            for b in (getattr(parent, f, None) for f in ("body", "orelse"))
            if isinstance(b, list) and node in b
        )
        before += body[: body.index(node)]
        node = parent
    # The spins (a token wait's token names the reads it orders).
    waits = (
        "while tile_dependency_readiness_wait",
        "while tile_dependency_root_barrier_wait",
    )
    inside = ast.unparse(guard)
    assert any(w in inside for w in waits) == waits_after_guard, code
    assert any(w in ast.unparse(s) for s in before for w in waits) != (
        waits_after_guard
    ), code
    assert waits_after_guard or "atomic_add" not in inside, code


def _barrier_between_dependent_roots(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    n = x.size(0)
    a = torch.empty_like(x)
    b = torch.empty_like(x)
    c = torch.empty_like(x)
    d = torch.empty_like(x)
    e = torch.empty_like(x)
    for t in hl.tile(n, block_size=128):
        a[t] = x[t] + 1
    for t in hl.tile(n, block_size=128):
        b[t] = a[t] * 2
    hl.barrier()
    for t in hl.tile(n, block_size=128):
        c[t] = b[t] + 3
    for t in hl.tile(n, block_size=128):
        d[t] = y[t] * 5
    for t in hl.tile(n, block_size=128):
        e[t] = c[t] + d[t]
    return e


@pytest.mark.cpu_only
@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not support barrier operations")
@skipIfRefEager("tile dependencies are built only in compiled mode")
@pytest.mark.parametrize("pipeline", ["static", "dynamic", "barrier"])
def test_a_barrier_orders_only_the_dependencies_it_separates(pipeline: str) -> None:
    """Root 1 -> 2 crosses the hl.barrier(): a root barrier, not a counter.
    Root 3 depends on nothing and stays unordered; 0 -> 1 and 2, 3 -> 4 keep
    their counters.  A megakernel's barrier is its root barriers, so it does
    not launch cooperatively; the 'barrier' pipeline keeps its grid barrier."""
    plans: list[Any] = []
    build = cross_loop_codegen.build_static_pipeline_plan

    def plan(**kwargs: Any) -> Any:
        plans.append(build(**kwargs))
        return plans[-1]

    args = (torch.empty(128 * 300), torch.empty(128 * 300))
    config = helion.Config(
        pid_type="persistent_blocked", cross_loop_pipeline=pipeline, num_warps=4
    )
    with (
        mock.patch.object(cross_loop_codegen, "build_static_pipeline_plan", plan),
        cuda_metadata_trace(),
    ):
        kernel = helion.kernel(_barrier_between_dependent_roots, static_shapes=True)
        code = cpu_bind(kernel, args).to_triton_code(config)
    if pipeline == "barrier":
        assert "grid_barrier(" in code and "launch_cooperative_grid=True" in code
        return
    assert "launch_cooperative_grid" not in code
    assert plans[-1].root_barrier_edges == {(1, 2)}, plans[-1]
    assert {
        (producer.producer_root, consumer.consumer_root)
        for counter in plans[-1].readiness_counters
        for producer in counter.producers
        for consumer in counter.consumers
    } == {(0, 1), (2, 4), (3, 4)}, plans[-1]


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not support barrier operations")
class TestExplicitBarrierInMegakernel(RefEagerTestBase, TestCase):
    @skipIfNotCUDA()
    @skipIfRefEager("persistent tile-dependency codegen is unavailable")
    def test_a_barrier_between_dependent_roots_matches_eager(self) -> None:
        x = torch.randn(128 * 300, device=DEVICE)
        y = torch.randn(128 * 300, device=DEVICE)
        kernel = helion.kernel(_barrier_between_dependent_roots, static_shapes=True)
        for pipeline in ("static", "dynamic", "barrier"):
            with self.subTest(pipeline=pipeline):
                out = output_only(
                    kernel,
                    (x, y),
                    pid_type="persistent_blocked",
                    cross_loop_pipeline=pipeline,
                    num_warps=4,
                )
                torch.testing.assert_close(out, (x + 1) * 2 + 3 + y * 5)
