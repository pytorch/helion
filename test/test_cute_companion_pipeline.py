"""``cross_loop_pipeline="companion"``: row movers and the grouped tcgen05
worklist that reads the rows of one, joined in one launch."""

from __future__ import annotations

import ast
import contextlib
import copy
import dataclasses
import functools
import inspect
import itertools
import operator
import os
import random
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from unittest.mock import patch

import numpy as np
import pytest
import torch

import helion
from helion._compiler.autotuner_heuristics import compiler_seed_configs
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute import companion_codegen
from helion._compiler.cute import companion_device
from helion._compiler.cute import companion_pipeline
from helion._compiler.cute.autotune.config_keys import GRID_INIT_KEY
from helion._compiler.cute.autotune.heuristics.cute_companion_pipeline import (
    CuteCompanionPipelineHeuristic,
)
from helion._compiler.cute.companion_block_scaled import block_scaled_refusal
from helion._compiler.cute.companion_codegen import idle_tails
from helion._compiler.cute.companion_codegen import producer_task_module
from helion._compiler.cute.companion_codegen import worklist_refusal
from helion._compiler.cute.companion_config import CHUNK_KEY
from helion._compiler.cute.companion_config import CONFIGS_KEY
from helion._compiler.cute.companion_config import ROWS_KEY
from helion._compiler.cute.companion_config import SEEDS_MAX
from helion._compiler.cute.companion_config import WARPS_KEY
from helion._compiler.cute.companion_config import _producer_forms
from helion._compiler.cute.companion_config import _row_ordered
from helion._compiler.cute.companion_config import companion_state_of
from helion._compiler.cute.companion_config import seed_root_configs
from helion._compiler.cute.companion_pipeline import CompanionAddresses
from helion._compiler.cute.companion_pipeline import CompanionFacts
from helion._compiler.cute.companion_pipeline import CompanionProducer
from helion._compiler.cute.companion_pipeline import CompanionRows
from helion._compiler.cute.companion_pipeline import CompanionShared
from helion._compiler.cute.companion_pipeline import CompanionWindowBase
from helion._compiler.cute.companion_pipeline import CompanionWindowRows
from helion._compiler.cute.companion_pipeline import CompanionWindows
from helion._compiler.cute.companion_task_loads import idle_end_function
from helion._compiler.cute.companion_task_loads import issue_guarded_loads_first
from helion._compiler.cute.companion_task_loads import keep_rows_in_flight
from helion._compiler.cute.companion_task_loads import rows_in_flight_refusal
from helion._compiler.cute.companion_task_loads import skip_rows_that_store_nothing
from helion._compiler.cute.compile_options import TCGEN05_PERSISTENT_PTXAS_OPTIONS
from helion._compiler.cute.fragment_epilogue import Tcgen05WorklistWindow
from helion._compiler.cute.state import cute_env_state
from helion._compiler.cute.tcgen05.worklist_program_store import _window_position
from helion._compiler.cute.tcgen05_constants import tcgen05_grouped_worklist_smem_bytes
from helion._hardware import HardwareInfo
from helion._testing import DEVICE
from helion._testing import default_cute_mma_support
from helion._testing.cute_batched_mxfp8 import gathered_mxfp8
from helion._testing.cute_batched_mxfp8 import gathered_mxfp8_operands
from helion._testing.cute_codegen import priced_smem_allocations
from helion._testing.cute_codegen import smem_allocations
from helion._testing.cute_codegen import stage_sources
from helion._testing.cute_companion_model import Launches
from helion._testing.cute_companion_model import consumer_lines
from helion._testing.cute_companion_model import model_int64
from helion._testing.cute_epilogue import gate
from helion.autotuner import config_spec
from helion.autotuner.aot_cache import AOTAutotuneCache
from helion.autotuner.base_search import BaseSearch
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_generation import ConfigGeneration
from helion.autotuner.effort_profile import get_effort_profile
from helion.exc import BackendUnsupported
from helion.exc import InvalidConfig
import helion.language as hl
from helion.language import memory_ops
from helion.language import tile_ops
from helion.runtime.cute import companion_launch
from helion.runtime.cute.host_wrappers import tcgen05 as tcgen05_wrappers
from helion.runtime.cute.host_wrappers.context import HostWrapperContext
from helion.runtime.cute.host_wrappers.grouped_static import RESIDENT_GRID_PLAN_KEY

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel

pytestmark = pytest.mark.cpu_only

COMPANION_KEYS = {WARPS_KEY, CHUNK_KEY, ROWS_KEY, CONFIGS_KEY}

# The B200 model as a CUDA device (the cross-loop pipelines and the tcgen05
# planners need one), with tcgen05 MMA support and the full opt-in SMEM
# budget: every test but the device ones renders on it.
cpu_render = pytest.mark.cpu_render(
    mma_support=default_cute_mma_support(),
    fake_device_sm_count=152,
    matmul_num_sm=152,
    smem_budget_bytes=232448,
    reduction_smem_budget_bytes=232448,
)

ROWS, FEATURES, GROUPS, WIDTH = 640, 256, 4, 512
# Rows the mover of ``_bounded_gather_project_fn`` may write.
CAPACITY = 603
# The planes of ``_slab_gather_project_fn``'s rows.
SLAB_PLANES = 4
# The flat buffer of ``_gather_save_gate_fn``: a row of the mover's and a row
# of the worklist's for every row, and a gap.
# Its rows: whole tiles of 256, which a worklist that stores a program asks.
SAVE_ROWS = 768
SAVE_ELEMENTS = SAVE_ROWS * (FEATURES + WIDTH) + 64
# A shape whose worklist the compiler seeds: (rows, features, groups, width).
SEEDED = (1024, 512, 4, 1024)
# ``hl.register_block_size`` under a name that does not say so.
_register = hl.register_block_size
# Rows a warp reads as 16-byte packets, four packets a thread (a block of
# 1,024 elements); the last packets of a row lie past its 960 elements.
PACKET_FEATURES = 960


def _gather_project_fn(
    dense: torch.Tensor,
    template: torch.Tensor,
    ptrs: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Rows read from raw addresses, then the grouped projection of the rows."""
    out = torch.empty(
        (dense.size(0), weight.size(1)), dtype=dense.dtype, device=dense.device
    )
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        address = hl.load(ptrs, [row], extra_mask=live)
        source = hl.stacktensor_like(template, address.to(torch.uint64))
        value = hl.load(source, [d], extra_mask=live & (address != 0))
        hl.store(dense, [row, d], value, extra_mask=live)
    hl.barrier()
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _gather_through_copy_fn(
    dense: torch.Tensor,
    template: torch.Tensor,
    ptrs: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """``_gather_project_fn`` whose mover stores through a copy the device
    code makes of ``dense``."""
    out = torch.empty(
        (dense.size(0), weight.size(1)), dtype=dense.dtype, device=dense.device
    )
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        address = hl.load(ptrs, [row], extra_mask=live)
        source = hl.stacktensor_like(template, address.to(torch.uint64))
        value = hl.load(source, [d], extra_mask=live & (address != 0))
        # A two-name chain deliberately keeps the device SSA copy for this
        # companion-pipeline test, outside the single stable binding proof.
        named_copy = dense
        rows_of_the_copy = named_copy
        hl.store(rows_of_the_copy, [row, d], value, extra_mask=live)
    hl.barrier()
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _gather_gate_fn(
    dense: torch.Tensor,
    template: torch.Tensor,
    ptrs: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
    activation: hl.constexpr,
) -> torch.Tensor:
    """The mover of ``_gather_project_fn``, then a worklist that stores a
    program of its accumulator: the gate of paired columns."""
    out = torch.empty(
        (dense.size(0), weight.size(1) // 2), dtype=dense.dtype, device=dense.device
    )
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        address = hl.load(ptrs, [row], extra_mask=live)
        source = hl.stacktensor_like(template, address.to(torch.uint64))
        value = hl.load(source, [d], extra_mask=live & (address != 0))
        hl.store(dense, [row, d], value, extra_mask=live)
    hl.barrier()
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        product = acc.to(torch.bfloat16)
        panels = product.reshape(tm.block_size, tn.block_size // 16, 2, 8)
        x, y = hl.split(panels.permute(0, 1, 3, 2))
        x = x.reshape(tm.block_size, tn.block_size // 2).float()
        y = y.reshape(tm.block_size, tn.block_size // 2).float()
        cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
        hl.store(
            out,
            [rows[:, None], cols],
            gate(x, y, activation).to(torch.bfloat16),
            extra_mask=active[:, None],
        )
    return out


def _gather_save_gate_fn(
    dense: torch.Tensor,
    template: torch.Tensor,
    ptrs: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
    buffer: torch.Tensor,
    byte_offset: torch.Tensor,
    field: torch.Tensor,
    form: hl.constexpr,
) -> torch.Tensor:
    """Two loops that store into one flat tensor.  The mover of
    ``_gather_project_fn`` also saves each row to ``buffer``, from element
    ``byte_offset[0] // 2`` on; the worklist of ``_gather_gate_fn`` also
    stores the rounded product it gates, rows of ``width`` elements of
    ``buffer`` from element ``(field[0] // 16) * 8`` on.  Neither loads the
    buffer, and each stores the rows below the layout's last offset only.
    ``form`` selects the idiom or one departure from it."""
    out = torch.empty(
        (dense.size(0), weight.size(1) // 2), dtype=dense.dtype, device=dense.device
    )
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        base = byte_offset[0]
        slot = base // 2 + (base * 0 + row) * dense.size(1)
        if form == "placed by the row":
            # A base that is no value of the launch.
            slot = hl.load(ptrs, [row]) + (base * 0 + row) * dense.size(1)
        if form == "row of 32 bits":
            # A product of 32 bits, which wraps where the launch's does not.
            slot = base // 2 + (base.to(torch.int32) * 0 + row) * dense.size(1)
        if form == "rows past 64 bits":
            # Rows whose ends the launch could not hold in 64 bits.
            slot = base // 2 + (base * 0 + row) * (1 << 54)
        if form == "rows of a tensor":
            # No address the launch could compare: the windows alone.
            value = hl.load(template, [d], extra_mask=live)
        else:
            address = hl.load(ptrs, [row], extra_mask=live)
            source = hl.stacktensor_like(template, address.to(torch.uint64))
            value = hl.load(source, [d], extra_mask=live & (address != 0))
        if form == "read back":
            value = value + hl.load(buffer, [slot + d.index.to(torch.int64)])
        hl.store(dense, [row, d], value, extra_mask=live)
        if form == "every task saves":
            hl.store(buffer, [slot + d.index.to(torch.int64)], value)
        elif form == "column of 32 bits":
            # A sum in the column's 32 bits, which wraps where the launch's
            # does not.
            hl.store(buffer, [slot + d.index], value, extra_mask=live)
        elif form == "base of 32 bits, rows of 64":
            # The base's quotient is one of 32 bits, the place one of 64.
            wide = base // 2 + (base.to(torch.int64) * 0 + row) * dense.size(1)
            hl.store(buffer, [wide + d.index.to(torch.int64)], value, extra_mask=live)
        elif form == "divisor past 32 bits":
            # A divisor the base's 32 bits do not hold: the division is by
            # what is left of it there, which is 1.
            wide = base // ((1 << 32) + 1) + (
                base.to(torch.int64) * 0 + row
            ) * dense.size(1)
            hl.store(buffer, [wide + d.index.to(torch.int64)], value, extra_mask=live)
        else:
            hl.store(buffer, [slot + d.index.to(torch.int64)], value, extra_mask=live)
        if form == "moved base":
            hl.store(byte_offset, [row * 0], base, extra_mask=live)
    hl.barrier()
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        saved = (field[0] // 16) * 8
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        product = acc.to(torch.bfloat16)
        panels = product.reshape(tm.block_size, tn.block_size // 16, 2, 8)
        x, y = hl.split(panels.permute(0, 1, 3, 2))
        x = x.reshape(tm.block_size, tn.block_size // 2)
        y = y.reshape(tm.block_size, tn.block_size // 2)
        cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
        hl.store(
            out,
            [rows[:, None], cols],
            gate(x.float(), y.float(), "swiglu").to(torch.bfloat16),
            extra_mask=active[:, None],
        )
        if form == "every row gates":
            # No mask of a group's rows: nothing the launch reads says which
            # rows the worklist stores.
            hl.store(buffer, [saved + rows[:, None] * width + cols], x)
            hl.store(buffer, [saved + rows[:, None] * width + (cols + width // 2)], y)
        else:
            hl.store(
                buffer,
                [saved + rows[:, None] * width + cols],
                x,
                extra_mask=active[:, None],
            )
            hl.store(
                buffer,
                [saved + rows[:, None] * width + (cols + width // 2)],
                y,
                extra_mask=active[:, None],
            )
    return out


def _gate_save_fn(
    dense: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
    buffer: torch.Tensor,
    field: torch.Tensor,
) -> torch.Tensor:
    """The worklist of ``_gather_save_gate_fn`` in a launch of its own, over
    rows its caller wrote: what the source's order leaves in ``buffer`` once
    the mover's rows lie there."""
    out = torch.empty(
        (dense.size(0), weight.size(1) // 2), dtype=dense.dtype, device=dense.device
    )
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        saved = (field[0] // 16) * 8
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        product = acc.to(torch.bfloat16)
        panels = product.reshape(tm.block_size, tn.block_size // 16, 2, 8)
        x, y = hl.split(panels.permute(0, 1, 3, 2))
        x = x.reshape(tm.block_size, tn.block_size // 2)
        y = y.reshape(tm.block_size, tn.block_size // 2)
        cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
        hl.store(
            out,
            [rows[:, None], cols],
            gate(x.float(), y.float(), "swiglu").to(torch.bfloat16),
            extra_mask=active[:, None],
        )
        hl.store(
            buffer,
            [saved + rows[:, None] * width + cols],
            x,
            extra_mask=active[:, None],
        )
        hl.store(
            buffer,
            [saved + rows[:, None] * width + (cols + width // 2)],
            y,
            extra_mask=active[:, None],
        )
    return out


def _bounded_gather_project_fn(
    dense: torch.Tensor,
    template: torch.Tensor,
    ptrs: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
    capacity: hl.constexpr,
) -> torch.Tensor:
    """``_gather_project_fn`` with a mover that writes the first ``capacity``
    rows only: the projection's storage has rows no task writes."""
    out = torch.empty(
        (dense.size(0), weight.size(1)), dtype=dense.dtype, device=dense.device
    )
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([capacity, dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        address = hl.load(ptrs, [row], extra_mask=live)
        source = hl.stacktensor_like(template, address.to(torch.uint64))
        value = hl.load(source, [d], extra_mask=live & (address != 0))
        hl.store(dense, [row, d], value, extra_mask=live)
    hl.barrier()
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _slab_gather_project_fn(
    dense: torch.Tensor,
    template: torch.Tensor,
    ptrs: torch.Tensor,
    edges: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """``_gather_project_fn`` with the rows as a slab of planes, one per entry
    of ``edges`` but the last: a plane holds its rows in its first tasks
    (``edges`` is the exclusive prefix of the planes' row counts, and the
    address of a plane's ``i``-th row is entry ``edges[plane] + i`` of
    ``ptrs``).  The tasks past a plane's rows move nothing."""
    out = torch.empty(
        (dense.size(0), weight.size(1)), dtype=dense.dtype, device=dense.device
    )
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    per = dense.size(0) // (edges.size(0) - 1)
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        plane = row // per
        first = edges[plane]
        live = row % per < edges[plane + 1] - first
        address = hl.load(ptrs, [first + row % per], extra_mask=live)
        source = hl.stacktensor_like(template, address.to(torch.uint64))
        value = hl.load(source, [d], extra_mask=live & (address != 0))
        hl.store(dense, [row, d], value, extra_mask=live)
    hl.barrier()
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _copy_project_fn(
    dense: torch.Tensor,
    source: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """The same with rows of a tensor: the compiler infers the dependency."""
    out = torch.empty(
        (dense.size(0), weight.size(1)), dtype=dense.dtype, device=dense.device
    )
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        value = hl.load(source, [row, d], extra_mask=live)
        hl.store(dense, [row, d], value, extra_mask=live)
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _copy_placed_fn(
    dense: torch.Tensor,
    source: torch.Tensor,
    weights: torch.Tensor,
    ends: torch.Tensor,
    routes: torch.Tensor,
    owners: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A row producer followed by a projection into two owner-checked destinations."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < ends[ends.size(0) - 1]
        value = hl.load(source, [row, d], extra_mask=live)
        hl.store(dense, [row, d], value, extra_mask=live)
    hl.barrier()
    for g, m, n in hl.tile(
        [weights.size(0), dense.size(0), weights.size(1)], block_size=[1, bm, bn]
    ):
        group = g.index.sum()
        start = ends[group]
        count = ends[group + 1] - start
        rows = start + m.index
        live = m.index < count
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(weights.size(2), block_size=bk):
            x = hl.load(dense, [rows, k], extra_mask=live[:, None])
            acc = torch.addmm(acc, x, weights[group, n, k].T)
        values = acc.to(first.dtype)
        route = hl.load(routes, [group, m.index], extra_mask=live)
        slot = route % first.size(0)
        tag = group * routes.size(1) + m.index
        for peer in hl.static_range(2):
            dest = first if peer == 0 else second
            owns = (route // first.size(0) == peer) & (owners[peer, slot] == tag)
            hl.store(dest, [slot, n], values, extra_mask=(live & owns)[:, None])
    return first, second


def _counted_rows_fn(
    dense: torch.Tensor,
    source: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
    count: torch.Tensor,
) -> torch.Tensor:
    """``_copy_project_fn`` moving as many rows as a 0-dim tensor says: tasks
    without an extent the bind knows."""
    out = torch.empty(
        (dense.size(0), weight.size(1)), dtype=dense.dtype, device=dense.device
    )
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([count, dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        value = hl.load(source, [row, d], extra_mask=live)
        hl.store(dense, [row, d], value, extra_mask=live)
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _tuned_rows_fn(
    dense: torch.Tensor,
    source: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """``_copy_project_fn`` with a tunable the kernel registers, which every
    root slice that reads it would register again."""
    out = torch.empty(
        (dense.size(0), weight.size(1)), dtype=dense.dtype, device=dense.device
    )
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    scale = hl.register_tunable("scale", EnumFragment((2, 4)))
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        value = hl.load(source, [row, d], extra_mask=live)
        hl.store(dense, [row, d], value * scale, extra_mask=live)
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _shared_block_rows_fn(
    dense: torch.Tensor,
    source: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """``_copy_project_fn`` whose mover scales its rows by the block size that
    the worklist registers for its K loop: two roots read one registration."""
    out = torch.empty(
        (dense.size(0), weight.size(1)), dtype=dense.dtype, device=dense.device
    )
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        value = hl.load(source, [row, d], extra_mask=live)
        hl.store(dense, [row, d], value * bk, extra_mask=live)
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _aliased_block_rows_fn(
    dense: torch.Tensor,
    source: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """``_shared_block_rows_fn`` whose mover reads the K loop's block size
    under another name: its slice keeps the registration through the copy."""
    out = torch.empty(
        (dense.size(0), weight.size(1)), dtype=dense.dtype, device=dense.device
    )
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    bk_copy = bk
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        value = hl.load(source, [row, d], extra_mask=live)
        hl.store(dense, [row, d], value * bk_copy, extra_mask=live)
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _named_registration_fn(
    dense: torch.Tensor,
    source: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """``_shared_block_rows_fn`` that registers its block sizes in one tuple
    assignment, under another name of the function."""
    out = torch.empty(
        (dense.size(0), weight.size(1)), dtype=dense.dtype, device=dense.device
    )
    groups, width, features = weight.shape
    bm, bn, bk = _register(256), _register(128), _register(64)
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        value = hl.load(source, [row, d], extra_mask=live)
        hl.store(dense, [row, d], value * bk, extra_mask=live)
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _asm_copy_project_fn(
    dense: torch.Tensor,
    source: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
    effects: str,
) -> torch.Tensor:
    """``_copy_project_fn`` whose mover masks its stores by a value of inline
    assembly: one with effects (``effects="some"``), a declared-pure load
    through an address the mover computes (``"reads"``), or arithmetic on
    registers."""
    out = torch.empty(
        (dense.size(0), weight.size(1)), dtype=dense.dtype, device=dense.device
    )
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        if effects == "some":
            column = hl.inline_asm_elementwise(
                "mov.b32 $0, $1;",
                "=r,r",
                [d.index.to(torch.int32)],
                dtype=torch.int32,
                is_pure=False,
                pack=1,
            )
        elif effects == "reads":
            column = hl.inline_asm_elementwise(
                "ld.global.b32 $0, [$1];",
                "=r,l",
                [offsets[0] + d.index.to(torch.int64)],
                dtype=torch.int32,
                is_pure=True,
                pack=1,
            )
        else:
            column = hl.inline_asm_elementwise(
                "mov.b32 $0, $1;",
                "=r,r",
                [d.index.to(torch.int32)],
                dtype=torch.int32,
                is_pure=True,
                pack=1,
            )
        value = hl.load(source, [row, d], extra_mask=live)
        hl.store(dense, [row, d], value, extra_mask=live & (column >= 0))
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _gather_fn(
    dense: torch.Tensor,
    template: torch.Tensor,
    ptrs: torch.Tensor,
    offsets: torch.Tensor,
) -> None:
    """The first loop of ``_gather_project_fn`` as a kernel of its own."""
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        address = hl.load(ptrs, [row], extra_mask=live)
        source = hl.stacktensor_like(template, address.to(torch.uint64))
        value = hl.load(source, [d], extra_mask=live & (address != 0))
        hl.store(dense, [row, d], value, extra_mask=live)


def _project_fn(
    dense: torch.Tensor, offsets: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """The second loop of ``_gather_project_fn`` as a kernel of its own."""
    out = torch.empty(
        (dense.size(0), weight.size(1)), dtype=dense.dtype, device=dense.device
    )
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _output_argument_fn(
    dense: torch.Tensor,
    template: torch.Tensor,
    ptrs: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """The projection stores into an argument: a raw address may name it, and
    the gather then reads what the caller put there."""
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        address = hl.load(ptrs, [row], extra_mask=live)
        source = hl.stacktensor_like(template, address.to(torch.uint64))
        value = hl.load(source, [d], extra_mask=live & (address != 0))
        hl.store(dense, [row, d], value, extra_mask=live)
    hl.barrier()
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _offset_address_fn(
    dense: torch.Tensor,
    template: torch.Tensor,
    ptrs: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """``_output_argument_fn`` reading behind the addresses of its table:
    where the mover reads is no value of a tensor the launch could look at."""
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        address = hl.load(ptrs, [row], extra_mask=live)
        source = hl.stacktensor_like(template, (address + 64).to(torch.uint64))
        value = hl.load(source, [d], extra_mask=live & (address != 0))
        hl.store(dense, [row, d], value, extra_mask=live)
    hl.barrier()
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _local_rows_fn(
    source: torch.Tensor, offsets: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Both loops use a tensor the prelude allocates: neither root owns it."""
    dense = torch.empty_like(source)
    out = torch.empty(
        (source.size(0), weight.size(1)), dtype=source.dtype, device=source.device
    )
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([source.size(0), source.size(1)], block_size=[1, None]):
        row = r.begin
        hl.store(dense, [row, d], hl.load(source, [row, d]))
    for group, tm, tn in hl.tile(
        [groups, source.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _viewed_rows_fn(source: torch.Tensor) -> torch.Tensor:
    """The mover stores through a view of a tensor the prelude allocates and
    the second loop loads the tensor: as kernels of their own, each loop
    would allocate one."""
    dense = torch.empty_like(source)
    moved = dense.view(source.size(0), source.size(1))
    out = torch.empty_like(source)
    for r, d in hl.tile([source.size(0), source.size(1)], block_size=[1, None]):
        row = r.begin
        hl.store(moved, [row, d], hl.load(source, [row, d]))
    for tile in hl.tile(source.size()):
        out[tile] = dense[tile] * 2
    return out


def _two_views_fn(source: torch.Tensor) -> torch.Tensor:
    """``_viewed_rows_fn`` where neither loop names the tensor the prelude
    allocates: the second loads its bytes as integers."""
    dense = torch.empty_like(source)
    moved = dense.view(source.size(0), source.size(1))
    words = dense.view(torch.int16)
    out = torch.empty_like(words)
    for r, d in hl.tile([source.size(0), source.size(1)], block_size=[1, None]):
        row = r.begin
        hl.store(moved, [row, d], hl.load(source, [row, d]))
    for tile in hl.tile(source.size()):
        out[tile] = words[tile] * 2
    return out


def _returned_view_fn(
    dense: torch.Tensor, source: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The mover also saves its rows in a tensor the prelude allocates, and
    the kernel returns a view of that tensor: the return is the last loop's,
    which would allocate a tensor of its own under the view."""
    saved = torch.empty_like(source)
    saved_view = saved.view(-1)
    out = torch.empty_like(source)
    for r, d in hl.tile([source.size(0), source.size(1)], block_size=[1, None]):
        row = r.begin
        value = hl.load(source, [row, d])
        hl.store(dense, [row, d], value)
        hl.store(saved, [row, d], value)
    for tile in hl.tile(source.size()):
        out[tile] = dense[tile] * 2
    return out, saved_view


def _viewed_argument_fn(dense: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    """``_viewed_rows_fn`` with the rows in a tensor of the caller's: every
    loop's view of it names the caller's storage."""
    moved = dense.view(source.size(0), source.size(1))
    out = torch.empty_like(source)
    for r, d in hl.tile([source.size(0), source.size(1)], block_size=[1, None]):
        row = r.begin
        hl.store(moved, [row, d], hl.load(source, [row, d]))
    for tile in hl.tile(source.size()):
        out[tile] = dense[tile] * 2
    return out


def _read_twice_fn(dense: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    """The second loop loads the mover's rows and, through a view, their
    bytes as integers."""
    words = dense.view(torch.int16)
    out = torch.empty_like(dense)
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        hl.store(dense, [row, d], hl.load(source, [row, d]))
    for tile in hl.tile(dense.size()):
        out[tile] = dense[tile] * words[tile]
    return out


def _state_argument_fn(
    dense: torch.Tensor, companion_state: torch.Tensor
) -> torch.Tensor:
    """``_copy_scale_fn`` with a parameter named like the launch state the
    joined kernel takes."""
    out = torch.empty_like(dense)
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        hl.store(dense, [row, d], hl.load(companion_state, [row, d]))
    for tile in hl.tile(dense.size()):
        out[tile] = dense[tile] * 2
    return out


def companion_named_fn(dense: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    """``_copy_scale_fn`` under a name whose kernel is named like the modules
    the join loads."""
    out = torch.empty_like(dense)
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        hl.store(dense, [row, d], hl.load(source, [row, d]))
    for tile in hl.tile(dense.size()):
        out[tile] = dense[tile] * 2
    return out


def _row_pairs_fn(
    dense: torch.Tensor,
    source: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """A mover task covers a block of rows the config sizes, not one row."""
    out = torch.empty(
        (dense.size(0), weight.size(1)), dtype=dense.dtype, device=dense.device
    )
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([dense.size(0), dense.size(1)]):
        hl.store(dense, [r, d], hl.load(source, [r, d]))
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _copy_scale_fn(dense: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    """A mover feeding a loop that is not a grouped worklist."""
    out = torch.empty_like(dense)
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        hl.store(dense, [row, d], hl.load(source, [row, d]))
    for tile in hl.tile(dense.size()):
        out[tile] = dense[tile] * 2
    return out


def _copy_copy_project_fn(
    dense: torch.Tensor,
    source: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
    extra: torch.Tensor,
    saved: torch.Tensor,
    capacity: hl.constexpr,
) -> torch.Tensor:
    """``_copy_project_fn`` with a second mover, of rows the projection does
    not read: the first ``capacity`` rows of ``extra``, saved."""
    out = torch.empty(
        (dense.size(0), weight.size(1)), dtype=dense.dtype, device=dense.device
    )
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        value = hl.load(source, [row, d], extra_mask=live)
        hl.store(dense, [row, d], value, extra_mask=live)
    for r, d in hl.tile([capacity, extra.size(1)], block_size=[1, None]):
        row = r.begin
        hl.store(saved, [row, d], hl.load(extra, [row, d]))
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _gather_copy_project_fn(
    dense: torch.Tensor,
    template: torch.Tensor,
    ptrs: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
    extra: torch.Tensor,
    saved: torch.Tensor,
) -> torch.Tensor:
    """The two movers with the first reading raw addresses: one may name
    ``saved``, which the first mover then reads before the second writes it."""
    out = torch.empty(
        (dense.size(0), weight.size(1)), dtype=dense.dtype, device=dense.device
    )
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        address = hl.load(ptrs, [row], extra_mask=live)
        source = hl.stacktensor_like(template, address.to(torch.uint64))
        value = hl.load(source, [d], extra_mask=live & (address != 0))
        hl.store(dense, [row, d], value, extra_mask=live)
    hl.barrier()
    for r, d in hl.tile([dense.size(0), extra.size(1)], block_size=[1, None]):
        row = r.begin
        hl.store(saved, [row, d], hl.load(extra, [row, d]))
    hl.barrier()
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _two_gathers_project_fn(
    dense: torch.Tensor,
    template: torch.Tensor,
    ptrs: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
    saved: torch.Tensor,
) -> torch.Tensor:
    """Two movers that read at the addresses of one table, each storing into
    an argument: the rows, and the first half of each row again."""
    out = torch.empty(
        (dense.size(0), weight.size(1)), dtype=dense.dtype, device=dense.device
    )
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        address = hl.load(ptrs, [row], extra_mask=live)
        source = hl.stacktensor_like(template, address.to(torch.uint64))
        value = hl.load(source, [d], extra_mask=live & (address != 0))
        hl.store(dense, [row, d], value, extra_mask=live)
    hl.barrier()
    for r, d in hl.tile([dense.size(0), saved.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        address = hl.load(ptrs, [row], extra_mask=live)
        source = hl.stacktensor_like(template, address.to(torch.uint64))
        value = hl.load(source, [d], extra_mask=live & (address != 0))
        hl.store(saved, [row, d], value, extra_mask=live)
    hl.barrier()
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _gather_words_project_fn(
    dense: torch.Tensor,
    template: torch.Tensor,
    ptrs: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
    words: torch.Tensor,
    word: torch.Tensor,
) -> torch.Tensor:
    """The mover of the rows and a mover of 4-byte words, read at the
    addresses of the same table into an argument."""
    out = torch.empty(
        (dense.size(0), weight.size(1)), dtype=dense.dtype, device=dense.device
    )
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        address = hl.load(ptrs, [row], extra_mask=live)
        source = hl.stacktensor_like(template, address.to(torch.uint64))
        value = hl.load(source, [d], extra_mask=live & (address != 0))
        hl.store(dense, [row, d], value, extra_mask=live)
    hl.barrier()
    for r, d in hl.tile([dense.size(0), words.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        address = hl.load(ptrs, [row], extra_mask=live)
        source = hl.stacktensor_like(word, address.to(torch.uint64))
        value = hl.load(source, [d], extra_mask=live & (address != 0))
        hl.store(words, [row, d], value, extra_mask=live)
    hl.barrier()
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _mover_of_a_mover_fn(
    dense: torch.Tensor,
    source: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
    saved: torch.Tensor,
) -> torch.Tensor:
    """The second mover reads the rows the first writes: its task for a row
    cannot run before the first's."""
    out = torch.empty(
        (dense.size(0), weight.size(1)), dtype=dense.dtype, device=dense.device
    )
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        hl.store(saved, [row, d], hl.load(source, [row, d]))
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        hl.store(dense, [row, d], hl.load(saved, [row, d]))
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _reversed_rows_fn(
    dense: torch.Tensor,
    source: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """A mover whose task ``r`` writes another row than ``r``."""
    out = torch.empty(
        (dense.size(0), weight.size(1)), dtype=dense.dtype, device=dense.device
    )
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = dense.size(0) - 1 - r.begin
        hl.store(dense, [row, d], hl.load(source, [row, d]))
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _copy_pair_sum_fn(
    dense: torch.Tensor, twice: torch.Tensor, source: torch.Tensor
) -> torch.Tensor:
    """A mover of two tensors' rows feeding a loop that reads both."""
    out = torch.empty_like(dense)
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        value = hl.load(source, [row, d])
        hl.store(dense, [row, d], value)
        hl.store(twice, [row, d], value * 2)
    for tile in hl.tile(dense.size()):
        out[tile] = dense[tile] + twice[tile]
    return out


def _kernel(fn: Any) -> Kernel[Any]:
    # The index type by name: what the tests read holds under either setting of
    # HELION_INDEX_DTYPE.
    return helion.kernel(
        fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        index_dtype=torch.int32,
    )


_gather_project = _kernel(_gather_project_fn)
_bounded_gather_project = _kernel(_bounded_gather_project_fn)
_slab_gather_project = _kernel(_slab_gather_project_fn)
_copy_project = _kernel(_copy_project_fn)
_copy_copy_project = _kernel(_copy_copy_project_fn)
_gather = _kernel(_gather_fn)
_project = _kernel(_project_fn)
_output_argument = _kernel(_output_argument_fn)
_gather_copy_project = _kernel(_gather_copy_project_fn)
_two_gathers_project = _kernel(_two_gathers_project_fn)
_gather_words_project = _kernel(_gather_words_project_fn)

# One warp per row; rows of FEATURES elements in 16-byte packets.
PRODUCER = {
    "block_sizes": [FEATURES],
    "num_threads": [32],
    "cute_vector_widths": [1, 8],
}
# The second mover of ``_copy_copy_project_fn``: rows of half the elements.
SAVER = PRODUCER | {"block_sizes": [FEATURES // 2]}
# The same warp reading its row through the device address in packets, each
# under the run-time checks of the address.
PACKETS = {
    "block_sizes": [1024],
    "num_threads": [32],
    "cute_vector_widths": [1, 8],
    "cute_lane_layouts": ["blocked", "strided"],
    "cute_pointer_packets": True,
}
_WORKLIST = {
    "block_sizes": [256, 128, 64],
    "pid_type": "persistent_interleaved",
    "tcgen05_cluster_m": 2,
    "tcgen05_cluster_n": 1,
    "tcgen05_ab_stages": 2,
    "tcgen05_acc_stages": 2,
    "tcgen05_c_stages": 2,
    "tcgen05_num_epi_warps": 4,
    "tcgen05_grouped_mode": "worklist_nm",
}
# The rows are operand A, read through one TensorMap over the allocation.
CONSUMER_MN = _WORKLIST | {
    "tcgen05_grouped_worklist_orientation": "mn",
    "tcgen05_grouped_worklist_mma_n": 256,
    "tcgen05_grouped_worklist_source_m_tile": 128,
    "tcgen05_grouped_full_allocation_a": True,
    "tcgen05_grouped_d_shift": True,
}
# The same worklist of a kernel that stores into an argument: the D shift
# asks a fresh output.
CONSUMER_MN_INTO = CONSUMER_MN | {"tcgen05_grouped_d_shift": False}
# The rows are operand A, read through a TensorMap per group.
CONSUMER_MN_GROUPS = _WORKLIST | {
    "tcgen05_grouped_worklist_orientation": "mn",
    "tcgen05_grouped_worklist_mma_n": 224,
    "tcgen05_grouped_worklist_source_m_tile": 256,
    "tcgen05_grouped_full_allocation_a": False,
    "tcgen05_grouped_d_shift": False,
}
# The rows are operand B of the transposed product.
CONSUMER_NM = dict(_WORKLIST)


def _args(
    shape: tuple[int, int, int, int] = (ROWS, FEATURES, GROUPS, WIDTH),
) -> tuple[torch.Tensor, ...]:
    rows, features, groups, width = shape
    return (
        torch.empty((rows, features), dtype=torch.bfloat16),
        torch.empty(features, dtype=torch.bfloat16),
        torch.zeros(rows, dtype=torch.int64),
        torch.zeros(groups + 1, dtype=torch.int64),
        torch.empty((groups, width, features), dtype=torch.bfloat16),
    )


def _save_gate_args(form: str = "idiom") -> tuple[object, ...]:
    """``_gather_save_gate_fn``'s: a buffer that holds the mover's rows and
    the worklist's side by side, and the two integers that place them."""
    dense, template, ptrs, offsets, weight = _args((SAVE_ROWS, FEATURES, GROUPS, WIDTH))
    return (
        dense,
        template,
        ptrs,
        offsets,
        weight,
        torch.empty(SAVE_ELEMENTS, dtype=torch.bfloat16),
        # The mover's base; of 32 bits, the idiom's product is one of 32.
        torch.zeros(
            1,
            dtype=torch.int32
            if form
            in (
                "base of 32 bits",
                "base of 32 bits, rows of 64",
                "divisor past 32 bits",
            )
            else torch.int64,
        ),
        torch.zeros(2, dtype=torch.int64),
        form,
    )


def _slab_args() -> tuple[torch.Tensor, ...]:
    """``_slab_gather_project_fn``'s: the rows are four planes."""
    dense, template, ptrs, offsets, weight = _args()
    edges = torch.zeros(SLAB_PLANES + 1, dtype=torch.int64)
    return dense, template, ptrs, edges, offsets, weight


def _copy_args() -> tuple[torch.Tensor, ...]:
    dense, _template, _ptrs, offsets, weight = _args()
    return dense, torch.empty_like(dense), offsets, weight


# The placed projection binds to whole 256-row tiles.
PLACED_ROWS = 512


def _copy_placed_args() -> tuple[torch.Tensor, ...]:
    dense, _template, _ptrs, _offsets, weight = _args(
        (PLACED_ROWS, FEATURES, GROUPS, WIDTH)
    )
    source = torch.empty_like(dense)
    ends = torch.tensor([-130, 5, 9, 10, 10], dtype=torch.int32)
    routes = torch.full((GROUPS, PLACED_ROWS), -1, dtype=torch.int32)
    owners = torch.full((2, ROWS), -1, dtype=torch.int32)
    first = torch.empty((ROWS, WIDTH), dtype=dense.dtype)
    return dense, source, weight, ends, routes, owners, first, torch.empty_like(first)


def _copy_copy_args(capacity: int = ROWS) -> tuple[object, ...]:
    extra = torch.empty((ROWS, FEATURES // 2), dtype=torch.bfloat16)
    return (*_copy_args(), extra, torch.empty_like(extra), capacity)


def _output_args() -> tuple[torch.Tensor, ...]:
    return (*_args(), torch.empty((ROWS, WIDTH), dtype=torch.bfloat16))


def _gather_copy_args() -> tuple[object, ...]:
    return (*_args(), *_copy_copy_args()[4:6])


# Words a row of ``_gather_words_project_fn``'s second mover holds: four
# 16-byte packets a thread of a warp.
WORDS = 512


def _gather_words_args() -> tuple[object, ...]:
    return (
        *_args(),
        torch.empty((ROWS, WORDS), dtype=torch.int32),
        torch.empty(WORDS, dtype=torch.int32),
    )


def _bind(kernel: Kernel[Any], args: tuple[object, ...]) -> BoundKernel[Any]:
    return kernel._bind_isolated(args)


def _config(
    *,
    warps: int = 4,
    chunk: int = 4,
    rows: int = 1,
    producer: dict[str, object] | None = None,
    consumer: dict[str, object] | None = None,
) -> helion.Config:
    return helion.Config.from_dict(
        {
            "cross_loop_pipeline": "companion",
            WARPS_KEY: warps,
            CHUNK_KEY: chunk,
            ROWS_KEY: rows,
            CONFIGS_KEY: [
                dict(PRODUCER if producer is None else producer),
                dict(CONSUMER_MN if consumer is None else consumer),
            ],
        }
    )


@functools.cache
def _rendered(consumer: str = "mn") -> tuple[str, str, str]:
    """The host module, the joined kernel module and the producer's task
    module of one config, rendered once for the tests that read them."""
    consumers = {"mn": CONSUMER_MN, "groups": CONSUMER_MN_GROUPS, "nm": CONSUMER_NM}
    code = _bind(_gather_project, _args()).to_code(
        _config(consumer=consumers[consumer])
    )
    (joined,) = stage_sources(code)
    (task,) = [
        node.args[0].value
        for node in ast.walk(ast.parse(joined))
        if isinstance(node, ast.Call)
        and ast.unparse(node.func).endswith("code_cache.load")
        and isinstance(node.args[0], ast.Constant)
    ]
    return code, joined, task


def _task_def(task: str) -> ast.FunctionDef:
    """The task function of a producer's task module: its one ``@cute.jit``
    function but the one that says where the idle tasks end."""
    (function,) = [
        node
        for node in ast.parse(task).body
        if isinstance(node, ast.FunctionDef)
        and any(ast.unparse(d) == "cute.jit" for d in node.decorator_list)
        and node.name != companion_device.PRODUCER_IDLE_END
    ]
    return function


def _kernel_def(source: str) -> ast.FunctionDef:
    (kernel,) = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
        and any(ast.unparse(d) == "cute.kernel" for d in node.decorator_list)
    ]
    return kernel


@cpu_render
@pytest.mark.parametrize(
    ("kernel", "args"), [(_gather_project, _args), (_copy_project, _copy_args)]
)
def test_mover_and_worklist_offer_the_pipeline(kernel: Kernel[Any], args: Any) -> None:
    """An explicit barrier (raw addresses need one) and an inferred dependency
    both prove the pair; the default stays the barrier form."""
    bound = _bind(kernel, args())
    spec = bound.config_spec
    state = companion_state_of(spec)
    assert state is not None and state.roots is not None and state.declined is None
    assert state.facts.tasks == ROWS
    (producer,) = state.facts.producers
    assert producer.shared == (CompanionShared("dense", by_row=True),)
    assert spec.cross_loop_pipeline is not None
    assert spec.cross_loop_pipeline.choices == ("barrier", "companion")
    default = spec.default_config()
    assert default.config["cross_loop_pipeline"] == "barrier"
    assert not any("companion" in key for key in default.config)
    assert "companion_state" not in bound.to_code(default)
    # A config that never names the pipeline keeps the barrier form too.
    plain = spec.normalized_config(helion.Config(block_sizes=[32, 32, 16, 256]))
    assert not any("companion" in key for key in plain.config)
    # The roots of this shape have no seeds: their default configs are not
    # known to join, so the search leaves the pipeline to explicit configs.
    assert spec.cross_loop_pipeline.search_choices == ("barrier",)
    assert not any("companion" in key for key in spec._flat_fields())
    assert not any("companion" in str(seed) for seed in spec.compiler_seed_configs)


@cpu_render
def test_offer_is_made_outside_the_compile_environment() -> None:
    """The heuristic's hook is handed the environment and reads no current
    one: outside it the hook proves the same facts and keeps the offer (the
    roots were bound with the arguments the binding had), and a bound kernel
    of one loop reads its seeds again."""
    bound = _bind(_gather_project, _args())
    spec = bound.config_spec
    first = companion_state_of(spec)
    assert first is not None and first.roots is not None
    assert not CompileEnvironment.has_current()
    CuteCompanionPipelineHeuristic.register_facts(
        bound.env, bound.host_function.device_ir
    )
    assert companion_state_of(spec) is first and first.roots is not None
    assert not CompileEnvironment.has_current()
    dense, _template, _ptrs, offsets, weight = _args()
    alone = _bind(_project, (dense, offsets, weight))
    compiler_seed_configs(alone.env, alone.host_function.device_ir)
    assert companion_state_of(alone.config_spec) is None


@cpu_render
def test_roots_are_the_two_loops_as_kernels_of_their_own() -> None:
    """A root's config is the config of the kernel that holds only its loop,
    and the root renders that kernel's device code."""
    state = companion_state_of(_bind(_gather_project, _args()).config_spec)
    assert state is not None and state.roots is not None
    dense, template, ptrs, offsets, weight = _args()
    for root, kernel, args, config in (
        (state.roots.producers[0], _gather, (dense, template, ptrs, offsets), PRODUCER),
        (state.roots.consumer, _project, (dense, offsets, weight), CONSUMER_MN),
    ):
        alone = _bind(kernel, args)
        # A launch of its own ends the blocks that store nothing; a root's program is
        # a part of one.
        assert not root.config_spec.cute_idle_block_sites
        alone.config_spec.cute_idle_block_sites = False
        assert sorted(root.config_spec.default_config().config) == sorted(
            alone.config_spec.default_config().config
        )
        ours = root.to_code(helion.Config.from_dict(config))
        theirs = alone.to_code(helion.Config.from_dict(config))
        assert ast.unparse(_kernel_def(ours)).replace(
            f"_helion_{_gather_project.name}", f"_helion_{kernel.name}"
        ) == ast.unparse(_kernel_def(theirs))


@cpu_render
def test_slices_keep_the_source_lines() -> None:
    state = companion_state_of(_bind(_gather_project, _args()).config_spec)
    assert state is not None
    facts = state.facts
    (mover,) = facts.producers
    producer = mover.source.splitlines()
    consumer = facts.consumer_source.splitlines()
    assert len(producer) == len(consumer)
    kept_by_both = [
        line for line, other in zip(producer, consumer, strict=True) if line and other
    ]
    # The signature and the docstring; every other statement has one owner.
    assert len(kept_by_both) == 8
    assert "hl.barrier()" not in mover.source + facts.consumer_source
    assert "torch.empty" in facts.consumer_source
    assert "torch.empty" not in mover.source
    assert "return out" in facts.consumer_source
    assert "return" not in mover.source


@cpu_render
def test_slices_of_two_kernels_of_one_file_keep_their_lines() -> None:
    """A slice's lines are read by its file name (the source comments, the
    source hash, ``inspect``): the roots of a second kernel of the file leave
    the first kernel's lines under the first kernel's names."""
    first = companion_state_of(_bind(_gather_project, _args()).config_spec)
    assert first is not None and first.roots is not None
    roots = [*first.roots.producers, first.roots.consumer]
    before = [inspect.getsource(root.kernel.fn) for root in roots]
    assert all("def _gather_project_fn(" in source for source in before)
    second = companion_state_of(_bind(_copy_project, _copy_args()).config_spec)
    assert second is not None and second.roots is not None
    others = [*second.roots.producers, second.roots.consumer]
    names = [inspect.getsourcefile(root.kernel.fn) for root in (*roots, *others)]
    assert len(set(names)) == 4
    assert all(
        name is not None and os.path.basename(name) == os.path.basename(__file__)
        for name in names
    )
    assert [inspect.getsource(root.kernel.fn) for root in roots] == before
    assert all(
        "def _copy_project_fn(" in inspect.getsource(root.kernel.fn) for root in others
    )


@functools.cache
def _seeded_gather_gate(activation: str) -> BoundKernel[Any]:
    return _bind(_kernel(_gather_gate_fn), (*_args(SEEDED), activation))


@cpu_render
def test_gated_companion_reaches_the_initial_population() -> None:
    # This gather and gate has over 100 collective matmul seeds. They use
    # the barrier pipeline, which cannot split the reshaped accumulator.
    bound = _seeded_gather_gate("swiglu")
    search = ConfigGeneration(bound.config_spec)
    profile = get_effort_profile("full").lfbo_pattern_search
    assert profile is not None
    population = search.random_population_flat(profile.initial_population)
    assert population[0] == search.default_flat()
    expected = [
        seed
        for _, seed in search.seed_flat_config_pairs()
        if seed.config["cross_loop_pipeline"] == "companion"
    ]
    joined = [
        seed
        for seed in map(search.unflatten, population)
        if seed.config["cross_loop_pipeline"] == "companion"
    ]
    assert joined and joined == expected
    (source,) = stage_sources(bound.to_code(joined[0]))
    assert "_helion_companion_producer._helion_companion_task(" in source


@cpu_render
def test_pipeline_is_seeded_from_the_roots() -> None:
    bound = _bind(_gather_project, _args(SEEDED))
    spec = bound.config_spec
    seeds = [
        seed
        for seed in spec.compiler_seed_configs
        if seed.config.get("cross_loop_pipeline") == "companion"
    ]
    # A search starts from every tile of the worklist (its first seed of each,
    # in the order of the worklist's seeds) with the producer's first form,
    # and from one other form of the producer with the first tile: the lists
    # are its only way from tile to tile.
    pairs = [seed.config[CONFIGS_KEY] for seed in seeds]
    tiles = [
        (
            consumer["tcgen05_grouped_worklist_source_m_tile"],
            consumer["tcgen05_grouped_worklist_mma_n"],
        )
        for _, consumer in pairs
    ]
    assert len(seeds) <= SEEDS_MAX
    assert len(set(tiles[:-1])) == len(tiles) - 1 and tiles[-1] == tiles[0]
    assert {rows for rows, _ in tiles} == {128, 256}
    assert all(producer == pairs[0][0] for producer, _ in pairs[:-1])
    assert pairs[-1][0] != pairs[0][0] and pairs[-1][1] == pairs[0][1]
    state = companion_state_of(spec)
    assert state is not None
    every = seed_root_configs(state, limit=1 << 20)
    assert every[: len(pairs)] == pairs and len(every) > len(pairs)
    assert seed_root_configs(state, limit=2) == pairs[:2]
    for seed in seeds:
        assert spec.normalized_config(seed) == seed
        producer, consumer = seed.config[CONFIGS_KEY]
        # One warp per task and one tile along the row, its bounds proven
        # from the launch (this producer's config spec takes the knob).
        assert producer["num_threads"] == [32]
        assert producer["block_sizes"] == [SEEDED[1]]
        assert producer["cute_proven_bounds"] is True
        # The worklist walks the rows in order: row tiles by column tiles,
        # a row tile's column tiles first.  A task has no launch of its own
        # to depend on; the worklist keeps its seed's choice.
        assert consumer["tcgen05_grouped_worklist_orientation"] == "mn"
        assert consumer["tcgen05_l2_swizzle_size"] == 32
        assert producer["cute_pdl"] is False and consumer["cute_pdl"] is True
    assert "companion_state" in stage_sources(bound.to_code(seeds[0]))[0]
    # The default stays the barrier form. The search takes the pipeline,
    # its knobs and the seeded pairs followed by their other column panels.
    assert spec.default_config().config["cross_loop_pipeline"] == "barrier"
    fields = spec._flat_fields()
    assert fields["cross_loop_pipeline"].search_choices is None
    assert {WARPS_KEY, CHUNK_KEY, ROWS_KEY, CONFIGS_KEY} <= set(fields)
    assert list(fields[CONFIGS_KEY].choices) == pairs + state.panel_choices
    # A config that names only the pipeline is the first seed.
    assert spec.normalized_config({"cross_loop_pipeline": "companion"}) == seeds[0]
    # What a search overrides in every config it overrides in the roots' too.
    overridden = helion.kernel(
        _gather_project_fn,
        backend="cute",
        static_shapes=True,
        index_dtype=torch.int32,
        autotune_config_overrides={"cute_pdl": False},
    )
    pairs = [
        seed.config[CONFIGS_KEY]
        for seed in _bind(overridden, _args(SEEDED)).config_spec.compiler_seed_configs
        if seed.config.get("cross_loop_pipeline") == "companion"
    ]
    assert len(pairs) == len(seeds)
    assert all(root["cute_pdl"] is False for pair in pairs for root in pair)
    # The kernel's own key reads what the launch is: the worklist's choice,
    # and under the override an ordinary launch.
    assert all(seed.config["cute_pdl"] is True for seed in seeds)
    assert spec.default_config().config["cute_pdl"] is False
    assert not any(
        seed.config["cute_pdl"]
        for seed in _bind(overridden, _args(SEEDED)).config_spec.compiler_seed_configs
        if seed.config.get("cross_loop_pipeline") == "companion"
    )
    # An override of a knob no root has (the pipeline's own, a knob of the
    # launch) stays the owner's: the roots keep their seeds, and a search
    # that is told the pipeline starts from the pipeline's lists alone.
    told = {"cross_loop_pipeline": "companion", "cute_pdl": False, ROWS_KEY: 2}
    fixed = helion.kernel(
        _gather_project_fn,
        backend="cute",
        static_shapes=True,
        index_dtype=torch.int32,
        autotune_config_overrides=told,
    )
    fixed_spec = _bind(fixed, _args(SEEDED)).config_spec
    assert [
        seed.config[CONFIGS_KEY]
        for seed in fixed_spec.compiler_seed_configs
        if seed.config.get("cross_loop_pipeline") == "companion"
    ] == pairs
    assert len(fixed_spec.compiler_seed_configs) > len(pairs)
    transferred = ConfigGeneration(fixed_spec, overrides=told).seed_flat_config_pairs()
    assert [config.config[CONFIGS_KEY] for _, config in transferred] == pairs
    # ... and a knob of the launch the settings fix is every start config's.
    assert all(config.config[ROWS_KEY] == 2 for _, config in transferred)
    # A list holds each root's seed as a search of the root alone tries it.
    # The worklist's seeds name ``num_warps`` and ``num_stages``, which are no
    # fields of its search: no config that search decodes names them, and no
    # list does.  But for the panel a list's worklist is then a config the
    # worklist's own search starts from, and a config that is one of those is
    # a list's worklist key for key.
    state = companion_state_of(spec)
    assert state is not None and state.roots is not None
    worklist = state.roots.consumer
    assert any(
        "num_warps" in seed.config and "num_stages" in seed.config
        for seed in worklist.config_spec.compiler_seed_configs
    )
    alone = ConfigGeneration(worklist.config_spec)
    starts = [config for _, config in alone.seed_flat_config_pairs()]
    for *_, consumer in every:
        assert "num_warps" not in consumer and "num_stages" not in consumer
        assert any(
            alone.canonicalize_flat(alone.flatten(helion.Config.from_dict(tried)))[1]
            in starts
            for tried in (consumer, {**consumer, "tcgen05_l2_swizzle_size": 1})
        )
    # A warp's lanes.  The mover's seeds spread a row over the threads of a
    # kernel of its own, a packet a thread (128 threads of 8-byte packets
    # among them), most with a cache policy for the loads, and none
    # names the knob a search sets on the configs it decodes.  A companion
    # warp reads the 16-byte packets of the device address, strided by its
    # threads, and in the first form loads the packets a thread holds (512
    # elements: two) ahead of its stores; the other form the search starts
    # from differs by the loads.
    mover = state.roots.producers[0]
    own = [seed.config for seed in mover.config_spec.compiler_seed_configs]
    assert not any(
        "cute_pointer_packets" in seed or "cute_lane_unroll" in seed for seed in own
    )
    assert (128, 4) in {
        (seed["num_threads"][0], seed["cute_vector_widths"][1]) for seed in own
    }
    assert any("load_eviction_policies" in seed for seed in own)
    first, other = (seeds[index].config[CONFIGS_KEY][0] for index in (0, -1))
    assert first["cute_vector_widths"] == [1, 8]
    assert first["cute_lane_layouts"] == ["blocked", "strided"]
    assert first["cute_pointer_packets"] is True and first["cute_lane_unroll"] == 2
    # The packets take no cache policy, nor the load forms a search opens for
    # the policy of a seed.
    assert not {
        "load_eviction_policies",
        "cute_wide_packet_hints",
        "cute_scalar_load_hints",
    } & {*first}
    assert other == {
        key: value for key, value in first.items() if key != "cute_lane_unroll"
    }
    packets = _producer_forms(mover, PRODUCER | {"cute_vector_widths": [1, 2]})
    assert [form.get("cute_lane_unroll") for form in packets] == [2, None]
    for form in packets:
        assert form["num_threads"] == [32] and form["block_sizes"] == [SEEDED[1]]
        assert form["cute_proven_bounds"] is True
        assert form["cute_pointer_packets"] is True
        assert form["cute_vector_widths"] == [1, 8]
        assert form["cute_lane_layouts"] == ["blocked", "strided"]
    # A config keeps the layouts it names; lanes of single elements have no
    # packets, of the address or to stride.
    blocked = PRODUCER | {"cute_lane_layouts": ["blocked", "blocked"]}
    assert [form["cute_lane_layouts"] for form in _producer_forms(mover, blocked)] == [
        ["blocked", "blocked"]
    ] * 2
    (plain,) = _producer_forms(mover, PRODUCER | {"cute_vector_widths": [1, 1]})
    assert not {"cute_pointer_packets", "cute_lane_layouts", "cute_lane_unroll"} & {
        *plain
    }
    assert plain["cute_proven_bounds"] is True
    # A mover that reads no device address strides its packets all the same,
    # and keeps the loads of its seed.
    copier = companion_state_of(_bind(_copy_project, _copy_args()).config_spec)
    assert copier is not None and copier.roots is not None
    (copied,) = _producer_forms(copier.roots.producers[0], PRODUCER)
    assert copied["cute_lane_layouts"] == ["blocked", "strided"]
    assert "cute_pointer_packets" not in copied and "cute_lane_unroll" not in copied
    # A root whose config spec refuses the knob keeps its form without it.
    with patch.object(mover.config_spec, "cute_proven_bounds_enabled", False):
        unproven = _producer_forms(mover, PRODUCER)
    assert unproven == [
        {key: value for key, value in form.items() if key != "cute_proven_bounds"}
        for form in packets
    ]
    # A consumer seed keeps the panel it names, and the order it has where
    # the worklist takes no panel (here: the N,M orientation).
    consumer = state.roots.consumer
    named = _row_ordered(consumer, CONSUMER_MN | {"tcgen05_l2_swizzle_size": 4})
    assert named["tcgen05_l2_swizzle_size"] == 4
    assert _row_ordered(consumer, CONSUMER_MN)["tcgen05_l2_swizzle_size"] == 32
    assert _row_ordered(consumer, CONSUMER_NM) == CONSUMER_NM


@cpu_render
@pytest.mark.parametrize("panel", [1, 16])
def test_companion_keeps_a_fixed_worklist_panel(panel: int) -> None:
    key = "tcgen05_l2_swizzle_size"
    overrides: dict[str, object] = {key: panel, "cute_pdl": False}
    kernel = helion.kernel(
        _gather_project_fn,
        backend="cute",
        static_shapes=True,
        index_dtype=torch.int32,
        autotune_config_overrides=overrides,
    )
    spec = _bind(kernel, _args((*SEEDED[:3], 4096))).config_spec
    choices = spec._flat_fields()[CONFIGS_KEY].choices
    assert choices and all(consumer[key] == panel for _, consumer in choices)
    search = ConfigGeneration(spec, overrides=overrides)
    joined = [
        config.config[CONFIGS_KEY]
        for _, config in search.seed_flat_config_pairs()
        if config.config["cross_loop_pipeline"] == "companion"
    ]
    assert joined == list(choices)
    # An existing config is still usable as given. As a seed it must take
    # the same fixed panel as the compiler seeds, without changing the donor.
    roots = copy.deepcopy(joined[0])
    roots[-1][key] = 32
    roots[-1]["cute_pdl"] = True
    donor = spec.normalized_config(
        {"cross_loop_pipeline": "companion", CONFIGS_KEY: roots}
    )
    ((flat, transferred),) = search.user_seed_flat_config_pairs([donor])
    assert transferred.config[CONFIGS_KEY] == joined[0]
    assert transferred.config["cute_pdl"] is False
    assert not any(root["cute_pdl"] for root in transferred.config[CONFIGS_KEY])
    assert search.unflatten(flat) == search.layer_overrides(donor) == transferred
    assert donor.config[CONFIGS_KEY][-1][key] == 32
    assert donor.config[CONFIGS_KEY][-1]["cute_pdl"] is donor.config["cute_pdl"] is True
    # A fixed list of roots is a second constraint, not a seed to replace.
    fixed = {"cross_loop_pipeline": "companion", CONFIGS_KEY: roots}
    for option in ({key: panel}, {"cute_pdl": False}):
        conflict = ConfigGeneration(spec, overrides={**fixed, **option})
        with pytest.raises(InvalidConfig, match=CONFIGS_KEY):
            conflict.layer_overrides(donor)
        assert not conflict.user_seed_flat_config_pairs([donor])
    matching = ConfigGeneration(spec, overrides={**overrides, CONFIGS_KEY: joined[0]})
    assert matching.layer_overrides(donor) == transferred
    # The other orientation supports only the unpaneled order.
    other = spec.normalized_config(_config(consumer=CONSUMER_NM))
    assert bool(search.user_seed_flat_config_pairs([other])) == (panel == 1)


@cpu_render
def test_companion_keeps_an_adaptive_worklist_panel() -> None:
    alternate = "tcgen05_grouped_l2_swizzle_alternate"
    ratio = "tcgen05_grouped_l2_swizzle_mn_ratio"
    overrides: dict[str, object] = {
        "cross_loop_pipeline": "companion",
        alternate: 4,
        ratio: 1,
    }
    kernel = helion.kernel(
        _gather_project_fn,
        backend="cute",
        static_shapes=True,
        index_dtype=torch.int32,
        autotune_config_overrides=overrides,
    )
    bound = _bind(kernel, _args(SEEDED))
    spec = bound.config_spec
    starts = [
        seed.config[CONFIGS_KEY]
        for seed in spec.compiler_seed_configs
        if seed.config.get("cross_loop_pipeline") == "companion"
    ]
    assert starts and all((c[alternate], c[ratio]) == (4, 1) for _, c in starts)
    search = ConfigGeneration(spec, overrides=overrides)
    assert [c.config[CONFIGS_KEY] for _, c in search.seed_flat_config_pairs()] == starts

    roots = copy.deepcopy(starts[0])
    roots[-1].update({alternate: 8, ratio: 2})
    donor = spec.normalized_config(
        {"cross_loop_pipeline": "companion", CONFIGS_KEY: roots}
    )
    ((flat, transferred),) = search.user_seed_flat_config_pairs([donor])
    assert transferred.config[CONFIGS_KEY] == starts[0]
    assert search.unflatten(flat) == search.layer_overrides(donor) == transferred
    assert donor.config[CONFIGS_KEY] == roots
    (source,) = stage_sources(bound.to_code(transferred))
    assert "tcgen05_grouped_panel_choice_m_clusters" in source

    fixed = ConfigGeneration(spec, overrides={**overrides, CONFIGS_KEY: roots})
    with pytest.raises(InvalidConfig, match=CONFIGS_KEY):
        fixed.layer_overrides(donor)
    assert not fixed.user_seed_flat_config_pairs([donor])
    matching = ConfigGeneration(spec, overrides={**overrides, CONFIGS_KEY: starts[0]})
    assert matching.layer_overrides(donor) == transferred


@cpu_render
def test_companion_transfer_keeps_the_producer_warp() -> None:
    # These are settings of the standalone loops. A companion producer
    # still holds the entire row in one warp, with its own packet layout.
    overrides: dict[str, object] = {
        "cross_loop_pipeline": "companion",
        "num_threads": [64],
        "block_sizes": [SEEDED[1] // 2],
        "load_eviction_policies": "first",
        "cute_proven_bounds": False,
        "cute_lane_unroll": 1,
    }
    kernel = helion.kernel(
        _gather_project_fn,
        backend="cute",
        static_shapes=True,
        index_dtype=torch.int32,
        autotune_config_overrides=overrides,
    )
    bound = _bind(kernel, _args(SEEDED))
    spec = bound.config_spec
    expected = [
        seed.config[CONFIGS_KEY]
        for seed in spec.compiler_seed_configs
        if seed.config.get("cross_loop_pipeline") == "companion"
    ]
    search = ConfigGeneration(spec, overrides=overrides)
    seeds = [config for _, config in search.seed_flat_config_pairs()]
    assert [config.config[CONFIGS_KEY] for config in seeds] == expected
    producer, _ = expected[0]
    assert producer["num_threads"] == [32]
    assert producer["block_sizes"] == [SEEDED[1]]
    assert producer["cute_proven_bounds"]
    assert "load_eviction_policies" not in producer
    assert producer["cute_lane_unroll"] > 1
    (source,) = stage_sources(bound.to_code(seeds[0]))
    assert "_helion_companion_producer._helion_companion_task(" in source


@cpu_render
def test_a_search_takes_an_alias_guard_only_where_it_is_told() -> None:
    """A mover that reads at addresses beside a worklist that stores into a
    tensor of the caller's: only the launch's comparison of the addresses
    keeps the two apart, and it compares virtual addresses (one buffer mapped
    at two of them compares apart).  The pipeline stays a choice of such a
    kernel, a config that names it is taken, and a search keeps the barrier
    form unless the kernel's settings name the pipeline.  A kernel whose
    worklist stores what the kernel allocates is searched as before."""
    rows, features, _groups, width = SEEDED
    args = (*_args(SEEDED), torch.empty((rows, width), dtype=torch.bfloat16))

    def searched(overrides: dict[str, object]) -> tuple[Any, list[object], bool]:
        kernel = helion.kernel(
            _output_argument_fn,
            backend="cute",
            static_shapes=True,
            index_dtype=torch.int32,
            autotune_config_overrides=overrides,
        )
        spec = _bind(kernel, args).config_spec
        state = companion_state_of(spec)
        assert state is not None and state.roots is not None
        assert state.facts.addresses and seed_root_configs(state)
        assert spec.cross_loop_pipeline is not None
        assert spec.cross_loop_pipeline.choices == ("barrier", "companion")
        seeds = [
            seed.config[CONFIGS_KEY]
            for seed in spec.compiler_seed_configs
            if seed.config.get("cross_loop_pipeline") == "companion"
        ]
        return spec, seeds, CONFIGS_KEY in spec._flat_fields()

    spec, seeds, knobs = searched({})
    assert spec.cross_loop_pipeline.search_choices == ("barrier",)
    assert seeds == [] and not knobs
    # A config that names the pipeline is the first list of the roots' seeds,
    # with the guard.
    state = companion_state_of(spec)
    assert state is not None
    named = spec.normalized_config({"cross_loop_pipeline": "companion"})
    assert named.config[CONFIGS_KEY] == seed_root_configs(state)[0]
    spec, seeds, knobs = searched({"cross_loop_pipeline": "companion"})
    assert spec.cross_loop_pipeline.search_choices is None
    assert seeds == seed_root_configs(companion_state_of(spec)) and knobs
    # No address table without a store into a tensor of the caller's.
    plain = _bind(_gather_project, _args(SEEDED)).config_spec
    state = companion_state_of(plain)
    assert state is not None and not state.facts.addresses
    assert plain.cross_loop_pipeline is not None
    assert plain.cross_loop_pipeline.search_choices is None
    # Two roots' windows of one tensor have the guard without an address
    # (the mover's rows come from a tensor): a search is told there too.
    for overrides, unsearched in (
        ({}, True),
        ({"cross_loop_pipeline": "companion"}, False),
    ):
        kernel = helion.kernel(
            _gather_save_gate_fn,
            backend="cute",
            static_shapes=True,
            index_dtype=torch.int32,
            autotune_config_overrides=overrides,
        )
        spec = _bind(kernel, _save_gate_args("rows of a tensor")).config_spec
        state = companion_state_of(spec)
        assert state is not None and state.roots is not None
        assert state.facts.windows and not state.facts.addresses
        assert state.unsearched is unsearched
        assert spec.cross_loop_pipeline is not None
        assert spec.cross_loop_pipeline.choices == ("barrier", "companion")
        if unsearched:
            assert spec.cross_loop_pipeline.search_choices == ("barrier",)
            assert CONFIGS_KEY not in spec._flat_fields()


@cpu_render
def test_companion_search_can_split_wide_column_panels() -> None:
    # A panel of 16 tiles of 224 columns covers 3,200 columns in one
    # sweep and needs a second for 3,712. Both can share one search.
    args = _args((*SEEDED[:3], 3712))
    bound = _bind(_gather_project, args)
    spec = bound.config_spec
    other = _bind(_gather_project, _args((*SEEDED[:3], 3200))).config_spec
    assert spec.structural_fingerprint() == other.structural_fingerprint()
    key = "tcgen05_l2_swizzle_size"
    starts = [
        seed.config[CONFIGS_KEY]
        for seed in spec.compiler_seed_configs
        if seed.config.get("cross_loop_pipeline") == "companion"
    ]
    assert all(consumer[key] == 32 for _, consumer in starts)
    extra = [[producer, {**consumer, key: 16}] for producer, consumer in starts]
    field = spec._flat_fields()[CONFIGS_KEY]
    assert list(field.choices) == starts + extra
    pair = next(
        pair for pair in extra if pair[-1]["tcgen05_grouped_worklist_mma_n"] == 224
    )
    config = spec.normalized_config(
        {"cross_loop_pipeline": "companion", CONFIGS_KEY: pair}
    )
    search = ConfigGeneration(spec)
    assert search.unflatten(search.flatten(config)) == config
    (joined,) = stage_sources(bound.to_code(config))
    assert "tcgen05_grouped_panel_tail_index" in joined
    fixed = helion.kernel(
        _gather_project_fn,
        backend="cute",
        static_shapes=True,
        index_dtype=torch.int32,
        autotune_config_overrides={key: 32},
    )
    fields = _bind(fixed, args).config_spec._flat_fields()
    assert list(fields[CONFIGS_KEY].choices) == starts


@cpu_render
def test_a_worklist_starts_from_every_tile_on_the_warp_groups_its_seeds_name() -> None:
    """A worklist whose program outlasts its tile's matmul (SiTU: two
    hyperbolic tangents an output) is seeded on one group of epilogue warps
    and, a twin of each tile's first seed, on two.  The joined search moves
    the worklist between the lists and has no other way to the groups: the
    twins are tiles of their own, and every tile starts, however many they
    are.  A program of one exponential has no twin."""

    def started(activation: str) -> tuple[BoundKernel[Any], list[helion.Config]]:
        bound = _seeded_gather_gate(activation)
        return bound, [
            seed
            for seed in bound.config_spec.compiler_seed_configs
            if seed.config.get("cross_loop_pipeline") == "companion"
        ]

    def tiles(seeds: list[helion.Config]) -> list[tuple[object, ...]]:
        return [
            (
                consumer["tcgen05_grouped_worklist_source_m_tile"],
                consumer["tcgen05_grouped_worklist_mma_n"],
                consumer["tcgen05_ab_stages"],
                consumer.get("tcgen05_epi_warp_groups", 1),
            )
            for *_, consumer in (seed.config[CONFIGS_KEY] for seed in seeds)
        ]

    _, cheap = started("swiglu")
    bound, seeds = started("situ")
    one = tiles(cheap)
    # Every tile and the mover's other form with the first.
    count = len(one) - 1
    assert len(set(one[:count])) == count and one[-1] == one[0]
    assert all(groups == 1 for *_, groups in one)
    assert tiles(seeds) == [
        *one[:count],
        *((rows, columns, stages, 2) for rows, columns, stages, _ in one[:count]),
        one[0],
    ]
    assert len(seeds) > SEEDS_MAX
    # But for the groups a twin is its tile's list, and both are joined kernels.
    key = "tcgen05_epi_warp_groups"
    first, twin = (seed.config[CONFIGS_KEY] for seed in (seeds[0], seeds[count]))
    assert twin[0] == first[0]
    assert twin[1] == {**first[1], key: 2} and key not in first[1]
    groups = "tcgen05_epi_group = tcgen05_warp_idx // cutlass.Int32(4)"
    for seed, on_two in ((seeds[0], False), (seeds[count], True)):
        assert bound.config_spec.normalized_config(seed) == seed
        (joined,) = stage_sources(bound.to_code(seed))
        assert "_helion_companion_producer._helion_companion_task(" in joined
        assert (groups in joined) == on_two
    # Each tile and warp group keeps its place ahead of the panel alternatives.
    fields = bound.config_spec._flat_fields()
    state = companion_state_of(bound.config_spec)
    assert state is not None
    assert (
        list(fields[CONFIGS_KEY].choices)
        == [seed.config[CONFIGS_KEY] for seed in seeds] + state.panel_choices
    )


@cpu_render
def test_a_warps_packet_is_what_one_load_carries() -> None:
    """A mover of 4-byte words read through device addresses beside the mover
    of the rows: a warp's packets are 16 bytes of each, four words and eight
    BF16 elements, whatever lanes a config sized for a kernel of its own
    (the seeds' and narrower ones) and whatever cache policy it names for
    its loads.  Its first form loads the packets a thread holds ahead of its
    stores.  A packet of eight words is two loads under a test of their
    overlap, which the task passes do not read: its task keeps one load in
    flight and does not say where its idle tasks end."""
    bound = _bind(_gather_words_project, _gather_words_args())
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.roots is not None and state.declined is None
    forms = []
    for mover, elements, held in zip(
        state.roots.producers, (8, 4), (None, WORDS // (4 * 32)), strict=True
    ):
        own = [seed.config for seed in mover.config_spec.compiler_seed_configs]
        assert any("load_eviction_policies" in seed for seed in own)
        sized = [
            {**seed, "cute_vector_widths": [1, width]}
            for seed in own
            for width in {seed["cute_vector_widths"][1], 2, elements // 2}
        ]
        seeded = [form for seed in sized for form in _producer_forms(mover, seed)]
        for form in seeded:
            assert form["cute_vector_widths"] == [1, elements]
            assert form["cute_lane_layouts"] == ["blocked", "strided"]
            assert form["cute_pointer_packets"] is True
            assert "load_eviction_policies" not in form
        # A row of 256 BF16 elements is one packet a thread: one form.
        assert {form.get("cute_lane_unroll") for form in seeded} == {held, None}
        assert seeded[0].get("cute_lane_unroll") == held
        forms.append(seeded[0])
    assert forms[1]["cute_lane_unroll"] == 4

    def words_task(words: dict[str, object]) -> str:
        config = helion.Config.from_dict(
            {
                "cross_loop_pipeline": "companion",
                CONFIGS_KEY: [forms[0], words, dict(CONSUMER_MN)],
            }
        )
        (joined,) = stage_sources(bound.to_code(config))
        _, task = [
            node.value.args[0].value
            for node in ast.parse(joined).body
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func).endswith("code_cache.load")
            and isinstance(node.value.args[0], ast.Constant)
        ]
        return task

    task = words_task(forms[1])
    assert task.count("lane_1_loads.append(cute.arch.load(") == 1
    assert "for lane_1_copy in cutlass.range_constexpr(4):" in task
    assert companion_device.PRODUCER_IDLE_END in task
    wide = words_task(forms[1] | {"cute_vector_widths": [1, 8]})
    assert "lane_1_loads" not in wide and wide.count("cute.arch.load(") == 2
    assert ".toint() - " in wide
    assert companion_device.PRODUCER_IDLE_END not in wide


@cpu_render
def test_a_row_is_one_task_in_a_process_of_several_ranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A block's largest size follows the ranks of the process
    (``BlockSizeSpec`` under torch.distributed: the axis divided by the world
    size), and a companion task is a whole row in every process.  The lists
    of a process of two ranks are those of a search's own process, and a
    config that names the pipeline alone, whose roots are the first list,
    renders there with a task a row."""

    class TwoRanks:
        """What a block size asks of torch.distributed."""

        @staticmethod
        def is_initialized() -> bool:
            return True

        @staticmethod
        def get_world_size(*args: object, **kwargs: object) -> int:
            return 2

    def lists_of(
        bound: BoundKernel[Any],
    ) -> tuple[int, list[list[dict[str, object]]]]:
        state = companion_state_of(bound.config_spec)
        assert state is not None and state.roots is not None
        (producer,) = state.roots.producers
        (item,) = producer.config_spec.block_sizes
        return item.dim_max_size, seed_root_configs(state)

    rows, features = SEEDED[:2]
    largest, own = lists_of(_bind(_gather_project, _args(SEEDED)))
    assert largest == features
    assert {tuple(roots[0]["block_sizes"]) for roots in own} == {(features,)}
    monkeypatch.setattr(config_spec, "dist", TwoRanks)
    bound = _bind(_gather_project, _args(SEEDED))
    largest, ranked = lists_of(bound)
    assert largest == features // 2
    assert ranked == own
    alone = helion.Config(cross_loop_pipeline="companion")
    (joined,) = stage_sources(bound.to_code(alone))
    assert f"tasks={rows}," in joined


@cpu_render
def test_search_moves_between_the_pipelines() -> None:
    """Random points of the search surface: a config of the pipeline keeps
    its knobs and the kernel's own knobs at their defaults (configs that
    differ only there are one config) but for the one that says what the
    launch is, any other config keeps none of the pipeline's, and each is its
    own flat encoding."""
    bound = _bind(_gather_project, _args(SEEDED))
    spec = bound.config_spec
    generation = ConfigGeneration(spec)
    defaults = spec.default_config().config
    # A config of the pipeline has no private grid counter: the knob is
    # offered under a cooperative barrier schedule, and its ``False`` is
    # dropped where it is not.
    own_defaults = {
        key: value for key, value in defaults.items() if key != GRID_INIT_KEY
    }
    state = random.getstate()
    random.seed(7)
    try:
        configs = [generation.unflatten(generation.random_flat()) for _ in range(96)]
    finally:
        random.setstate(state)
    joined = [
        config
        for config in configs
        if config.config["cross_loop_pipeline"] != "barrier"
    ]
    assert 16 <= len(joined) <= 80
    for config in configs:
        assert generation.unflatten(generation.flatten(config)) == config
        if config in joined:
            # The launch is the worklist's: a dependent where its config says
            # so, which the kernel's own ``cute_pdl`` then reads.
            assert {
                key: value
                for key, value in config.config.items()
                if key not in COMPANION_KEYS
            } == own_defaults | {
                "cross_loop_pipeline": "companion",
                "cute_pdl": config.config[CONFIGS_KEY][-1]["cute_pdl"],
            }
        else:
            assert not COMPANION_KEYS & set(config.config)
    assert "companion_state" in stage_sources(bound.to_code(joined[0]))[0]
    # Roots that no seed names are a config of the pipeline all the same, and
    # a search starts from it where its caller gives it as a seed
    # (``autotune_seed_configs``): the way the winners of searches of the
    # roots alone enter the search of the joined kernel.
    roots = copy.deepcopy(joined[0].config[CONFIGS_KEY])
    roots[0]["cute_lane_unroll"] = 4
    assert roots not in list(spec._flat_fields()[CONFIGS_KEY].choices)
    named = spec.normalized_config(
        {"cross_loop_pipeline": "companion", WARPS_KEY: 2, CONFIGS_KEY: roots}
    )
    assert named.config[CONFIGS_KEY] == roots
    ((flat, seeded),) = generation.user_seed_flat_config_pairs([named])
    assert seeded == named and generation.unflatten(flat) == named
    # A key the kernel does not accept is still reported.
    with pytest.raises(InvalidConfig, match="cute_companion_warp'"):
        spec.normalized_config(
            {"cross_loop_pipeline": "companion", "cute_companion_warp": 4}
        )


@cpu_render
def test_one_launch_joins_the_roots() -> None:
    code, joined, task = _rendered()
    kernel = _kernel_def(joined)
    parameters = [argument.arg for argument in kernel.args.args]
    # The consumer's launch arguments, the producer's, the state, then the
    # arguments the launcher builds from the consumer's plans.
    assert parameters[:4] == ["offsets", "dense", "weight", "out"]
    assert parameters[4:8] == [f"companion_arg_{i}" for i in range(3)] + [
        "companion_state"
    ]
    assert parameters[8].startswith("tcgen05_")
    body = ast.unparse(kernel)
    assert "setmaxregister" not in body
    # The wait comes before the tile's first operand load.
    assert body.index("companion_wait_done") < body.index("gA_tma = ")
    assert body.index("gA_tma = ") < body.index("companion_ticket")
    # A task is the producer's kernel with the companion's task as its
    # program id.
    assert "_helion_companion_task = _helion__gather_project_fn" in task
    assert "@cute.jit" in task and "@cute.kernel" not in task
    assert "block_idx" not in ast.unparse(_task_def(task))
    # Its threads are the lanes of a companion warp, in a block of any shape.
    assert "thread_idx" not in task
    assert "cutlass.Int32(cute.arch.lane_idx()) * 8" in ast.unparse(_task_def(task))
    # ... and the launch state's address as its anchor.
    assert [argument.arg for argument in _task_def(task).args.args] == [
        "_helion_companion_pid",
        "_helion_companion_anchor",
        "offsets",
        "ptrs",
        "dense",
    ]
    assert (
        "_helion_companion_producer._helion_companion_task(companion_task, "
        "companion_addr, companion_arg_0, companion_arg_1, companion_arg_2)" in body
    )
    assert code.count("PyCodeCache.load") == 1


@cpu_render
def test_task_names_its_thread_as_a_lane() -> None:
    """The producer's kernel has one warp a block, so its thread is
    ``thread_idx()[0]``; a companion warp is 32 threads of a block of any
    shape, where only the lane index names them 0 to 31."""
    state = companion_state_of(_bind(_gather_project, _args()).config_spec)
    assert state is not None and state.roots is not None
    alone = state.roots.producers[0].to_code(helion.Config.from_dict(PRODUCER))
    thread = "cute.arch.thread_idx()[0]"
    assert thread in alone
    task, _ = producer_task_module(alone, _gather_project.name, ROWS)
    assert "thread_idx" not in task
    assert task.count("cute.arch.lane_idx()") == alone.count(thread)
    # Another coordinate of the thread is not a lane.
    with pytest.raises(BackendUnsupported, match="not its lane"):
        producer_task_module(
            alone.replace(thread, "cute.arch.thread_idx()[1]"),
            _gather_project.name,
            ROWS,
        )
    # What a task cannot use, no function of its module may: a helper runs
    # on the companion warp too, where the block is the worklist's.
    kernel = alone.index("@cute.kernel\n")
    helper = (
        "@cute.jit\n"
        "def _block_of_the_task():\n"
        "    return cute.arch.block_idx()[1]\n\n\n"
    )
    with pytest.raises(
        BackendUnsupported, match=r"module uses cute\.arch\.block_idx, which a task"
    ):
        producer_task_module(
            alone[:kernel] + helper + alone[kernel:], _gather_project.name, ROWS
        )


@cpu_render
def test_host_launches_once_with_both_roots_arguments() -> None:
    code, _joined, _task = _rendered()
    namespace: dict[str, Any] = {}
    exec(code, namespace)
    args = _args()
    launches = []
    state = torch.zeros(4, dtype=torch.int32)
    with patch.object(companion_launch, "companion_state", return_value=state):
        out = namespace[_gather_project.name](
            *args,
            _launcher=lambda kernel, grid, *operands, **kwargs: launches.append(
                (kernel, grid, operands, kwargs)
            ),
        )
    ((kernel, grid, operands, kwargs),) = launches
    dense, _template, ptrs, offsets, weight = args
    assert kwargs == {
        "block": (32, 8 + 4, 1),
        "cute_compile_options": f"--ptxas-options='{TCGEN05_PERSISTENT_PTXAS_OPTIONS}'",
    }
    assert len(grid) == 3
    assert [id(x) for x in operands] == [
        id(x) for x in (offsets, dense, weight, out, offsets, ptrs, dense, state)
    ]
    assert out.shape == (ROWS, WIDTH)
    assert kernel is namespace[_gather_project.name]._helion_cute_kernels[0]


@cpu_render
@pytest.mark.parametrize(("warps", "chunk"), [(1, 1), (8, 32)])
def test_warps_and_chunk_follow_the_knobs(warps: int, chunk: int) -> None:
    bound = _bind(_gather_project, _args())
    code = bound.to_code(_config(warps=warps, chunk=chunk))
    (joined,) = stage_sources(code)
    tickets = -(-ROWS // chunk)
    assert f"warps={warps}," in joined
    assert f"state_bytes={companion_device.state_bytes(ROWS, chunk)}," in joined
    assert f"while companion_ticket < cutlass.Int32({tickets}):" in joined
    assert f"companion_first = companion_ticket * cutlass.Int32({chunk})" in joined
    # A count word serves 32 tickets: a wait finds a row's word by its rows.
    rows = chunk * companion_device.COUNT_TICKETS
    assert (
        f"companion_wait_word = companion_wait_first // cutlass.Int32({rows})" in joined
    )
    # The ticket once every companion warp has drawn its last claim.
    assert (
        "companion_wait_drawn = (companion_wait_epoch + cutlass.Int64(1)) * "
        f"(cutlass.Int64({tickets}) + companion_wait_ctas * cutlass.Int64({warps}))\n"
        in joined
    )


@cpu_render
def test_a_launch_finds_its_number_and_clears_nothing() -> None:
    """The launch state is never reset: every CTA counts its arrival ahead of
    the kernel's first block-wide sync, and the arrivals give the launch its
    number.  Nothing ends the kernel but the companion role."""
    _code, joined, _task = _rendered()
    assert "companion_arrival_thread" in joined
    arrival = joined.index("companion_arrival_thread")
    assert arrival < joined.index("    cute.arch.sync_threads()\n")
    kernel = ast.unparse(_kernel_def(joined))
    assert "companion_epoch = " in kernel
    assert "cute.arch.store(" not in kernel[kernel.index("companion_ticket_ptr") :]
    for retired in ("grid_barrier", "companion_reset", "companion_go", "nanosleep"):
        assert retired not in joined


def _wait_interval(
    joined: str, *, start: int, rows: int, tile: int = 0
) -> tuple[int, int]:
    """Evaluate the two bounds the generated TMA warp uses for one work tile."""
    names: dict[str, Any] = {
        "cutlass": SimpleNamespace(Int32=int),
        "tcgen05_grouped_global_m_start": start,
        "tcgen05_grouped_problem_m": rows,
        "tcgen05_grouped_cta_tile_idx_m": tile,
    }
    for field in ("companion_wait_first", "companion_wait_end"):
        (line,) = (
            s.strip()
            for s in joined.splitlines()
            if s.strip().startswith(f"{field} = ")
        )
        exec(line, names)
    return names["companion_wait_first"], names["companion_wait_end"]


@cpu_render
@pytest.mark.parametrize(
    ("consumer", "row_operand", "row_tile"),
    [("mn", "A", 128), ("groups", "A", 256), ("nm", "B", 224)],
)
def test_wait_covers_the_rows_of_the_work_tile(
    consumer: str, row_operand: str, row_tile: int
) -> None:
    _code, joined, _task = _rendered(consumer)
    assert (
        "companion_wait_first = tcgen05_grouped_global_m_start + "
        f"tcgen05_grouped_cta_tile_idx_m * cutlass.Int32({row_tile})" in joined
    )
    # A full-allocation TensorMap reads the next group's rows in the tail
    # of the box. A per-group TensorMap zero-fills those lanes instead.
    end = row_tile if consumer == "mn" else 64
    assert _wait_interval(joined, start=0, rows=64) == (0, end)
    assert _wait_interval(joined, start=17, rows=row_tile + 64, tile=1) == (
        17 + row_tile,
        17 + row_tile + end,
    )
    tile = next(
        line
        for line in joined.splitlines()
        if line.lstrip().startswith(f"g{row_operand}_tma = cute.local_tile(")
    )
    assert f"({row_tile}, 64), (tcgen05_grouped_cta_tile_idx_m, None)" in tile


@cpu_render
@pytest.mark.parametrize(
    ("consumer", "row_tile"), [(CONSUMER_MN_INTO, 128), (CONSUMER_MN_GROUPS, 256)]
)
def test_placed_work_tiles_wait_only_for_rows_of_the_operand(
    consumer: dict[str, object], row_tile: int
) -> None:
    bound = _bind(_kernel(_copy_placed_fn), _copy_placed_args())
    (joined,) = stage_sources(bound.to_code(_config(consumer=consumer)))
    assert (
        "companion_wait_first = max(tcgen05_grouped_global_m_start + "
        f"tcgen05_grouped_cta_tile_idx_m * cutlass.Int32({row_tile}), cutlass.Int32(0))"
    ) in joined
    if consumer["tcgen05_grouped_full_allocation_a"]:
        # The first box is wholly before row zero. The second starts
        # two rows before it and reads through row 125, past the group.
        assert _wait_interval(joined, start=-130, rows=135) == (0, -2)
        assert _wait_interval(joined, start=-130, rows=135, tile=1) == (0, 126)
    else:
        assert _wait_interval(joined, start=-130, rows=135) == (0, 5)
    assert _wait_interval(joined, start=500, rows=40) == (500, PLACED_ROWS)


@cpu_render
def test_wait_ends_at_the_last_row_a_task_writes() -> None:
    """A mover over a prefix of the rows: the tickets cover the prefix, and a
    work tile waits for none of the rows past it."""
    bound = _bind(_bounded_gather_project, (*_args(), CAPACITY))
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.roots is not None
    assert state.facts.tasks == CAPACITY
    (producer,) = state.facts.producers
    assert [tensor.name for tensor in producer.shared] == ["dense"]
    (joined,) = stage_sources(bound.to_code(_config(chunk=5)))
    tickets = -(-CAPACITY // 5)
    assert f"tasks={CAPACITY}," in joined
    assert f"while companion_ticket < cutlass.Int32({tickets}):" in joined
    assert (
        "for companion_task in range(companion_first, min(companion_first + "
        f"cutlass.Int32(5), cutlass.Int32({CAPACITY}))):" in joined
    )
    assert _wait_interval(joined, start=512, rows=64) == (512, CAPACITY)


def _lines_before(source: str, marker: str) -> list[str]:
    """The two source lines ahead of the first line that holds ``marker``."""
    lines = [line.strip() for line in source.splitlines()]
    index = next(i for i, line in enumerate(lines) if marker in line)
    return lines[index - 2 : index]


@cpu_render
def test_a_producer_keeps_the_task_it_is_told() -> None:
    """A task is the row of its ticket.  An order of a flat grid's tiles
    named for a producer (``cute_mixed_tile_order``) would remap the task
    the warp is told, so that it writes one row and counts another as
    complete: the producer's config drops it, and renders what the config
    without it renders."""
    bound = _bind(_gather_project, _args())
    flat = PRODUCER | {"pid_type": "flat"}
    plain = _config(producer=flat)
    mixed = _config(producer=flat | {"cute_mixed_tile_order": True})
    spec = bound.config_spec
    producer, _consumer = spec.normalized_config(mixed).config[CONFIGS_KEY]
    assert producer.get("cute_mixed_tile_order") is not True
    assert spec.normalized_config(mixed) == spec.normalized_config(plain)
    assert bound.to_code(mixed) == bound.to_code(plain)


@cpu_render
def test_a_join_counts_its_tasks_in_int32(monkeypatch: pytest.MonkeyPatch) -> None:
    """A companion warp counts rows and tickets in ``Int32``: it adds a chunk
    to a ticket's first row before it cuts the sum to the tasks, and draws one
    claim past the last ticket.  A kernel of more tasks than half the range
    gets no join."""
    assert companion_pipeline.TASKS_MAX == 2**30
    for most, joined in ((ROWS, True), (ROWS - 1, False)):
        monkeypatch.setattr(companion_pipeline, "TASKS_MAX", most)
        spec = _bind(_copy_project, _copy_args()).config_spec
        assert (companion_state_of(spec) is not None) == joined


@cpu_render
def test_no_join_for_calls_that_are_not_asked_about_storage() -> None:
    """The join rests on the stores of its roots lying apart, which the bind
    proved of its call's arguments.  A module generated for calls that are
    not asked which of their tensors share memory (an ahead-of-time
    standalone export without a structural policy) gets no join: such a
    call could pass the movers' rows and the weights in one storage."""
    bound = _bind(_gather_project, _args())
    assert "companion_state" in bound.to_code(_config())
    with (
        bound.env.without_storage_facts(),
        pytest.raises(BackendUnsupported, match="share memory"),
    ):
        bound.to_code(_config())


@cpu_render
def test_a_search_for_the_original_aot_bundle_keeps_the_barrier() -> None:
    """The original AOT bundle's standalone module asks no call which of its
    tensors share memory, and the join is refused there: a search whose
    winner goes into that bundle does not take the pipeline, and has no
    seed of it.  A config that names it is taken as given."""
    bundled = helion.kernel(
        _gather_project_fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        index_dtype=torch.int32,
        autotune_cache="AOTAutotuneCache",
    )
    spec = _bind(bundled, _args(SEEDED)).config_spec
    assert spec.unversioned_aot_bundle
    assert spec.cross_loop_pipeline is not None
    assert spec.cross_loop_pipeline.choices == ("barrier", "companion")
    assert spec.cross_loop_pipeline.search_choices == ("barrier",)
    assert not any(
        seed.config.get("cross_loop_pipeline") == "companion"
        for seed in spec.compiler_seed_configs
    )
    named = spec.normalized_config({"cross_loop_pipeline": "companion"})
    assert named.config["cross_loop_pipeline"] == "companion"
    # The same kernel without that cache searches the pipeline.
    plain = _bind(_gather_project, _args(SEEDED)).config_spec
    assert not plain.unversioned_aot_bundle
    assert plain.cross_loop_pipeline.search_choices is None


@cpu_render
def test_an_aot_cache_around_any_search_keeps_the_barrier(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The kernel's default cache is not the only way to an ahead-of-time
    cache: one can be built around a search of a bind that has the
    pipeline's seeds already.  Its bundle cannot export the join either, so
    the backend refuses the pipeline for such a bundle, and the search drops
    the candidates that name it."""
    # The cache reads and writes its data directory when it is built.
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path / "aot"))
    args = _args(SEEDED)
    bound = _bind(_gather_project, args)
    spec = bound.config_spec
    assert not spec.unversioned_aot_bundle
    joined = _config()
    barrier = helion.Config.from_dict({"cross_loop_pipeline": "barrier"})
    with pytest.raises(InvalidConfig, match="companion"):
        spec.backend.validate_aot_bundle_config(joined)
    spec.backend.validate_aot_bundle_config(barrier)
    search = BaseSearch(bound, args)
    assert search._apply_config_filter([joined, barrier], record_trace=False) == (
        [joined, barrier],
        [0, 1],
    )
    hardware = HardwareInfo(
        device_kind="cuda",
        hardware_name="CPU proof",
        runtime_version="13.0",
        compute_capability="sm100",
    )
    with patch("helion.autotuner.aot_cache.get_hardware_info", return_value=hardware):
        AOTAutotuneCache(search)
    assert search._apply_config_filter([joined, barrier], record_trace=False) == (
        [barrier],
        [1],
    )


@cpu_render
def test_companion_packets_follow_the_consumers_launch() -> None:
    bound = _bind(_copy_project, _copy_args())
    for pdl, policy in (
        (False, "nc_l2_first"),
        (True, "nc_l2_first"),
        (True, ["nc_l2_first"]),
    ):
        config = _config(
            producer=PRODUCER | {"load_eviction_policies": policy},
            consumer=CONSUMER_MN | {"cute_pdl": pdl},
        )
        (source,) = stage_sources(bound.to_code(config))
        assert ("_cute_load_nc_l2_evict_first" in source) is not pdl


@cpu_render
def test_dependent_consumer_waits_before_the_launch_state() -> None:
    """A worklist launched as a programmatic dependent starts under the kernel
    before it, which may be the previous launch of the same state: the joined
    code waits for that kernel wherever a thread can reach the state first."""
    wait = "cute.arch.griddepcontrol_wait()"
    bound = _bind(_gather_project, _args())
    sources = {}
    for pdl in (True, False):
        config = _config(
            producer=PRODUCER | {"cute_pdl": True},
            consumer=CONSUMER_MN | {"cute_pdl": pdl},
        )
        # A task runs inside the worklist's launch: it is no dependent launch.
        normalized = bound.config_spec.normalized_config(config).config[CONFIGS_KEY]
        assert [root["cute_pdl"] for root in normalized] == [False, pdl]
        (sources[pdl],) = stage_sources(bound.to_code(config))
    dependent, plain = sources[True], sources[False]
    assert "._helion_cute_use_pdl = True" in dependent
    assert "._helion_cute_use_pdl" not in plain
    # The companion warps, which are no role of the worklist's.
    assert _lines_before(dependent, "companion_lane = ")[-1] == wait
    assert _lines_before(plain, "companion_lane = ")[-1] != wait
    assert _lines_before(dependent, "companion_arrival_thread = ")[-1] == wait
    assert _lines_before(plain, "companion_arrival_thread = ")[-1] != wait
    # The TMA warp has waited by its first work tile: nothing per tile.
    assert _lines_before(dependent, "companion_wait_addr = ")[-1] != wait
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.roots is not None
    worklist = state.roots.consumer.to_code(
        helion.Config.from_dict(CONSUMER_MN | {"cute_pdl": True})
    )
    # The companion role and the arrival count.
    assert dependent.count(wait) == worklist.count(wait) + 2


def _packet_lane_loop(task: str) -> ast.For:
    """The loop over a thread's packets of a row."""
    (loop,) = [
        node
        for node in ast.walk(_task_def(task))
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id in ("lane_1", "lane_1_block")
    ]
    return loop


def _row_mask(task: str) -> str:
    """The test the loop over a thread's packets of a row is alone under."""
    loop = ast.unparse(_packet_lane_loop(task))
    (mask,) = [
        node
        for node in ast.walk(_task_def(task))
        if isinstance(node, ast.If)
        and [ast.unparse(statement) for statement in node.body] == [loop]
    ]
    assert not mask.orelse
    return ast.unparse(mask.test)


@cpu_render
def test_task_issues_its_guarded_packet_loads_first() -> None:
    """``cute_lane_unroll`` of the producer's config: a companion warp issues
    that many of a thread's packet loads ahead of the first packet's stores,
    which the kernel on its own (a load under a guard) does not."""
    shape = (ROWS, PACKET_FEATURES, GROUPS, WIDTH)
    bound = _bind(_gather_project, _args(shape))
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.roots is not None
    (producer,) = state.roots.producers
    # On its own the kernel renders the same code with and without the knob.
    alone = producer.to_code(helion.Config.from_dict(PACKETS))
    assert alone == producer.to_code(
        helion.Config.from_dict(PACKETS | {"cute_lane_unroll": 4})
    )
    plain, _ = producer_task_module(alone, _gather_project.name, ROWS)
    lanes = _packet_lane_loop(plain)
    assert ast.unparse(lanes.iter) == "range(4)"
    guard = lanes.body[-1]
    assert isinstance(guard, ast.If)
    # A task past the launch's rows runs no lane, with the knob or without:
    # ``live`` masks the row's packets and every store of its elements.
    assert "v_0 = operator.gt(load, tile_offset_0)" in plain
    assert _row_mask(plain) == "v_0"
    assert "if v_0:" not in alone
    # The row's tile of 1,024 elements is wider than its 960: its coordinate
    # is the task's index over the tasks, zero in every task.  A producer that
    # proves its bounds (the seeded form) divides the index, which the launch
    # holds non-negative, unsigned, and with it reads which of a thread's
    # packets lie past the row.
    assert "    pid_1 = cutlass.Int32(_helion_companion_pid) // num_blocks_0\n" in plain
    proven, _ = producer_task_module(
        producer.to_code(
            helion.Config.from_dict(PACKETS | {"cute_proven_bounds": True})
        ),
        _gather_project.name,
        ROWS,
    )
    index = "cutlass.Uint32(cutlass.Int32(_helion_companion_pid))"
    tasks = "cutlass.Uint32(num_blocks_0)"
    assert f"    pid_0 = cutlass.Int32({index} % {tasks})\n" in proven
    assert f"    pid_1 = cutlass.Int32({index} // {tasks})\n" in proven
    assert _row_mask(proven) == "v_0"

    code = bound.to_code(_config(producer=PACKETS | {"cute_lane_unroll": 4}))
    (joined,) = stage_sources(code)
    (task,) = [
        node.args[0].value
        for node in ast.walk(ast.parse(joined))
        if isinstance(node, ast.Call)
        and ast.unparse(node.func).endswith("code_cache.load")
        and isinstance(node.args[0], ast.Constant)
    ]
    assert (
        task
        == producer_task_module(alone, _gather_project.name, ROWS, lane_unroll=4)[0]
    )
    blocks = _packet_lane_loop(task)
    assert ast.unparse(blocks.iter) == "range(1)"
    assert _row_mask(task) == "v_0"
    packets, issue, use = blocks.body
    assert ast.unparse(packets) == "lane_1_loads = []"
    assert isinstance(issue, ast.For) and isinstance(use, ast.For)
    for phase in (issue, use):
        assert ast.unparse(phase.iter) == "cutlass.range_constexpr(4)"
        assert ast.unparse(phase.body[0]) == "lane_1 = lane_1_block * 4 + lane_1_copy"
        # The lane's index arithmetic, in both phases.
        assert [ast.unparse(statement) for statement in phase.body[1:-1]] == [
            ast.unparse(statement) for statement in lanes.body[:-1]
        ]
    # Every lane issues one load: its packet where the guard holds, a packet
    # of the launch state where it does not.
    (load,) = [
        node
        for node in ast.walk(issue)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "cute.arch.load"
    ]
    assert ast.unparse(issue.body[-1].value.args[0]) == ast.unparse(load)  # type: ignore[attr-defined]
    pointer = load.args[0]
    assert isinstance(pointer, ast.IfExp)
    assert ast.unparse(pointer.test) == ast.unparse(guard.test)
    original = guard.body[0]
    assert isinstance(original, ast.Assign) and isinstance(original.value, ast.Call)
    assert ast.unparse(pointer.body) == ast.unparse(original.value.args[0])
    assert ast.unparse(pointer.orelse) == (
        "cute.make_ptr(cutlass.BFloat16, _helion_companion_anchor, "
        "cute.AddressSpace.gmem)"
    )
    assert "store" not in ast.unparse(issue)
    # Then every lane runs as before, on the packet it issued.
    served = use.body[-1]
    assert isinstance(served, ast.If)
    assert ast.unparse(served.test) == ast.unparse(guard.test)
    assert ast.unparse(served.body[0]) == (
        f"{ast.unparse(original.targets[0])} = lane_1_loads[lane_1_copy]"
    )
    for ours, theirs in (
        (served.body[1:], guard.body[1:]),
        (served.orelse, guard.orelse),
    ):
        assert [ast.unparse(statement) for statement in ours] == [
            ast.unparse(statement) for statement in theirs
        ]
    assert "cute.arch.load" not in ast.unparse(ast.Module(served.body, []))

    # The largest of the knob's choices that divides the lanes, at most the
    # depth asked for.
    for depth, unroll in ((2, 2), (8, 4), (16, 4)):
        deep, _ = producer_task_module(
            alone, _gather_project.name, ROWS, lane_unroll=depth
        )
        blocks = _packet_lane_loop(deep)
        assert ast.unparse(blocks.iter) == f"range({4 // unroll})"
        assert f"cutlass.range_constexpr({unroll})" in ast.unparse(blocks)
    # A task that walks no guarded packets keeps its loops.
    elements = producer.to_code(
        helion.Config.from_dict(PRODUCER | {"block_sizes": [1024]})
    )
    assert producer_task_module(
        elements, _gather_project.name, ROWS, lane_unroll=4
    ) == producer_task_module(elements, _gather_project.name, ROWS)


@cpu_render
def test_rows_of_a_ticket_share_a_call_of_the_task() -> None:
    """``cute_companion_rows``: a companion warp takes a ticket's tasks that
    many at a time, and the task of guarded packets issues every load of them
    ahead of the first store; a task of another form that starts with what it
    reads keeps those loads in flight, and any other runs its rows in turn."""
    shape = (ROWS, PACKET_FEATURES, GROUPS, WIDTH)
    bound = _bind(_gather_project, _args(shape))
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.roots is not None
    (producer,) = state.roots.producers
    name = _gather_project.name
    alone = producer.to_code(helion.Config.from_dict(PACKETS))
    one, count = producer_task_module(alone, name, ROWS, lane_unroll=4)
    assert producer_task_module(alone, name, ROWS, lane_unroll=4, rows=1)[0] == one
    two, same = producer_task_module(alone, name, ROWS, lane_unroll=4, rows=2)
    assert same == count
    # Three passes over the two rows: what a row reads ahead of its lanes
    # (its address), the packets, the stores.
    setup, issue, use = [
        node for node in _task_def(two).body if isinstance(node, ast.For)
    ]
    for phase in (setup, issue, use):
        assert ast.unparse(phase.iter) == "cutlass.range_constexpr(2)"
        assert ast.unparse(phase.target) == "lane_1_row"
    assert "cutlass.Int32(_helion_companion_pid + lane_1_row) % num_blocks_0" in (
        ast.unparse(setup)
    )
    assert "_helion_companion_pid" not in ast.unparse(issue) + ast.unparse(use)
    text = {phase: ast.unparse(phase) for phase in (setup, issue, use)}
    # The address of a row is read once, with the row's own mask.
    assert text[setup].count("ptrs.iterator") == 1
    assert "cute.arch.load" not in text[setup] and "store" not in text[setup]
    assert text[issue].count("cute.arch.load(") == 1 and "store" not in text[issue]
    assert "cute.arch.load" not in text[use] and "_cute_store_u16_vec" in text[use]
    # A row's stores are under its mask; its packets cannot be.
    (masked,) = [node for node in use.body if isinstance(node, ast.If)]
    assert ast.unparse(masked.test) == "v_0" and masked is use.body[-1]
    assert not [node for node in issue.body if isinstance(node, ast.If)]
    # Two blocks of two lanes hold no row, and neither do the lanes of a
    # task that walks no guarded packets: what such a task reads ahead of
    # its lanes is kept in flight, the bound of the rows, then the address
    # under the row's mask, and the lanes of the rows follow in turn.
    elements = producer.to_code(
        helion.Config.from_dict(PRODUCER | {"block_sizes": [1024]})
    )
    for source, unroll in ((alone, 2), (elements, 4)):
        single, _ = producer_task_module(source, name, ROWS, lane_unroll=unroll)
        turns, _ = producer_task_module(source, name, ROWS, lane_unroll=unroll, rows=2)
        assert rows_in_flight_refusal(single, _task_def(single).name) is None
        bound_of_rows, address, lanes = [
            node for node in _task_def(turns).body if isinstance(node, ast.For)
        ]
        for phase in (bound_of_rows, address, lanes):
            assert ast.unparse(phase.iter) == "cutlass.range_constexpr(2)"
            assert ast.unparse(phase.target) == "_helion_companion_row"
        text = {phase: ast.unparse(phase) for phase in (bound_of_rows, address, lanes)}
        assert text[bound_of_rows].count(".load()") == 1
        assert "offsets.iterator" in text[bound_of_rows]
        assert "(_helion_companion_pid + _helion_companion_row)" in text[bound_of_rows]
        assert text[address].count(".load()") == 1 and "ptrs.iterator" in text[address]
        assert "_helion_companion_pid" not in text[address] + text[lanes]
        assert "store" not in text[bound_of_rows] + text[address]
        assert "store" in text[lanes]
    # A task that reads nothing ahead of its lanes runs its rows in turn.
    copies = companion_state_of(
        _bind(_copy_copy_project, _copy_copy_args()).config_spec
    )
    assert copies is not None and copies.roots is not None
    saver = copies.roots.producers[1].to_code(helion.Config.from_dict(SAVER))
    name = _copy_copy_project.name
    single, _ = producer_task_module(saver, name, ROWS)
    turns, _ = producer_task_module(saver, name, ROWS, rows=2)
    assert turns.startswith(single)
    function = _task_def(single).name
    assert turns[len(single) :] == (
        f"\n@cute.jit\ndef {function}_rows(_helion_companion_pid, "
        "_helion_companion_anchor, extra, saved):\n"
        "    for _helion_companion_row in cutlass.range_constexpr(2):\n"
        f"        {function}(_helion_companion_pid + _helion_companion_row, "
        "_helion_companion_anchor, extra, saved)\n"
        f"\n_helion_companion_task = {function}_rows\n"
    )
    # The role steps a ticket's tasks by the rows of a call.
    (joined,) = stage_sources(
        bound.to_code(_config(rows=2, producer=PACKETS | {"cute_lane_unroll": 4}))
    )
    assert (
        "for companion_group in range((min(companion_first + cutlass.Int32(4), "
        f"cutlass.Int32({ROWS})) - companion_first) // cutlass.Int32(2)):\n"
    ) in joined
    assert (
        "companion_task = companion_first + companion_group * cutlass.Int32(2)\n"
        in joined
    )
    assert "companion_group" not in _rendered()[1]


# A task in the form of a rendered packet mover, which runs as Python on the
# stand-ins of ``_run_lanes``: thread ``thread`` of a warp moves its packets
# of a row of 1,000 elements.
_LANES = """
def task(pid, anchor, address, thread):
    row = pid * 1000
    for lane in range(4):
        base = (cutlass.Int32(lane) * 32 + cutlass.Int32(thread)) * 8
        if address != 0 and base + cutlass.Int32(7) < 1000:
            packet = cute.arch.load(cute.make_ptr(cutlass.BFloat16, cutlass.Int64(address), cute.AddressSpace.gmem) + base, ir.VectorType.get([8], cutlass.Uint16.mlir_type))
            # The row's packet.
            store(row + base, packet)
        else:
            for element in cutlass.range_constexpr(8):
                store(row + base + element, None)
"""
_ANCHOR = -64


def _run_lanes(
    source: str, address: int, thread: int, live: bool | None = None, pid: int = 3
) -> list[tuple[object, ...]]:
    """The loads and stores of ``task`` in ``source`` for task ``pid``, in
    order; ``live`` is the row's mask where the task takes one."""
    events: list[tuple[object, ...]] = []

    def load(pointer: int, vector: object) -> tuple[str, int]:
        events.append(("load", int(pointer)))
        return ("packet", int(pointer))

    class Pointer(int):
        def __add__(self, offset: int) -> Pointer:
            return Pointer(int(self) + int(offset))

        def load(self) -> tuple[str, int]:
            events.append(("read", int(self)))
            return ("element", int(self))

    namespace = {
        "cutlass": SimpleNamespace(
            Int32=int,
            Int64=int,
            BFloat16="bf16",
            Uint16=SimpleNamespace(mlir_type="u16"),
            range_constexpr=range,
        ),
        "cute": SimpleNamespace(
            arch=SimpleNamespace(load=load),
            make_ptr=lambda element, address, space: Pointer(address),
            AddressSpace=SimpleNamespace(gmem="gmem"),
        ),
        "ir": SimpleNamespace(VectorType=SimpleNamespace(get=lambda shape, element: 8)),
        "store": lambda index, value: events.append(("store", index, value)),
    }
    exec(source, namespace)
    masks = () if live is None else (live,)
    namespace["task"](pid, _ANCHOR, address, thread, *masks)
    return events


def test_loads_first_keeps_what_every_lane_stores() -> None:
    """The rewritten task as Python: the same stores in the same order, a
    block's loads ahead of them, and nothing read past a failing guard."""
    for depth, unroll in ((2, 2), (4, 4), (16, 4)):
        first = issue_guarded_loads_first(_LANES, "task", depth, "anchor")
        assert first != _LANES
        # A row with an address and one without; a thread whose every packet
        # lies inside the row, the last such thread, and one past it.
        for address in (4096, 0):
            for thread in (0, 28, 29, 31):
                plain = _run_lanes(_LANES, address, thread)
                events = _run_lanes(first, address, thread)
                stores = [event for event in plain if event[0] == "store"]
                assert [event for event in events if event[0] == "store"] == stores
                wanted = [event[1] for event in plain if event[0] == "load"]
                issued = [event[1] for event in events if event[0] == "load"]
                assert len(issued) == 4
                assert [pointer for pointer in issued if pointer != _ANCHOR] == wanted
                position = 0
                for _block in range(4 // unroll):
                    block = events[position : position + unroll]
                    assert [event[0] for event in block] == ["load"] * unroll
                    position = next(
                        (
                            index
                            for index in range(position + unroll, len(events))
                            if events[index][0] == "load"
                        ),
                        len(events),
                    )
                assert position == len(events)


def test_loads_stay_under_a_guard_this_module_cannot_read() -> None:
    """Anything but the guarded packet loop keeps its order."""
    cases = {
        # The knob is off.
        "depth 1": (_LANES, 1),
        # No choice of the knob divides three lanes.
        "three lanes": (_LANES.replace("range(4)", "range(3)"), 2),
        # ``unroll_lane_loads.py`` served the knob.
        "unrolled": (_LANES + "\n    _lane_unroll_loads_0_0 = []\n", 4),
        # The guard reads memory.
        "guard loads": (_LANES.replace("address != 0 and", "peek(address) and"), 4),
        # The index arithmetic reads what the lane before it left behind.
        "carried index": (
            _LANES.replace("* 8\n", "* 8 + element\n").replace(
                "def task(pid, anchor, address, thread):",
                "def task(pid, anchor, address, thread, element=0):",
            ),
            4,
        ),
        # A store ahead of the load.
        "store first": (
            _LANES.replace(
                "            packet = ",
                "            store(row, None)\n            packet = ",
            ),
            4,
        ),
        # The address is not register arithmetic.
        "address": (_LANES.replace("cutlass.Int64(address)", "peek(address)"), 4),
        # No element-wise form: not the packets of a device address.
        "no else": (_LANES[: _LANES.index("        else:")], 4),
        # Two such loops.
        "two loops": (
            _LANES + _LANES[_LANES.index("    for lane in range(4):") :],
            4,
        ),
        # The names of the rewrite are taken.
        "names": (
            _LANES.replace("row = pid * 1000", "row = lane_loads = pid * 1000"),
            4,
        ),
        "parameter": (_LANES.replace("(pid, anchor,", "(pid, anchor, lane_copy,"), 4),
    }
    for name, (source, depth) in cases.items():
        compile(source, name, "exec")
        assert issue_guarded_loads_first(source, "task", depth, "anchor") == source, (
            name
        )


# The mover of ``_LANES`` in a task space larger than a launch's rows: ``live``
# masks the row, a packet and each store of the element-wise form, which
# stores zeros (``None``) for a live row without an address.
_MASKED_LANES = """
def task(pid, anchor, address, thread, live):
    row = pid * 1000
    wanted = live and address != 0
    for lane in range(4):
        base = (cutlass.Int32(lane) * 32 + cutlass.Int32(thread)) * 8
        if wanted and (base + cutlass.Int32(7) < 1000 and live):
            packet = cute.arch.load(cute.make_ptr(cutlass.BFloat16, cutlass.Int64(address), cute.AddressSpace.gmem) + base, ir.VectorType.get([8], cutlass.Uint16.mlir_type))
            store(row + base, packet)
        else:
            for element in cutlass.range_constexpr(8):
                inside = base + element < 1000
                # A masked element reads nothing.
                value = (cute.make_ptr(cutlass.BFloat16, cutlass.Int64(address), cute.AddressSpace.gmem) + base + element).load() if wanted and inside else None
                if live and inside:
                    store(row + base + element, value)
                else:
                    pass
"""


def _lane_loop_and_mask(source: str) -> tuple[ast.For, ast.If | None]:
    """The lane loop of ``task`` in ``source`` and the test it alone is under."""
    tree = ast.parse(source)
    (loop,) = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id in ("lane", "lane_block")
    ]
    masks = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and loop in node.body
    ]
    assert all(len(mask.body) == 1 and not mask.orelse for mask in masks)
    return loop, masks[0] if masks else None


def test_a_row_that_stores_nothing_runs_no_lane() -> None:
    """A mask of the guard that masks every store of the element-wise form:
    the lane loop goes under it, so a task past the launch's rows reads and
    stores nothing; a live row moves as before, its loads first or not."""
    skipped = skip_rows_that_store_nothing(_MASKED_LANES, "task")
    plain_loop, no_mask = _lane_loop_and_mask(_MASKED_LANES)
    loop, mask = _lane_loop_and_mask(skipped)
    assert no_mask is None and mask is not None
    # ``wanted`` masks a packet too, but not the zeros of a row without an
    # address: only ``live`` says the row stores nothing.
    assert ast.unparse(mask.test) == "live"
    assert ast.unparse(loop) == ast.unparse(plain_loop)
    compile(skipped, "skipped", "exec")
    # The mask is tested once: the rewritten task is its own fixed point.
    assert skip_rows_that_store_nothing(skipped, "task") == skipped

    first = issue_guarded_loads_first(skipped, "task", 4, "anchor")
    blocks, block_mask = _lane_loop_and_mask(first)
    assert block_mask is not None and ast.unparse(block_mask.test) == "live"
    assert ast.unparse(blocks.iter) == "range(1)"
    unmasked = issue_guarded_loads_first(_MASKED_LANES, "task", 4, "anchor")
    for address in (4096, 4098, 0):
        for thread in (0, 28, 29, 31):
            moved = _run_lanes(_MASKED_LANES, address, thread, True)
            assert any(event[0] == "store" for event in moved)
            assert _run_lanes(skipped, address, thread, True) == moved
            assert _run_lanes(first, address, thread, True) == _run_lanes(
                unmasked, address, thread, True
            )
            # A row past the launch's rows: nothing on its own, and under the
            # mask not even the packets a failing guard points at the anchor.
            assert _run_lanes(_MASKED_LANES, address, thread, False) == []
            assert _run_lanes(skipped, address, thread, False) == []
            assert _run_lanes(first, address, thread, False) == []
            assert (
                _run_lanes(unmasked, address, thread, False) == [("load", _ANCHOR)] * 4
            )


def test_a_row_runs_its_lanes_where_no_mask_proves_them_idle() -> None:
    """Anything but a mask over every store keeps the lane loop as it is."""
    store = "                if live and inside:\n"
    assert store in _MASKED_LANES
    cases = {
        # No mask among the guard's conjuncts, and stores under none.
        "no mask": _LANES,
        # The element-wise form stores without the mask.
        "unmasked store": _MASKED_LANES.replace(store, "                if inside:\n"),
        # The mask is one of two alternatives.
        "either": _MASKED_LANES.replace(
            store, "                if (live or wanted) and inside:\n"
        ),
        # Something other than a store under the mask, a binding or a read.
        "effect": _MASKED_LANES.replace(
            store, "                store(row, None)\n" + store
        ),
        "binding": _MASKED_LANES.replace(
            "                inside = base + element < 1000\n",
            "                inside = pop(base + element)\n",
        ),
        # The mask is a lane's own.
        "lane mask": _MASKED_LANES.replace(
            "* 8\n", "* 8\n        live = address != 0\n"
        ),
        # The task reads what the loop binds: a skipped loop binds nothing.
        "read after": _MASKED_LANES + "    store(row, base)\n",
        # Two such loops.
        "two loops": (
            _MASKED_LANES
            + _MASKED_LANES[_MASKED_LANES.index("    for lane in range(4):") :]
        ),
    }
    for name, source in cases.items():
        compile(source, name, "exec")
        assert skip_rows_that_store_nothing(source, "task") == source, name


def _in_flight(source: str, depth: int, rows: int) -> str:
    """``source`` as ``producer_task_module`` rewrites a task of ``rows``."""
    first = issue_guarded_loads_first(
        skip_rows_that_store_nothing(source, "task"), "task", depth, "anchor"
    )
    return keep_rows_in_flight(first, "task", rows)


def test_rows_in_flight_issue_every_load_ahead_of_the_first_store() -> None:
    """A task of several rows as Python: what each row reads ahead of its
    lanes, then every row's packets, then the rows' stores in order, each
    row's the stores of its own task."""
    for source, lives in ((_MASKED_LANES, (True, False)), (_LANES, (None,))):
        one = _in_flight(source, 4, 1)
        assert one == _in_flight(source, 16, 1)
        for rows in (2, 4):
            flight = _in_flight(source, 4, rows)
            assert flight != one
            compile(flight, "flight", "exec")
            for address in (4096, 4098, 0):
                for thread in (0, 29):
                    for live in lives:
                        alone = [
                            _run_lanes(one, address, thread, live, pid)
                            for pid in range(8, 8 + rows)
                        ]
                        events = _run_lanes(flight, address, thread, live, 8)
                        kinds = [event[0] for event in events]
                        # Four packets a row, wanted or pointed at the anchor.
                        assert kinds[: 4 * rows] == ["load"] * 4 * rows
                        assert "load" not in kinds[4 * rows :]
                        # Each kind of event as the rows' own tasks have it,
                        # row by row; a packet no row wants reads the anchor.
                        for kind in ("load", "store", "read"):
                            assert [
                                event
                                for event in events
                                if event[0] == kind and event[1:] != (_ANCHOR,)
                            ] == [
                                event
                                for task in alone
                                for event in task
                                if event[0] == kind and event[1:] != (_ANCHOR,)
                            ]
                        # A row past the launch's rows does nothing else.
                        if live is False:
                            assert events == [("load", _ANCHOR)] * 4 * rows


def test_rows_run_in_turn_where_no_block_holds_a_row() -> None:
    """Anything but a preamble and one block of loads-first lanes is left for
    the caller to run a task at a time, and the refusal says what the task
    lacks."""
    block = _in_flight(_MASKED_LANES, 4, 1)
    assert "for lane_block in range(1):" in block
    assignment = "    row = pid * 1000\n"
    assert assignment in block
    # The block stands under the mask its guard holds.
    assert "    if live:\n        for lane_block in range(1):\n" in block
    assert ") if (wanted and (base + cutlass.Int32(7) < 1000 and live)) else " in block
    # One row: the form is the one that takes several.
    assert keep_rows_in_flight(block, "task", 1) == block
    assert rows_in_flight_refusal(block, "task") is None
    cases = {
        # Two blocks of two lanes: a row's last loads follow its first stores.
        "two blocks": (
            _in_flight(_MASKED_LANES, 2, 1),
            "not one block of loads-first lanes",
        ),
        # The lanes one at a time.
        "lane loop": (
            skip_rows_that_store_nothing(_MASKED_LANES, "task"),
            "not one block of loads-first lanes",
        ),
        # The preamble does more than compute and read.
        "preamble": (
            block.replace(assignment, assignment + "    store(0, None)\n"),
            "ahead of the lane loop is no assignment",
        ),
        # The lanes read the program id.
        "program id": (
            block.replace("* 8\n", "* 8 + pid * 0\n"),
            "reads the program id (pid)",
        ),
        # The names of the rewrite are taken.
        "names": (
            block.replace(assignment, "    row = lane_row = pid * 1000\n"),
            "a name of the rows' pass",
        ),
        # Something after the block.
        "after": (block + "    store(0, None)\n", "does not end with its lane loop"),
        # A mask the loads' guard does not hold: the rows' loads are issued
        # ahead of it, and those of a row it turns off would read at the
        # row's addresses.
        "mask outside the guard": (
            block.replace("thread, live):\n", "thread, live, other):\n").replace(
                "    if live:\n", "    if other:\n"
            ),
            "the mask of the lane loop is not part of the guard of its loads",
        ),
        # A piece reads what its pass for the row before left in a name: the
        # preamble a parameter it rebinds, the stores a name of one branch.
        "carried preamble": (
            block.replace(assignment, assignment + "    address = address + 16\n"),
            "the statements ahead of the lane loop read a name ahead of binding",
        ),
        "carried store": (
            block.replace(
                "                    store(row + base, packet)\n",
                "                    store(row + base, packet)\n"
                "                    last = base\n",
            ).replace(
                "                        inside = base + element < 1000\n",
                "                        inside = base + element < 1000 + last\n",
            ),
            "the stores' loop read a name ahead of binding",
        ),
    }
    for name, (source, why) in cases.items():
        compile(source, name, "exec")
        assert keep_rows_in_flight(source, "task", 2) == source, name
        refusal = rows_in_flight_refusal(source, "task")
        assert refusal is not None and why in refusal, (name, refusal)


# A task in the form of a rendered mover of one word a thread, which runs as
# Python on the stand-ins of ``_run_words``: a row is live below the bound of
# its group of four, its word is read at the address of the row's entry, and
# thread ``thread`` stores it.
_WORDS = """
def task(pid, anchor, bounds, table, thread):
    row = pid * 100
    group = pid // 4
    bound = (bounds + cutlass.Int32(group)).load()
    place = row + thread
    live = operator.gt(bound, pid)
    address = (table + cutlass.Int32(pid)).load() if live else cutlass.Int64(0)
    named = live and address != 0
    word = (cute.make_ptr(cutlass.Int32, cutlass.Int64(address), cute.AddressSpace.gmem) + cutlass.Int32(thread)).load() if named else cutlass.Int32(0)
    if live:
        # The row's word.
        store(place, word)
    else:
        pass
"""


def _run_words(
    source: str, pid: int, bounds: list[int], table: list[int], thread: int = 5
) -> list[tuple[object, ...]]:
    """The reads and stores of ``task`` in ``source`` for task ``pid`` (and
    the tasks behind it that a call runs), in order."""
    events: list[tuple[object, ...]] = []

    class Pointer:
        def __init__(self, name: str, at: int, values: list[int] | None) -> None:
            self.name, self.at, self.values = name, at, values

        def __add__(self, offset: int) -> Pointer:
            return Pointer(self.name, self.at + int(offset), self.values)

        def load(self) -> int:
            events.append((self.name, self.at))
            return self.at if self.values is None else self.values[self.at]

    namespace = {
        "operator": __import__("operator"),
        "cutlass": SimpleNamespace(Int32=int, Int64=int, range_constexpr=range),
        "cute": SimpleNamespace(
            make_ptr=lambda element, address, space: Pointer("word", address, None),
            AddressSpace=SimpleNamespace(gmem="gmem"),
        ),
        "store": lambda index, value: events.append(("store", index, value)),
    }
    exec(source, namespace)
    namespace["task"](
        pid,
        _ANCHOR,
        Pointer("bounds", 0, bounds),
        Pointer("table", 0, table),
        thread,
    )
    return events


def test_rows_of_a_task_without_lanes_are_in_flight_by_the_depth_of_their_loads() -> (
    None
):
    """The rewritten task as Python: the stores of its rows in the rows'
    order, every row's bound read ahead of the first address, every address
    ahead of the first word, every word ahead of the first store, and nothing
    read for a row that the task alone would not read."""
    assert rows_in_flight_refusal(_WORDS, "task") is None
    # Two groups of four rows: the first holds three, the second one; a row
    # without an address.
    bounds = [3, 5]
    table = [4096, 0, 8192, 12288, 16384, 20480, 24576, 28672]
    for rows in (2, 4):
        flight = keep_rows_in_flight(_WORDS, "task", rows)
        assert flight != _WORDS
        compile(flight, "flight", "exec")
        # The comment of the store moves with it.
        assert flight.count("# The row's word.") == 1
        for first in range(0, 8, rows):
            alone = [
                _run_words(_WORDS, pid, bounds, table)
                for pid in range(first, first + rows)
            ]
            events = _run_words(flight, first, bounds, table)
            assert sorted(events) == sorted(event for row in alone for event in row)
            kinds = [event[0] for event in events]
            order = ["bounds", "table", "word", "store"]
            assert kinds == sorted(kinds, key=order.index)
            for kind in order:
                assert [event for event in events if event[0] == kind] == [
                    event for row in alone for event in row if event[0] == kind
                ]


def test_rows_of_a_task_without_lanes_run_in_turn_where_its_head_cannot_be_reordered() -> (
    None
):
    """A head that reads nothing, binds a name twice or leaves a name to the
    row behind it, and a program id read behind the head: the rows run in
    turn, and the refusal names the form the task lacks."""
    cases = {
        # Nothing read ahead of the store.
        "no load": (
            _WORDS.replace("(bounds + cutlass.Int32(group)).load()", "8")
            .replace("(table + cutlass.Int32(pid)).load()", "4096")
            .replace(
                "(cute.make_ptr(cutlass.Int32, cutlass.Int64(address), "
                "cute.AddressSpace.gmem) + cutlass.Int32(thread)).load()",
                "7",
            ),
            "no load of a row stands ahead of what the task stores",
        ),
        "bound twice": (
            _WORDS.replace(
                "    place = row + thread\n",
                "    place = row\n    place = place + thread\n",
            ),
            "binds a name twice",
        ),
        "program id": (
            _WORDS.replace("store(place, word)", "store(place + pid * 0, word)"),
            "reads its program id (pid) behind its first loads",
        ),
        "carried": (
            _WORDS.replace(
                "        store(place, word)\n",
                "        store(place + last, word)\n        last = 0\n",
            ),
            "what follows its head reads a name ahead of binding it",
        ),
        "names": (
            _WORDS.replace(
                "    row = pid * 100\n",
                "    row = pid * 100\n    _helion_companion_row_states_1 = 0\n",
            ),
            "a name of the rows' pass",
        ),
    }
    for name, (source, why) in cases.items():
        assert source != _WORDS, name
        compile(source, name, "exec")
        assert keep_rows_in_flight(source, "task", 2) == source, name
        refusal = rows_in_flight_refusal(source, "task")
        assert refusal is not None and why in refusal, (name, refusal)
        # The other form's reason stands first.
        assert refusal.startswith("the task does not end with its lane loop"), name


# A task in the form of a rendered mover of a slab's rows, which runs as
# Python on the stand-ins of ``_slab_task``: four planes of 70 tasks, a
# plane's rows its first tasks (``edges`` is the exclusive prefix of the
# planes' row counts), a row read from its place among the planes' rows.
_SLAB_TASK = """
import operator
from helion._compiler.cute.integer_helpers import python_mod as _cute_python_mod

@cute.jit
def task(pid, anchor, edges, dense):
    num_blocks_0 = 280
    pid_0 = cutlass.Int32(pid) % num_blocks_0
    tile_offset_0 = pid_0
    floordiv = tile_offset_0 // 70
    first = (edges.iterator + cutlass.Int32(floordiv) * cutlass.Int32(edges.layout.stride[0])).load()
    mod = _cute_python_mod(tile_offset_0, 70)
    add = 1 + tile_offset_0 // 70
    load_1 = (edges.iterator + cutlass.Int32(add) * cutlass.Int32(edges.layout.stride[0])).load()
    v_0 = load_1 - first
    v_1 = operator.gt(v_0, mod)
    v_2 = first + mod
    for lane in range(2):
        value = (dense.iterator + cutlass.Int32(v_2)).load() if v_1 else cutlass.Int32(0)
        if v_1:
            (dense.iterator + cutlass.Int32(tile_offset_0)).store(value)
        else:
            pass
"""
_SLAB_TASKS = 280
# The same for rows that are a prefix of the tasks: the bound is one entry.
_PREFIX_TASK = """
import operator

@cute.jit
def task(pid, anchor, edges, dense):
    pid_0 = cutlass.Int32(pid)
    tile_offset_0 = pid_0
    load = (edges.iterator + cutlass.Int32(2) * cutlass.Int32(edges.layout.stride[0])).load()
    v_0 = operator.gt(load, tile_offset_0)
    if v_0:
        for lane in range(2):
            (dense.iterator + cutlass.Int32(tile_offset_0)).store(cutlass.Int32(lane))
"""


class _Cell:
    """An element of a stand-in tensor: reads its value, records a store."""

    def __init__(self, values: list[int], stores: list[int], at: int = 0) -> None:
        self.values, self.stores, self.at = values, stores, at

    def __add__(self, offset: int) -> _Cell:
        return _Cell(self.values, self.stores, self.at + int(offset))

    def load(self) -> int:
        return self.values[self.at]

    def store(self, value: object) -> None:
        self.stores.append(self.at)


def _slab_task(source: str, held: list[int]) -> tuple[Any, Any]:
    """``source``'s task and the function that says where its idle tasks end
    (``idle_end_function``; None where there is none) as functions of a task,
    for planes that hold ``held`` rows: whether the task stores anything, and
    the function's answer."""
    idle = idle_end_function(source, "task", _SLAB_TASKS, "idle_end")
    stores: list[int] = []
    edges = [sum(held[:plane]) for plane in range(len(held) + 1)]

    def tensor(values: list[int]) -> SimpleNamespace:
        return SimpleNamespace(
            iterator=_Cell(values, stores), layout=SimpleNamespace(stride=(1,))
        )

    namespace: dict[str, Any] = {
        "cutlass": SimpleNamespace(Int32=int, Int64=int, Uint32=int),
        "cute": SimpleNamespace(
            jit=lambda function: function,
            arch=SimpleNamespace(lane_idx=lambda: 0),
        ),
    }
    exec(source + (idle or ""), namespace)
    arguments = (None, tensor(edges), tensor([0] * _SLAB_TASKS))

    def stored(task: int) -> bool:
        stores.clear()
        namespace["task"](task, *arguments)
        return bool(stores)

    def end(task: int) -> int:
        stores.clear()
        answer = namespace["idle_end"](task, *arguments)
        assert not stores
        return answer

    return stored, (end if idle is not None else None)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("", ""),
        # The comparison spelled as an expression, and from its other side.
        ("operator.gt(v_0, mod)", "v_0 > mod"),
        ("operator.gt(v_0, mod)", "operator.lt(mod, v_0)"),
        # One more row a plane: still a prefix.
        ("operator.gt(v_0, mod)", "operator.ge(v_0, mod)"),
        # The task's number through the unsigned type of proven bounds.
        (
            "cutlass.Int32(pid) % num_blocks_0",
            "cutlass.Int32(cutlass.Uint32(cutlass.Int32(pid)) % cutlass.Uint32(num_blocks_0))",
        ),
    ],
)
def test_idle_tasks_end_with_their_plane(old: str, new: str) -> None:
    """The function a task module gets where its mask is a prefix of the
    planes, run as Python beside the task: it answers a task with that task
    exactly where the task stores something, and otherwise with the end of
    the task's plane, before which no task stores anything."""
    source = _SLAB_TASK.replace(old, new)
    assert source != _SLAB_TASK or not old
    # Full and empty planes, one row, all but one row.
    for held in ([70, 0, 33, 6], [0, 0, 0, 0], [70, 70, 70, 70], [1, 69, 0, 1]):
        stored, end = _slab_task(source, held)
        assert end is not None
        stores = [stored(task) for task in range(_SLAB_TASKS)]
        assert sum(stores) >= sum(held)
        for task in range(_SLAB_TASKS):
            answer = end(task)
            if stores[task]:
                assert answer == task
            else:
                assert answer == 70 * (task // 70 + 1)
                assert not any(stores[task:answer])


def test_idle_tasks_end_with_the_tasks_under_a_prefix_of_the_rows() -> None:
    """A mask that compares the task with one bound: the tasks are one
    plane."""
    function = idle_end_function(_PREFIX_TASK, "task", _SLAB_TASKS, "idle_end")
    assert function is not None
    assert function.splitlines()[-1] == (
        "    return cutlass.Int32(pid) if v_0 else cutlass.Int32(280)"
    )
    for rows in (0, 1, 150, 280):
        stored, end = _slab_task(_PREFIX_TASK, [0, rows])
        assert end is not None
        assert [end(task) for task in range(_SLAB_TASKS)] == [
            task if task < rows else _SLAB_TASKS for task in range(_SLAB_TASKS)
        ]
        assert [stored(task) for task in range(_SLAB_TASKS)] == [
            task < rows for task in range(_SLAB_TASKS)
        ]


# Twelve cases of one axis: each departs from the proved form in one place,
# a condition of ``idle_end_function`` of its own, and costs one string
# replacement and one parse (no bind, no render).
@pytest.mark.parametrize(
    ("old", "new"),
    [
        # A bound read at the task's own entry: it may differ within a plane.
        ("cutlass.Int32(add) *", "cutlass.Int32(tile_offset_0) *"),
        # The bound of another plane size than the index, and of two.
        ("floordiv = tile_offset_0 // 70", "floordiv = tile_offset_0 // 35"),
        ("add = 1 + tile_offset_0 // 70", "add = 1 + tile_offset_0 // 71"),
        # A bound computed from a name bound twice, the second time from the
        # task.
        ("    mod = _cute", "    first = first + tile_offset_0\n    mod = _cute"),
        # The rows are a plane's last tasks.
        ("operator.gt(v_0, mod)", "operator.lt(v_0, mod)"),
        # A store the mask does not stand over.
        ("        if v_1:\n", "        if v_0:\n"),
        # A mask bound twice.
        ("    v_2 = first + mod\n", "    v_2 = first + mod\n    v_1 = v_1\n"),
        # An index that differs by lane.
        (", 70)\n", ", 70) + cute.arch.lane_idx()\n"),
        # A helper this module does not know.
        ("helion._compiler.cute.integer_helpers", "operator"),
        # A plane size the source does not state.
        ("floordiv = tile_offset_0 // 70", "floordiv = tile_offset_0 // anchor"),
        # A plane of no task.
        ("// 70\n    first", "// 0\n    first"),
        # A task that writes the table its mask is read from.
        (
            "(dense.iterator + cutlass.Int32(tile_offset_0)).store(value)",
            "(edges.iterator + cutlass.Int32(0)).store(value)",
        ),
    ],
)
def test_no_idle_end_without_a_prefix_mask_over_every_store(old: str, new: str) -> None:
    """Anything but a prefix mask of planes over everything the task stores
    leaves the task module without the function: its tickets all run."""
    source = _SLAB_TASK.replace(old, new)
    assert source != _SLAB_TASK
    ast.parse(source)
    assert idle_end_function(source, "task", _SLAB_TASKS, "idle_end") is None


@cpu_render
def test_task_modules_say_where_their_idle_tasks_end() -> None:
    """A mover whose rows are a prefix of its tasks, or of the planes of its
    tasks, says so in its task module, and the companion role asks before it
    runs a ticket; a mover that writes every row has nothing to say, and its
    role is the role without idle tails."""
    name = companion_device.PRODUCER_IDLE_END
    asked = f"companion_idle = _helion_companion_producer.{name}(companion_first, companion_addr, "
    for kernel, args, end in (
        (_gather_project, _args(), "cutlass.Int32(640)"),
        (
            _slab_gather_project,
            _slab_args(),
            (
                "min((cutlass.Int32(_helion_companion_pid) // cutlass.Int32(160) + "
                "cutlass.Int32(1)) * cutlass.Int32(160), cutlass.Int32(640))"
            ),
        ),
    ):
        # The last form keeps two rows of a call in flight: the function is
        # read off the task of one row.
        packets = PACKETS | {"cute_lane_unroll": 4}
        for producer, rows in ((PRODUCER, 1), (packets, 1), (packets, 2)):
            code = _bind(kernel, args).to_code(_config(producer=producer, rows=rows))
            (joined,) = stage_sources(code)
            (task,) = [
                node.args[0].value
                for node in ast.walk(ast.parse(joined))
                if isinstance(node, ast.Call)
                and ast.unparse(node.func).endswith("code_cache.load")
                and isinstance(node.args[0], ast.Constant)
            ]
            assert idle_tails([task])
            (function,) = [
                node
                for node in ast.parse(task).body
                if isinstance(node, ast.FunctionDef) and node.name == name
            ]
            # Called as the task is: the task, the anchor, the arguments.
            assert [argument.arg for argument in function.args.args] == [
                argument.arg for argument in _task_def(task).args.args
            ]
            (answer,) = [
                node for node in ast.walk(function) if isinstance(node, ast.Return)
            ]
            assert isinstance(answer.value, ast.IfExp)
            assert ast.unparse(answer.value.body) == (
                "cutlass.Int32(_helion_companion_pid)"
            )
            assert ast.unparse(answer.value.orelse) == end
            # It computes and reads: no store, no lane.
            text = ast.unparse(function)
            assert ".store(" not in text and "lane_idx" not in text
            role = ast.unparse(_kernel_def(joined))
            assert role.count(asked) == 1
            # The ticket's tasks stand in the branch of a ticket that runs.
            assert role.index(asked) < role.index(
                "if companion_skip > companion_ticket:"
            )
            assert role.index("cute.arch.atomic_max(companion_ticket_ptr") < role.index(
                "._helion_companion_task(companion_task"
            )
    # Two movers, the second of which writes every row: every ticket runs.
    roots = [dict(PRODUCER), dict(SAVER), dict(CONSUMER_MN)]
    code = _bind(_gather_copy_project, _gather_copy_args()).to_code(
        helion.Config.from_dict(
            {"cross_loop_pipeline": "companion", CONFIGS_KEY: roots}
        )
    )
    (joined,) = stage_sources(code)
    tasks = [
        node.args[0].value
        for node in ast.walk(ast.parse(joined))
        if isinstance(node, ast.Call)
        and ast.unparse(node.func).endswith("code_cache.load")
        and isinstance(node.args[0], ast.Constant)
    ]
    assert [idle_tails([task]) for task in tasks] == [True, False]
    assert not idle_tails(tasks)
    assert "companion_idle = " not in joined and "companion_skip" not in joined


@cpu_render
def test_movers_of_one_task_space_share_the_tickets() -> None:
    """Two movers ahead of the worklist: a ticket hands out rows, a companion
    warp runs each mover's task of a row, and the row's flag says both ran."""
    bound = _bind(_copy_copy_project, _copy_copy_args())
    spec = bound.config_spec
    state = companion_state_of(spec)
    assert state is not None and state.roots is not None and state.declined is None
    facts = state.facts
    assert facts.tasks == ROWS and len(state.roots.producers) == 2
    # The worklist waits for the rows of the first and reads nothing of the
    # second, whose rows only have to be written by the end of the launch.
    assert [mover.shared for mover in facts.producers] == [
        (CompanionShared("dense", by_row=True),),
        (),
    ]
    first, second = (mover.source for mover in facts.producers)
    for source, own in (
        (first, "hl.load(source"),
        (second, "hl.load(extra"),
        (facts.consumer_source, "hl.load(dense"),
    ):
        assert [
            marker
            for marker in ("hl.load(source", "hl.load(extra", "hl.load(dense")
            if marker in source
        ] == [own]
    # A config per root in the order of the loops, the worklist's last.
    roots = [dict(PRODUCER), dict(SAVER), dict(CONSUMER_MN)]
    config = helion.Config.from_dict(
        {"cross_loop_pipeline": "companion", CONFIGS_KEY: roots}
    )
    normalized = spec.normalized_config(config).config[CONFIGS_KEY]
    assert [root["cute_pdl"] for root in normalized] == [False, False, True]
    assert [root["block_sizes"] for root in normalized[:2]] == [
        [FEATURES],
        [FEATURES // 2],
    ]
    with pytest.raises(
        InvalidConfig,
        match=r"must be \[producer config, producer config, consumer config\]",
    ):
        spec.normalized_config(
            {"cross_loop_pipeline": "companion", CONFIGS_KEY: roots[1:]}
        )
    named = spec.normalized_config({"cross_loop_pipeline": "companion"})
    assert [root["block_sizes"] for root in named.config[CONFIGS_KEY][:2]] == [
        [FEATURES],
        [FEATURES // 2],
    ]

    code = bound.to_code(config)
    (joined,) = stage_sources(code)
    kernel = _kernel_def(joined)
    parameters = [argument.arg for argument in kernel.args.args]
    # The worklist's launch arguments, each mover's in the order of the
    # movers, the state, then what the launcher builds.
    assert parameters[:4] == ["offsets", "dense", "weight", "out"]
    assert parameters[4:10] == [f"companion_arg_{i}" for i in range(5)] + [
        "companion_state"
    ]
    tasks = {
        ast.unparse(node.targets[0]): node.value.args[0].value
        for node in ast.parse(joined).body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func).endswith("code_cache.load")
        and isinstance(node.value.args[0], ast.Constant)
    }
    assert list(tasks) == ["_helion_companion_producer", "_helion_companion_producer_1"]
    assert [
        [argument.arg for argument in _task_def(task).args.args][2:]
        for task in tasks.values()
    ] == [["offsets", "source", "dense"], ["extra", "saved"]]
    # One loop over the ticket's rows runs both tasks of a row, the first
    # mover's first; one count follows the loop.
    (rows,) = [
        node
        for node in ast.walk(kernel)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "companion_task"
    ]
    task = "._helion_companion_task(companion_task, companion_addr, "
    first_arguments = "companion_arg_0, companion_arg_1, companion_arg_2)"
    assert [ast.unparse(statement) for statement in rows.body] == [
        f"_helion_companion_producer{task}{first_arguments}",
        f"_helion_companion_producer_1{task}companion_arg_3, companion_arg_4)",
    ]
    assert (
        ast.unparse(kernel).count("cute.arch.atomic_add(cute.make_ptr(cutlass.Uint32")
        == 1
    )
    name = _copy_copy_project.name
    assert (
        f"        (_helion_companion_producer.{name}, "
        f"_helion_companion_producer_1.{name},),\n" in joined
    )

    # The host launches once, with the movers' arguments in that order.
    namespace: dict[str, Any] = {}
    exec(code, namespace)
    args = _copy_copy_args()
    launches = []
    launch_state = torch.zeros(4, dtype=torch.int32)
    with patch.object(companion_launch, "companion_state", return_value=launch_state):
        out = namespace[name](
            *args,
            _launcher=lambda kernel, grid, *operands, **kwargs: launches.append(
                (operands, kwargs)
            ),
        )
    ((operands, kwargs),) = launches
    dense, source, offsets, weight, extra, saved, _capacity = args
    assert kwargs == {
        "block": (32, 8 + 2, 1),
        "cute_compile_options": f"--ptxas-options='{TCGEN05_PERSISTENT_PTXAS_OPTIONS}'",
    }
    assert [id(x) for x in operands] == [
        id(x)
        for x in (
            *(offsets, dense, weight, out),
            *(offsets, source, dense),
            *(extra, saved),
            launch_state,
        )
    ]

    # Movers of different row counts have no task space to share.
    short = _bind(_copy_copy_project, _copy_copy_args(CAPACITY))
    assert companion_state_of(short.config_spec) is None


def _guarded(
    kernel: Kernel[Any],
    args: tuple[object, ...],
    consumer: dict[str, object] = CONSUMER_MN,
) -> ast.AST:
    """The joined kernel of ``kernel``'s pipeline, a ``PRODUCER`` config for
    every mover and ``consumer`` for the worklist."""
    bound = _bind(kernel, args)
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.roots is not None and state.declined is None
    movers = len(state.roots.producers)
    config = _config().config | {
        CONFIGS_KEY: [dict(PRODUCER), *[dict(SAVER)] * (movers - 1), dict(consumer)]
    }
    (joined,) = stage_sources(bound.to_code(helion.Config.from_dict(config)))
    return _kernel_def(joined)


@cpu_render
def test_no_root_stores_into_the_memory_of_a_table_the_guard_reads() -> None:
    """The guard reads the address table ahead of every root.  A mover that
    stores its rows into the storage of its own table would load, in later
    tasks, addresses the guard never compared: the storage facts are asked
    for a table against the stores of the root that loads it too.  Without a
    guard the same call is the mover's own order, as it is under the barrier
    (``test_arguments_that_share_storage_keep_the_barrier``)."""
    _dense, template, _ptrs, offsets, weight, out = _output_args()
    held = torch.empty(2 * ROWS * FEATURES + 8 * ROWS, dtype=torch.uint8)
    rows = held[: 2 * ROWS * FEATURES].view(torch.bfloat16).view(ROWS, FEATURES)
    table = held[2 * ROWS * FEATURES :].view(torch.int64)
    spec = _bind(
        _output_argument, (rows, template, table, offsets, weight, out)
    ).config_spec
    assert companion_state_of(spec) is None
    assert spec.cross_loop_pipeline is None or (
        spec.cross_loop_pipeline.choices == ("barrier",)
    )


@cpu_render
def test_address_mover_shares_the_launch_with_a_store_into_an_argument() -> None:
    """A mover reads its rows at addresses and the worklist stores into an
    argument, which an address may name.  The loops share the launch with the
    alias guard: the companion warps compare every address of the mover's
    table with the argument's bytes before their first claim, and the TMA
    warp stands at the guard's gate ahead of its tiles."""
    bound = _bind(_output_argument, _output_args())
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.roots is not None and state.declined is None
    # The table: the tensor the mover loads its addresses from, an address
    # per entry, each read for a template's bytes.  The other root's store:
    # the worklist's (root 1) into ``out``.
    assert state.facts.addresses == (
        CompanionAddresses(
            producer=0,
            table="ptrs",
            entries=ROWS,
            nbytes=2 * FEATURES,
            stored=((1, "out", 2 * ROWS * WIDTH),),
        ),
    )
    kernel = _guarded(_output_argument, _output_args(), CONSUMER_MN_INTO)
    parameters = [argument.arg for argument in kernel.args.args]
    assert parameters[:7] == ["offsets", "dense", "weight", "out"] + [
        f"companion_arg_{i}" for i in range(3)
    ]
    body = ast.unparse(kernel)
    # The mover's launch arguments are offsets, ptrs, dense.
    table = "cutlass.Int64(companion_arg_1.iterator.toint())"
    stored = "cutlass.Int64(out.iterator.toint())"
    assert (
        f"companion_guard_at = cute.arch.load(cute.make_ptr(cutlass.Int64, {table} + "
        f"min(companion_guard_entry, cutlass.Int64({ROWS - 1})) * cutlass.Int64(8), "
        "cute.AddressSpace.gmem), cutlass.Int64)" in body
    )
    assert (
        f"companion_guard_at < {stored} + cutlass.Int64({2 * ROWS * WIDTH})) & "
        f"(companion_guard_at > {stored} - cutlass.Int64({2 * FEATURES}))" in body
    )
    # The check and its answer stand ahead of the first claim; the gate ahead
    # of the first tile's wait.  The gate reads the arrivals, then the alias
    # word: a warp raises the word ahead of its arrival.
    order = [
        body.index(marker)
        for marker in (
            "companion_wait_guard_seen = ",
            "companion_wait_guard_tag = ",
            "companion_wait_guard_open = cute.arch.vote_all_sync(",
            "companion_wait_first = ",
            "companion_guard_found = ",
            "companion_guard_aliased = ",
            "if companion_guard_aliased:",
            "companion_ticket = cutlass.Int32(0)",
            "if not companion_guard_aliased:",
        )
    ]
    assert order == sorted(order)
    # One producer: where an address names the output, the gate waits for a
    # check's arrival and the producer's, per companion warp.
    assert (
        "companion_wait_guard_need = companion_wait_guard_warps * (cutlass.Int64(2) "
        "if companion_wait_guard_tag == companion_wait_guard_launch else "
        "cutlass.Int64(1))" in body
    )
    # Nothing clears the guard's words: a launch reads them by its number.
    assert "cute.arch.store(cute.make_ptr(cutlass.Int64, companion" not in body


@cpu_render
def test_address_mover_shares_the_launch_with_a_mover_into_an_argument() -> None:
    """Two movers, the first reading at addresses, the second storing into
    an argument an address may name.  Where one does, the launch runs every
    task of the first mover, then every task of the second, then the tiles:
    the order of the source."""
    bound = _bind(_gather_copy_project, _gather_copy_args())
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.roots is not None and state.declined is None
    # The second mover is root 1; the worklist's output is the kernel's own.
    assert state.facts.addresses == (
        CompanionAddresses(
            producer=0,
            table="ptrs",
            entries=ROWS,
            nbytes=2 * FEATURES,
            stored=((1, "saved", ROWS * FEATURES),),
        ),
    )
    kernel = _guarded(_gather_copy_project, _gather_copy_args())
    (ordered,) = [
        node
        for node in ast.walk(kernel)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "companion_guard_aliased"
    ]
    # In the order of the lines: the first mover's tasks, the arrivals behind
    # them that every warp waits for, the second mover's tasks.  The gate
    # waits for the arrivals behind those.
    steps = sorted(
        (node.lineno, ast.unparse(node.func), ast.unparse(node.args[0]))
        for node in ast.walk(ordered)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func).endswith(
            ("._helion_companion_task", "vote_all_sync")
        )
    )
    assert [step[1:] for step in steps] == [
        ("_helion_companion_producer._helion_companion_task", "companion_task"),
        (
            "cute.arch.vote_all_sync",
            "companion_guard_seen >= companion_guard_warps * cutlass.Int64(2)",
        ),
        ("_helion_companion_producer_1._helion_companion_task", "companion_task"),
    ]
    assert "(cutlass.Int64(3) if companion_wait_guard_tag == " in ast.unparse(kernel)
    # The second mover's argument is its own launch argument.
    assert "cutlass.Int64(companion_arg_4.iterator.toint())" in ast.unparse(kernel)


@cpu_render
def test_address_movers_of_one_table_share_its_scan() -> None:
    """Two movers read at the addresses of one table and each stores into an
    argument: an address may name what the other mover stores, either way.
    The launch scans the table once, against both arguments."""
    args = (*_args(), torch.empty((ROWS, FEATURES // 2), dtype=torch.bfloat16))
    bound = _bind(_two_gathers_project, args)
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.roots is not None and state.declined is None
    rows, saved = 2 * ROWS * FEATURES, ROWS * FEATURES
    assert state.facts.addresses == (
        CompanionAddresses(
            producer=0,
            table="ptrs",
            entries=ROWS,
            nbytes=2 * FEATURES,
            stored=((1, "saved", saved),),
        ),
        CompanionAddresses(
            producer=1,
            table="ptrs",
            entries=ROWS,
            nbytes=2 * FEATURES,
            stored=((0, "dense", rows),),
        ),
    )
    body = ast.unparse(_guarded(_two_gathers_project, args))
    # The movers' launch arguments: offsets, ptrs, dense; offsets, ptrs, saved.
    assert body.count("companion_guard_at = cute.arch.load(") == 1
    assert "cutlass.Int64(companion_arg_1.iterator.toint()) + min(" in body
    for stored, nbytes in (("companion_arg_5", saved), ("companion_arg_2", rows)):
        first = f"cutlass.Int64({stored}.iterator.toint())"
        assert (
            f"(companion_guard_at < {first} + cutlass.Int64({nbytes})) & "
            f"(companion_guard_at > {first} - cutlass.Int64({2 * FEATURES}))" in body
        )


@cpu_render
def test_launch_without_an_address_another_root_could_store_at_has_no_guard() -> None:
    """The gather whose projection stores into the kernel's own tensor: no
    address the caller passes can name it, and the launch has no guard."""
    state = companion_state_of(_bind(_gather_project, _args()).config_spec)
    assert state is not None and state.facts.addresses == ()
    code, joined, _task = _rendered()
    assert "guard" not in joined and "'guard'" not in code


@cpu_render
def test_worklist_waits_for_the_rows_of_one_producer() -> None:
    """A grouped worklist waits in its TMA warp for rows of its row operand:
    the pipeline is declined when a task of the operand's producer is not a
    row of it, or when the worklist reads the tensor of a second producer."""
    bound = _bind(_kernel(_reversed_rows_fn), _copy_args())
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.roots is None
    (mover,) = state.facts.producers
    assert mover.shared == (CompanionShared("dense", by_row=False),)
    assert state.declined == worklist_refusal(state.facts)
    assert state.declined is not None and "does not write one row" in state.declined
    assert bound.config_spec.cross_loop_pipeline is not None
    assert bound.config_spec.cross_loop_pipeline.choices == ("barrier",)

    def facts(*movers: tuple[str, ...]) -> CompanionFacts:
        return CompanionFacts(
            producers=tuple(
                CompanionProducer(
                    shared=tuple(CompanionShared(name, by_row=True) for name in names),
                    source="",
                )
                for names in movers
            ),
            tasks=ROWS,
            consumer_source="",
            first_line=1,
            rows=tuple(
                CompanionRows(name, 2 * FEATURES, 0, readers=((name, 0),))
                for names in movers
                for name in names
            ),
        )

    assert worklist_refusal(facts(("dense",))) is None
    assert worklist_refusal(facts((), ("dense",))) is None
    # Two tensors, of two movers or of one.
    for movers in ((("dense",), ("scales",)), (("dense", "scales"),)):
        refusal = worklist_refusal(facts(*movers))
        assert refusal is not None and "reads 2 the producers write" in refusal
    # The worklist loads the mover's storage through another tensor, through
    # a second one, or at a second place.
    for readers, loads in (
        ((("words", 0),), 1),
        ((("dense", 0), ("words", 0)), 2),
        ((("dense", 0),), 2),
    ):
        rows = CompanionRows("dense", 2 * FEATURES, 0, readers=readers, loads=loads)
        refusal = worklist_refusal(dataclasses.replace(facts(("dense",)), rows=(rows,)))
        assert refusal is not None and f"has {loads} loads of the storage" in refusal


@cpu_render
def test_a_block_scaled_consumer_takes_no_windows() -> None:
    """A launch whose roots store windows of one tensor is a launch with the
    alias guard, whose barriers the grid of a batched block-scaled
    contraction does not keep: such a consumer refuses facts with windows,
    as it refuses those with address tables."""
    operands = gathered_mxfp8_operands("cpu", e=3, m=137, k=512, columns=128)
    state = companion_state_of(_bind(gathered_mxfp8, operands[:-1]).config_spec)
    assert state is not None and state.roots is not None and state.declined is None
    assert block_scaled_refusal(state.facts) is None
    windows = dataclasses.replace(state.facts, windows=(_window_facts(_WINDOWS[0]),))
    refusal = block_scaled_refusal(windows)
    assert refusal is not None and "store windows of one tensor" in refusal


@cpu_render
def test_no_root_stores_into_the_memory_of_a_window_integer() -> None:
    """The guard reads the integers that place and bound the windows ahead
    of every root.  A root that stores into the memory of one, under another
    tensor, could move its window behind the guard: the storage facts are
    asked for each table against every root's stores, those of the root
    that loads it too.  The mover's base inside the storage of the rows it
    writes keeps the barrier."""
    dense, template, ptrs, offsets, weight, buffer, _base, field, form = (
        _save_gate_args()
    )
    held = torch.empty(2 * SAVE_ROWS * FEATURES, dtype=torch.uint8)
    rows = held.view(torch.bfloat16).view(SAVE_ROWS, FEATURES)
    base = held[:8].view(torch.int64)
    assert base.untyped_storage()._cdata == rows.untyped_storage()._cdata
    refused = _bind(
        _kernel(_gather_save_gate_fn),
        (rows, template, ptrs, offsets, weight, buffer, base, field, form),
    )
    assert companion_state_of(refused.config_spec) is None
    fragment = refused.config_spec.cross_loop_pipeline
    assert fragment is None or "companion" not in fragment.choices


@cpu_render
@pytest.mark.parametrize(
    "form",
    [
        "placed by the row",
        "read back",
        "moved base",
        "base of 32 bits",
        "row of 32 bits",
        "column of 32 bits",
        "divisor past 32 bits",
        "rows past 64 bits",
        "every row gates",
    ],
)
def test_windows_the_launch_cannot_compare_keep_the_barrier(form: str) -> None:
    """Two roots that store into one flat tensor keep their loops apart
    where the launch could not tell their rows apart: a base that is no
    value of the launch, a tensor a root reads back, or a base a root
    stores.  The launch compares in 64 bits: a mover that places its rows by
    a product of 32 bits (a base of 32 bits makes the idiom's product one),
    or adds a column of 32 bits to their place, stores where that wraps to,
    which is not where the launch would look; a divisor the base's integers
    do not hold is another number in the mover's division than in the
    launch's; and rows whose ends 64 bits do not hold are none it could
    compare.  A worklist whose stores no group's row count masks may store
    rows ahead of its window or behind it, and nothing the launch reads
    says so."""
    refused = _bind(_kernel(_gather_save_gate_fn), _save_gate_args(form))
    assert companion_state_of(refused.config_spec) is None
    fragment = refused.config_spec.cross_loop_pipeline
    assert fragment is None or "companion" not in fragment.choices


@cpu_render
def test_an_axis_without_an_extent_names_no_windows() -> None:
    """A block size that is used over two extents leaves its task axes none
    (``TaskAxis.extent`` is None).  The analysis runs for every kernel when
    its heuristics are registered: it finds no windows there, and no
    producer over such a row axis, and it does not fail the bind."""
    bound = _bind(_kernel(_gather_save_gate_fn), _save_gate_args())
    env, host = bound.env, bound.host_function
    graph = host.device_ir.tile_dependency_graph
    families = graph.task_families
    with companion_pipeline.entered(env), host:
        found = companion_pipeline.analyze_companion_roots(env, host)
        assert found is not None and found.windows
        # The mover's columns, its rows, and the worklist's rows.
        for root, at in ((0, 1), (0, 0), (1, 1)):
            axes = list(families[root].axes)
            axes[at] = dataclasses.replace(axes[at], extent=None)
            changed = list(families)
            changed[root] = dataclasses.replace(families[root], axes=tuple(axes))
            other = dataclasses.replace(graph, task_families=type(families)(changed))
            with patch.object(host.device_ir, "tile_dependency_graph", other):
                found = companion_pipeline.analyze_companion_roots(env, host)
            assert found is None or not found.windows, (root, at)


@cpu_render
def test_a_base_of_32_bits_places_rows_of_64_bits() -> None:
    """The base may be an integer of 32 bits where the place is one of 64:
    its quotient by a divisor it holds cannot wrap, and the launch reads the
    base as the mover does, four bytes of it."""
    bound = _bind(
        _kernel(_gather_save_gate_fn), _save_gate_args("base of 32 bits, rows of 64")
    )
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.declined is None
    (pair,) = state.facts.windows
    assert pair.mover == CompanionWindowBase("byte_offset", 0, 2, 1, 4)


def test_a_rows_expression_is_walked_once() -> None:
    """The analysis follows the expression of a worklist's row to the tiles
    it is computed from, each value once: sixty sums deep, every sum of the
    last one twice, the walk ends at once and names the tile once.  A value
    the worklist loads (a group's first row) is no tile's."""
    graph = torch.fx.Graph()
    tile = graph.call_function(tile_ops.tile_index, (graph.placeholder("tile"),))
    loaded = graph.call_function(
        memory_ops.load, (graph.placeholder("offsets"), [tile], None, None)
    )
    value = graph.call_function(operator.add, (loaded, tile))
    for _ in range(60):
        value = graph.call_function(operator.add, (value, value))
    assert companion_pipeline._row_tiles(value) == [tile]
    assert companion_pipeline._row_tiles(loaded) == []


@cpu_render
def test_two_roots_store_windows_of_one_flat_tensor() -> None:
    """A mover saves its rows into a flat tensor the worklist also stores
    rows of, each from a base the launch reads, and neither loads it.  The
    loops share the launch: the stores need no order where the windows lie
    apart, and the launch's guard compares the two bases before any root
    stores.

    A window is the rows its root can store.  Every store of the mover is
    masked by the layout's last offset and every row of the worklist lies
    below an offset of its layout, so the guard reads the offsets too: a
    buffer laid out for the rows of the call takes both loops."""
    # Kernels outside this repository read the markers by module and name.
    assert vars(companion_pipeline)["COMPANION_WINDOWS_ABI"] == 1
    assert vars(companion_pipeline)["COMPANION_LIVE_WINDOWS_ABI"] == 1
    bound = _bind(_kernel(_gather_save_gate_fn), _save_gate_args())
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.roots is not None and state.declined is None
    facts = state.facts
    # The worklist waits for the rows of ``dense`` alone: the buffer is no
    # tensor it reads of the mover.
    assert [producer.shared for producer in facts.producers] == [
        (CompanionShared("dense", by_row=True),)
    ]
    pair = CompanionWindows(
        name="buffer",
        elements=SAVE_ELEMENTS,
        producer=0,
        # A row a task from element ``byte_offset[0] // 2`` on, to the end
        # of the last row's columns; the tasks below ``offsets[4]`` store.
        mover=CompanionWindowBase("byte_offset", 0, 2, 1, 8),
        mover_elements=SAVE_ROWS * FEATURES,
        mover_rows=SAVE_ROWS,
        mover_pitch=FEATURES,
        mover_live=CompanionWindowRows("offsets", GROUPS, 1, 8),
        # A row of ``WIDTH`` elements for every row of the worklist, from
        # element ``(field[0] // 16) * 8`` on; a group's rows end below an
        # offset of the layout.
        worklist=CompanionWindowBase("field", 0, 16, 8, 8),
        worklist_elements=SAVE_ROWS * WIDTH,
        worklist_rows=SAVE_ROWS,
        worklist_pitch=WIDTH,
        worklist_live=CompanionWindowRows("offsets", 0, GROUPS + 1, 8),
    )
    assert facts.windows == (pair,)
    # The host's answer for a buffer laid out for the rows of a call: the
    # worklist's rows right behind the mover's.  With every row it holds
    # both; with 480 rows of 768 the worklist's field lies inside the rows
    # the mover could store, and apart from the rows it can.
    behind = 2 * 480 * FEATURES
    assert pair.apart(0, 2 * SAVE_ROWS * FEATURES)
    assert not pair.apart(0, behind)
    assert not pair.apart(0, behind, mover_limit=SAVE_ROWS, worklist_end=SAVE_ROWS)
    assert pair.apart(0, behind, mover_limit=480, worklist_end=480)
    assert not pair.apart(0, behind - 16, mover_limit=480, worklist_end=480)
    # The other order, and rows past the buffer's end.
    assert pair.apart(2 * 480 * WIDTH, 0, mover_limit=480, worklist_end=480)
    assert not pair.apart(2 * 480 * WIDTH - 2, 0, mover_limit=480, worklist_end=480)
    last = 2 * (SAVE_ELEMENTS - 480 * WIDTH)
    assert pair.apart(0, last, mover_limit=0, worklist_end=480)
    assert not pair.apart(0, last + 16, mover_limit=0, worklist_end=480)
    # A root that stores no row meets nothing; a limit outside the mover's
    # tasks reads as none and as all of them.
    assert pair.apart(0, 0, mover_limit=0, worklist_end=SAVE_ROWS)
    assert pair.apart(0, 0, mover_limit=SAVE_ROWS, worklist_end=0)
    assert pair.apart(0, 0, mover_limit=-3, worklist_end=SAVE_ROWS)
    assert not pair.apart(0, behind, mover_limit=SAVE_ROWS + 9, worklist_end=480)
    assert not pair.apart(-2, 0, mover_limit=0, worklist_end=0)
    # An offset past the worklist's rows, or a negative one, is a group with
    # rows outside the window: no layout of the buffer holds both loops.
    apart = 2 * SAVE_ROWS * FEATURES
    assert pair.apart(0, apart, mover_limit=480, worklist_end=SAVE_ROWS)
    assert not pair.apart(0, apart, mover_limit=480, worklist_end=SAVE_ROWS + 1)
    assert not pair.apart(
        0, apart, mover_limit=480, worklist_end=480, worklist_begin=-16
    )
    # An address the mover reads at may name the buffer, which the worklist
    # stores: the tables stand beside the windows.
    (table,) = facts.addresses
    assert table.stored == ((1, "buffer", 2 * SAVE_ELEMENTS),)
    # A save without the mask: every task may store, whatever the layout
    # says, and the launch compares all of the mover's rows.
    unmasked = _bind(_kernel(_gather_save_gate_fn), _save_gate_args("every task saves"))
    other = companion_state_of(unmasked.config_spec)
    assert other is not None and other.declined is None
    assert other.facts.windows == (dataclasses.replace(pair, mover_live=None),)
    (every,) = other.facts.windows
    assert not every.apart(0, behind, mover_limit=480, worklist_end=480)
    assert every.apart(0, 2 * SAVE_ROWS * FEATURES, mover_limit=480, worklist_end=480)

    consumer = CONSUMER_MN_GROUPS | {
        "tcgen05_grouped_worklist_mma_n": 192,
        "tcgen05_ab_stages": 8,
    }
    code = bound.to_code(_config(consumer=consumer))
    assert "'guard': ['ptrs'], 'windows': ['buffer']" in code
    (joined,) = stage_sources(code)
    body = ast.unparse(_kernel_def(joined))
    # The mover's launch arguments are offsets, byte_offset, ptrs, dense,
    # buffer; the field is the worklist's.
    w = "companion_guard_window_0"
    saved = (
        f"{w}_saved = cute.arch.load(cute.make_ptr(cutlass.Int64, "
        "cutlass.Int64(companion_arg_1.iterator.toint()) + cutlass.Int64(0), "
        "cute.AddressSpace.gmem), cutlass.Int64)"
    )
    field = (
        f"{w}_field = cute.arch.load(cute.make_ptr(cutlass.Int64, "
        "cutlass.Int64(field.iterator.toint()) + cutlass.Int64(0), "
        "cute.AddressSpace.gmem), cutlass.Int64)"
    )
    assert saved in body and field in body
    assert f"{w}_save = max({w}_saved, cutlass.Int64(0)) // cutlass.Int64(2)" in body
    # A field of any size is cut to the unit behind the buffer's last.
    assert (
        f"{w}_rows = min(max({w}_field, cutlass.Int64(0)) // cutlass.Int64(16), "
        f"cutlass.Int64({SAVE_ELEMENTS // 8 + 1})) * cutlass.Int64(8)" in body
    )
    # The mover's tasks below the layout's last offset store: its elements
    # end with the last of them.
    limit = (
        "cute.arch.load(cute.make_ptr(cutlass.Int64, "
        f"cutlass.Int64(companion_arg_0.iterator.toint()) + cutlass.Int64({8 * GROUPS}), "
        "cute.AddressSpace.gmem), cutlass.Int64)"
    )
    assert (
        f"{w}_tasks = min(max({limit}, cutlass.Int64(0)), cutlass.Int64({SAVE_ROWS}))"
        in body
    )
    assert (
        f"{w}_kept = min({w}_tasks, cutlass.Int64(1)) * max({w}_tasks * "
        f"cutlass.Int64({FEATURES}) - cutlass.Int64(0), cutlass.Int64(0))" in body
    )
    # The worklist's rows end below the largest offset of its layout: the
    # lanes share the offsets, each checks the window of its own.
    assert (
        f"for {w}_turn in range(cutlass.Int32((cutlass.Int64({GROUPS + 1}) + "
        "companion_guard_slots - cutlass.Int64(1)) // companion_guard_slots)):" in body
    )
    assert (
        f"{w}_end = cute.arch.load(cute.make_ptr(cutlass.Int64, "
        "cutlass.Int64(offsets.iterator.toint()) + cutlass.Int64(0) + "
        f"min({w}_entry, cutlass.Int64({GROUPS})) * cutlass.Int64(8), "
        "cute.AddressSpace.gmem), cutlass.Int64)" in body
    )
    assert (
        f"{w}_taken = min(max({w}_end, cutlass.Int64(0)), cutlass.Int64({SAVE_ROWS})) * "
        f"cutlass.Int64({WIDTH})" in body
    )
    # The rows the mover can store end inside the buffer, or the launch
    # keeps the order of the source: the mover's store places them in the
    # kernel's index type, which holds the buffer's elements, and an Int32
    # one wraps past them.
    # So it does for a negative field, which names no window of the buffer.
    assert (
        f"companion_guard_hit = companion_guard_hit | ({w}_saved < cutlass.Int64(0)) | "
        f"({w}_field < cutlass.Int64(0)) | "
        f"({w}_kept > cutlass.Int64(0)) & ({w}_save > cutlass.Int64({SAVE_ELEMENTS}) "
        f"- {w}_kept)" in body
    )
    # The worklist's rows end inside the buffer, or it stores only what lies
    # inside of them.  The comparisons are of differences, which 64 bits
    # hold whatever the two integers are.
    assert f"{w}_moved = {w}_rows > cutlass.Int64({SAVE_ELEMENTS}) - {w}_taken" in body
    # An offset of the layout that is negative or past the worklist's rows
    # gives a group rows outside the window.
    assert (
        f"{w}_outside = ({w}_end < cutlass.Int64(0)) | "
        f"({w}_end > cutlass.Int64({SAVE_ROWS}))" in body
    )
    assert f"& ({w}_outside | {w}_moved | {w}_meet)" in body
    assert (
        f"{w}_meet = ({w}_kept > cutlass.Int64(0)) & ({w}_taken > cutlass.Int64(0)) & "
        f"({w}_save - {w}_rows < {w}_taken) & ({w}_rows - {w}_save < {w}_kept)" in body
    )
    # The check stands with the tables' ahead of the first claim, and the
    # TMA warp at the guard's gate ahead of its tiles.
    order = [
        body.index(marker)
        for marker in (
            "companion_wait_guard_open = cute.arch.vote_all_sync(",
            "companion_wait_first = ",
            "companion_guard_at = ",
            f"{w}_meet = ",
            "companion_guard_found = ",
            "if companion_guard_aliased:",
            "companion_ticket = cutlass.Int32(0)",
        )
    ]
    assert order == sorted(order)
    # The worklist in a launch of its own, which the device test compares
    # with, compiles under the root's config and stores the same two windows.
    dense, _template, _ptrs, offsets, weight, buffer, _saved, field, _form = (
        _save_gate_args()
    )
    alone = _bind(_kernel(_gate_save_fn), (dense, offsets, weight, buffer, field))
    assert companion_state_of(alone.config_spec) is None
    worklist = ast.unparse(ast.parse(alone.to_code(helion.Config.from_dict(consumer))))
    stores = [
        line.strip()
        for line in body.splitlines()
        if "buffer" in line and "companion_" not in line
    ]
    assert stores and all(line in worklist for line in stores)


@cpu_render
def test_roots_that_cannot_share_a_launch_are_refused() -> None:
    bound = _bind(_gather_project, _args())
    # Four warps per task.
    with pytest.raises(BackendUnsupported, match="one warp per task"):
        bound.to_code(_config(producer=PRODUCER | {"num_threads": [128]}))
    # Two tiles along a row: a task is not a row.
    with pytest.raises(BackendUnsupported, match="one warp per task"):
        bound.to_code(_config(producer=PRODUCER | {"block_sizes": [FEATURES // 2]}))
    # A consumer that is not the grouped worklist.
    with pytest.raises(BackendUnsupported, match="companion pipeline"):
        bound.to_code(_config(consumer={"block_sizes": [32, 32, 16]}))


@cpu_render
def test_knobs_are_validated() -> None:
    spec = _bind(_gather_project, _args()).config_spec
    for key, value in (
        (WARPS_KEY, 0),
        (WARPS_KEY, 9),
        (CHUNK_KEY, 0),
        (ROWS_KEY, 0),
        (ROWS_KEY, 9),
        (ROWS_KEY, 2.0),
        # Three rows at a time leave a ticket of four with a row over.
        (ROWS_KEY, 3),
    ):
        config = _config()
        config.config[key] = value
        with pytest.raises(InvalidConfig, match=key):
            spec.normalized_config(config)
    config = _config()
    config.config[CONFIGS_KEY] = [dict(PRODUCER)]
    with pytest.raises(InvalidConfig, match=CONFIGS_KEY):
        spec.normalized_config(config)
    # The roots' configs are normalized by the roots' own config specs.
    config = _config(producer=PRODUCER | {"num_threads": [48]})
    with pytest.raises(InvalidConfig):
        spec.normalized_config(config)
    # A config that names only the pipeline: the knobs' defaults, and without
    # seeds the roots' default configs, the producer's in the companion form.
    named = spec.normalized_config({"cross_loop_pipeline": "companion"})
    assert named.config[WARPS_KEY] == 2 and named.config[CHUNK_KEY] == 4
    assert named.config[ROWS_KEY] == 1
    # Rows at a time divide the chunk and the tasks; a search's config is
    # moved to the most rows within what it named that do.
    for chunk, rows, fixed in ((8, 4, 4), (4, 8, 4), (6, 4, 2), (1, 2, 1), (5, 5, 5)):
        config = _config(chunk=chunk, rows=rows)
        if rows == fixed:
            assert spec.normalized_config(config).config[ROWS_KEY] == rows
            continue
        with pytest.raises(InvalidConfig, match=ROWS_KEY):
            spec.normalized_config(config)
        raw = dict(config.config)
        spec.normalize(raw, _fix_invalid=True)
        assert raw[ROWS_KEY] == fixed and raw[CHUNK_KEY] == chunk
    assert named.config[CONFIGS_KEY][0]["num_threads"] == [32]
    assert named.config[CONFIGS_KEY][0]["block_sizes"] == [FEATURES]
    assert spec.normalized_config(named) == named
    assert helion.Config.from_json(named.to_json()) == named


@cpu_render
@pytest.mark.parametrize(
    ("fn", "args"),
    [
        (_offset_address_fn, _output_args),
        (_local_rows_fn, lambda: _copy_args()[1:]),
        (_viewed_rows_fn, lambda: _copy_args()[1:2]),
        (_two_views_fn, lambda: _copy_args()[1:2]),
        (_returned_view_fn, lambda: _copy_args()[:2]),
        (_state_argument_fn, lambda: _copy_args()[:2]),
        (companion_named_fn, lambda: _copy_args()[:2]),
        (_counted_rows_fn, lambda: (*_copy_args(), torch.tensor(4))),
        (_tuned_rows_fn, _copy_args),
        (_shared_block_rows_fn, _copy_args),
        (_aliased_block_rows_fn, _copy_args),
        (_named_registration_fn, _copy_args),
        (_row_pairs_fn, _copy_args),
        (
            _mover_of_a_mover_fn,
            lambda: (
                *_copy_args(),
                torch.empty((ROWS, FEATURES), dtype=torch.bfloat16),
            ),
        ),
    ],
)
def test_other_programs_keep_the_barrier(fn: Any, args: Any) -> None:
    # One axis of fourteen programs, each kept out of the join for a reason of
    # its own, which its function's docstring names.
    bound = _bind(_kernel(fn), args())
    spec = bound.config_spec
    assert companion_state_of(spec) is None
    assert spec.cross_loop_pipeline is None or spec.cross_loop_pipeline.choices == (
        "barrier",
    )
    config = dict(spec.default_config().config) | {"cross_loop_pipeline": "companion"}
    with pytest.raises(InvalidConfig, match="cross_loop_pipeline"):
        spec.normalized_config(config)


@cpu_render
def test_a_view_of_the_callers_tensor_is_one_storage_in_every_slice() -> None:
    """What ``_viewed_rows_fn`` and ``_two_views_fn`` are refused for is the
    allocation: the same loops over a tensor of the caller's are a mover and
    its consumer."""
    dense, source = _copy_args()[:2]
    state = companion_state_of(
        _bind(_kernel(_viewed_argument_fn), (dense, source)).config_spec
    )
    assert state is not None
    (mover,) = state.facts.producers
    assert mover.shared == (CompanionShared("moved", by_row=True),)
    assert state.facts.rows == (
        CompanionRows(
            "moved", row_bytes=2 * FEATURES, row_offset=0, readers=(("dense", 0),)
        ),
    )


@cpu_render
def test_arguments_that_share_storage_keep_the_barrier() -> None:
    """Two tensors of the caller are two allocations to the dependency
    analysis and may be one memory in the call.  The weights as a view of the
    rows the mover writes: the first tiles would wait for their own rows and
    read weights the mover has not written.  The pipeline is offered where
    the binding's storage facts prove what a loop stores apart from what the
    other loops access; a call whose arguments share storage is another
    binding, which keeps the barrier.  An argument no loop accesses (the
    template of the peer rows, a row of the mover's tensor) does not count."""

    def offered(args: tuple[object, ...]) -> bool:
        spec = _bind(_gather_project, args).config_spec
        state = companion_state_of(spec)
        if state is None:
            assert spec.cross_loop_pipeline is None or (
                spec.cross_loop_pipeline.choices == ("barrier",)
            )
            return False
        return state.roots is not None and state.declined is None

    dense, template, ptrs, offsets, weight = _args()
    assert offered((dense, template, ptrs, offsets, weight))
    assert offered((dense, dense[0], ptrs, offsets, weight))
    # One buffer: the rows, and behind them the weights.
    buffer = torch.empty((ROWS + GROUPS * WIDTH, FEATURES), dtype=torch.bfloat16)
    rows = buffer[:ROWS]
    behind = buffer[ROWS:].view(GROUPS, WIDTH, FEATURES)
    over = buffer[: GROUPS * WIDTH].view(GROUPS, WIDTH, FEATURES)
    # The first weights are the rows the mover writes.
    assert not offered((rows, template, ptrs, offsets, over))
    # The storage facts are a storage's: bytes behind the rows are not
    # proven apart either.
    assert not offered((rows, template, ptrs, offsets, behind))
    # The address table in the mover's storage, behind its rows: the mover
    # loads it, the consumer never does, and no store of the consumer is an
    # argument's.
    held = torch.empty(2 * ROWS * FEATURES + 8 * ROWS, dtype=torch.uint8)
    rows = held[: 2 * ROWS * FEATURES].view(torch.bfloat16).view(ROWS, FEATURES)
    table = held[2 * ROWS * FEATURES :].view(torch.int64)
    assert table.shape == ptrs.shape
    assert table.untyped_storage()._cdata == rows.untyped_storage()._cdata
    assert offered((rows, template, table, offsets, weight))


@cpu_render
def test_a_store_through_a_copy_is_a_store_of_the_tensor_it_copies() -> None:
    """A copy the device code makes of an argument is a tensor of its own to
    the trace and the argument's allocation to the dependency analysis.
    What a loop stores through it is the argument's memory: the storage
    facts are asked for the argument, and weights that share its storage
    keep the barrier."""
    kernel = _kernel(_gather_through_copy_fn)

    def found(args: tuple[object, ...]) -> bool:
        bound = _bind(kernel, args)
        env, host = bound.env, bound.host_function
        with companion_pipeline.entered(env), host:
            return companion_pipeline.analyze_companion_roots(env, host) is not None

    dense, template, ptrs, offsets, weight = _args()
    assert found((dense, template, ptrs, offsets, weight))
    buffer = torch.empty((ROWS + GROUPS * WIDTH, FEATURES), dtype=torch.bfloat16)
    over = buffer[: GROUPS * WIDTH].view(GROUPS, WIDTH, FEATURES)
    assert not found((buffer[:ROWS], template, ptrs, offsets, over))


@cpu_render
def test_inline_assembly_with_effects_keeps_the_barrier() -> None:
    """A snippet with effects may store through its operands, and one
    declared pure may still load through them, where no access of the loop
    says: the barrier between the loops orders both, the waits for rows
    neither.  Arithmetic on registers is a value like any other."""
    kernel = _kernel(_asm_copy_project_fn)
    pure = companion_state_of(_bind(kernel, (*_copy_args(), "none")).config_spec)
    assert pure is not None and pure.roots is not None and pure.declined is None
    for effects in ("some", "reads"):
        spec = _bind(kernel, (*_copy_args(), effects)).config_spec
        assert companion_state_of(spec) is None
        assert spec.cross_loop_pipeline is None or (
            spec.cross_loop_pipeline.choices == ("barrier",)
        )


@cpu_render
def test_a_kernel_of_a_process_group_keeps_its_barrier() -> None:
    """There the barrier orders the loops of every rank."""
    bound = _bind(_copy_project, _copy_args())
    env, host = bound.env, bound.host_function
    with companion_pipeline.entered(env), host:
        assert companion_pipeline.analyze_companion_roots(env, host) is not None
        with patch.object(env, "process_group_name", "ranks"):
            assert companion_pipeline.analyze_companion_roots(env, host) is None


@cpu_render
def test_rows_that_share_bytes_are_no_rows_of_a_task() -> None:
    """A tensor whose rows overlap: the task of a row writes bytes of the
    next, which a worklist that waits for a row's task would read early."""
    dense, source, offsets, weight = _copy_args()
    over = torch.empty(ROWS * FEATURES, dtype=dense.dtype).as_strided(
        (ROWS, FEATURES), (FEATURES // 2, 1)
    )
    state = companion_state_of(
        _bind(_copy_project, (over, source, offsets, weight)).config_spec
    )
    assert state is not None and state.roots is None
    (mover,) = state.facts.producers
    assert mover.shared == (CompanionShared("dense", by_row=False),)
    refusal = worklist_refusal(state.facts)
    assert refusal is not None and "does not write one row" in refusal


@cpu_render
def test_worklist_reads_the_movers_storage_at_its_row_operand_alone() -> None:
    """A consumer that loads the bytes the mover writes a second time, under
    another tensor: a worklist's wait covers what its row operand loads."""
    dense, source = _copy_args()[:2]
    state = companion_state_of(
        _bind(_kernel(_read_twice_fn), (dense, source)).config_spec
    )
    assert state is not None and state.roots is None
    assert state.facts.rows == (
        CompanionRows(
            "dense",
            row_bytes=2 * FEATURES,
            row_offset=0,
            readers=(("dense", 0), ("words", 0)),
            loads=2,
        ),
    )
    refusal = worklist_refusal(state.facts)
    assert refusal is not None and "2 loads of the storage of 'dense'" in refusal


# The consumer's deepest operand ring on a 232,448-byte CTA of four groups:
# a plain worklist of 256 rows by 224 columns beside its output ring (seven
# stages, every byte of the CTA), and a worklist that stores a program, which
# has no output ring, on 192 columns (eight stages).  A program is planned
# for the binds the worklist's heuristic seeds, whole tiles of 256 rows: its
# kernel binds 1,024 rows where the plain one binds the module's 640.
@cpu_render
@pytest.mark.parametrize(
    ("fn", "tail", "rows", "columns", "stages", "staging"),
    [
        (_gather_project_fn, (), ROWS, 224, 7, "ring"),
        (_gather_gate_fn, ("swiglu",), 1024, 192, 8, "registers"),
    ],
)
def test_joined_kernel_allocates_what_the_worklist_footprint_prices(
    fn: Any,
    tail: tuple[str, ...],
    rows: int,
    columns: int,
    stages: int,
    staging: str,
) -> None:
    """The companion's warps add no shared memory to the worklist's CTA: its
    tickets and flags are words of the launch state, and a task may not
    allocate. The joined kernel's allocations are those the worklist's
    footprint bound prices (``tcgen05_grouped_worklist_smem_bytes``), one for
    one, at the deepest operand ring the bound admits, so a ring that fits
    the worklist alone fits it with its movers; one stage more is refused."""
    consumer = CONSUMER_MN_GROUPS | {"tcgen05_grouped_worklist_mma_n": columns}
    bound = _bind(_kernel(fn), (*_args((rows, FEATURES, GROUPS, WIDTH)), *tail))
    code = bound.to_code(_config(consumer=consumer | {"tcgen05_ab_stages": stages}))
    (joined,) = stage_sources(code)
    assert "_helion_companion_producer._helion_companion_task(" in joined
    allocations = smem_allocations(joined)
    priced, total = priced_smem_allocations(
        functools.partial(
            tcgen05_grouped_worklist_smem_bytes,
            group_count=GROUPS,
            device_split_sizes=True,
            sched_stage_count=1,
            bm=256,
            bn=columns,
            bk=64,
            dtype_bytes=2,
            ab_stages=stages,
            acc_stages=2,
            c_stages=2,
            cluster_m=2,
            orientation="mn",
            output_staging=staging,
        )
    )
    assert [alignment for *_, alignment in allocations] == [
        alignment for _, alignment in priced
    ]
    assert all(
        size in (None, expected)
        for (_, size, _), (expected, _) in zip(allocations, priced, strict=True)
    )
    assert total <= 232448
    with pytest.raises(InvalidConfig, match="per-CTA SMEM footprint"):
        bound.to_code(_config(consumer=consumer | {"tcgen05_ab_stages": stages + 1}))


@cpu_render
def test_consumer_without_a_grouped_worklist_is_declined() -> None:
    dense = torch.empty((ROWS, FEATURES), dtype=torch.bfloat16)
    bound = _bind(_kernel(_copy_scale_fn), (dense, torch.empty_like(dense)))
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.roots is None
    assert state.declined == (
        "the consumer is neither a grouped tcgen05 worklist nor a batched "
        "MXFP8 contraction"
    )
    assert bound.config_spec.cross_loop_pipeline is not None
    assert bound.config_spec.cross_loop_pipeline.choices == ("barrier",)
    # The facts name every tensor the consumer reads of a mover.
    bound = _bind(
        _kernel(_copy_pair_sum_fn),
        (dense, torch.empty_like(dense), torch.empty_like(dense)),
    )
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.roots is None
    (mover,) = state.facts.producers
    assert mover.shared == (
        CompanionShared("dense", by_row=True),
        CompanionShared("twice", by_row=True),
    )


@cpu_render
def test_a_worklist_that_meets_behind_its_roles_is_refused() -> None:
    """A one-CTA worklist ends with a block-wide sync behind its warp roles,
    ahead of freeing its tensor memory.  The companion warps take none of the
    roles: they would stand at that sync until the worklist's warps arrive,
    which wait for the rows the companion warps have not moved.  The join
    refuses it; the lists a search starts from hold worklists on a CTA pair,
    which meet only ahead of their roles."""
    bound = _bind(_gather_project, _args(SEEDED))
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.roots is not None
    worklist = state.roots.consumer
    one_cta = next(
        seed.config
        for seed in worklist.config_spec.compiler_seed_configs
        if seed.config.get("tcgen05_cluster_m") == 1
    )
    assert one_cta["tcgen05_grouped_mode"] == "worklist_nm"

    def meets(source: str) -> list[bool]:
        """Whether each top-level statement behind the TMA warp's role is a
        block-wide sync."""
        kernel = _kernel_def(source)
        (role,) = [
            index
            for index, statement in enumerate(kernel.body)
            if isinstance(statement, ast.If)
            and "tcgen05_grouped_cta_tile_idx_m" in ast.unparse(statement)
            and "gA_tma = " in ast.unparse(statement)
        ]
        return [
            ast.unparse(statement) == "cute.arch.sync_threads()"
            for statement in kernel.body[role + 1 :]
        ]

    assert any(meets(worklist.to_code(helion.Config.from_dict(one_cta))))
    producer = PRODUCER | {"block_sizes": [SEEDED[1]]}
    config = _config().config | {CONFIGS_KEY: [producer, dict(one_cta)]}
    with pytest.raises(BackendUnsupported, match="block-wide sync behind its warp"):
        bound.to_code(helion.Config.from_dict(config))
    # A worklist on a CTA pair, as every list of the search names.
    assert state.seeds
    assert all(seed[-1]["tcgen05_cluster_m"] == 2 for seed in state.seeds)
    pair = state.seeds[0]
    (joined,) = stage_sources(
        bound.to_code(helion.Config.from_dict(_config().config | {CONFIGS_KEY: pair}))
    )
    assert not any(meets(joined))


def test_launch_joins_the_host_wrappers() -> None:
    """``companion_launch`` on plain callables: the producer's arguments are
    recorded, the consumer launches with both and the companion warps."""
    launched: list[tuple[object, ...]] = []
    state = torch.zeros(4, dtype=torch.int32)
    tensor = torch.zeros(1)

    def producer(a: object, b: object, *, _launcher: Any) -> None:
        _launcher("producer kernel", (6,), b, 7, block=(32, 1, 1))

    def consumer(a: object, b: object, *, _launcher: Any) -> str:
        _launcher("joined kernel", (2, 1, 3), a, tensor, block=(32, 8, 1), extra=1)
        return "result"

    def launcher(kernel: object, grid: object, *args: object, **kwargs: object) -> None:
        launched.append((kernel, grid, args, kwargs))

    def second(a: object, b: object, *, _launcher: Any) -> None:
        _launcher("second kernel", (6,), a, block=(32, 1, 1))

    # The producers' arguments follow the consumer's, producer by producer.
    for producers, recorded in (
        ((producer,), ("b", 7)),
        ((producer, second), ("b", 7, "a")),
        ((second, producer), ("a", "b", 7)),
    ):
        launched.clear()
        with patch.object(companion_launch, "companion_state", return_value=state):
            result = companion_launch.companion_launch(
                launcher,
                producers,
                consumer,
                ("a", "b"),
                warps=2,
                tasks=6,
                state_bytes=16,
            )
        assert result == "result"
        assert launched == [
            (
                "joined kernel",
                (2, 1, 3),
                ("a", tensor, *recorded, state),
                {"block": (32, 10, 1), "extra": 1},
            )
        ]

    def wide_producer(a: object, b: object, *, _launcher: Any) -> None:
        _launcher("producer kernel", (6,), b, block=(64, 1, 1))

    def silent_producer(a: object, b: object, *, _launcher: Any) -> None:
        return None

    def eager_producer(a: object, b: object, *, _launcher: Any) -> None:
        _launcher("producer kernel", (6,), a, block=(32, 1, 1))
        _launcher("producer kernel", (6,), b, block=(32, 1, 1))

    # Each producer launches once: two launches of one do not stand in for
    # the launch of another.
    for producers, message in (
        ((wide_producer,), "one warp per task"),
        ((producer, wide_producer), "one warp per task"),
        ((silent_producer,), "exactly once"),
        ((eager_producer, silent_producer), "exactly once"),
    ):
        with pytest.raises(BackendUnsupported, match=message):
            companion_launch.companion_launch(
                launcher,
                producers,
                consumer,
                ("a", "b"),
                warps=2,
                tasks=6,
                state_bytes=16,
            )


def _state_steps(
    monkeypatch: pytest.MonkeyPatch, *, exchanged: bool, capturing: bool
) -> list[str]:
    """Record what the launch state's helpers do, in order."""
    steps: list[str] = []

    @contextlib.contextmanager
    def ignored() -> Iterator[bool]:
        steps.append("enter")
        yield exchanged
        steps.append("exit")

    def zeroed(device: torch.device, nbytes: int) -> torch.Tensor:
        steps.append("fill")
        return torch.zeros(nbytes // 4, dtype=torch.int32, device=device)

    stream = SimpleNamespace(synchronize=lambda: steps.append("wait"))
    monkeypatch.setattr(companion_launch, "_other_threads_captures_ignored", ignored)
    monkeypatch.setattr(companion_launch, "_capturing_on_any_device", lambda: capturing)
    monkeypatch.setattr(companion_launch, "_zeroed", zeroed)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    return steps


def test_a_spare_is_zeroed_beside_other_threads_captures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A spare's fill is waited for.  In a thread's default mode CUDA refuses
    that wait while another thread captures a graph, and the refused wait
    invalidates the capture: the fill and the wait run with the captures of
    other threads ignored."""
    steps = _state_steps(monkeypatch, exchanged=True, capturing=False)
    spare = companion_launch._spare_state(torch.device("cpu"), 64)
    assert spare is not None and spare.shape == (16,) and not spare.any()
    assert steps == ["enter", "fill", "wait", "exit"]


@pytest.mark.parametrize(
    ("exchanged", "capturing", "spare_steps"),
    [(False, False, ["enter", "exit"]), (True, True, [])],
    ids=["mode_refused", "thread_captures_elsewhere"],
)
def test_no_spare_is_made_where_its_wait_can_cost_a_capture(
    monkeypatch: pytest.MonkeyPatch,
    exchanged: bool,
    capturing: bool,
    spare_steps: list[str],
) -> None:
    """Where CUDA refuses the mode that ignores other threads' captures, and
    while the calling thread captures on any device, nothing is filled or
    waited for: no spare is made, and the next eager launch asks again."""
    steps = _state_steps(monkeypatch, exchanged=exchanged, capturing=capturing)
    assert companion_launch._spare_state(torch.device("cpu"), 64) is None
    assert steps == spare_steps


def test_an_eager_state_is_zeroed_without_a_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The launches that use an eager state are on the stream of its fill,
    behind it: the host waits for nothing, whatever mode CUDA grants.  With
    no spare to be had the launch still gets its state."""
    steps = _state_steps(monkeypatch, exchanged=False, capturing=False)
    monkeypatch.setattr(
        companion_launch, "cuda_stream_capture_context", lambda device: (7, None)
    )
    kernel = SimpleNamespace()
    state = companion_launch.companion_state(kernel, torch.device("cpu"), (2,), 64)
    assert state.shape == (16,) and not state.any()
    assert steps == ["enter", "exit", "fill"]
    assert not getattr(kernel, companion_launch._SPARE_CACHE)
    # The next launch asks for a spare again and finds its state.
    assert companion_launch.companion_state(kernel, torch.device("cpu"), (2,), 64) is (
        state
    )
    assert steps == ["enter", "exit", "fill", "enter", "exit"]


def test_a_first_eager_launch_is_refused_while_the_thread_captures_elsewhere(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A conservative refusal: while the calling thread captures a graph on
    another device, a launch that needs a new eager state is refused before the
    state is allocated or filled, which CUDA would refuse in the global and
    the thread-local capture modes, and a refused call can cost the capture.
    A state that an earlier launch made bypasses the refusal."""
    steps = _state_steps(monkeypatch, exchanged=True, capturing=False)
    monkeypatch.setattr(
        companion_launch, "cuda_stream_capture_context", lambda device: (7, None)
    )
    kernel = SimpleNamespace()
    state = functools.partial(
        companion_launch.companion_state, kernel, torch.device("cpu"), (2,), 64
    )
    earlier = state()
    getattr(kernel, companion_launch._SPARE_CACHE).clear()
    steps.clear()
    monkeypatch.setattr(companion_launch, "_capturing_on_any_device", lambda: True)
    assert state() is earlier
    monkeypatch.setattr(
        companion_launch, "cuda_stream_capture_context", lambda device: (8, None)
    )
    with pytest.raises(
        BackendUnsupported, match="captures a CUDA graph on another device"
    ):
        state()
    assert steps == []


def test_state_serves_eager_launches_and_captures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One zeroed state per stream and graph capture.  A capture can neither
    wait for a fill nor run one outside its graph: it takes a state an earlier
    launch zeroed, or zeroes its own inside the graph."""
    context: list[tuple[int, int | None]] = [(7, None)]
    zeroed: list[torch.Tensor] = []

    def zeroed_state(device: torch.device, nbytes: int) -> torch.Tensor:
        zeroed.append(torch.zeros(nbytes // 4, dtype=torch.int32, device=device))
        return zeroed[-1]

    monkeypatch.setattr(
        companion_launch, "cuda_stream_capture_context", lambda device: context[0]
    )
    monkeypatch.setattr(companion_launch, "_spare_state", zeroed_state)
    monkeypatch.setattr(companion_launch, "_eager_state", zeroed_state)
    state = functools.partial(
        companion_launch.companion_state,
        SimpleNamespace(),
        torch.device("cpu"),
        (2, 1, 3),
        64,
    )
    eager = state()
    assert eager.shape == (16,) and eager.dtype == torch.int32
    assert state() is eager
    # The launch's state and a spare for the next capture.
    assert [id(item) for item in zeroed] == [id(zeroed[0]), id(eager)]
    spare = zeroed[0]
    # Another stream has a state of its own.
    context[0] = (8, None)
    assert state() is not eager
    made = len(zeroed)
    # A capture takes the spare: nothing is zeroed or waited for under it.
    context[0] = (7, 101)
    captured = state()
    assert captured is spare and state() is captured
    # The next capture finds none: its state is zeroed inside the graph.
    context[0] = (7, 102)
    replayed = state()
    assert all(replayed is not item for item in zeroed) and not replayed.any()
    assert len(zeroed) == made
    # The next eager launch readies a spare again.
    context[0] = (7, None)
    assert state() is eager
    assert len(zeroed) == made + 1
    # Eager states are bounded; the captures' stay with their graphs.
    for stream in range(20, 40):
        context[0] = (stream, None)
        state()
    keys = list(getattr(state.args[0], companion_launch._STATE_CACHE))
    assert sum(key[-1] is None for key in keys) == 8
    assert {key[-1] for key in keys} == {None, 101, 102}


def _model_launch(
    launches: Launches,
    schedule: random.Random,
    *,
    chunk: int,
    warps: int,
    kept: bool,
    tiles: list[tuple[int, int]],
    guard: tuple[companion_device.AddressTable, ...] = (),
    windows: tuple[companion_device.GuardWindows, ...] = (),
    ordered: bool = False,
    idle: bool = False,
) -> list[int]:
    """One launch of ``companion_device``'s lines on ``launches``: every CTA
    counts its arrival, then runs a consumer warp over its share of ``tiles``
    and ``warps`` companion warps, in the schedule's order.  A consumer
    checks behind each wait that its tile's rows are written.  With a
    ``guard`` (address tables) or ``windows`` (of a flat tensor two roots
    store) the launch has the alias guard; ``ordered`` says that it must run
    the source order: a consumer then checks behind each wait that every task
    has run.  ``idle`` says that the producers tell where their idle tasks
    end (``launches.idle_end``).  Returns the count words as the roles leave
    them."""
    tasks, ctas = launches.tasks, launches.ctas
    stages = launches.producers if guard or windows else 0
    role = companion_device.companion_lines(
        first_warp=1,
        warps=warps,
        chunk=chunk,
        tasks=tasks,
        producers=[[] for _ in range(launches.producers)],
        dependent=False,
        guard=guard,
        windows=windows,
        idle=idle,
    )
    if kept:
        setup = companion_device.wait_setup_lines(
            chunk=chunk,
            tasks=tasks,
            dependent=False,
            warps=warps,
            guard=stages,
        )
    elif stages:
        setup = companion_device.gate_lines(
            warps=warps, producers=stages, dependent=False
        )
    else:
        setup = []
    wait = companion_device.wait_lines(
        first_row="tile_first",
        end_row="tile_end",
        chunk=chunk,
        tasks=tasks,
        dependent=False,
        warps=warps if kept else None,
    )
    arrived = [False] * ctas

    def after_wait(first: int, end: int) -> None:
        rows = range(tasks) if ordered else range(first, min(end, tasks))
        missing = [row for row in rows if not launches.written(row)]
        assert not missing, (first, end, missing)

    def arrival(cta: int) -> Any:
        yield from launches.warp(
            companion_device.arrival_lines(dependent=False), cta=cta, thread=0
        )
        arrived[cta] = True

    def behind_arrival(cta: int, warp: Any) -> Any:
        # A CTA's roles start behind its own arrival, not behind the others'.
        while not arrived[cta]:
            yield ("sleep",)
        yield from warp

    running: dict[str, Any] = {}
    for cta in range(ctas):
        running[f"arrival {cta}"] = arrival(cta)
        running[f"consumer {cta}"] = behind_arrival(
            cta,
            launches.warp(
                consumer_lines(setup, wait),
                cta=cta,
                names={"tiles": tiles[cta::ctas], "after_wait": after_wait},
            ),
        )
        for warp in range(1, 1 + warps):
            running[f"companion {cta}.{warp}"] = behind_arrival(
                cta, launches.warp(role, cta=cta, warp=warp)
            )
    launches.run(running, schedule)
    assert all(launches.written(row) for row in range(tasks))
    return [
        launches.word(companion_device.COUNTS_WORD + word)
        for word in range(companion_device.count_words(tasks, chunk))
    ]


# The lines of ``companion_device`` executed as warps, in both forms of the
# wait (the launch values kept across a warp's tiles, as the worklist's TMA
# warp keeps them, and the wait that stands alone, as a wait wrapped in a
# function is).
@pytest.mark.parametrize("kept", [True, False])
def test_device_lines_serve_every_tile_of_every_launch(kept: bool) -> None:
    """Under random schedules, over launches that share a state: every row is
    written once, no wait returns ahead of its tile's rows, and every warp
    ends.  The rows no tile reads are moved too.  Each launch leaves the
    state the next one counts from."""
    ctas, warps, tasks, chunk = 3, 2, 270, 2
    tickets = companion_device.tickets(tasks, chunk)
    per = companion_device.COUNT_TICKETS
    counts = companion_device.count_words(tasks, chunk)
    # Four full count words of 64 rows and a partial one, which the last
    # tile reads.  Tiles end with a word's last rows (the last a word counts),
    # inside a word and across words; rows past the last tile.
    assert (tickets, counts) == (135, 5)
    tiles = list(itertools.pairwise([5, 64, 101, 128, 192, 245, 265]))
    assert tiles[-1][1] > chunk * per * (counts - 1)
    launches = Launches(ctas=ctas, tasks=tasks, chunk=chunk)
    schedule = random.Random(f"epoch 0 {kept}")
    claims = tickets + ctas * warps
    for launch in range(3):
        launches.next_launch()
        _model_launch(
            launches,
            schedule,
            chunk=chunk,
            warps=warps,
            kept=kept,
            tiles=tiles,
        )
        # Nothing is cleared: a launch counts on from the launches before it.
        done = launch + 1
        ticket = launches.word(companion_device.TICKET_WORD, model_int64)
        assert ticket == done * claims
        assert [
            launches.word(companion_device.COUNTS_WORD + word) for word in range(counts)
        ] == [done * min(per, tickets - per * word) for word in range(counts)]
        arrivals = launches.word(companion_device.ARRIVALS_WORD, model_int64)
        assert arrivals == done * ctas


# A slab of four planes of 70 tasks whose rows are a prefix of each plane:
# all of the first, none of the second, 33 and 6 of the others.  A plane is
# no whole number of tickets.
_PLANE, _HELD = 70, (70, 0, 33, 6)


def _slab_idle_end(producer: int, task: int) -> int:
    """What a mover of the slab's rows answers: the plane's end from a task
    past the plane's rows."""
    plane, local = divmod(task, _PLANE)
    return task if local < _HELD[plane] else _PLANE * (plane + 1)


def _prefix_idle_end(producer: int, task: int) -> int:
    """What a mover of the first 150 tasks answers: the end of the tasks."""
    return task if task < 150 else _PLANE * len(_HELD)


# The idle tails of ``companion_device`` executed as warps, in the forms of
# ``test_device_lines_serve_every_tile_of_every_launch``.
@pytest.mark.parametrize("kept", [True, False])
def test_device_lines_pass_the_tickets_of_idle_tails(kept: bool) -> None:
    """Under random schedules, over launches that share a state: a ticket
    whose tasks all lie in one idle tail runs none of them, whether a warp
    drew it or the launch's ticket passed it; the ticket that holds the last
    tasks of a tail and the first of the next plane runs its tasks; every
    wait is served, the tiles of idle rows too; and the launch leaves the
    ticket and the count words as a launch that runs every task does."""
    ctas, warps, chunk = 3, 2, 3
    tasks = _PLANE * len(_HELD)
    tickets = companion_device.tickets(tasks, chunk)
    per = companion_device.COUNT_TICKETS
    counts = companion_device.count_words(tasks, chunk)
    # The last ticket is the last task alone.
    assert (tickets, counts, tasks % chunk) == (94, 3, 1)

    def passed(ticket: int) -> bool:
        rows = range(chunk * ticket, min(chunk * ticket + chunk, tasks))
        plane = rows[0] // _PLANE
        return rows[0] % _PLANE >= _HELD[plane] and rows[-1] // _PLANE == plane

    # The second plane but for the tickets it shares with its neighbors, the
    # third plane's tail from its first whole ticket, and the fourth's to the
    # last task.
    assert [ticket for ticket in range(tickets) if passed(ticket)] == [
        *range(24, 46),
        *range(58, 70),
        *range(72, 94),
    ]
    expected = [int(not passed(row // chunk)) for row in range(tasks)]
    # Tiles of rows the planes hold, of idle rows, and across both.
    tiles = list(itertools.pairwise([0, 64, 70, 100, 140, 173, 200, 216, 260, 280]))
    launches = Launches(ctas=ctas, tasks=tasks, chunk=chunk, idle_end=_slab_idle_end)
    schedule = random.Random(f"idle epoch 0 {kept}")
    claims = tickets + ctas * warps
    for launch in range(3):
        launches.next_launch()
        counted = _model_launch(
            launches,
            schedule,
            chunk=chunk,
            warps=warps,
            kept=kept,
            tiles=tiles,
            idle=True,
        )
        assert launches.ran == [expected]
        # Every ticket is counted, drawn or passed.
        assert counted == [
            (launch + 1) * min(per, tickets - per * word) for word in range(counts)
        ]
        # Some warp raised the launch's ticket over a tail.
        assert any(
            "atomic_max" in operations
            for name, operations in launches.operations.items()
            if name.startswith("companion")
        )
        done = launch + 1
        ticket = launches.word(companion_device.TICKET_WORD, model_int64)
        assert ticket == done * claims
        assert [
            launches.word(companion_device.COUNTS_WORD + word) for word in range(counts)
        ] == [done * min(per, tickets - per * word) for word in range(counts)]


def test_idle_tails_end_where_one_producer_stores() -> None:
    """Two producers share the tickets: a ticket is passed where both store
    nothing, to the nearer end of their tails.  Under the alias guard the
    launch that keeps the order of the source runs every task before its
    tickets are drawn, and passes the same tickets."""
    ctas, warps, chunk, producers = 2, 2, 2, 2
    tasks = _PLANE * len(_HELD)
    tickets = companion_device.tickets(tasks, chunk)

    def idle_end(producer: int, task: int) -> int:
        return (_slab_idle_end, _prefix_idle_end)[producer](producer, task)

    # The second producer stores for the tasks below 150: both are idle in
    # the third plane's tail (from row 173, the second row of a ticket) and
    # in the fourth's.
    def passed(ticket: int) -> bool:
        first, last = chunk * ticket, chunk * ticket + chunk - 1
        plane = first // _PLANE
        return (
            first >= 150 and first % _PLANE >= _HELD[plane] and last // _PLANE == plane
        )

    expected = [int(not passed(row // chunk)) for row in range(tasks)]
    assert expected.count(0) == (210 - 174) + (280 - 216)
    tiles = list(itertools.pairwise([0, 70, 150, 174, 216, 280]))
    launches = Launches(
        ctas=ctas, tasks=tasks, chunk=chunk, producers=producers, idle_end=idle_end
    )
    schedule = random.Random("idle pair epoch")
    for launch, aliased in enumerate([False, True, False]):
        launches.next_launch()
        _fill_table(launches, {3: _STORED} if aliased else {})
        counted = _model_launch(
            launches,
            schedule,
            chunk=chunk,
            warps=warps,
            kept=True,
            tiles=tiles,
            guard=_GUARD,
            ordered=aliased,
            idle=True,
        )
        # The source order runs every task; the tickets run the others.
        assert launches.ran == [[1] * tasks if aliased else expected] * producers
        done = launch + 1
        assert launches.word(companion_device.TICKET_WORD, model_int64) == (
            done * (tickets + ctas * warps)
        )
        assert counted == [
            done * min(companion_device.COUNT_TICKETS, tickets - 32 * word)
            for word in range(companion_device.count_words(tasks, chunk))
        ]


# Where the modelled launches keep an address table and the storage another
# root writes: 150 addresses that each read 6 bytes, and 100 bytes.
_TABLE, _TABLE_ENTRIES, _READ_BYTES = 1 << 12, 150, 6
_STORED, _STORED_BYTES = 1 << 16, 100
_GUARD = (
    companion_device.AddressTable(
        first=f"cutlass.Int64({_TABLE})",
        entries=_TABLE_ENTRIES,
        nbytes=_READ_BYTES,
        stored=((f"cutlass.Int64({_STORED})", _STORED_BYTES),),
    ),
)


def _fill_table(launches: Launches, named: dict[int, int]) -> None:
    """The table's addresses: far from the stored bytes, but for ``named``
    (entry: address)."""
    for entry in range(_TABLE_ENTRIES):
        launches.outside[_TABLE + 8 * entry] = named.get(entry, 8 * entry)


# The alias guard of ``companion_device`` executed as warps, in both places of
# the consumer's gate (the setup of a TMA warp that loops over its tiles, and
# the gate that stands alone).
@pytest.mark.parametrize("kept", [True, False])
def test_alias_guard_runs_the_source_order_where_an_address_names_a_store(
    kept: bool,
) -> None:
    """Under random schedules, over launches that share a state.  A launch
    whose addresses name none of the stored bytes runs as an unguarded one:
    every row once, each tile behind its rows.  A launch with one address
    inside runs every task of the first producer before any of the second
    and every task before a consumer's first tile, also where that tile
    reads no row of the producers and waits for none.  Either launch leaves
    the state the next one counts from."""
    ctas, warps, tasks, chunk, producers = 3, 2, 270, 2, 2
    # The first tile of the first CTA reads rows past the producers' tasks.
    tiles = [(270, 300), *itertools.pairwise([5, 64, 101, 128, 192, 245, 265])]
    launches = Launches(ctas=ctas, tasks=tasks, chunk=chunk, producers=producers)
    schedule = random.Random(f"guard epoch 0 {kept}")
    # The address a launch names the stored bytes with, by its entry: none,
    # the first byte from the table's last entry (the share of one lane of
    # the fifth companion warp), none, the last byte from its first entry.
    named: list[dict[int, int]] = [
        {},
        {_TABLE_ENTRIES - 1: _STORED - _READ_BYTES + 1},
        {},
        {0: _STORED + _STORED_BYTES - 1},
        {},
    ]
    found = 0
    for launch, addresses in enumerate(named):
        launches.next_launch()
        _fill_table(launches, addresses)
        _model_launch(
            launches,
            schedule,
            chunk=chunk,
            warps=warps,
            kept=kept,
            tiles=tiles,
            guard=_GUARD,
            ordered=bool(addresses),
        )
        ran = [producer for producer, _row in launches.order]
        if addresses:
            found = launch + 1
            assert ran == sorted(ran)
        else:
            # The producers take turns row by row.
            assert ran != sorted(ran)
        done = launch + 1
        assert launches.word(companion_device.GUARD_WORD, model_int64) == (
            done * ctas * warps * (1 + producers)
        )
        assert launches.word(companion_device.ALIAS_WORD, model_int64) == found
        assert launches.word(companion_device.TICKET_WORD, model_int64) == (
            done * (companion_device.tickets(tasks, chunk) + ctas * warps)
        )


@pytest.mark.parametrize(
    ("address", "inside"),
    [
        # A read that ends where the storage starts, and one byte further.
        (_STORED - _READ_BYTES, False),
        (_STORED - _READ_BYTES + 1, True),
        (_STORED + 40, True),
        # The storage's last byte, and the byte behind it.
        (_STORED + _STORED_BYTES - 1, True),
        (_STORED + _STORED_BYTES, False),
        # No address: the null pointer and all 64 bits.
        (0, False),
        (-1, False),
    ],
)
def test_alias_guard_finds_the_addresses_that_reach_a_store(
    address: int, inside: bool
) -> None:
    """The check's answer for one address at entries of the table in turn:
    whichever lane's share holds it, and in whichever of the lane's turns,
    the launch's alias word says whether the bytes read from it reach the
    stored bytes."""
    ctas, warps, tasks, chunk = 2, 1, 8, 4
    launches = Launches(ctas=ctas, tasks=tasks, chunk=chunk)
    schedule = random.Random(address)
    # 64 lanes read the table in three turns, the last a partial one.
    entries = (0, 31, 32, 63, 64, 127, 128, _TABLE_ENTRIES - 1)
    for launch, entry in enumerate(entries):
        launches.next_launch()
        _fill_table(launches, {entry: address})
        _model_launch(
            launches,
            schedule,
            chunk=chunk,
            warps=warps,
            kept=True,
            tiles=[(0, 8)],
            guard=_GUARD,
            ordered=inside,
        )
        assert launches.word(companion_device.ALIAS_WORD, model_int64) == (
            launch + 1 if inside else 0
        )


# Where the modelled launches keep the two integers that place the windows
# of a flat tensor of 1,000 elements: a producer's 100 elements from element
# ``saved // 2`` on, a worklist's 300 from element ``(field // 16) * 8`` on.
_SAVED_AT, _FIELD_AT = 1 << 14, (1 << 14) + 8
_WINDOWS = (
    companion_device.GuardWindows(
        mover=companion_device.GuardBase(
            address=f"cutlass.Int64({_SAVED_AT})", itemsize=8, divisor=2, scale=1
        ),
        mover_elements=100,
        worklist=companion_device.GuardBase(
            address=f"cutlass.Int64({_FIELD_AT})", itemsize=8, divisor=16, scale=8
        ),
        worklist_elements=300,
        elements=1000,
    ),
)
# (the producer's integer, the worklist's, whether the windows lie apart).
_PLACES = [
    # The worklist's rows first, the producer's from their end on: at the
    # element behind them (also from an odd byte), and one element into them.
    (600, 0, True),
    (601, 0, True),
    (599, 0, False),
    # The producer's rows first: the worklist's base is whole units of eight
    # elements, behind the producer's end or inside its rows.
    (0, 208, True),
    (0, 223, True),
    (0, 207, False),
    (0, 0, False),
    # A field whose rows end inside the tensor, and one a unit further:
    # the worklist stores only what lies inside the tensor of those rows.
    (0, 1400, True),
    (0, 1416, False),
    (1900, 1416, False),
    # A negative field names no window of the tensor: the launch keeps the
    # order of the source.
    (600, -5, False),
    (0, -5, False),
    # A negative integer of the producer names no rows of the tensor.
    (-2, 1400, False),
    # Rows of the producer's end inside the tensor (the last base, also from
    # an odd byte) or the launch keeps the order of the source: past the end
    # the index type of the producer's store says where they land, if anywhere.
    (1800, 0, True),
    (1801, 0, True),
    (1802, 0, False),
    (4000, 0, False),
    # Integers of any size: a field far past the tensor's end names no
    # window of it; a base of the producer's there is one whose rows an
    # index of 32 bits stores from element 0 on (2**32 elements), or anywhere.
    (0, (1 << 63) - 8, False),
    (1 << 33, 0, False),
    ((1 << 63) - 1, 0, False),
]


@pytest.mark.parametrize("kept", [True, False])
def test_alias_guard_tells_the_windows_of_two_roots_apart(kept: bool) -> None:
    """Two roots store rows of one flat tensor, each from a base the launch
    reads.  Under random schedules, over launches that share a state: where
    the windows lie apart the launch runs as an unguarded one; where they
    meet, where the worklist's field is negative or its rows are not where
    the field says, or where the producer's base is negative or its rows end
    past the tensor, it runs every task of the producers ahead of the
    consumers' first tiles, the order of the source."""
    ctas, warps, tasks, chunk, producers = 2, 2, 96, 4, 2
    tiles = [(0, 32), (32, 96)]
    launches = Launches(ctas=ctas, tasks=tasks, chunk=chunk, producers=producers)
    schedule = random.Random(f"windows {kept}")
    # The facts these device records come from answer the same on the host.
    (pair,) = _WINDOWS
    facts = CompanionWindows(
        name="buffer",
        elements=pair.elements,
        producer=0,
        mover=CompanionWindowBase("saved", 0, pair.mover.divisor, pair.mover.scale, 8),
        mover_elements=pair.mover_elements,
        mover_rows=10,
        mover_pitch=10,
        mover_live=None,
        worklist=CompanionWindowBase(
            "field", 0, pair.worklist.divisor, pair.worklist.scale, 8
        ),
        worklist_elements=pair.worklist_elements,
        worklist_rows=30,
        worklist_pitch=10,
        worklist_live=None,
    )
    found = 0
    for launch, (saved, field, apart) in enumerate(_PLACES):
        assert facts.apart(saved, field) is apart, (saved, field)
        # Roots that say nothing of their rows: a count changes no answer.
        assert facts.apart(saved, field, 0, 0) is apart, (saved, field)
        launches.next_launch()
        launches.outside[_SAVED_AT] = saved
        launches.outside[_FIELD_AT] = field
        _model_launch(
            launches,
            schedule,
            chunk=chunk,
            warps=warps,
            kept=kept,
            tiles=tiles,
            windows=_WINDOWS,
            ordered=not apart,
        )
        ran = [producer for producer, _row in launches.order]
        if apart:
            # The producers take turns row by row.
            assert ran != sorted(ran), (saved, field)
        else:
            found = launch + 1
            assert ran == sorted(ran), (saved, field)
        assert launches.word(companion_device.ALIAS_WORD, model_int64) == found
        assert launches.word(companion_device.GUARD_WORD, model_int64) == (
            (launch + 1) * ctas * warps * (1 + producers)
        )


def test_alias_guard_checks_windows_beside_address_tables() -> None:
    """A launch with address tables and windows runs the source order where
    either finds what another root stores, and reads a base of 32 bits as
    it reads one of 64."""
    ctas, warps, tasks, chunk = 2, 1, 8, 4
    launches = Launches(ctas=ctas, tasks=tasks, chunk=chunk)
    schedule = random.Random("windows and tables")
    cases = [
        # (an address inside the stored bytes or none, the producer's
        # integer, whether the launch keeps the order of the source)
        (None, 600, False),
        (_STORED + 40, 600, True),
        (None, 0, True),
        (_STORED + 40, 0, True),
    ]
    found = 0
    for launch, (address, saved, aliased) in enumerate(cases):
        launches.next_launch()
        _fill_table(launches, {} if address is None else {3: address})
        launches.outside[_SAVED_AT] = saved
        launches.outside[_FIELD_AT] = 0
        _model_launch(
            launches,
            schedule,
            chunk=chunk,
            warps=warps,
            kept=True,
            tiles=[(0, 8)],
            guard=_GUARD,
            windows=_WINDOWS,
            ordered=aliased,
        )
        found = launch + 1 if aliased else found
        assert launches.word(companion_device.ALIAS_WORD, model_int64) == found
    narrow = dataclasses.replace(
        _WINDOWS[0], mover=dataclasses.replace(_WINDOWS[0].mover, itemsize=4)
    )
    lines = companion_device.companion_lines(
        first_warp=1,
        warps=1,
        chunk=4,
        tasks=8,
        producers=[[]],
        dependent=False,
        windows=(narrow,),
    )
    (read,) = [line for line in lines if "companion_guard_window_0_saved = " in line]
    assert read.strip() == (
        "companion_guard_window_0_saved = cutlass.Int64(cute.arch.load("
        f"cute.make_ptr(cutlass.Int32, cutlass.Int64({_SAVED_AT}), "
        "cute.AddressSpace.gmem), cutlass.Int32))"
    )


# The modelled launches whose roots say which rows they can store: the
# producer's ten tasks, a row of one element every eleven, below the integer
# at ``_LIMIT_AT``; the worklist's thirty rows of ten elements below the
# largest of the layout's integers from ``_LAYOUT_AT`` on.
_LIMIT_AT, _LAYOUT_AT = (1 << 14) + 16, (1 << 14) + 64


def _live_windows(entries: int) -> companion_device.GuardWindows:
    return dataclasses.replace(
        _WINDOWS[0],
        mover_rows=10,
        mover_pitch=11,
        mover_live=companion_device.GuardRows(
            address=f"cutlass.Int64({_LIMIT_AT})", itemsize=8, count=1
        ),
        worklist_rows=30,
        worklist_pitch=10,
        worklist_live=companion_device.GuardRows(
            address=f"cutlass.Int64({_LAYOUT_AT})", itemsize=8, count=entries
        ),
    )


# (the producer's base, the worklist's, the producer's row limit, the
# worklist's layout, whether the rows the two can store lie apart).
_LIVE_PLACES = [
    # Every row: the windows of ``_PLACES``.
    (600, 0, 10, [0, 5, 12, 30, 30, 30], True),
    (599, 0, 10, [0, 5, 12, 30, 30, 30], False),
    (0, 80, 10, [0, 5, 12, 30, 30, 30], False),
    # Four tasks store 34 elements, twelve rows 120: the worklist's base
    # inside the producer's ten rows, behind the four and inside them.
    (0, 80, 4, [0, 5, 12, 12, 12, 12], True),
    (0, 64, 4, [0, 5, 12, 12, 12, 12], False),
    # The producer's rows behind the worklist's twelve, and one element in.
    (240, 0, 4, [0, 5, 12, 12, 12, 12], True),
    (238, 0, 4, [0, 5, 12, 12, 12, 12], False),
    # The layout's largest integer decides, wherever it stands.
    (0, 80, 4, [0, 20, 7, 3, 0, 1], True),
    (0, 80, 10, [0, 20, 7, 3, 0, 1], False),
    (400, 0, 10, [0, 20, 7, 3, 0, 1], True),
    (398, 0, 10, [0, 20, 7, 3, 0, 1], False),
    # A root that stores no row meets nothing: no task below a limit of zero
    # or less, no row below a layout of zeros.
    (0, 0, 0, [0, 5, 12, 30, 30, 30], True),
    (0, 0, -7, [0, 5, 12, 30, 30, 30], True),
    (0, 0, 10, [0, 0, 0, 0, 0, 0], True),
    # A negative integer of the layout gives a group rows ahead of row 0
    # (here rows -4 to -1 of the group that starts there), which lie ahead
    # of the window: the order of the source, wherever the producer's rows
    # are, and for a producer that stores none.
    (0, 0, 10, [0, 0, 0, -4, 0, 0], False),
    (0, 208, 10, [-4, 5, 12, 30, 30, 30], False),
    (0, 0, 0, [-4, 5, 12, 30, 30, 30], False),
    # So does one past the worklist's thirty rows: rows 30 to 39 lie behind
    # the window, on the producer's rows from element 600 on.
    (600, 0, 10, [0, 5, 12, 30, 40, 40], False),
    # Rows the worklist can store end inside the tensor, or it stores only
    # what lies inside of them: thirty rows from element 704 do not, twelve
    # do.
    (0, 1416, 4, [0, 5, 12, 30, 30, 30], False),
    (0, 1416, 4, [0, 5, 12, 12, 12, 12], True),
    # A limit past the producer's tasks reads as all of them; an integer of
    # the layout past the worklist's rows is rows behind the window.
    (0, 80, 99, [0, 5, 12, 12, 12, 12], False),
    (0, 80, 4, [0, 99, 12, 12, 12, 12], False),
    (0, 1416, 4, [0, 99, 12, 12, 12, 12], False),
    # A negative base of the producer names no rows of the tensor.
    (-2, 1400, 0, [0, 0, 0, 0, 0, 0], False),
    # The rows the producer can store end inside the tensor (four tasks' 34
    # elements from element 966) or the launch keeps the order of the source,
    # also for a base whose rows an index of 32 bits wraps to element 0; a
    # producer that stores no row has none past the end.
    (1932, 0, 4, [0, 5, 12, 12, 12, 12], True),
    (1934, 0, 4, [0, 5, 12, 12, 12, 12], False),
    (1 << 33, 0, 4, [0, 5, 12, 12, 12, 12], False),
    (1 << 33, 0, 0, [0, 5, 12, 12, 12, 12], True),
    # A field of any size is rows past the tensor's end, whatever the layout.
    (0, (1 << 63) - 8, 4, [1, 5, 12, 12, 12, 12], False),
]


@pytest.mark.parametrize("kept", [True, False])
def test_alias_guard_compares_the_rows_two_roots_can_store(kept: bool) -> None:
    """Where every store of a root is masked by a row count the launch
    reads, the windows the guard compares are the rows the roots can store:
    the producer's tasks below its limit, the worklist's rows below the
    largest integer of its layout.  Under random schedules, over launches
    that share a state, the launch keeps the order of the source exactly
    where the facts' answer on the host says the two meet."""
    ctas, warps, tasks, chunk, producers = 2, 2, 96, 4, 2
    tiles = [(0, 32), (32, 96)]
    launches = Launches(ctas=ctas, tasks=tasks, chunk=chunk, producers=producers)
    schedule = random.Random(f"live windows {kept}")
    pair = _live_windows(6)
    facts = CompanionWindows(
        name="buffer",
        elements=pair.elements,
        producer=0,
        mover=CompanionWindowBase("saved", 0, pair.mover.divisor, pair.mover.scale, 8),
        mover_elements=pair.mover_elements,
        mover_rows=pair.mover_rows,
        mover_pitch=pair.mover_pitch,
        mover_live=CompanionWindowRows("limit", 0, 1, 8),
        worklist=CompanionWindowBase(
            "field", 0, pair.worklist.divisor, pair.worklist.scale, 8
        ),
        worklist_elements=pair.worklist_elements,
        worklist_rows=pair.worklist_rows,
        worklist_pitch=pair.worklist_pitch,
        worklist_live=CompanionWindowRows("layout", 0, 6, 8),
    )
    found = 0
    for launch, (saved, field, limit, layout, apart) in enumerate(_LIVE_PLACES):
        case = (saved, field, limit, layout)
        assert facts.apart(saved, field, limit, max(layout), min(layout)) is apart, case
        launches.next_launch()
        launches.outside[_SAVED_AT] = saved
        launches.outside[_FIELD_AT] = field
        launches.outside[_LIMIT_AT] = limit
        for entry, value in enumerate(layout):
            launches.outside[_LAYOUT_AT + 8 * entry] = value
        _model_launch(
            launches,
            schedule,
            chunk=chunk,
            warps=warps,
            kept=kept,
            tiles=tiles,
            windows=(pair,),
            ordered=not apart,
        )
        ran = [producer for producer, _row in launches.order]
        if apart:
            assert ran != sorted(ran), case
        else:
            found = launch + 1
            assert ran == sorted(ran), case
        assert launches.word(companion_device.ALIAS_WORD, model_int64) == found


def test_alias_guard_shares_a_layout_between_its_lanes() -> None:
    """A layout with more integers than the launch has companion lanes: a
    lane reads every thirty-second from its own, and the largest decides
    wherever it stands.  Integers of 32 bits are read as those of 64, and a
    pair whose roots say nothing compares every row as before."""
    ctas, warps, tasks, chunk = 1, 1, 8, 4
    launches = Launches(ctas=ctas, tasks=tasks, chunk=chunk)
    schedule = random.Random("layout shares")
    entries = 70
    pair = _live_windows(entries)
    found = 0
    # The producer's hundred elements from element 50 on.  Three rows of the
    # worklist end at element 30 and thirty at 300: the two meet where one
    # integer of the layout is thirty, whichever lane reads it in whichever
    # of its three turns.
    for launch, largest in enumerate([None, 69, 37, 0, None]):
        launches.next_launch()
        launches.outside[_SAVED_AT] = 100
        launches.outside[_FIELD_AT] = 0
        launches.outside[_LIMIT_AT] = 10
        for entry in range(entries):
            launches.outside[_LAYOUT_AT + 8 * entry] = 30 if entry == largest else 3
        aliased = largest is not None
        _model_launch(
            launches,
            schedule,
            chunk=chunk,
            warps=warps,
            kept=True,
            tiles=[(0, 8)],
            windows=(pair,),
            ordered=aliased,
        )
        found = launch + 1 if aliased else found
        assert launches.word(companion_device.ALIAS_WORD, model_int64) == found

    def lines(windows: companion_device.GuardWindows) -> list[str]:
        return [
            line.strip()
            for line in companion_device.companion_lines(
                first_warp=1,
                warps=1,
                chunk=4,
                tasks=8,
                producers=[[]],
                dependent=False,
                windows=(windows,),
            )
        ]

    w = "companion_guard_window_0"
    narrow = dataclasses.replace(
        pair,
        mover_live=dataclasses.replace(pair.mover_live, itemsize=4),
        worklist_live=dataclasses.replace(pair.worklist_live, itemsize=4),
    )
    text = lines(narrow)
    assert (
        f"{w}_tasks = min(max(cutlass.Int64(cute.arch.load(cute.make_ptr("
        f"cutlass.Int32, cutlass.Int64({_LIMIT_AT}), cute.AddressSpace.gmem), "
        "cutlass.Int32)), cutlass.Int64(0)), cutlass.Int64(10))" in text
    )
    assert (
        f"{w}_kept = min({w}_tasks, cutlass.Int64(1)) * max({w}_tasks * "
        "cutlass.Int64(11) - cutlass.Int64(10), cutlass.Int64(0))" in text
    )
    assert (
        f"{w}_end = cutlass.Int64(cute.arch.load(cute.make_ptr(cutlass.Int32, "
        f"cutlass.Int64({_LAYOUT_AT}) + min({w}_entry, cutlass.Int64({entries - 1})) * "
        "cutlass.Int64(4), cute.AddressSpace.gmem), cutlass.Int32))" in text
    )
    # Roots that say nothing: every row, against constants.
    text = lines(_WINDOWS[0])
    assert (
        f"{w}_rows = min(max({w}_field, cutlass.Int64(0)) // cutlass.Int64(16), "
        "cutlass.Int64(126)) * cutlass.Int64(8)" in text
    )
    assert f"{w}_moved = {w}_rows > cutlass.Int64(700)" in text
    assert (
        f"{w}_meet = ({w}_save - {w}_rows < cutlass.Int64(300)) & "
        f"({w}_rows - {w}_save < cutlass.Int64(100))" in text
    )
    # The producer's hundred elements end inside the thousand from element
    # 900 or below.
    assert (
        f"companion_guard_hit = companion_guard_hit | ({w}_saved < cutlass.Int64(0)) | "
        f"({w}_field < cutlass.Int64(0)) | "
        f"({w}_save > cutlass.Int64(900)) | {w}_moved | {w}_meet" in text
    )
    assert not any("_turn in range" in line and w in line for line in text)
    # One root says: the producer's rows against every row of the worklist.
    text = lines(dataclasses.replace(pair, worklist_live=None))
    assert (
        f"{w}_meet = ({w}_kept > cutlass.Int64(0)) & ({w}_save - {w}_rows < "
        f"cutlass.Int64(300)) & ({w}_rows - {w}_save < {w}_kept)" in text
    )


def _window_facts(pair: companion_device.GuardWindows) -> CompanionWindows:
    """The facts whose device record is ``pair``."""

    def rows(live: companion_device.GuardRows | None) -> CompanionWindowRows | None:
        if live is None:
            return None
        return CompanionWindowRows("integers", 0, live.count, live.itemsize)

    return CompanionWindows(
        name="buffer",
        elements=pair.elements,
        producer=0,
        mover=CompanionWindowBase("saved", 0, pair.mover.divisor, pair.mover.scale, 8),
        mover_elements=pair.mover_elements,
        mover_rows=pair.mover_rows,
        mover_pitch=pair.mover_pitch,
        mover_live=rows(pair.mover_live),
        worklist=CompanionWindowBase(
            "field", 0, pair.worklist.divisor, pair.worklist.scale, 8
        ),
        worklist_elements=pair.worklist_elements,
        worklist_rows=pair.worklist_rows,
        worklist_pitch=pair.worklist_pitch,
        worklist_live=rows(pair.worklist_live),
    )


def _window_hit(pair: companion_device.GuardWindows) -> Any:
    """The guard's check of ``pair`` as one lane computes it on the device,
    every value an integer of 64 or of 32 bits: a function of the integers
    the lane reads (by address) that says whether the lane raises the hit,
    and fails where an operation leaves its bits."""
    code = compile(
        "\n".join(companion_device._window_lines(0, pair)), "<window guard>", "exec"
    )

    def hit(integers: dict[int, int]) -> bool:
        def load(address: np.int64, dtype: Any) -> Any:
            return dtype(integers[int(address)])

        names: dict[str, object] = {
            "cutlass": SimpleNamespace(Int64=np.int64, Int32=np.int32),
            "cute": SimpleNamespace(
                arch=SimpleNamespace(load=load),
                make_ptr=lambda dtype, address, space: address,
                AddressSpace=SimpleNamespace(gmem=None),
            ),
            # One lane that takes every turn at a layout's integers.
            "companion_guard_hit": np.False_,
            "companion_guard_slot": np.int64(0),
            "companion_guard_slots": np.int64(1),
        }
        with np.errstate(over="raise"):
            exec(code, names)
        return bool(names["companion_guard_hit"])

    return hit


def test_alias_guard_compares_windows_inside_64_bits() -> None:
    """The integers that place and bound two windows may be any 64 bits.
    The guard's check, computed in 64 bits as on the device, forms no value
    outside them and answers as the facts do on the host in exact integers:
    a field near the largest integer is rows past the tensor's end, not a
    sum that wraps to rows inside it.  A producer whose rows overlap each
    other (more columns than its pitch) meets nothing where it stores no
    row."""
    largest = (1 << 63) - 1
    (static,) = _WINDOWS
    # A field in units of its scale, where the largest fields are the
    # largest rows; one in elements, where its rows are eight times the
    # field; and a producer whose base counts elements.
    units = dataclasses.replace(
        static, worklist=dataclasses.replace(static.worklist, divisor=8)
    )
    scaled = dataclasses.replace(
        _live_windows(2),
        mover=dataclasses.replace(static.mover, divisor=1),
        worklist=dataclasses.replace(static.worklist, divisor=1),
    )
    # Ten rows of fourteen elements, one every eleven: no task, no element;
    # one task, its fourteen.
    wide = dataclasses.replace(_live_windows(2), mover_elements=9 * 11 + 14)
    assert _window_facts(wide).apart(0, 0, 0, 30)
    assert not _window_facts(wide).apart(0, 0, 1, 30)
    assert not _window_facts(wide).apart(0, 16, 1, 30)
    assert _window_facts(wide).apart(0, 32, 1, 30)
    # Bases whose rows end past the tensor among them: by one element, and
    # by 2**32 elements, which an index of 32 bits takes for element 0.
    bases = [-largest - 1, -2, 0, 160, 1200, 1802, 1 << 33, largest]
    fields = [-largest - 1, -5, 0, 207, 208, 1400, 1416, largest - 7, largest]
    counts = [-largest - 1, 0, 4, 30, largest]
    checked = 0
    for pair in (static, units, _live_windows(2), scaled, wide):
        facts = _window_facts(pair)
        hit = _window_hit(pair)
        says = pair.mover_live is not None
        for saved, field, limit, end in itertools.product(
            bases, fields, counts if says else [0], counts if says else [0]
        ):
            integers = {
                _SAVED_AT: saved,
                _FIELD_AT: field,
                _LIMIT_AT: limit,
                # The largest integer of the layout decides.
                _LAYOUT_AT: min(end, 1),
                _LAYOUT_AT + 8: end,
            }
            case = (pair, saved, field, limit, end)
            assert hit(integers) is not facts.apart(saved, field, limit, end), case
            checked += 1
    assert checked == 2 * 72 + 3 * 72 * 25


@dataclasses.dataclass(frozen=True)
class _WindowField:
    """The field a window's position reads: an iterator that takes the
    integer's place in its tensor and loads it."""

    value: int

    def __add__(self, place: int) -> _WindowField:
        assert place == 0
        return self

    def load(self) -> int:
        return self.value


def _group_positions(
    pair: companion_device.GuardWindows | CompanionWindows,
    field: int,
    layout: list[int],
) -> list[tuple[int, int, int]]:
    """Where the worklist places the groups of ``layout`` that have rows, as
    (position, first row, end row): the statements of its window's position
    (``worklist_program_store._window_position``) in exact integers, a group
    at a time."""
    window = Tcgen05WorklistWindow(
        field=torch.fx.Graph().placeholder("field"),
        index=0,
        divisor=pair.worklist.divisor,
        scale=pair.worklist.scale,
        pitch=pair.worklist_pitch,
        row=None,
        column=None,
        flat=frozenset(),
        position=frozenset(),
        # Exact integers: no sum of the rows or the columns wraps.
        row_bits=64,
        index_bits=64,
    )
    statements = "\n".join(
        _window_position(
            window,
            "field",
            name="position",
            start="start",
            end="end",
            elements=pair.elements,
            # Whole rows.
            columns=(0, pair.worklist_pitch - 1),
        )
    )
    places: list[tuple[int, int, int]] = []
    for start, end in itertools.pairwise(layout):
        if end > start:
            names: dict[str, Any] = {
                "cutlass": SimpleNamespace(Int64=int),
                "field": SimpleNamespace(
                    iterator=_WindowField(field),
                    layout=SimpleNamespace(stride=(1,)),
                ),
                "start": start,
                "end": end,
            }
            exec(statements, names)
            places.append((names["position"], start, end))
    return places


def test_a_field_the_guard_passes_places_every_group_at_one_base() -> None:
    """The guard compares the worklist's rows from one base, ``(field //
    divisor) * scale``, and the worklist places the rows of every group from
    the position its statements compute
    (``worklist_program_store._window_position``).  Over fields from
    ahead of the tensor to past its end and five layouts, for a producer
    that stores nothing: wherever the guard raises no hit, the rows of
    every group lie inside the window the guard compared, the rows below
    the layout's largest integer from that base on, and inside the tensor.
    A negative field raises the hit, and so does a layout with a group
    that starts ahead of row 0 or ends past the worklist's rows: its rows
    lie outside that window."""
    pair = _live_windows(6)
    facts, hit = _window_facts(pair), _window_hit(pair)
    divisor, scale = pair.worklist.divisor, pair.worklist.scale
    pitch = pair.worklist_pitch
    # The smallest integer of the layout decides by itself, with or without
    # the largest: rows -4 to -1 lie ahead of a window that is apart from
    # the producer's rows.
    assert facts.apart(0, 208, mover_limit=10)
    assert not facts.apart(0, 208, mover_limit=10, worklist_begin=-4)
    # And a smallest integer past the worklist's rows, where the guard
    # raises the hit whatever the field is.
    past = facts.worklist_rows + 1
    assert facts.apart(620, 0, mover_limit=10)
    assert facts.apart(620, 0, mover_limit=10, worklist_begin=facts.worklist_rows)
    assert not facts.apart(620, 0, mover_limit=10, worklist_begin=past)
    assert not facts.apart(0, 208, mover_limit=10, worklist_end=-1)
    passed = hits = 0
    for layout, inside in (
        ([0, 5, 12, 30, 30, 30], True),
        ([0, 5, 12, 12, 12, 12], True),
        ([0, 0, 7, 7, 21, 21], True),
        # Rows 30 to 39, behind the worklist's thirty, and rows -4 to -1.
        ([0, 5, 12, 30, 40, 40], False),
        ([-4, 5, 12, 30, 30, 30], False),
    ):
        for field in range(-640, 1760, 7):
            integers = {_SAVED_AT: 0, _FIELD_AT: field, _LIMIT_AT: 0}
            integers |= {_LAYOUT_AT + 8 * i: end for i, end in enumerate(layout)}
            passes = facts.apart(0, field, 0, max(layout), min(layout))
            assert hit(integers) is not passes, (layout, field)
            if passes:
                assert inside and field >= 0, (layout, field)
                base = field // divisor * scale
                taken = max(layout) * pitch
                assert base + taken <= pair.elements, (layout, field)
                for position, start, end in _group_positions(pair, field, layout):
                    first, last = position + start * pitch, position + end * pitch
                    assert base <= first <= last <= base + taken, (layout, field)
                passed += 1
            else:
                hits += 1
    # Both happen: fields that pass, and fields that raise the hit.
    assert passed and hits


def test_wait_is_one_turn_and_none_behind_the_last_claim() -> None:
    """Behind the producers' work a tile's wait is one trip to memory, in
    either form; the warp that keeps the launch values reads the ticket in
    that trip and waits for nothing afterwards.  Two producers share the
    tickets and the counts."""
    ctas, warps, tasks, chunk = 2, 3, 600, 4
    launches = Launches(ctas=ctas, tasks=tasks, chunk=chunk, producers=2)
    schedule = random.Random(0)
    tiles = [(first, first + 256) for first in (3, 259, 300)]
    for _launch in range(2):
        launches.next_launch()
        # A launch whose consumers have no tile: the companion warps move
        # every row.
        _model_launch(
            launches,
            schedule,
            chunk=chunk,
            warps=warps,
            kept=True,
            tiles=[],
        )
        loads = {}
        for kept in (True, False):
            seen: list[int] = []

            def after_wait(first: int, end: int, seen: list[int] = seen) -> None:
                seen.append(len(launches.operations["late"]))

            setup = (
                companion_device.wait_setup_lines(
                    chunk=chunk,
                    tasks=tasks,
                    dependent=False,
                    warps=warps,
                )
                if kept
                else []
            )
            wait = companion_device.wait_lines(
                first_row="tile_first",
                end_row="tile_end",
                chunk=chunk,
                tasks=tasks,
                dependent=False,
                warps=warps if kept else None,
            )
            launches.operations.pop("late", None)
            late = launches.warp(
                consumer_lines(setup, wait),
                names={"tiles": tiles, "after_wait": after_wait},
            )
            launches.run({"late": late}, schedule)
            loads[kept] = seen
        # The launch number is one load of the arrivals; a 256-row tile is
        # three words of 128 rows, one turn.  Kept: the launch number once,
        # one turn (the lanes' words and the ticket, two loads in flight
        # together), then nothing.  Alone: the launch number and a turn of
        # the words for every tile.
        assert loads[True] == [3, 3, 3]
        assert loads[False] == [2, 4, 6]


def test_a_wait_acquires_whole_words_and_meets_before_the_tile() -> None:
    """What a wait loads it acquires at the width the companion warps release
    it at: a count word is 32 bits, the ticket 64 (a load of the ticket's low
    half is no acquire of a claim).  Every lane loads the ticket itself, and
    behind the last turn the warp meets at a barrier ahead of the fence and
    the tile's loads: a vote passes what the lanes saw, the barrier gives
    every lane the order each word has with the rows."""
    role = companion_device.companion_lines(
        first_warp=5,
        warps=2,
        chunk=4,
        tasks=600,
        producers=[["source"]],
        dependent=False,
    )
    # What the companion warps release: a claim of the ticket (the first one
    # and the one behind every ticket's work) and a ticket's count.
    claim = (
        "companion_ticket = cutlass.Int32(cute.arch.atomic_add(companion_ticket_ptr, "
        'cutlass.Int64(1), sem="release", scope="gpu") - companion_base)'
    )
    counted = (
        "cute.arch.atomic_add(cute.make_ptr(cutlass.Uint32, companion_addr + "
        "cutlass.Int64(64) + cutlass.Int64(companion_ticket // cutlass.Int32(32)) * "
        'cutlass.Int64(4), cute.AddressSpace.gmem), cutlass.Uint32(1), sem="release", '
        'scope="gpu")'
    )
    released = [line.strip() for line in role if 'sem="release"' in line]
    assert released == [claim, counted, claim]
    assert (
        "    companion_ticket_ptr = cute.make_ptr(cutlass.Int64, companion_addr + "
        "cutlass.Int64(0), cute.AddressSpace.gmem)" in role
    )
    setup = companion_device.wait_setup_lines(
        chunk=4, tasks=600, dependent=False, warps=2
    )
    assert (
        "companion_wait_ticket_ptr = cute.make_ptr(cutlass.Int64, companion_wait_addr "
        "+ cutlass.Int64(0), cute.AddressSpace.gmem)" in setup
    )
    word = (
        "companion_wait_seen = cute.arch.load(cute.make_ptr(cutlass.Uint32, "
        "companion_wait_at, cute.AddressSpace.gmem), cutlass.Uint32, "
        'sem="acquire", scope="gpu")'
    )
    ticket = (
        "companion_wait_claims = cute.arch.load(companion_wait_ticket_ptr, "
        'cutlass.Int64, sem="acquire", scope="gpu")'
    )
    for warps, loads in ((2, [word, ticket]), (None, [word])):
        wait = companion_device.wait_lines(
            first_row="tile_first",
            end_row="tile_end",
            chunk=4,
            tasks=600,
            dependent=False,
            warps=warps,
        )
        lines = [line.strip() for line in wait]
        # The words a lane loads are count words alone, and each lane's own.
        (at,) = [line for line in lines if line.startswith("companion_wait_at = ")]
        assert at == (
            "companion_wait_at = companion_wait_addr + cutlass.Int64(64) + "
            "cutlass.Int64(companion_wait_mine) * cutlass.Int64(4)"
        )
        assert (
            "companion_wait_mine = min(companion_wait_word + companion_wait_lane, "
            "companion_wait_last)" in lines
        )
        assert [line for line in lines if "cute.arch.load(" in line][-len(loads) :] == (
            loads
        )
        if warps is not None:
            # Every lane has to have read the last claim itself.
            assert (
                "companion_wait_all = cute.arch.vote_all_sync(companion_wait_claims "
                "== companion_wait_drawn)" in lines
            )
            assert not any("vote_any_sync" in line for line in lines)
        # The barrier and the fence stand behind the loop over the turns.
        assert lines[-2:] == [
            "cute.arch.sync_warp()",
            'cute.arch.fence_proxy("async.global")',
        ]
        (turns,) = [
            line
            for line in wait
            if line.lstrip().startswith("while companion_wait_word")
        ]
        indents = {len(line) - len(line.lstrip()) for line in (turns, *wait[-2:])}
        assert len(indents) == 1


def _wrapper_plans(source: str) -> list[dict[str, object]]:
    (plans,) = [
        ast.literal_eval(node.value)
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]).endswith("._helion_cute_wrapper_plans")
    ]
    return plans


@cpu_render
def test_alias_guard_asks_for_a_grid_the_device_holds_at_once() -> None:
    """The guard's barriers end once every CTA of the launch has started, so
    the worklist's grid plan of a guarded launch asks its host wrapper for a
    grid the device holds at once, a pair grid as a grid of four-CTA clusters;
    a launch without a guard keeps the worklist's own grid."""
    quad = CONSUMER_MN | {"tcgen05_cluster_n": 2}

    def plans(
        kernel: Kernel[Any], args: tuple[object, ...], consumer: dict[str, object]
    ) -> tuple[list[object], list[dict[str, object]]]:
        bound = _bind(kernel, args)
        (joined,) = stage_sources(bound.to_code(_config(consumer=consumer)))
        found = _wrapper_plans(joined)
        # What the launcher reads on the kernel is what the compile recorded.
        assert found == cute_env_state(bound.env).resolved_wrapper_plans
        grids = [
            plan
            for plan in found
            if plan["kind"] == "tcgen05_grouped_static_persistent"
        ]
        assert len(grids) == 1
        others = [plan for plan in found if plan is not grids[0]]
        assert all(RESIDENT_GRID_PLAN_KEY not in plan for plan in others)
        return [grids[0].get(RESIDENT_GRID_PLAN_KEY), grids[0]["cluster_n"]], found

    for consumer, cluster_n in ((CONSUMER_MN, 1), (quad, 2)):
        into = consumer | {"tcgen05_grouped_d_shift": False}
        assert plans(_output_argument, _output_args(), into)[0] == [True, cluster_n]
        assert plans(_gather_project, _args(), consumer)[0] == [None, cluster_n]


def test_no_alias_guard_on_a_grid_of_a_cluster_per_work_item() -> None:
    """A CLC worklist launches a cluster per work item and cancels the ones
    it has no work for: clusters the guard's barriers would wait for."""
    grid = {"kind": "tcgen05_grouped_static_persistent", "cluster_m": 2}
    other = {"kind": "tcgen05_ab_tma"}
    assert companion_codegen._resident_grid_plans([other, grid]) == [
        other,
        grid | {RESIDENT_GRID_PLAN_KEY: True},
    ]
    assert RESIDENT_GRID_PLAN_KEY not in grid
    with pytest.raises(BackendUnsupported, match="a cluster per work item"):
        companion_codegen._resident_grid_plans(
            [grid | {"scheduler_mode": "runtime_clc"}]
        )
    with pytest.raises(BackendUnsupported, match="0 of its wrapper plans size a grid"):
        companion_codegen._resident_grid_plans([other])


def test_a_resident_grid_holds_the_clusters_the_driver_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A grid plan that asks for a grid the device holds at once is bounded
    by the driver's count of co-resident clusters: 33 clusters of four CTAs
    on a B200's 148 SMs, where the SMs over the CTAs of a cluster say 37, and
    one CTA an SM whatever multiplier the plan carries.  Other plans keep
    their grid, and a CPU build has no driver to ask."""
    asked: list[tuple[str, int, int]] = []

    def clusters(
        device: torch.device, cluster_size: int, *, reserved_sms: int = 0
    ) -> int:
        asked.append((device.type, cluster_size, reserved_sms))
        return min(
            {1: 148, 2: 74, 4: 33}[cluster_size], (148 - reserved_sms) // cluster_size
        )

    monkeypatch.setattr(tcgen05_wrappers, "get_max_active_clusters", clusters)
    cuda = torch.device("cuda", 0)
    base: dict[str, object] = {
        "kind": "tcgen05_grouped_static_persistent",
        "sched_params_arg": "params",
        "total_clusters_arg": "total",
        "cluster_m": 2,
        "cluster_n": 2,
    }
    resident = {RESIDENT_GRID_PLAN_KEY: True}

    def grid(plan: dict[str, object], device: torch.device | None) -> int:
        ctx = HostWrapperContext(
            body=[],
            call_args=[],
            plan=plan,
            num_sm=148,
            schema_key=None,
            device=device,
            descriptors=None,
        )
        tcgen05_wrappers.emit_grouped_static_persistent(ctx, plan)
        (shape,) = [line for line in ctx.body if "get_grid_shape(" in line]
        found = re.search(r"get_grid_shape\(params, cutlass\.Int32\((\d+)\)\)$", shape)
        assert found is not None, shape
        return int(found.group(1))

    assert grid(base, cuda) == 37 and asked == []
    assert grid(base | resident, cuda) == 33 and asked == [("cuda", 4, 0)]
    assert grid(base | resident, None) == 37
    pair = base | {"cluster_n": 1}
    assert grid(pair, cuda) == grid(pair | resident, cuda) == 74
    doubled = base | {"cluster_m": 1, "cluster_n": 1, "num_sm_multiplier": 2}
    assert grid(doubled, cuda) == 296
    assert grid(doubled | resident, cuda) == 148
    reserved = base | {"tcgen05_grouped_static_reserved_sms": 32}
    assert grid(reserved, cuda) == 29
    assert grid(reserved | resident, cuda) == 29
    clc = base | {
        "cluster_n": 1,
        "orientation": "nm",
        "scheduler_mode": "runtime_clc",
        "runtime_tile_records_arg": "records",
        "fixed_tensormaps": True,
    }
    with pytest.raises(BackendUnsupported, match="a cluster per work item"):
        grid(clc | resident, cuda)


_DEVICE_LAYOUTS = (
    # Balanced groups.
    [0, 160, 320, 480, 640],
    # Empty groups, a ragged last chunk, rows no group owns.
    [0, 0, 259, 259, 601],
    # One row per group.
    [0, 1, 2, 3, 4],
    # No rows at all.
    [0, 0, 0, 0, 0],
)


def _row_operand(rows: int, features: int) -> torch.Tensor:
    """The worklist's row operand on the device, in an allocation that goes
    on behind its last row.

    A grouped worklist whose TensorMaps follow the groups was measured
    reading past the end of its row operand: where a box stuck out of a
    group smaller than 128 KiB the launch touched the first 128 KiB of that
    group's map, whose values go nowhere.  It faulted when the operand
    ended its allocator segment, which made these cases depend on what ran
    before them (also the worklist as a kernel of its own, their
    reference).  The worklist has since moved a short group's map back so
    that the window lies inside the operand
    (test/test_cute_grouped_short_group_maps.py); these cases have not run
    without the rows behind the operand since, and keep them."""
    slack = -(-(1 << 17) // (2 * features))
    backing = torch.empty((rows + slack, features), dtype=torch.bfloat16, device=DEVICE)
    return backing[:rows]


def _device_reference(args: tuple[torch.Tensor, ...]) -> torch.Tensor:
    dense, template, ptrs, offsets, weight = args
    _gather(dense, template, ptrs, offsets)
    return _project(dense, offsets, weight)


# Six launches' worth of kernels: the consumer forms, a bounded mover and the
# packet producer once each, a consumer that asks for every row at once, and
# rows in flight for a task that keeps their loads in flight and for one that
# runs them in turn.
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("consumer", "warps", "chunk", "capacity", "producer", "features", "rows"),
    [
        # The worklists launch as programmatic dependents (their default).
        # The seeded order: a row tile's column tiles first.
        (
            CONSUMER_MN | {"tcgen05_l2_swizzle_size": 32},
            4,
            4,
            None,
            PRODUCER,
            FEATURES,
            1,
        ),
        # A mover bounded to a prefix of the rows, and a ragged last ticket.
        (CONSUMER_MN_GROUPS, 2, 5, CAPACITY, PRODUCER, FEATURES, 1),
        # A worklist that sweeps the columns first asks for every row at once.
        (CONSUMER_NM | {"cute_pdl": False}, 1, 16, None, PRODUCER, FEATURES, 1),
        # Rows read as guarded packets, a thread's four loads issued first.
        (
            CONSUMER_MN,
            2,
            8,
            None,
            PACKETS | {"cute_lane_unroll": 4},
            PACKET_FEATURES,
            1,
        ),
        # Four rows of a ticket in flight: the addresses of the four, then the
        # packets of the four, then their stores; groups of live rows, rows no
        # group owns, a row without an address and one no packet can be read
        # from.  The producer proves its bounds, as the seeded form does: the
        # coordinate of its one column tile is settled.
        (
            CONSUMER_MN,
            2,
            8,
            None,
            PACKETS | {"cute_lane_unroll": 4, "cute_proven_bounds": True},
            PACKET_FEATURES,
            4,
        ),
        # A task that is no block of guarded packets keeps what its two rows
        # read ahead of their lanes in flight (the rows' bound, then their
        # addresses), beside a consumer on its deepest operand ring: seven
        # stages take every byte of the CTA's shared memory, which the movers
        # add none to.
        (
            CONSUMER_MN_GROUPS | {"tcgen05_ab_stages": 7},
            2,
            4,
            None,
            PRODUCER,
            FEATURES,
            2,
        ),
    ],
)
def test_pipeline_matches_the_two_kernels_on_device(
    consumer: dict[str, object],
    warps: int,
    chunk: int,
    capacity: int | None,
    producer: dict[str, object],
    features: int,
    rows: int,
) -> None:
    """Bit-exact against the mover followed by the worklist, for every row
    layout, over repeated launches and under graph replay."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires SM100-family")
    generator = torch.Generator(device=DEVICE).manual_seed(11)
    # One row more than the mover reads: a row may start one element late.
    values = torch.randint(
        -3, 4, (ROWS + 1, features), generator=generator, device=DEVICE
    )
    source = values.to(torch.bfloat16)
    weight = torch.randint(
        -3, 4, (GROUPS, WIDTH, features), generator=generator, device=DEVICE
    ).to(torch.bfloat16)
    dense = _row_operand(ROWS, features)
    ptrs = source.data_ptr() + torch.arange(ROWS, device=DEVICE) * (features * 2)
    # A row without an address reads as zeros.
    ptrs[5] = 0
    # A row at an address no 16-byte packet can be read from.
    ptrs[7] += 2
    offsets = torch.zeros(GROUPS + 1, dtype=torch.int64, device=DEVICE)
    args = (dense, dense[0], ptrs, offsets, weight)

    reference_configs = (
        helion.Config.from_dict(producer),
        helion.Config.from_dict(consumer),
    )
    _gather.reset()
    _project.reset()
    _gather.bind((dense, dense[0], ptrs, offsets)).set_config(reference_configs[0])
    _project.bind((dense, offsets, weight)).set_config(reference_configs[1])
    if capacity is None:
        kernel = _kernel(_gather_project_fn)
        fused_args: tuple[object, ...] = args
    else:
        kernel = _kernel(_bounded_gather_project_fn)
        fused_args = (*args, capacity)
    kernel.bind(fused_args).set_config(
        _config(
            warps=warps,
            chunk=chunk,
            rows=rows,
            producer=producer,
            consumer=consumer,
        )
    )

    sentinel = float("nan")
    for layout in _DEVICE_LAYOUTS:
        if capacity is not None and layout[-1] > capacity:
            # The two kernels gather every row; the bounded mover would not.
            continue
        offsets.copy_(torch.tensor(layout, device=DEVICE))
        live = layout[-1]
        dense.fill_(sentinel)
        expected = _device_reference(args).clone()
        expected_rows = dense.clone()
        for _launch in range(2):
            dense.fill_(sentinel)
            # Two launches with no host sync between them: a dependent launch
            # starts under the launch before it.
            first = kernel(*fused_args)
            out = kernel(*fused_args)
            assert torch.equal(dense.view(torch.int16), expected_rows.view(torch.int16))
            for result in (first, out):
                assert torch.equal(
                    result[:live].view(torch.int16), expected[:live].view(torch.int16)
                )
        # Two captures of two launches each, the second capture with no launch
        # before it: each owns its launch state, whichever is replayed.
        graphs = []
        for _capture in range(2):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                first = kernel(*fused_args)
                out = kernel(*fused_args)
            graphs.append((graph, first, out))
        for graph, first, out in (*graphs, *graphs):
            dense.fill_(sentinel)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(dense.view(torch.int16), expected_rows.view(torch.int16))
            for result in (first, out):
                assert torch.equal(
                    result[:live].view(torch.int16), expected[:live].view(torch.int16)
                )
        del graphs, graph


@pytest.mark.cuda
def test_placed_work_tiles_wait_only_for_produced_rows_on_device() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires SM100-family")
    args = tuple(tensor.to(DEVICE) for tensor in _copy_placed_args())
    dense, source, weight, _ends, routes, owners, first, second = args
    source.copy_(torch.arange(1, PLACED_ROWS + 1, device=DEVICE)[:, None])
    dense.fill_(-11)
    weight.fill_(1)
    first.fill_(-7)
    second.fill_(-7)
    expected = torch.full((2, ROWS, WIDTH), -7, dtype=first.dtype, device=DEVICE)
    # The first group crosses row zero two rows into its second 128-row tile.
    # Place rows from both tiles, and an ordinary row from the following group.
    for group, row, peer, slot, source_row in (
        (0, 0, 0, 0, -130),
        (0, 128, 1, 1, -2),
        (0, 131, 0, 2, 1),
        (1, 1, 1, 3, 6),
    ):
        routes[group, row] = peer * ROWS + slot
        owners[peer, slot] = group * PLACED_ROWS + row
        expected[peer, slot] = (source_row + 1) * FEATURES if source_row >= 0 else 0

    kernel = _kernel(_copy_placed_fn)
    kernel.bind(args).set_config(_config(consumer=CONSUMER_MN_INTO))
    kernel(*args)
    assert torch.equal(first, expected[0])
    assert torch.equal(second, expected[1])


@pytest.mark.cuda
def test_two_movers_share_the_launch_on_device() -> None:
    """Two movers on the companion warps of one worklist: both movers' rows
    and the projection are bit-exact, over repeated launches and under graph
    replay."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires SM100-family")
    generator = torch.Generator(device=DEVICE).manual_seed(13)
    source, extra, weight = (
        torch.randint(-3, 4, shape, generator=generator, device=DEVICE).to(
            torch.bfloat16
        )
        for shape in (
            (ROWS, FEATURES),
            (ROWS, FEATURES // 2),
            (GROUPS, WIDTH, FEATURES),
        )
    )
    dense = _row_operand(*source.shape)
    saved = torch.empty_like(extra)
    offsets = torch.zeros(GROUPS + 1, dtype=torch.int64, device=DEVICE)
    _project.reset()
    _project.bind((dense, offsets, weight)).set_config(
        helion.Config.from_dict(CONSUMER_MN)
    )
    kernel = _kernel(_copy_copy_project_fn)
    args = (dense, source, offsets, weight, extra, saved, ROWS)
    kernel.bind(args).set_config(
        helion.Config.from_dict(
            {
                "cross_loop_pipeline": "companion",
                WARPS_KEY: 2,
                CHUNK_KEY: 8,
                CONFIGS_KEY: [dict(PRODUCER), dict(SAVER), dict(CONSUMER_MN)],
            }
        )
    )

    sentinel = float("nan")

    def check(results: tuple[torch.Tensor, ...]) -> None:
        assert torch.equal(dense.view(torch.int16), expected_rows.view(torch.int16))
        assert torch.equal(saved.view(torch.int16), extra.view(torch.int16))
        for result in results:
            assert torch.equal(
                result[:live].view(torch.int16), expected[:live].view(torch.int16)
            )

    for layout in _DEVICE_LAYOUTS:
        offsets.copy_(torch.tensor(layout, device=DEVICE))
        live = layout[-1]
        # The first mover writes the rows a group owns; the second every row.
        expected_rows = torch.full_like(dense, sentinel)
        expected_rows[:live] = source[:live]
        dense.copy_(expected_rows)
        expected = _project(dense, offsets, weight).clone()
        for _launch in range(2):
            dense.fill_(sentinel)
            saved.fill_(sentinel)
            first = kernel(*args)
            check((first, kernel(*args)))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            first = kernel(*args)
            out = kernel(*args)
        for _replay in range(2):
            dense.fill_(sentinel)
            saved.fill_(sentinel)
            graph.replay()
            torch.cuda.synchronize()
            check((first, out))
        del graph


# Rows the planes of ``_slab_gather_project_fn`` hold, a launch each: full
# and empty planes, rows that end inside a ticket and inside a count word, a
# plane of one row, and no idle task at all.
_SLAB_LAYOUTS = (
    [160, 0, 97, 3],
    [0, 0, 0, 0],
    [1, 159, 0, 160],
    [160, 160, 160, 160],
)


# Three launches' worth of kernels: a chunk that no plane is whole tickets
# of (and a ragged last ticket) with the planes' bounds and the addresses of
# two rows in flight, whole tickets with the packets of two rows in flight,
# and four rows in flight under proven bounds.
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("consumer", "warps", "chunk", "producer", "features", "rows"),
    [
        (CONSUMER_MN, 2, 6, PRODUCER, FEATURES, 2),
        (
            CONSUMER_MN_GROUPS,
            4,
            4,
            PACKETS | {"cute_lane_unroll": 4},
            PACKET_FEATURES,
            2,
        ),
        (
            CONSUMER_MN,
            2,
            8,
            PACKETS | {"cute_lane_unroll": 4, "cute_proven_bounds": True},
            PACKET_FEATURES,
            4,
        ),
    ],
)
def test_idle_tails_pass_their_tickets_on_device(
    consumer: dict[str, object],
    warps: int,
    chunk: int,
    producer: dict[str, object],
    features: int,
    rows: int,
) -> None:
    """A slab of four planes whose rows are a prefix of each plane, and a
    worklist that reads every task's row: bit-exact against the rows a mover
    of every task leaves and the worklist over them, for every layout of the
    planes, over repeated launches and under graph replay.  The tickets of
    the tasks past a plane's rows are passed, and the tiles that read those
    rows are served."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires SM100-family")
    generator = torch.Generator(device=DEVICE).manual_seed(13)
    # One row more than the mover reads: a row may start one element late.
    values = torch.randint(
        -3, 4, (ROWS + 1, features), generator=generator, device=DEVICE
    )
    source = values.to(torch.bfloat16)
    weight = torch.randint(
        -3, 4, (GROUPS, WIDTH, features), generator=generator, device=DEVICE
    ).to(torch.bfloat16)
    dense = _row_operand(ROWS, features)
    ptrs = source.data_ptr() + torch.arange(ROWS, device=DEVICE) * (features * 2)
    # What an entry of the table reads: its row; zeros where it has no
    # address; a row that starts one element late, which no 16-byte packet
    # can be read from.
    ptrs[5] = 0
    ptrs[7] += 2
    read = source[:ROWS].clone()
    read[5] = 0
    read[7] = source.flatten()[7 * features + 1 : 8 * features + 1]
    edges = torch.zeros(SLAB_PLANES + 1, dtype=torch.int64, device=DEVICE)
    # The worklist reads every row of the slab, the rows no task writes too.
    per = ROWS // SLAB_PLANES
    offsets = per * torch.arange(GROUPS + 1, device=DEVICE)
    args = (dense, dense[0], ptrs, edges, offsets, weight)
    _project.reset()
    _project.bind((dense, offsets, weight)).set_config(
        helion.Config.from_dict(consumer)
    )
    kernel = _kernel(_slab_gather_project_fn)
    kernel.bind(args).set_config(
        _config(
            warps=warps,
            chunk=chunk,
            rows=rows,
            producer=producer,
            consumer=consumer,
        )
    )
    # A row no task writes keeps this value, which the worklist reads.
    sentinel = 9.0

    def check(results: tuple[torch.Tensor, ...]) -> None:
        assert torch.equal(dense.view(torch.int16), expected_rows.view(torch.int16))
        for result in results:
            assert torch.equal(result.view(torch.int16), expected.view(torch.int16))

    for held in _SLAB_LAYOUTS:
        counts = torch.tensor(held, device=DEVICE)
        edges[1:] = torch.cumsum(counts, 0)
        expected_rows = torch.full_like(dense, sentinel)
        for plane, count in enumerate(held):
            first = int(edges[plane])
            expected_rows[plane * per : plane * per + count] = read[
                first : first + count
            ]
        dense.copy_(expected_rows)
        expected = _project(dense, offsets, weight).clone()
        for _launch in range(2):
            dense.fill_(sentinel)
            # Two launches with no host sync between them.
            first_out = kernel(*args)
            check((first_out, kernel(*args)))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            first_out = kernel(*args)
            out = kernel(*args)
        for _replay in range(2):
            dense.fill_(sentinel)
            graph.replay()
            torch.cuda.synchronize()
            check((first_out, out))
        del graph


def _on_guard_device(
    fn: Any,
    config: helion.Config,
    extra_shapes: tuple[tuple[int, ...], ...],
    stored: int,
    reach: torch.Tensor,
    compared: tuple[int, ...],
) -> None:
    """``fn`` (a gather by address ahead of other loops) under ``config``
    against its barrier pipeline, each on tensors of its own: launches whose
    addresses name the gather's source alone, and launches whose last
    addresses name bytes ``reach`` of argument ``stored``, which another loop
    stores into and whose content the caller set.  The arguments ``compared``
    and the result's live rows are equal bit for bit after one launch, after
    two with no host sync between them, and after the replays of one graph
    whose addresses change between them."""
    generator = torch.Generator(device=DEVICE).manual_seed(17)

    def small(*shape: int) -> torch.Tensor:
        values = torch.randint(-3, 4, shape, generator=generator, device=DEVICE)
        return values.to(torch.bfloat16)

    source, weight = small(ROWS, FEATURES), small(GROUPS, WIDTH, FEATURES)
    extras = list(itertools.starmap(small, extra_shapes))
    offsets = torch.zeros(GROUPS + 1, dtype=torch.int64, device=DEVICE)
    clean = source.data_ptr() + torch.arange(ROWS, device=DEVICE) * (2 * FEATURES)
    named = torch.arange(ROWS - len(reach), ROWS, device=DEVICE)
    sentinel = float("nan")
    runs = []
    for pipeline in ("companion", "barrier"):
        dense = _row_operand(ROWS, FEATURES)
        args = (
            dense,
            dense[0],
            clean.clone(),
            offsets,
            weight,
            *(extra.clone() for extra in extras),
        )
        kernel = _kernel(fn)
        bound = kernel.bind(args)
        if pipeline == "companion":
            bound.set_config(config)
        else:
            # The function's default config keeps the loops apart.
            default = bound.config_spec.default_config().config
            assert default["cross_loop_pipeline"] == "barrier"
        runs.append((kernel, args))
    (kernel, mine), (barrier, theirs) = runs

    def start(names: bool) -> None:
        for args in (mine, theirs):
            dense, _template, ptrs = args[:3]
            for argument, extra in zip(args[5:], extras, strict=True):
                argument.copy_(extra)
            ptrs.copy_(clean)
            if names:
                ptrs[named] = args[stored].data_ptr() + reach
            dense.fill_(sentinel)

    def same(results: tuple[torch.Tensor, torch.Tensor]) -> None:
        torch.cuda.synchronize()
        for index in compared:
            assert torch.equal(
                mine[index].view(torch.int16), theirs[index].view(torch.int16)
            ), index
        assert torch.equal(
            results[0][:live].view(torch.int16), results[1][:live].view(torch.int16)
        )

    before = extras[stored - 5].view(-1)
    for layout in _DEVICE_LAYOUTS:
        offsets.copy_(torch.tensor(layout, device=DEVICE))
        live = layout[-1]
        for names in (False, True, False):
            start(names)
            same((kernel(*mine), barrier(*theirs)))
            if names:
                # What the caller left at the addresses, read before any
                # other loop stored there.
                for row, at in zip(named.tolist(), reach.tolist(), strict=True):
                    if row < live:
                        assert torch.equal(
                            mine[0][row].view(torch.int16),
                            before[at // 2 : at // 2 + FEATURES].view(torch.int16),
                        )
            # A second launch gathers what the first one stored.
            start(names)
            kernel(*mine)
            barrier(*theirs)
            same((kernel(*mine), barrier(*theirs)))
        # One graph of two launches: the addresses a replay finds decide.
        start(False)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            kernel(*mine)
            result = kernel(*mine)
        for names in (False, True, True, False):
            start(names)
            graph.replay()
            barrier(*theirs)
            same((result, barrier(*theirs)))
        del graph


@pytest.mark.cuda
@pytest.mark.slow
def test_a_search_told_the_pipeline_returns_a_joined_launch_on_device() -> None:
    """A search of a kernel that is told the pipeline: it starts from the
    seeded lists of root configs, launches what it tries on the device, and
    returns a config of the one launch that is bit-exact against the mover
    followed by the worklist, each with its root's config.  The candidates
    are timed in this process: the rows' addresses are this process's."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires SM100-family")
    rows, features, groups, width = SEEDED
    generator = torch.Generator(device=DEVICE).manual_seed(17)
    source = torch.randint(
        -3, 4, (rows + 1, features), generator=generator, device=DEVICE
    ).to(torch.bfloat16)
    weight = torch.randint(
        -3, 4, (groups, width, features), generator=generator, device=DEVICE
    ).to(torch.bfloat16)
    dense = _row_operand(rows, features)
    ptrs = source.data_ptr() + torch.arange(rows, device=DEVICE) * (features * 2)
    # Groups of uneven sizes, one of them empty.
    offsets = torch.tensor([0, 300, 300, 811, rows], device=DEVICE)
    args = (dense, dense[0], ptrs, offsets, weight)
    kernel = helion.kernel(
        _gather_project_fn,
        backend="cute",
        static_shapes=True,
        index_dtype=torch.int32,
        autotune_effort="quick",
        # The default search at this effort (HeuristicSearch) times up to 100
        # configs, compiled and timed here one after another, for as long as
        # its time budget lasts: the budget ends it after about a minute.
        autotune_budget_seconds=60,
        autotune_benchmark_subprocess=False,
        autotune_config_overrides={"cross_loop_pipeline": "companion"},
    )
    bound = kernel.bind(args)
    lists = list(bound.config_spec._flat_fields()[CONFIGS_KEY].choices)
    sentinel = float("nan")
    dense.fill_(sentinel)
    config = bound.autotune(args, force=True)
    assert config.config["cross_loop_pipeline"] == "companion"
    assert config.config[CONFIGS_KEY] in lists
    producer, consumer = (
        helion.Config.from_dict(root) for root in config.config[CONFIGS_KEY]
    )
    _gather.reset()
    _project.reset()
    _gather.bind((dense, dense[0], ptrs, offsets)).set_config(producer)
    _project.bind((dense, offsets, weight)).set_config(consumer)
    dense.fill_(sentinel)
    expected = _device_reference(args).clone()
    expected_rows = dense.clone()
    assert torch.equal(expected_rows.view(torch.int16), source[:rows].view(torch.int16))
    for _launch in range(2):
        dense.fill_(sentinel)
        out = kernel(*args)
        assert torch.equal(dense.view(torch.int16), expected_rows.view(torch.int16))
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


# The alias guard on a device.  What a launch does where an address names
# what another loop stores is the order of the source, so the reference is
# the same function under the barrier pipeline.
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("consumer", "warps", "chunk", "rows"),
    [
        (CONSUMER_MN_INTO, 4, 4, 1),
        # Two rows a call of the task.
        (CONSUMER_MN_GROUPS, 2, 4, 2),
    ],
)
def test_alias_guard_keeps_the_source_order_on_device(
    consumer: dict[str, object],
    warps: int,
    chunk: int,
    rows: int,
) -> None:
    """Addresses of the mover's table name the worklist's output argument:
    the launch gathers what the caller left there before the projection
    stores, as the barrier pipeline does.  The last rows read the output's
    first rows, which the first tiles store."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires SM100-family")
    # FEATURES elements from the 64th of an output row.
    reach = torch.arange(48, device=DEVICE) * (2 * WIDTH) + 2 * 64
    _on_guard_device(
        _output_argument_fn,
        _config(warps=warps, chunk=chunk, rows=rows, consumer=consumer),
        ((ROWS, WIDTH),),
        5,
        reach,
        (0, 5),
    )


@pytest.mark.cuda
def test_alias_guard_orders_two_movers_on_device() -> None:
    """Addresses of the first mover's table name what the second mover
    stores: every row of the first is gathered before the second mover writes
    one, as the barrier pipeline does.  The last rows read the first rows the
    second mover saves, two saved rows an address."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires SM100-family")
    reach = torch.arange(48, device=DEVICE) * (2 * FEATURES)
    config = _config(warps=2, chunk=8).config | {
        CONFIGS_KEY: [dict(PRODUCER), dict(SAVER), dict(CONSUMER_MN)]
    }
    _on_guard_device(
        _gather_copy_project_fn,
        helion.Config.from_dict(config),
        ((ROWS, FEATURES // 2), (ROWS, FEATURES // 2)),
        6,
        reach,
        (0, 6),
    )


# Rows of the launches below: one companion warp a CTA gathers them for a
# hundred microseconds and more, while a first tile is stored within some ten.
LONG_ROWS = 1 << 16


def _long_gather_on_device(
    fn: Any, config: helion.Config, stored: tuple[int, ...], saves: bool
) -> None:
    """``fn`` (a gather by address ahead of other loops) under ``config`` on
    ``LONG_ROWS`` rows, against the gather worked out on the host and the
    projection as a kernel of its own.

    The LAST rows of the gather read, by address, the FIRST rows of argument
    5 or 6 (of shape ``stored``), which another loop stores into: without the
    order of the source they would read what the launch itself stored there
    long before, so the equality below does not hold by the luck of a short
    launch.  ``saves``: the other loop copies argument 5 into argument 6 (a
    second mover); otherwise it is the projection, storing its result."""
    generator = torch.Generator(device=DEVICE).manual_seed(19)

    def small(*shape: int) -> torch.Tensor:
        values = torch.randint(-3, 4, shape, generator=generator, device=DEVICE)
        return values.to(torch.bfloat16)

    rows = LONG_ROWS
    source, weight, before = (
        small(rows, FEATURES),
        small(GROUPS, WIDTH, FEATURES),
        small(*stored),
    )
    extra = small(*stored) if saves else None
    dense = _row_operand(rows, FEATURES)
    target = torch.empty(stored, dtype=torch.bfloat16, device=DEVICE)
    offsets = torch.arange(GROUPS + 1, device=DEVICE) * (rows // GROUPS)
    clean = source.data_ptr() + torch.arange(rows, device=DEVICE) * (2 * FEATURES)
    ptrs = clean.clone()
    # 64 addresses, each FEATURES elements from the start of every second
    # KiB of the stored tensor.
    named = torch.arange(rows - 64, rows, device=DEVICE)
    reach = torch.arange(64, device=DEVICE) * 2048
    span = (reach // 2)[:, None] + torch.arange(FEATURES, device=DEVICE)
    args = (
        (dense, dense[0], ptrs, offsets, weight, extra, target)
        if saves
        else (dense, dense[0], ptrs, offsets, weight, target)
    )
    kernel = _kernel(fn)
    kernel.bind(args).set_config(config)
    consumer = cast("list[dict[str, object]]", config.config[CONFIGS_KEY])[-1]
    _project.reset()
    _project.bind((dense, offsets, weight)).set_config(
        helion.Config.from_dict(consumer)
    )

    def gathered(memory: torch.Tensor, names: bool) -> torch.Tensor:
        """The rows a gather reads while ``memory`` is what the stored
        tensor holds."""
        expected = source.clone()
        if names:
            expected[named] = memory.reshape(-1)[span]
        return expected

    def launch(names: bool, launches: int, run: Any) -> None:
        """``run`` moves ``launches`` launches; then every tensor holds what
        the loops leave one after another, launch by launch."""
        ptrs.copy_(clean)
        if names:
            ptrs[named] = target.data_ptr() + reach
        target.copy_(before)
        dense.fill_(float("nan"))
        result = run()
        torch.cuda.synchronize()
        memory = before
        for _launch in range(launches):
            rows_read = gathered(memory, names)
            projected = _project(rows_read, offsets, weight).clone()
            memory = cast("torch.Tensor", extra) if saves else projected
        assert torch.equal(dense.view(torch.int16), rows_read.view(torch.int16))
        assert torch.equal(target.view(torch.int16), memory.view(torch.int16))
        assert torch.equal(result.view(torch.int16), projected.view(torch.int16))

    def twice() -> torch.Tensor:
        # No host sync between them: the second starts under the first.
        kernel(*args)
        return kernel(*args)

    for names in (False, True, False):
        launch(names, 1, lambda: kernel(*args))
        launch(names, 2, twice)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = twice()

    def replay() -> torch.Tensor:
        graph.replay()
        return captured

    for names in (False, True, True, False):
        launch(names, 2, replay)


# Where the two loops of ``_gather_save_gate_fn`` lay their rows in the
# buffer on a device: (the mover's byte offset, the worklist's field).
_DEVICE_PLACES = (
    # The mover's rows first, the worklist's from their end on.
    (0, 2 * SAVE_ROWS * FEATURES),
    # The worklist's rows first; the mover's from an odd byte behind them,
    # and behind a gap, to the buffer's last element.
    (2 * SAVE_ROWS * WIDTH + 1, 0),
    (2 * (SAVE_ROWS * WIDTH + 64), 0),
    # A negative field names no window of the buffer: the launch keeps the
    # order of the source.
    (2 * SAVE_ROWS * WIDTH, -100),
    # The worklist's rows from eight elements inside the mover's on, and
    # from the same element: the order of the source.
    (0, 2 * (SAVE_ROWS * FEATURES - 8)),
    (0, 0),
    # A field past the buffer: none of the worklist's rows lies inside it,
    # and the launch keeps the order of the source.
    (2 * (SAVE_ELEMENTS - SAVE_ROWS * FEATURES), 2 * SAVE_ELEMENTS),
)


# Two worklist kernels compile here, the joined launch and the worklist in a
# launch of its own: about 20 s on a device, so it runs in the slow tier.
@pytest.mark.cuda
@pytest.mark.slow
def test_two_roots_store_windows_of_one_tensor_on_device() -> None:
    """A mover saves its rows into a flat buffer the worklist also stores
    rows of, each from a base the launch reads.  Bit-exact against the
    source's order, buffer, rows and result (the mover's rows copied on the
    host, then the worklist in a launch of its own): where the windows lie
    apart, where they meet (the worklist's stores stand) and where the
    worklist's field names no window of the buffer, for every row layout,
    and in the replays of one graph whose bases change between them.

    The launch decides by the rows the two loops can store: it keeps the
    order of the source exactly where the facts' answer on the host says
    those meet (the launch's alias word says which launch did), so a buffer
    that holds the worklist's rows right behind the rows of the layout takes
    both loops side by side, also where the layout has fewer rows than the
    mover has tasks.

    A field that is negative, or whose rows would end past the buffer,
    places every group's rows from the one position it names, and the
    worklist stores what lies inside the buffer of them: the launch keeps
    the order of the source there, and the buffer is the source's bit for
    bit."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires SM100-family")
    generator = torch.Generator(device=DEVICE).manual_seed(29)

    def small(*shape: int) -> torch.Tensor:
        values = torch.randint(-3, 4, shape, generator=generator, device=DEVICE)
        return values.to(torch.bfloat16)

    source, weight = small(SAVE_ROWS, FEATURES), small(GROUPS, WIDTH, FEATURES)
    before = small(SAVE_ELEMENTS)
    offsets = torch.zeros(GROUPS + 1, dtype=torch.int64, device=DEVICE)
    ptrs = source.data_ptr() + torch.arange(SAVE_ROWS, device=DEVICE) * (2 * FEATURES)
    dense = _row_operand(SAVE_ROWS, FEATURES)
    mine = (
        dense,
        dense[0],
        ptrs,
        offsets,
        weight,
        before.clone(),
        torch.zeros(1, dtype=torch.int64, device=DEVICE),
        torch.zeros(2, dtype=torch.int64, device=DEVICE),
        "idiom",
    )
    kernel = _kernel(_gather_save_gate_fn)
    bound = kernel.bind(mine)
    bound.set_config(_config(warps=2, chunk=4, consumer=CONSUMER_MN_GROUPS))
    state = companion_state_of(bound.config_spec)
    assert state is not None
    (pair,) = state.facts.windows
    assert pair.mover_live is not None and pair.worklist_live is not None
    # The launch states, as the launches take them (the replays of a graph
    # run on the state of its capture): a launch that keeps the order of the
    # source writes its number, the largest so far, into its state's alias
    # word.
    states: list[torch.Tensor] = []
    words: dict[int, int] = {}
    launch_state = companion_launch.companion_state

    def recorded(*args: Any, **kwargs: Any) -> torch.Tensor:
        states.append(launch_state(*args, **kwargs))
        return states[-1]

    def side_by_side(place: tuple[int, int], layout: list[int]) -> bool:
        """Whether the launch just run ran its loops side by side: exactly
        where the rows the two can store lie apart."""
        torch.cuda.synchronize()
        state = states[-1]
        word = int(state.view(torch.int64)[companion_device.ALIAS_WORD // 2])
        kept = word == words.get(id(state), 0)
        words[id(state)] = word
        assert kept is pair.apart(place[0], place[1], layout[-1], max(layout)), (
            place,
            layout,
        )
        return kept

    # The function has no config that keeps its loops apart (a worklist that
    # stores a program is no root of the barrier pipeline's), so the source's
    # order is the mover's rows written here and the worklist by itself.
    moved = _row_operand(SAVE_ROWS, FEATURES)
    theirs = (
        moved,
        offsets,
        weight,
        before.clone(),
        torch.zeros(2, dtype=torch.int64, device=DEVICE),
    )
    worklist = _kernel(_gate_save_fn)
    worklist.bind(theirs).set_config(helion.Config.from_dict(CONSUMER_MN_GROUPS))
    sentinel = float("nan")

    def start(place: tuple[int, int], live: int) -> None:
        dense.fill_(sentinel)
        mine[5].copy_(before)
        mine[6][0], mine[7][0] = place
        moved.fill_(sentinel)
        moved[:live] = source[:live]
        saved = place[0] // 2
        theirs[3].copy_(before)
        theirs[3][saved : saved + live * FEATURES] = source[:live].reshape(-1)
        theirs[4][0] = place[1]

    def same(results: tuple[torch.Tensor, torch.Tensor], live: int) -> None:
        torch.cuda.synchronize()
        assert torch.equal(
            dense[:live].view(torch.int16), moved[:live].view(torch.int16)
        )
        assert torch.equal(
            results[0][:live].view(torch.int16), results[1][:live].view(torch.int16)
        )
        # Every group's rows lie at the one position the field names, so no
        # two groups store one element: the whole buffer is the source's.
        assert torch.equal(mine[5].view(torch.int16), theirs[3].view(torch.int16))

    joined = 0
    for layout in _DEVICE_LAYOUTS:
        offsets.copy_(torch.tensor(layout, device=DEVICE))
        live = layout[-1]
        # A buffer laid out for the rows of the layout: the worklist's rows
        # right behind the mover's, and the other order.
        places = (
            *_DEVICE_PLACES,
            (0, 2 * live * FEATURES),
            (2 * live * WIDTH, 0),
        )
        with patch.object(companion_launch, "companion_state", recorded):
            for place in places:
                start(place, live)
                mine_result = kernel(*mine)
                joined += side_by_side(place, layout)
                same((mine_result, worklist(*theirs)), live)
                if layout is _DEVICE_LAYOUTS[0] and place == _DEVICE_PLACES[0]:
                    # Both loops stored: the rows the mover stored lie at the
                    # buffer's start, and the worklist changed its rows behind
                    # the mover's.
                    saved = mine[5][: live * FEATURES].view(live, FEATURES)
                    assert torch.equal(
                        saved.view(torch.int16), source[:live].view(torch.int16)
                    )
                    first = SAVE_ROWS * FEATURES
                    behind = slice(first, first + live * WIDTH)
                    assert not torch.equal(
                        mine[5][behind].view(torch.int16),
                        before[behind].view(torch.int16),
                    )
            # One graph: the integers a replay finds decide.
            start(places[0], live)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = kernel(*mine)
            for place in (*places, places[0]):
                start(place, live)
                graph.replay()
                side_by_side(place, layout)
                same((result, worklist(*theirs)), live)
            del graph
    # Launches of both kinds ran.
    assert 0 < joined < len(_DEVICE_LAYOUTS) * (len(_DEVICE_PLACES) + 2)


@pytest.mark.cuda
@pytest.mark.parametrize("cluster_n", [1, 2])
def test_alias_guard_orders_a_long_gather_before_the_stores_on_device(
    cluster_n: int,
) -> None:
    """The gather's last rows read the first rows of the worklist's output
    argument, which the first tiles store while the gather has most of its
    rows to go: they read what the caller left there, in plain launches, in
    launches that start under the launch before them and in the replays of
    a graph whose addresses change between replays.

    The worklist has 1,024 work tiles, more clusters than any device holds:
    its grid is as large as the wrapper lets it be, in pairs and in clusters
    of four CTAs, of which a device holds fewer than its SMs over four.  The
    guard's barriers end only in a grid the device holds at once."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires SM100-family")
    _long_gather_on_device(
        _output_argument_fn,
        _config(
            warps=1,
            chunk=4,
            consumer=CONSUMER_MN_INTO | {"tcgen05_cluster_n": cluster_n},
        ),
        (LONG_ROWS, WIDTH),
        saves=False,
    )


@pytest.mark.cuda
def test_alias_guard_orders_a_long_gather_before_a_mover_on_device() -> None:
    """The gather's last rows read the first rows a second mover saves, which
    it writes with the first tickets: they read what the caller left there."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires SM100-family")
    config = _config(warps=1, chunk=4).config | {
        CONFIGS_KEY: [dict(PRODUCER), dict(SAVER), dict(CONSUMER_MN)]
    }
    _long_gather_on_device(
        _gather_copy_project_fn,
        helion.Config.from_dict(config),
        (LONG_ROWS, FEATURES // 2),
        saves=True,
    )
