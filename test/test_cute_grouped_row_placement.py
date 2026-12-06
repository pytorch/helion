"""Rows of a grouped tcgen05 worklist placed through a table.

A device-offset worklist normally stores row ``ends[g] + m`` of its output.
``grouped_row_placement`` proves the owner-checked form in which every row
goes to the row of one of two tensors that a table names, and the M,N
worklist's lanes then store the rows themselves: each epilogue subtile is
staged in shared memory and stored in 16-byte chunks, whole row runs to a
store instruction, without an output ring or an output TensorMap.

The M,N worklist, placing rows or storing its own, also contracts weights
that are the transposed view of stored ones (its MN-major B).
"""

from __future__ import annotations

import ast
import functools
import gc
import importlib.util
from itertools import pairwise
import random
import re
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import ContextManager
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import DimDynamic
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.fx.experimental.symbolic_shapes import StatelessSymbolicContext

from test._cute_grouped_gemm_split_sizes import _device_offsets_kernel
from test._cute_grouped_gemm_split_sizes import _selected_config

import helion
from helion import _hardware
from helion import exc
from helion._compiler._inductor.template_buffer import render_inductor_ast
from helion._compiler.compile_environment import HELION_STATIC_DIMS_ATTR
from helion._compiler.compile_environment import tensor_input_sources
from helion._compiler.cute import cute_mma
from helion._compiler.cute import grouped_panel_raster
from helion._compiler.cute import grouped_row_placement
from helion._compiler.cute import standalone
from helion._compiler.cute import target_facts
from helion._compiler.cute import thread_budget
from helion._compiler.cute.target_facts import B200
from helion._compiler.cute.target_facts import GB300
from helion._compiler.cute.target_facts import TargetFacts
from helion._compiler.cute.tcgen05 import search_plan
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES,
)
from helion._compiler.cute.tcgen05_constants import tcgen05_grouped_worklist_smem_bytes
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import default_cute_mma_support
from helion._testing.cuda_page_touch import tensor_at_block_end
from helion._testing.cute_codegen import HostStorage
from helion._testing.cute_codegen import grouped_raw_launch_kernel
from helion._testing.cute_codegen import marshal_grouped_raw_launch
from helion._testing.cute_codegen import priced_smem_allocations
from helion._testing.cute_codegen import require_cute_codegen
from helion._testing.cute_codegen import smem_allocations
from helion._testing.cute_d_shift_gate import d_shift_proposals
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_device_layout import device_layout_table
from helion._testing.cute_launcher import MARSHALLED_STEPS
from helion._testing.cute_launcher import marshalled_launch
from helion._testing.cute_worklist_program import plain
from helion._testing.cute_worklist_program import plain_fresh
from helion._testing.cute_worklist_program import worklist_config
from helion.autotuner.config_fragment import BooleanFragment
from helion.autotuner.config_fragment import EnumFragment
import helion.language as hl
from helion.runtime.cute import launcher
from helion.runtime.cute.launch_descriptor import CuteLaunchDescriptor
from helion.runtime.cute.standalone_launcher import _standalone_validate_one_device

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

_ENDS = [0, 0, 1, 77, 193]
_SENTINEL = -4096.0


def _target(
    model: TargetFacts = GB300, *, smem_capacity_bytes: int | None = None
) -> ContextManager[None]:
    """The CPU model of one device (a GB300 without one named) with every
    fact the planner reads set to the device's own: its SM count as the
    matmul SM count too, and its opt-in shared memory, or
    ``smem_capacity_bytes`` in its place, as the budget of the reductions.
    Nothing is left to the host or to a surrounding model, and each bind of
    this module is ``kernel.bind`` or ``kernel._bind_isolated`` inside."""
    capacity = smem_capacity_bytes or model.smem_capacity_bytes
    assert model.num_sm is not None and capacity is not None
    return cpu_render_target(
        model,
        mma_support=default_cute_mma_support(),
        matmul_num_sm=model.num_sm,
        smem_capacity_bytes=capacity,
        reduction_smem_budget_bytes=capacity,
    )


def _config(width: int = 128, **override: object) -> helion.Config:
    return helion.Config.from_dict(
        {
            "block_sizes": [256, 128, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_grouped_mode": "worklist_nm",
            "tcgen05_grouped_worklist_orientation": "mn",
            "tcgen05_grouped_worklist_mma_n": width,
            "tcgen05_grouped_worklist_source_m_tile": 128,
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 4,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            "tcgen05_num_epi_warps": 4,
            **override,
        }
    )


# 32-bit row indices, as a kernel has by default: the tests of layouts whose
# entries leave 32 bits hold what the source computes with them.
@helion.kernel(
    backend="cute", static_shapes=True, index_dtype=torch.int32, config=_config()
)
def _placed(
    a,
    weights,
    ends,
    routes,
    owners,
    first,
    second,
    form: hl.constexpr,
    kept,
    other,
    beside: hl.constexpr,
):
    """Row ``m`` of group ``g`` goes to the slot ``routes[g, m]`` names in
    ``first`` or ``second``, when ``owners`` names that row for the slot.
    ``form`` selects a spelling of the idiom, or one departure from it, or
    another layout of the groups: a start clamped at row 0, or split sizes
    (``ends`` then holds the four sizes). ``beside`` adds a statement of
    the column tile beside the contraction, with an effect of its own on
    ``kept`` or with a value of it."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, m, n in hl.tile(
        [weights.size(0), a.size(0), weights.size(1)], block_size=[1, bm, bn]
    ):
        if form == "narrow_group":
            g = group.index.sum(dtype=torch.int16)
        else:
            g = group.index.sum()
        if form == "clamped_start":
            raw = ends[g]
            start = torch.clamp_min(raw, 0)
            size = torch.clamp_min(
                torch.clamp_min(ends[g + 1] - raw, 0) + torch.clamp_max(raw, 0), 0
            )
        elif form == "split_sizes":
            start = (
                torch.where(g > 0, ends[0], 0)
                + torch.where(g > 1, ends[1], 0)
                + torch.where(g > 2, ends[2], 0)
            )
            size = ends[g]
        else:
            start = ends[g]
            size = ends[g + 1] - start
        rows = start + m.index
        live = m.index < size
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [rows, k], extra_mask=live[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        value = accum.to(first.dtype)
        if form == "columns":
            code = routes[g, m]
        elif form == "subscript":
            code = routes[g, m.index]
        elif form == "tile":
            code = hl.load(routes, [g, m], extra_mask=live)
        else:
            code = hl.load(routes, [g, m.index], extra_mask=live)
        slots = first.size(0)
        offset = code % slots
        if form == "alpha":
            tag = torch.add(g * routes.size(1), m.index, alpha=2)
        else:
            tag = g * (7 if form == "stride" else routes.size(1)) + m.index
        if form == "second_reader":
            value = value + code[:, None].to(first.dtype)
        for peer in hl.static_range(2):
            dest = first if peer == 0 or form == "one_destination" else second
            if form == "no_owner":
                belongs = code // slots == peer
            elif form == "swapped_peers":
                belongs = (code // slots == 1 - peer) & (
                    owners[1 - peer, offset] == tag
                )
            else:
                belongs = (code // slots == peer) & (owners[peer, offset] == tag)
            if form == "columns":
                hl.store(
                    dest,
                    [offset, n],
                    value,
                    extra_mask=live[:, None] & belongs[:, None],
                )
            elif form == "store_index":
                hl.store(
                    dest, [offset, n.index], value, extra_mask=(live & belongs)[:, None]
                )
            else:
                hl.store(dest, [offset, n], value, extra_mask=(live & belongs)[:, None])
        if beside == "copy":
            kept[n] = other[n]
        elif beside == "index":
            kept[n] = (n.index // 16).to(kept.dtype)
        elif beside == "print":
            hl.device_print("column ", kept[n])
        elif beside == "prefetch":
            hl.prefetch(kept, [n])
        elif beside == "atomic":
            hl.atomic_add(kept, [n], other[n])
        elif beside == "assembly":
            hl.inline_asm_elementwise(
                "mov.b32 $0, $1;",
                "=r,r",
                [kept[n]],
                dtype=torch.int32,
                is_pure=False,
                pack=1,
            )
    return first, second


def _kernel(**settings: object) -> helion.Kernel:
    """A kernel of its own over ``_placed``'s source, with 32-bit row indices
    and static shapes where ``settings`` name no others."""
    options = {"static_shapes": True, "index_dtype": torch.int32, **settings}
    return helion.kernel(_placed.fn, backend="cute", **options)


# What a bind passes for ``kept``, ``other`` and ``beside`` where it has no
# statement beside the contraction. (The kernel has no default: no bind of a
# kernel with a default is held.)
_ALONE = (None, None, "")


def _operands(
    *,
    n: int = 512,
    slots: int = 320,
    route_rows: int = 256,
    owner_rows: int = 2,
    dtype: torch.dtype = torch.bfloat16,
    rows: int = 256,
) -> tuple[torch.Tensor, ...]:
    return (
        torch.empty((rows, 256), dtype=torch.bfloat16),
        torch.empty((4, n, 256), dtype=torch.bfloat16),
        torch.tensor(_ENDS),
        torch.empty((4, route_rows), dtype=torch.int32),
        torch.empty((owner_rows, slots), dtype=torch.int32),
        torch.empty((slots, n), dtype=dtype),
        torch.empty((slots, n), dtype=dtype),
    )


def _transposed(weights: torch.Tensor) -> torch.Tensor:
    """Weights of the same shape and values as ``weights`` [G, N, K] that
    are the transposed view of ones stored [G, K, N]: the output dimension
    is the contiguous one, as in the contraction of an input gradient."""
    return weights.transpose(1, 2).contiguous().transpose(1, 2)


def test_capability_markers_keep_their_module_name_and_value() -> None:
    """Kernels outside the repository probe the markers by module and name:
    they write the placed form only where the first reads 1, place the rows
    of a contraction with transposed weights only where the second does,
    name the panel of a guarded worklist, or of one on transposed weights,
    only where the third does, and ask for a panel's mixed row order only
    where the fourth does."""
    assert vars(grouped_row_placement)["GROUPED_ROW_PLACEMENT_ABI"] == 1
    assert vars(grouped_row_placement)["GROUPED_ROW_PLACEMENT_MN_MAJOR_B"] == 1
    assert vars(grouped_panel_raster)["GROUPED_NAMED_MN_PANEL"] == 1
    assert vars(grouped_panel_raster)["GROUPED_MIXED_ROWS"] == 1


@functools.cache
def _spelled(
    form: str, width: int, model: TargetFacts = GB300
) -> tuple[bool, dict[str, object], list[dict[str, object]], str]:
    """A spelling of the idiom, bound for ``model`` and rendered once at
    ``width`` columns: whether it is placed, its default config, its seeds
    and the code. (A kernel keeps its binds by their arguments, whatever the
    model: the B200 binds a kernel of its own.)"""
    require_cute_codegen()
    kernel = _placed if model is GB300 else _kernel()
    with _target(model):
        bound = kernel.bind((*_operands(), form, *_ALONE))
        spec = bound.config_spec
        source = bound.to_code(spec.normalized_config(_config(width)))
    return (
        spec.tcgen05.grouped_row_placement,
        dict(spec.default_config().config),
        [dict(seed.config) for seed in spec.compiler_seed_configs],
        source,
    )


def test_a_tile_and_its_index_spell_one_placement() -> None:
    """The route table is read at the rows of the row tile, which the source
    names by the tile or by its index, in a subscript or in a masked load
    (``routes[g, m]``, ``routes[g, m.index]``, ``hl.load(routes, [g, m],
    ...)``, ``hl.load(routes, [g, m.index], ...)``), and the stores name
    their columns by the column tile or by its index. The proof runs before
    an index that only subscripts is rewritten to its tile, so it sees both
    nodes: every spelling is the same candidate with the same default config
    and the same seeds, and renders the same kernel but for the comments
    that quote the source."""
    placed, default, seeds, source = _spelled("idiom", 128)
    assert placed and seeds
    for form in ("columns", "subscript", "tile", "store_index"):
        other = _spelled(form, 128)
        assert other[:3] == (placed, default, seeds), form
        assert _statements(other[3]) == _statements(source), form


def _statements(source: str) -> list[str]:
    """Generated code without the comments that quote the source."""
    return [
        line for line in source.splitlines() if not line.lstrip().startswith("# src[")
    ]


@pytest.mark.parametrize(
    ("model", "arch"), [(GB300, "sm103"), (B200, "sm100")], ids=["GB300", "B200"]
)
def test_a_bind_reads_the_device_model_it_is_made_under(
    model: TargetFacts, arch: str
) -> None:
    """The bound kernel records the capability and the SM count of the model
    it was bound under, and the planner reads that model's facts at the
    render: the two models of this module are a GB300 and a B200 in each."""
    require_cute_codegen()
    with _target(model):
        bound = _kernel().bind((*_operands(), "idiom", *_ALONE))
        spec = bound.config_spec
        assert spec.target_device_capability == model.capability
        assert spec._cute_tcgen05_config.device_sm_count == model.num_sm
        bound.to_code(spec.default_config())
        device = bound.env.device
        assert search_plan._cuda_num_sms_or_zero(device) == model.num_sm
        assert helion.runtime.get_num_sm(device) == model.num_sm
        capacity = model.smem_capacity_bytes
        assert capacity is not None
        assert target_facts.per_cta_smem_capacity_bytes(device) == capacity
        assert target_facts.per_cta_smem_budget_bytes(device) == (
            capacity - TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES
        )
        assert thread_budget.shared_memory_budget_bytes() == capacity
        assert _hardware.get_hardware_info(device).compute_capability == arch


def test_a_placed_bind_is_the_same_on_both_device_models() -> None:
    """The placed worklist of the module's bind asks nothing that a B200 and
    a GB300 answer differently: the bind is placed on both, with the same
    default config and the same seeds, and the 128-column config renders the
    same kernel."""
    gb300, b200 = (_spelled("idiom", 128, model) for model in (GB300, B200))
    assert gb300[0] and b200[0]
    assert b200[1:3] == gb300[1:3]
    assert _statements(b200[3]) == _statements(gb300[3])


@pytest.mark.parametrize("form", ["idiom", "columns", "subscript"])
@pytest.mark.parametrize("width", [128, 192])
def test_placed_rows_are_staged_and_stored_as_row_runs(form: str, width: int) -> None:
    """Each spelling of the mask and of the route load (a masked load, a
    tile subscript, an index subscript) gives one epilogue: per tile the
    lanes read the tables for the rows whose chunks they store; per subtile
    they stage their registers behind a barrier and store the staged subtile
    at the rows' destinations, with no output ring, TensorMap or scalar copy
    of the idiom. Chunks of a partial last column tile (192 columns on 512)
    outside the destination are left out by the same call."""
    placed, _, _, source = _spelled(form, width)
    assert placed
    plans = wrapper_plans(source)
    assert [plan["kind"] for plan in plans] == [
        "tcgen05_grouped_static_persistent",
        "tcgen05_ab_tma",
    ]
    (group,) = (p for p in plans if p["kind"] == "tcgen05_grouped_static_persistent")
    assert group.get("orientation", "mn") == "mn" and group["bn"] == width
    # 128 epilogue lanes; row 1024 bytes; 320 slots a destination; 256 rows of
    # routes a group; rows counted as the source counts them
    # (test_placed_rows_are_the_rows_of_the_source)
    assert (
        "_helion_tc_place.staged_row_addresses(tcgen05_place_addresses, "
        "tcgen05_tiled_copy_t2r, tcgen05_place_coordinates, tcgen05_epi_tidx, 128, "
        "tcgen05_grouped_cta_tile_idx_m * cutlass.Int32(128) + "
        "tcgen05_place_row_shift, routes, owners, first, second, "
        "tcgen05_grouped_group_idx, tcgen05_grouped_problem_m + "
        "tcgen05_place_row_shift, 320, 256, 1024)"
    ) in source
    assert (
        "assert _helion_tc_place.lanes_own_rows(tiled_mma, tcgen05_tiled_copy_t2r, "
        f"(128, {width}), tcgen05_epi_tile, 2, 8)"
    ) in source
    # One subtile of shared memory, and the barrier of the four epilogue warps
    # before it is overwritten and once it is staged.
    assert (
        "tcgen05_place_stage_ptr = cute.arch.alloc_smem(cutlass.BFloat16, "
        "_helion_tc_place.subtile_elements(tcgen05_epi_tile), alignment=128)"
    ) in source
    assert (
        "tcgen05_place_barrier = cutlass.pipeline.NamedBarrier("
        "barrier_id=cutlass.Int32(2), num_threads=cutlass.Int32(128))"
    ) in source
    staged = source.index(
        "_helion_tc_place.stage_lane(tcgen05_place_stage, tcgen05_tTR_rD, "
        "tcgen05_epi_tidx, 8, tcgen05_place_stage_atom)"
    )
    stored = source.index(
        "_helion_tc_place.store_staged_rows(tcgen05_place_stage, "
        "tcgen05_place_addresses, tcgen05_tiled_copy_t2r, tcgen05_place_coordinates, "
        "tcgen05_epi_tidx, 128, cutlass.Int32(_tcgen05_subtile), "
        f"tcgen05_grouped_cta_tile_idx_n * cutlass.Int32({width}), 512, "
        "cutlass.BFloat16, tcgen05_place_align, 8, tcgen05_place_atom)"
    )
    waits = [
        match.start()
        for match in re.finditer(r"tcgen05_place_barrier\.arrive_and_wait\(\)", source)
    ]
    assert len(waits) == 2 and waits[0] < staged < waits[1] < stored
    for absent in (
        "tcgen05_tma_store_atom",
        "tcgen05_c_pipeline",
        "tcgen05_sD",
        "routes.iterator",
        "owners.iterator",
        "first.iterator +",
        "second.iterator +",
    ):
        assert absent not in source, absent


@pytest.mark.parametrize(
    "form",
    [
        "no_owner",
        "stride",
        "alpha",
        "second_reader",
        "one_destination",
        "swapped_peers",
        "narrow_group",
    ],
)
def test_placement_needs_the_owner_checked_idiom(form: str) -> None:
    """Without the owner check two rows could name one slot; a tag of another
    stride does not identify a row, nor does one whose add scales the row (a
    keyword argument, ``alpha=2``); a second reader of the route needs the
    scalar value; one destination or peers out of order are other programs;
    a group index summed into 16 bits multiplies the tag's stride in 16
    bits, where the placed store computes the tag in 32.
    None is a placed worklist: the kernel keeps its generic lowering and a
    worklist config is refused."""
    require_cute_codegen()
    with _target():
        bound = _placed.bind((*_operands(), form, *_ALONE))
        assert not bound.config_spec.tcgen05.grouped_row_placement
        default = bound.config_spec.default_config()
        assert default.get("tcgen05_grouped_mode") is None
        assert "_helion_tc_place" not in bound.to_code(default)
        with pytest.raises((exc.InvalidConfig, exc.BackendUnsupported)):
            bound.to_code(_config())


@pytest.mark.parametrize(
    ("operands", "placed"),
    [
        # a route table wider than the 256 packed rows: the tag's stride is
        # its width
        ({"route_rows": 320}, True),
        # a table that does not hold every packed row, a single column
        # included
        ({"route_rows": 128}, False),
        ({"route_rows": 1}, False),
        ({"owner_rows": 3}, False),
        ({"dtype": torch.float32}, False),
        # packed rows of 130,560 bytes, one row less than the device's fetch
        # window of 2**17 bytes (256 rows, the other cases)
        ({"rows": 255}, False),
    ],
)
def test_placement_tables_are_typed(operands: dict[str, object], placed: bool) -> None:
    """One owner row per destination, destinations of one slot count, the
    16-bit element type of the packed rows, and a route table with a column
    for every packed row, the most rows a group has. A narrower table is not
    placed: the kernel keeps its generic lowering, which reads the table its
    own way, and a worklist config is refused. So is a packed operand of
    fewer bytes than the device's fetch window: a placed group may run past
    the operand, and the row map that gives the rows behind it as zeros has
    to hold the window (``tensormap_fetch_window``)."""
    require_cute_codegen()
    with _target():
        bound = _placed.bind((*_operands(**operands), "idiom", *_ALONE))  # type: ignore[arg-type]
        assert bound.config_spec.tcgen05.grouped_row_placement is placed
        if placed:
            source = bound.to_code(bound.config_spec.normalized_config(_config()))
            assert "tcgen05_place_row_shift, 320, 320, 1024)" in source
        else:
            default = bound.config_spec.default_config()
            assert default.get("tcgen05_grouped_mode") is None
            assert "_helion_tc_place" not in bound.to_code(default)
            with pytest.raises((exc.InvalidConfig, exc.BackendUnsupported)):
                bound.to_code(_config())


def test_a_bind_the_launch_would_refuse_is_not_placed() -> None:
    """The launch of a placed worklist refuses a table or a destination on
    another device than the packed rows, and a grid of more clusters than an
    Int32 counts, whatever the offsets. A bind on another device keeps its
    generic lowering, and so does one that has more clusters at the 128 by
    128 tile, the tile of the most clusters (a conservative bound: a larger
    tile of such a bind can still be within the count). Four groups of 2**22
    rows by 3 * 2**20 columns are 3 * 2**30 clusters there (32,768 by 24,576
    for each group), though every tensor is within the reach of 32-bit row
    indices and the destinations hold eight rows."""
    require_cute_codegen()
    a, weights, ends, routes, owners, first, second = _operands()
    with _target():
        # (one destination alone on another device is no kernel: the two are
        # one variable of the peer loop)
        # (a tensor without storage stands for one on another device)
        other_device = torch.device("meta")
        elsewhere = (
            torch.empty_like(first, device=other_device),
            torch.empty_like(second, device=other_device),
        )
        bound = _kernel().bind(
            (a, weights, ends, routes, owners, *elsewhere, "idiom", *_ALONE)
        )
        assert not bound.config_spec.tcgen05.grouped_row_placement
        # The kernel's key holds whether the tables and the destinations
        # are on the device of the packed rows, by a fact of its own (the
        # key holds no device index, and the tensors here differ in the
        # disjointness fact as well, having no storage): one kernel serves
        # a call of each kind with a bind of its own, in either order, and
        # a call like an earlier one with that call's bind.
        fact = bound.env.runtime_input_specializations[
            grouped_row_placement.PLACED_ROWS_ONE_DEVICE_KEY
        ]
        assert len(fact.sources) == 5
        assert fact.classifier((a, routes, owners, first, second)) is True
        assert fact.classifier((a, routes, owners, *elsewhere)) is False
        assert fact.classifier((a, routes, owners, first, elsewhere[1])) is False
        for order in (("same", "other"), ("other", "same")):
            kernel = _kernel()
            binds = {}
            for where in (*order, *order):
                destinations = (first, second) if where == "same" else elsewhere
                bound = kernel.bind(
                    (a, weights, ends, routes, owners, *destinations, "idiom", *_ALONE)
                )
                assert binds.setdefault(where, bound) is bound
                placed = bound.config_spec.tcgen05.grouped_row_placement
                assert placed is (where == "same")
            assert binds["same"] is not binds["other"]
        rows, columns = 1 << 22, 3 << 20
        wide = (
            torch.empty((rows, 64), dtype=torch.bfloat16),
            torch.empty((4, columns, 64), dtype=torch.bfloat16),
            ends,
            torch.empty((4, rows), dtype=torch.int32),
            torch.empty((2, 8), dtype=torch.int32),
            torch.empty((8, columns), dtype=torch.bfloat16),
            torch.empty((8, columns), dtype=torch.bfloat16),
        )
        bound = _kernel().bind((*wide, "idiom", *_ALONE))
        assert not bound.config_spec.tcgen05.grouped_row_placement
        # Half the columns: 3 * 2**29 clusters, and the same bind is placed.
        half = list(wide)
        half[1] = torch.empty((4, columns // 2, 64), dtype=torch.bfloat16)
        half[5] = torch.empty((8, columns // 2), dtype=torch.bfloat16)
        half[6] = torch.empty((8, columns // 2), dtype=torch.bfloat16)
        bound = _kernel().bind((*half, "idiom", *_ALONE))
        assert bound.config_spec.tcgen05.grouped_row_placement


# The statement's own load of the element and the print of that value, in
# the generic lowering.
_PRINTED_ELEMENT = re.compile(
    r"(load_\d+) = \(kept\.iterator \+ cutlass\.Int32\(indices_\d+\) \* "
    r"cutlass\.Int32\(kept\.layout\.stride\[0\]\)\)\.load\(\)\n"
    r"\s*cute\.printf\('column \{\}', \1\)"
)


@pytest.mark.parametrize(
    "beside", ["copy", "index", "print", "prefetch", "atomic", "assembly"]
)
def test_a_statement_beside_the_contraction_is_not_placed(beside: str) -> None:
    """A statement beside the contraction with an effect of its own is
    outside the placement's proof, and the collective path runs the rest of
    the root's body once a thread: it refuses a statement that reads
    per-element tile coordinates when it generates the code, or runs it on a
    value that is not the element's (the print of a column's element would
    print a zero). A placed worklist is planned only where the two placed
    stores are the kernel's every statement that dead-code elimination
    keeps for its effect: here a copy of the column tile, a store of its
    index, a print of its elements, a prefetch, an atomic and inline
    assembly that is not declared pure are each one more. With such a
    statement the kernel is not placed: it has the generic lowering with
    the collective heuristic's seeds and default, renders, and refuses a
    worklist config. The printed value is the element the statement
    loads."""
    require_cute_codegen()
    dtype = torch.int32 if beside == "assembly" else torch.float32
    kept, other = torch.empty(512, dtype=dtype), torch.empty(512, dtype=dtype)
    with _target():
        bound = _placed.bind((*_operands(), "idiom", kept, other, beside))
        _assert_generic_bind(bound)
        code = bound.to_code(bound.config_spec.default_config())
        assert "tcgen05" not in code
        if beside == "print":
            assert len(_PRINTED_ELEMENT.findall(code)) == 1


# One axis, the source's form: each has its own scalar statements of a
# group's start and size.
@pytest.mark.parametrize("form", ["idiom", "split_sizes", "clamped_start"])
def test_no_kernel_is_placed_under_64_bit_row_indices(form: str) -> None:
    """A kernel has 64-bit row indices by its ``index_dtype``, or chosen for
    it with an operand of more than ``2**31 - 1`` elements, and no bind is
    held under them (``cute_mma._held_bind_proven``). So the kernel is not
    placed, over 32-bit offsets or sizes as over a layout as wide as the
    indices: it has the generic lowering with the collective heuristic's
    seeds and default, and renders, and each config of the placed form is
    refused by name."""
    require_cute_codegen()
    kernel = helion.kernel(
        _placed.fn, backend="cute", static_shapes=True, index_dtype=torch.int64
    )
    a, weights, _, *rest = _operands()
    entries = [0, 1, 76, 116] if form == "split_sizes" else _ENDS
    with _target():
        for dtype in (torch.int32, torch.int64):
            layout = torch.tensor(entries, dtype=dtype)
            bound = kernel.bind((a, weights, layout, *rest, form, *_ALONE))
            assert bound.env.index_dtype is torch.int64
            _assert_generic_bind(bound)
            code = bound.to_code(bound.config_spec.default_config())
            assert "tcgen05" not in code


def test_unsigned_row_indices_over_32_bit_offsets_are_not_placed() -> None:
    """Under unsigned row indices (``index_dtype=torch.uint32``) a worklist's
    schedule reads a layout of neither width
    (``worklist_schedule_reads_layout``: the lowering casts a group's start
    and size to the unsigned type, and the worklist's render replaces no
    statement behind such a cast), so the kernel is not placed: it has the
    generic lowering with the collective heuristic's seeds and default, and
    renders. This is the 32-bit layout; the 64-bit one is a row of
    ``_FACTS``."""
    require_cute_codegen()
    kernel = helion.kernel(
        _placed.fn, backend="cute", static_shapes=True, index_dtype=torch.uint32
    )
    a, weights, _, *rest = _operands()
    with _target():
        ends = torch.tensor(_ENDS, dtype=torch.int32)
        bound = kernel.bind((a, weights, ends, *rest, "idiom", *_ALONE))
        _assert_generic_bind(bound)
        code = bound.to_code(bound.config_spec.default_config())
    assert "nvgpu.tcgen05" not in code


@helion.kernel(backend="cute", static_shapes=True, index_dtype=torch.int32)
def _placed_twice(a, weights, ends, routes, owners, first, second):
    """``_placed``'s idiom with its tile body, the K loop in it, run twice
    by a loop of the tile loop."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, m, n in hl.tile(
        [weights.size(0), a.size(0), weights.size(1)], block_size=[1, bm, bn]
    ):
        for _rep in hl.grid(2):
            g = group.index.sum()
            start = ends[g]
            size = ends[g + 1] - start
            rows = start + m.index
            live = m.index < size
            accum = hl.zeros([m, n], dtype=torch.float32)
            for k in hl.tile(a.size(1), block_size=bk):
                x = hl.load(a, [rows, k], extra_mask=live[:, None])
                accum = torch.addmm(accum, x, weights[g, n, k].T)
            value = accum.to(first.dtype)
            code = hl.load(routes, [g, m.index], extra_mask=live)
            slots = first.size(0)
            offset = code % slots
            tag = g * routes.size(1) + m.index
            for peer in hl.static_range(2):
                dest = first if peer == 0 else second
                belongs = (code // slots == peer) & (owners[peer, offset] == tag)
                hl.store(dest, [offset, n], value, extra_mask=(live & belongs)[:, None])
    return first, second


@helion.kernel(backend="cute", static_shapes=True, index_dtype=torch.int32)
def _placed_into_its_own(
    a, more, weights, ends, routes, owners, first, form: hl.constexpr
):
    """``_placed``'s idiom with a second destination that the kernel's
    host code allocates; ``form`` ``"sum"`` also stores the sum of two
    contractions, the second over the packed rows of ``more``."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    second = torch.empty(
        (first.size(0), first.size(1)), dtype=first.dtype, device=first.device
    )
    for group, m, n in hl.tile(
        [weights.size(0), a.size(0), weights.size(1)], block_size=[1, bm, bn]
    ):
        g = group.index.sum()
        start = ends[g]
        size = ends[g + 1] - start
        rows = start + m.index
        live = m.index < size
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [rows, k], extra_mask=live[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        if form == "sum":
            other = hl.zeros([m, n], dtype=torch.float32)
            for k in hl.tile(more.size(1), block_size=bk):
                y = hl.load(more, [rows, k], extra_mask=live[:, None])
                other = torch.addmm(other, y, weights[g, n, k].T)
            accum = accum + other
        value = accum.to(first.dtype)
        code = hl.load(routes, [g, m.index], extra_mask=live)
        slots = first.size(0)
        offset = code % slots
        tag = g * routes.size(1) + m.index
        for peer in hl.static_range(2):
            dest = first if peer == 0 else second
            belongs = (code // slots == peer) & (owners[peer, offset] == tag)
            hl.store(dest, [offset, n], value, extra_mask=(live & belongs)[:, None])
    return first, second


@pytest.mark.parametrize("form", ["one", "sum"])
def test_a_bind_whose_devices_the_key_would_not_hold_is_not_placed(form: str) -> None:
    """The one-device fact of a placed bind's key reads the packed rows,
    the tables and the destinations of a call, and is one fact of a bind.
    A destination that the kernel's host code allocates is no argument of
    a call: its device is not in the key, and the kernel is not placed.
    The sum of two contractions has two packed operands, and each
    contraction reaches the store proof: both are declined ahead of the
    fact (the worklist heuristic seeds one contraction), which two
    contractions would give two sets of tensors. The kernel has its
    generic lowering and no such fact."""
    require_cute_codegen()
    a, weights, ends, routes, owners, first, _second = _operands()
    with _target():
        bound = _placed_into_its_own.bind(
            (a, torch.empty_like(a), weights, ends, routes, owners, first, form)
        )
        spec = bound.config_spec
        assert not spec.tcgen05.grouped_row_placement
        assert (
            grouped_row_placement.PLACED_ROWS_ONE_DEVICE_KEY
            not in bound.env.runtime_input_specializations
        )
        code = bound.to_code(spec.default_config())
    assert "_helion_tc_place" not in code


def test_device_guard_export_keeps_the_declined_bind_cached() -> None:
    """Only the aligned bind registers the device guard. Both binds can be cached."""
    require_cute_codegen()
    with _target():
        aligned, _ = _fact_bind("none")
        unaligned, _ = _fact_bind("A off a boundary")
        kernel = _kernel()
        assert kernel.bind(aligned).config_spec.tcgen05.grouped_row_placement
        declined = kernel.bind(unaligned)
        assert not declined.config_spec.tcgen05.grouped_row_placement
        assert kernel.bind(unaligned) is declined


def test_an_export_without_helion_writes_the_one_device_fact_as_a_check() -> None:
    """A module exported without Helion keeps no key, and the export
    refuses a bind with a runtime fact it cannot write into the module. It
    writes the one-device fact, of the bind's own five tensors, as a check
    of each call (``_standalone_validate_one_device``), so a bind that has
    the fact exports as a kernel of this form did without it, whatever
    config of it is exported and whatever a later proof decides of the
    bind (here with BF16 and with FP16 destinations over BF16 operands).
    The check takes the tensors of a call like the bind's and refuses a
    destination on another device."""
    require_cute_codegen()
    a, weights, ends, routes, owners, first, second = _operands()
    check = "_standalone_validate_one_device((a, routes, owners, first, second), True)"
    with _target():
        for dtype in (torch.bfloat16, torch.float16):
            operands = _operands(dtype=dtype)
            bound = _kernel().bind((*operands, "idiom", *_ALONE))
            assert (
                grouped_row_placement.PLACED_ROWS_ONE_DEVICE_KEY
                in bound.env.runtime_input_specializations
            )
            with bound.env:
                _residues, guards = standalone._input_specializations(bound)
            assert check in [ast.unparse(guard) for guard in guards]
    _standalone_validate_one_device((a, routes, owners, first, second), True)
    elsewhere = torch.empty_like(second, device=torch.device("meta"))
    with pytest.raises(ValueError, match="devices do not match the exported"):
        _standalone_validate_one_device((a, routes, owners, first, elsewhere), True)
    _standalone_validate_one_device((a, routes, owners, first, elsewhere), False)


def test_a_product_in_a_loop_of_the_tile_loop_is_not_placed() -> None:
    """With the K loop in a loop of the tile loop the full worklist proof
    plans no worklist (``k_loop_in_a_loop``), so the heuristic seeds none.
    The placed proof, which runs before the search surface and makes a
    kernel a tcgen05 candidate, asks the same question: the kernel is not
    placed and has the generic lowering with the collective heuristic's
    seeds and default, renders, and refuses each config of the placed
    form by name."""
    require_cute_codegen()
    with _target():
        bound = _placed_twice.bind(_operands())
        _assert_generic_bind(bound)
        code = bound.to_code(bound.config_spec.default_config())
    assert "tcgen05" not in code


# What a bind that is not placed answers to the two configs that carry the
# admissions of the placed form, the M,N worklist with the placed store and
# its immutable inputs behind the launch guard: the kernel is no tcgen05
# candidate, and normalization names the first key it does not take.
_PLACED_CONFIGS = (
    (_config(), "tcgen05_cluster_m is only supported for tcgen05-enabled"),
    (
        _config(tcgen05_grouped_full_allocation_a=True),
        "tcgen05_grouped_full_allocation_a=True requires an independent device",
    ),
)


def _assert_generic_bind(bound: BoundKernel[object]) -> None:
    """``bound`` is the kernel without the placement: no tcgen05 search, the
    collective heuristic's seeds and default, and each config of the placed
    form refused by name."""
    spec = bound.config_spec
    assert not spec.tcgen05.search_enabled
    assert not spec.tcgen05.grouped_row_placement
    # (these binds carry no one-device fact: it is registered last, for a
    # bind that would be placed or that is declined for its devices alone)
    assert (
        grouped_row_placement.PLACED_ROWS_ONE_DEVICE_KEY
        not in bound.env.runtime_input_specializations
    )
    assert spec.autotuner_heuristics == ["cute_collective_matmul"]
    assert spec.default_config().config["block_sizes"] == [16, 16, 16]
    assert spec.compiler_seed_configs
    assert not any(
        "tcgen05_grouped_mode" in seed.config for seed in spec.compiler_seed_configs
    )
    for config, refusal in _PLACED_CONFIGS:
        with pytest.raises(exc.InvalidConfig, match=refusal):
            bound.to_code(config)


# fact -> whether the module's bind with that one fact changed is placed
# (``_fact_bind`` makes the bind).
_FACTS: dict[str, bool] = {
    "none": True,
    # A statement beside the contraction is outside the proof, and the
    # collective path runs it once a thread.
    "a copy beside": False,
    "a print beside": False,
    # The schedule does not read the layout in the type of the row indices
    # (and under 64-bit ones no bind is held).
    "64-bit row indices over 32-bit offsets": False,
    "unsigned row indices": False,
    # Inductor binds such a kernel from placeholders, and its graphs with a
    # symbolic operand stride refuse the worklist.
    "no static shapes": False,
    # A group's row map cannot hold the device's fetch window.
    "an operand below the fetch window": False,
    # The worklist heuristic seeds no M,N worklist: extents that are not
    # whole tiles, an operand no TensorMap addresses, operands that are not
    # compact, a tensor that is not proven within the reach of the row
    # indices.
    "896 rows": False,
    "480 columns": False,
    "A off a boundary": False,
    "rows of A padded": False,
    "every second element of a row of A": False,
    "every second group of the weights": False,
    "weight rows padded": False,
    "group ends from an outer trace": False,
    # ... which is the tensor of another trace, not how far apart its
    # entries lie: the same entries are placed in a tensor of the caller's.
    "every second entry of the group ends": True,
    # Placed, on the descriptors the worklist rewrites for every group
    # (``_MUTABLE``): the transposed view of stored weights is the M,N
    # worklist's MN-major B, and an immutable A is that of K-major weights.
    "weights stored along N": True,
    # A lane stores a run of consecutive elements at a destination row, and
    # a launch takes contiguous destinations alone.
    "destination rows padded": False,
    "every second element of a destination row": False,
    # Admitted: no TensorMap addresses a destination. The lanes store its
    # rows in pieces as wide as the alignment its tensor is passed with.
    "a destination off a boundary": True,
}
# The placed binds whose worklist keeps its mutable descriptors: no seed
# carries an immutable input, and the config that names one is refused.
_MUTABLE = frozenset({"weights stored along N"})


def _fact_bind(fact: str) -> tuple[tuple[object, ...], dict[str, object]]:
    """The arguments of the module's bind with ``fact`` changed, and the
    kernel settings that differ from ``_kernel``'s."""
    if fact == "896 rows":
        # not whole 256-row tiles
        return (*_operands(rows=896, route_rows=896), "idiom", *_ALONE), {}
    if fact == "480 columns":
        # not whole 128-column tiles
        return (*_operands(n=480), "idiom", *_ALONE), {}
    a, weights, ends, routes, owners, first, second = _operands()
    beside: tuple[object, ...] = ()
    settings: dict[str, object] = {}
    if fact in ("a copy beside", "a print beside"):
        beside = (torch.empty(512), torch.empty(512), fact.split()[1])
    elif fact == "64-bit row indices over 32-bit offsets":
        ends, settings = ends.to(torch.int32), {"index_dtype": torch.int64}
    elif fact == "unsigned row indices":
        # over the module's 64-bit offsets
        settings = {"index_dtype": torch.uint32}
    elif fact == "no static shapes":
        settings = {"static_shapes": False}
    elif fact == "an operand below the fetch window":
        # 256 rows of 192 elements: 98,304 bytes of the window's 131,072
        a = torch.empty((256, 192), dtype=a.dtype)
        weights = torch.empty((4, 512, 192), dtype=weights.dtype)
    elif fact == "A off a boundary":
        # A starts 6 bytes into its storage: no TensorMap addresses it
        a = torch.empty(a.numel() + 3, dtype=a.dtype)[3:].view(a.shape)
    elif fact == "rows of A padded":
        # the rows of A lie 8 elements apart
        a = torch.empty((256, 264), dtype=a.dtype)[:, :256]
    elif fact == "every second element of a row of A":
        a = torch.empty((256, 512), dtype=a.dtype)[:, ::2]
    elif fact == "weights stored along N":
        # weights stored [G, K, N]: the M,N worklist's MN-major B, seeded as
        # stored weights are
        weights = _transposed(weights)
    elif fact == "every second group of the weights":
        weights = torch.empty((8, 512, 256), dtype=weights.dtype)[::2]
    elif fact == "weight rows padded":
        # the rows of a group's matrix lie 8 elements apart (16 bytes: a
        # TensorMap addresses them)
        weights = torch.empty((4, 512, 264), dtype=weights.dtype)[:, :, :256]
    elif fact in (
        "group ends from an outer trace",
        "every second entry of the group ends",
    ):
        spaced = torch.zeros(2 * ends.numel() - 1, dtype=ends.dtype)[::2]
        spaced.copy_(ends)
        ends = spaced
        if fact.startswith("group ends"):
            # an input from an outer trace is no plain tensor: the key of a
            # bind records whether its tensor arguments are exactly
            # ``torch.Tensor`` or ``nn.Parameter`` instances, which is false
            # here, and the proof of the row indices' reach declines on
            # that before it reads the stride (that trace's symbol besides).
            ends = FakeTensorMode(shape_env=ShapeEnv()).from_tensor(
                spaced,
                symbolic_context=StatelessSymbolicContext(
                    dynamic_sizes=[DimDynamic.STATIC],
                    dynamic_strides=[DimDynamic.DYNAMIC],
                    constraint_sizes=[None],
                    constraint_strides=[None],
                ),
            )
            assert isinstance(ends.stride(0), torch.SymInt)
    elif fact == "destination rows padded":
        first = torch.empty((320, 520), dtype=first.dtype)[:, :512]
    elif fact == "every second element of a destination row":
        first = torch.empty((320, 1024), dtype=first.dtype)[:, ::2]
    elif fact == "a destination off a boundary":
        # two bytes past a 16-byte boundary
        raw = torch.empty(first.numel() + 16, dtype=first.dtype)
        skip = (-raw.data_ptr() % 16) // 2 + 1
        first = raw[skip : skip + first.numel()].view(first.shape)
        assert first.data_ptr() % 16 == 2
    else:
        assert fact == "none"
    arguments = (
        a,
        weights,
        ends,
        routes,
        owners,
        first,
        second,
        "idiom",
        *(beside or _ALONE),
    )
    return arguments, settings


# 40 cases: the 20 rows of ``_FACTS``, one bind each, on both device models.
# A row is one fact that the store proof, the worklist heuristic or the
# planner asks of a bind (or the bind with every one of them), and is needed
# for the line that asks it; a model is needed because the shared-memory
# budgets, the SM count and the families a bind is offered are the model's.
# The two admissions of the form are the cells of a row, checked in a case.
@pytest.mark.parametrize("model", [GB300, B200], ids=["GB300", "B200"])
@pytest.mark.parametrize("fact", _FACTS)
def test_a_placed_worklist_is_offered_where_its_facts_hold(
    fact: str, model: TargetFacts
) -> None:
    """A placed kernel is a tcgen05 candidate: the search surface narrows its
    block sizes to tcgen05 tiles and the collective heuristic leaves it to
    the worklist heuristic, which seeds an M,N worklist on whole tiles of
    256 rows, 128 columns and 64 of K over compact operands that a
    TensorMap addresses, the weights stored K-major or the transposed view
    of such. A bind without a fact that the placed worklist
    rests on would have neither a worklist nor the seeds it had, so the
    store proof declines it: the kernel is not placed and has its generic
    lowering, with the collective heuristic's seeds and default, which
    compiles, and each config of the placed form is refused by name. The
    search is enabled exactly where the worklist is the default, and there
    the default and every seed carry the immutable inputs, and both configs
    of the form render the placed store. Over weights stored along N the
    worklist keeps the descriptors it rewrites for every group: no seed
    carries an immutable input, and the config that names one is refused by
    the proof of the immutable A.

    (That is with the compiler's heuristics. Under
    ``disable_autotuner_heuristics`` no heuristic seeds anything, and a
    placed kernel has the plain default of the search surface like every
    tcgen05 candidate; an explicit placed config stays usable there.)"""
    require_cute_codegen()
    arguments, settings = _fact_bind(fact)
    with _target(model):
        bound = _kernel(**settings).bind(arguments)
        spec = bound.config_spec
        default = spec.default_config()
        placed = default.get("tcgen05_grouped_mode") == "worklist_nm"
        assert placed == _FACTS[fact]
        assert spec.tcgen05.search_enabled == placed
        assert spec.tcgen05.grouped_row_placement == placed
        code = bound.to_code(default)
        if not placed:
            _assert_generic_bind(bound)
            assert "tcgen05" not in code
            return
        seeds = spec.compiler_seed_configs
        immutable = fact not in _MUTABLE
        assert seeds and all(
            config["tcgen05_grouped_worklist_orientation"] == "mn"
            and (config.get("tcgen05_grouped_full_allocation_a") is True) == immutable
            for config in (default, *seeds)
        )
        stored = "_helion_tc_place.store_staged_rows("
        assert stored in code
        (plain, _), (immutable_a, _) = _PLACED_CONFIGS
        assert stored in bound.to_code(spec.normalized_config(plain))
        if immutable:
            assert stored in bound.to_code(spec.normalized_config(immutable_a))
            return
        with pytest.raises(
            exc.BackendUnsupported, match="full-allocation physical A requires"
        ):
            bound.to_code(spec.normalized_config(immutable_a))


# The rows of ``_FACTS`` that are facts of the worklist heuristic and the
# planner, which the store proof restates ahead of the search surface
# (``cute_mma._placed_rows_bind_is_seeded``).
_UNSEEDED = (
    "896 rows",
    "480 columns",
    "A off a boundary",
    "rows of A padded",
    "every second element of a row of A",
    "every second group of the weights",
    "weight rows padded",
    "group ends from an outer trace",
)


# 16 cases: the eight rows of ``_UNSEEDED``, one bind each, on both device
# models. A row is one condition of the proof's copy (each is a line of
# the heuristic's or the planner's), and a model is needed because what
# the heuristic seeds is read from the model's shared memory and SM count.
@pytest.mark.parametrize("model", [GB300, B200], ids=["GB300", "B200"])
@pytest.mark.parametrize("fact", _UNSEEDED)
def test_the_seeding_proof_declines_what_gets_no_worklist_seed(
    fact: str, model: TargetFacts
) -> None:
    """The store proof declines a bind that the worklist heuristic would
    leave without an M,N worklist seed, in a copy of the heuristic's and the
    planner's conditions that runs before the search surface exists. The
    table test holds one direction (a placed bind has its seeds); this holds
    the other: with the proof's answer forced, the bind it declines is a
    tcgen05 candidate with no M,N worklist among its seeds and none as its
    default. A heuristic that comes to seed such a bind fails here, and the
    proof's copy then declines a bind it could place: the two change
    together."""
    require_cute_codegen()
    assert not _FACTS[fact]
    arguments, settings = _fact_bind(fact)
    answers: list[bool] = []
    proof = cute_mma._placed_rows_bind_is_seeded

    def asked(*args: object, **kwargs: object) -> bool:
        answers.append(proof(*args, **kwargs))  # type: ignore[arg-type]
        return answers[-1]

    with _target(model):
        with patch.object(cute_mma, "_placed_rows_bind_is_seeded", asked):
            _kernel(**settings).bind(arguments)
        # the proof is what declines this bind
        assert answers and not any(answers)
        # (forced with the question asked behind it, which a tensor of an
        # outer trace does not answer: whether the destinations lie apart
        # from the tensors the kernel loads)
        with (
            patch.object(
                cute_mma, "_placed_rows_bind_is_seeded", return_value=True
            ) as forced,
            patch.object(cute_mma, "_placed_destinations_lie_apart", return_value=True),
        ):
            spec = _kernel(**settings).bind(arguments).config_spec
        assert forced.called
        assert spec.tcgen05.search_enabled
        assert spec.default_config().get("tcgen05_grouped_mode") is None
        assert not any(
            seed.get("tcgen05_grouped_worklist_orientation") == "mn"
            for seed in spec.compiler_seed_configs
        )


def test_groups_past_the_shared_memory_are_not_placed() -> None:
    """A device worklist keeps its groups' layout in shared memory, and the
    heuristic seeds the M,N tiles that fit beside it: none where the
    smallest one does not, past 9,133 groups on a GB300. Such a bind is not
    placed. Here 64 KiB of shared memory stand for the groups: 1,024 of
    them leave no room for a tile, four do.

    In between a bind is placed with the tiles that fit. Four groups have
    the 192-column tile on 128 rows, which leads the seeds and is the
    default (``_tcgen05_grouped_placed_row_seeds``). 700 groups leave room
    for the smallest tile alone, 128 columns on 128 rows at two stages: it
    is the one seed and the default, and the default renders the placed
    store.

    The leading seed is the default where the heuristic promotes one, which
    it does where the N,M families that it ranks have a ring beside the
    group tables (``should_promote``). On a GB300, 9,000 groups leave them
    none and the smallest M,N tile its room: the bind is placed with that
    tile for its one seed, and its default is the plain default of the
    search surface, which compiles the generic lowering."""
    require_cute_codegen()
    a, _weights, _ends, _routes, *rest = _operands(n=128)
    keys = (
        "tcgen05_grouped_worklist_mma_n",
        "tcgen05_grouped_worklist_source_m_tile",
        "tcgen05_ab_stages",
    )
    placed_store = "_helion_tc_place.store_staged_rows("

    def bind(groups: int) -> BoundKernel[object]:
        return _placed.bind(
            (
                a,
                torch.empty((groups, 128, 256), dtype=torch.bfloat16),
                torch.zeros(groups + 1, dtype=torch.int64),
                torch.empty((groups, 256), dtype=torch.int32),
                *rest,
                "idiom",
                *_ALONE,
            )
        )

    with _target(smem_capacity_bytes=1 << 16):
        _assert_generic_bind(bind(1024))
        for groups, seeded in (
            (4, [(192, 128, 2), (128, 128, 2), (224, 128, 2), (128, 128, 3)]),
            (700, [(128, 128, 2)]),
        ):
            bound = bind(groups)
            spec = bound.config_spec
            assert spec.tcgen05.grouped_row_placement
            tiles = [
                tuple(seed[key] for key in keys) for seed in spec.compiler_seed_configs
            ]
            assert tiles == seeded, groups
            default = spec.default_config()
            assert default["tcgen05_grouped_mode"] == "worklist_nm"
            assert tuple(default[key] for key in keys) == seeded[0]
            assert placed_store in bound.to_code(default)
    with _target():
        bound = bind(9000)
        spec = bound.config_spec
        assert spec.tcgen05.grouped_row_placement
        assert [
            tuple(seed[key] for key in keys) for seed in spec.compiler_seed_configs
        ] == [(128, 128, 2)]
        # No seed is promoted: the default is the plain one of the surface.
        assert spec.compiler_default_config is None
        default = spec.default_config()
        assert default.get("tcgen05_grouped_mode") is None
        assert default.block_sizes == [128, 16, 16]
        code = bound.to_code(default)
        assert "tcgen05" not in code and placed_store not in code


def test_a_placed_bind_renders_after_its_tensors_died() -> None:
    """A render has no call arguments: it reads the bind's tensors through
    weak references, those still alive. The placed proof runs again in the
    render, on the alignment facts the bind recorded, so the default is the
    placed worklist whichever tensors have died since the bind: here the
    packed operand and the weights, the two that a TensorMap addresses."""
    require_cute_codegen()
    codes = []
    for dead in ((), (0, 1)):
        operands = _operands()
        arguments = [
            value.clone() if index in dead else value
            for index, value in enumerate(operands)
        ]
        with _target():
            bound = _kernel().bind((*arguments, "idiom", *_ALONE))
            del arguments
            gc.collect()
            codes.append(_statements(bound.to_code(bound.config_spec.default_config())))
    assert any("_helion_tc_place.store_staged_rows(" in line for line in codes[0])
    assert codes[0] == codes[1]


# A placed kernel over split sizes, as a module of its own (a kernel's source
# is read from its file). ``PREFIX`` stands for the sizes ahead of a group,
# added as a balanced tree: the frontend and the generic lowering take that
# at any number of groups, while a chain of as many additions is one nested
# expression to them.
_MANY_GROUPS = """\
import torch

import helion
import helion.language as hl


@helion.kernel(backend="cute", static_shapes=True, index_dtype=torch.int32)
def many(a, weights, sizes, routes, owners, first, second):
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, m, n in hl.tile(
        [weights.size(0), a.size(0), weights.size(1)], block_size=[1, bm, bn]
    ):
        g = group.index.sum()
        start = PREFIX
        size = sizes[g]
        rows = start + m.index
        live = m.index < size
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [rows, k], extra_mask=live[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        value = accum.to(first.dtype)
        code = hl.load(routes, [g, m.index], extra_mask=live)
        slots = first.size(0)
        offset = code % slots
        tag = g * routes.size(1) + m.index
        for peer in hl.static_range(2):
            dest = first if peer == 0 else second
            belongs = (code // slots == peer) & (owners[peer, offset] == tag)
            hl.store(dest, [offset, n], value, extra_mask=(live & belongs)[:, None])
    return first, second
"""


def _sizes_ahead(low: int, high: int) -> str:
    """The split sizes of groups ``low`` to ``high - 1`` that lie ahead of
    group ``g``, added as a balanced tree."""
    if high - low == 1:
        return f"torch.where(g > {low}, sizes[{low}], 0)"
    middle = (low + high) // 2
    return f"({_sizes_ahead(low, middle)} + {_sizes_ahead(middle, high)})"


@pytest.mark.parametrize("groups", [256, pytest.param(1025, marks=pytest.mark.slow)])
def test_a_placed_worklist_of_many_groups_reads_one_size_a_tile(
    groups: int, tmp_path: Path
) -> None:
    """The epilogue of a placed worklist over split sizes takes the rows
    ahead of a group from one entry of the layout, the group's own size,
    whatever the number of groups. The sizes ahead of the group added again,
    one term a group, are an expression as deep as the kernel has groups:
    from about 250 groups the code generator cannot take it at the
    interpreter's default recursion limit, and the kernel's generic lowering
    compiles there. (The bind and the render of 1,025 groups take a minute:
    the slow tier.)"""
    require_cute_codegen()
    path = tmp_path / f"many_groups_{groups}.py"
    path.write_text(_MANY_GROUPS.replace("PREFIX", _sizes_ahead(0, groups - 1)))
    module_spec = importlib.util.spec_from_file_location(path.stem, path)
    assert module_spec is not None and module_spec.loader is not None
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    a, _weights, _ends, _routes, *rest = _operands(n=128)
    # (named, so the tensors live until the render: a bind keeps the facts of
    # its arguments, not the arguments)
    operands = (
        a,
        torch.empty((groups, 128, 256), dtype=torch.bfloat16),
        torch.zeros(groups, dtype=torch.int64),
        torch.empty((groups, 256), dtype=torch.int32),
        *rest,
    )
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(1000)  # the interpreter's default
    try:
        with _target():
            bound = module.many.bind(operands)
            spec = bound.config_spec
            default = spec.default_config()
            assert spec.tcgen05.grouped_row_placement
            assert default["tcgen05_grouped_mode"] == "worklist_nm"
            code = bound.to_code(default)
    finally:
        sys.setrecursionlimit(limit)
    assert "_helion_tc_place.store_staged_rows(" in code
    (rows_ahead,) = re.findall(
        r"^ *tcgen05_place_row_shift = (.+)$", code, re.MULTILINE
    )
    assert rows_ahead.count(".load()") == 1


def test_a_kernel_without_static_shapes_is_not_placed() -> None:
    """Inductor binds a kernel without static shapes from placeholders, in
    which every literal size is static and a stride its graph keeps symbolic
    is 1 (``lower_helion_kernel``). Such a binding of the placed kernel
    would choose the placed worklist as its default, and the render for a
    graph that keeps the inner stride of ``a`` or of the weights symbolic
    refuses that config. A placed worklist is planned for a kernel with
    static shapes only: without them the kernel has the generic lowering
    as its default and no worklist seed, and renders in every graph.

    It keeps the seeds it had: the 184 of the collective heuristic, the
    count of this bind without the placed form. (A heuristic that raises on
    a bind without static shapes leaves it without a seed, and no other
    assertion here would say so.)"""
    require_cute_codegen()
    kernel = helion.kernel(
        _placed.fn, backend="cute", static_shapes=False, autotune_effort="none"
    )
    tensors = _operands()
    for tensor in tensors:
        setattr(tensor, HELION_STATIC_DIMS_ATTR, frozenset(range(tensor.ndim)))
    named = dict(zip(kernel.signature.parameters, tensors, strict=False))
    with _target():
        bound = kernel._bind_isolated((*tensors, "idiom", *_ALONE))
        spec = bound.config_spec
        default = spec.default_config()
        assert "tcgen05_grouped_mode" not in default.config
        assert not any(
            "tcgen05_grouped_mode" in seed.config for seed in spec.compiler_seed_configs
        )
        assert spec.autotuner_heuristics == ["cute_collective_matmul"]
        assert len(spec.compiler_seed_configs) == 184
        for symbolic in ((), ("a",), ("weights",)):
            code = ast.unparse(
                render_inductor_ast(
                    bound,
                    default,
                    symbolic_input_layouts=bool(symbolic),
                    symbolic_strides=tensor_input_sources(
                        named, [named[name] for name in symbolic]
                    ),
                )
            )
            assert "tcgen05" not in code, symbolic


def test_route_table_has_a_row_for_every_group() -> None:
    """The source reads ``routes[g]`` for each of the four groups. A table
    with more rows is the same program, since the rows past the groups are
    never read: its rows are placed, and its default, the guarded immutable
    inputs, launches with it, as does a launch with a table of four rows or
    of six. A table with fewer rows is refused at the launch, and is no
    placed worklist at the bind."""
    require_cute_codegen()
    a, weights, ends, routes, owners, first, second = _operands()

    def table(rows: int) -> torch.Tensor:
        return torch.empty((rows, routes.size(1)), dtype=torch.int32)

    def launch(routes: torch.Tensor) -> None:
        marshal_grouped_raw_launch(
            plans, (ends, a, weights, first, routes, owners, second)
        )

    with _target():
        tall = table(5)
        bound = _placed.bind(
            (a, weights, ends, tall, owners, first, second, "idiom", *_ALONE)
        )
        assert bound.config_spec.tcgen05.grouped_row_placement
        default = bound.config_spec.default_config()
        assert default["tcgen05_grouped_full_allocation_a"] is True
        plans = wrapper_plans(bound.to_code(default))
        (group,) = (
            plan
            for plan in plans
            if plan["kind"] == "tcgen05_grouped_static_persistent"
        )
        assert [
            group[key]
            for key in (
                "layout_idx",
                "lhs_idx",
                "rhs_idx",
                "d_idx",
                "route_index_idx",
                "inverse_owner_idx",
                "other_out_idx",
            )
        ] == list(range(7))
        for rows in (5, 4, 6):
            launch(tall if rows == 5 else table(rows))
        with pytest.raises(exc.BackendUnsupported, match="placed grouped rows"):
            launch(table(3))
        short = _placed.bind(
            (a, weights, ends, table(3), owners, first, second, "idiom", *_ALONE)
        )
        assert not short.config_spec.tcgen05.grouped_row_placement
        assert short.config_spec.default_config().get("tcgen05_grouped_mode") is None


class _Layout:
    """A layout tensor as the rendered kernel reads it:
    ``(layout.iterator + index * layout.layout.stride[0]).load()``, an
    integer of the layout's type."""

    def __init__(self, values: list[int], dtype: torch.dtype) -> None:
        integer = np.int64 if dtype is torch.int64 else np.int32
        self.values = [integer(value) for value in values]
        self.iterator = self
        self.layout = SimpleNamespace(stride=(1,))

    def __add__(self, index: int) -> SimpleNamespace:
        return SimpleNamespace(load=lambda: self.values[index])


def _raced_entries(count: int, dtype: torch.dtype) -> list[int]:
    """Values a group's layout entry may hold when the epilogue reads it
    again after a store into the layout: sizes and starts below and above
    the ``count`` rows the prologue kept, at the ends of 32 bits and, for an
    int64 layout, beyond them."""
    values = [0, 1, count // 2, count - 1, count + 1, 255, 257, -1, -5]
    values += [2**31 - 1, -(2**31)]
    if dtype is torch.int64:
        values += [2**31, 2**32 + 5, -(2**32) - 2, 2**62, -(2**62)]
    return values


# The statements that give a group its rows, in the order of the rendered
# kernel: the prologue's, and the row map's of each tile.
_GROUP_ROWS = re.compile(
    r"^ *(tcgen05_grouped_(?:raw_start|raw_end|raw_extent|raw_split_value|"
    r"running_start|source_start|source_extent|visible_start|visible_extent)) = "
    r"(.+)$",
    re.MULTILINE,
)

_ROW_MAP = re.compile(
    r"^ *(tcgen05_grouped_tensormap_(?:map_rows|row_shift)) = (.+)$", re.MULTILINE
)


def _source_rows(
    form: str, layout: torch.Tensor, group: int, rows: int
) -> list[tuple[int, int]]:
    """``(m, row)`` for every row ``m`` of the row loop that ``group`` stores,
    with the row of ``a`` it reads: ``_placed``'s own expressions of the
    group's start and size, of its rows and of their mask, run by torch on
    the layout's entries without dimensions and on the indices of the whole
    loop in the kernel's 32-bit index type.  torch promotes and wraps here as
    it does in the source: a sum of 32-bit sizes wraps, and a 64-bit start or
    size is narrowed where it meets the indices."""
    index = torch.arange(rows, dtype=torch.int32)
    g = torch.tensor(group)
    if form == "clamped_start":
        raw = layout[g]
        start = torch.clamp_min(raw, 0)
        size = torch.clamp_min(
            torch.clamp_min(layout[g + 1] - raw, 0) + torch.clamp_max(raw, 0), 0
        )
    elif form == "split_sizes":
        start = (
            torch.where(g > 0, layout[0], 0)
            + torch.where(g > 1, layout[1], 0)
            + torch.where(g > 2, layout[2], 0)
        )
        size = layout[g]
    else:
        start = layout[g]
        size = layout[g + 1] - start
    live = index < size
    return list(zip(index[live].tolist(), (start + index)[live].tolist(), strict=True))


@pytest.mark.parametrize(
    ("form", "dtype", "layouts"),
    [
        # offsets: a group that starts one row and 50 rows ahead of ``a``,
        # groups at and behind its end (the first row behind it, a group
        # across its last row, one wholly behind it), and offsets that fall
        (
            "idiom",
            torch.int64,
            (
                [-1, 1, 1, 1, 1],
                [-50, 200, 200, 256, 300],
                [256, 257, 257, 257, 257],
                [200, 230, 230, 300, 340],
                [300, 600, 100, 900, 0],
                _ENDS,
            ),
        ),
        # split sizes: a negative size puts the next start ahead of ``a``,
        # and a group of 300 rows behind it has the 256 rows of the loop
        (
            "split_sizes",
            torch.int64,
            ([-1, 2, 0, 5], [-300, 40, 300, 10], [250, 20, 0, 300], [0, 1, 76, 116]),
        ),
        # split sizes of 32 bits whose sum leaves 32 bits: the source's sum
        # wraps, to row 0 for the third group of the first layout
        (
            "split_sizes",
            torch.int32,
            ([-(2**31), -(2**31), 2, 0], [2**31 - 1, 1, 3, 0], [0, 1, 76, 116]),
        ),
        # a start the source clamps at row 0, in a layout wider than the row
        # indices and in one of their type; in the wider one, 32-bit entries
        # whose difference leaves 32 bits (a first group of 2**31 - 1 rows,
        # the 256 of the loop) too: the clamps run on the 64 bits of the
        # bind's type
        (
            "clamped_start",
            torch.int64,
            (
                [-50, 200, 200, 256, 300],
                [-5, 2**31 - 1, 2**31 - 1, 2**31 - 1, 2**31 - 1],
                _ENDS,
            ),
        ),
        ("clamped_start", torch.int32, ([-50, 200, 200, 256, 300], _ENDS)),
        # 64-bit layouts whose entries leave 32 bits. The source narrows a
        # start and a size where they meet its 32-bit row indices: an offset
        # of 2**32 is row 0 and one of 2**32 - 3 starts three rows ahead of
        # ``a``, a difference of 2**32 + 230 is 230 rows and one of
        # -3 * 2**32 + 38 is 38, and 2**32 + 2**31 starts far ahead of ``a``
        (
            "idiom",
            torch.int64,
            (
                [2**32, 2**32 + 10, 2**32 + 5, 2**32 + 2**31, 2**31],
                [2**32 - 3, 2**32 + 20, 2**33 + 250, 2**33 + 262, -(2**32) + 300],
            ),
        ),
        # sizes of 2**32 + 5 (five rows), 2**31 (none) and 2**32 + 300 (the
        # 256 rows of the loop), and running starts of 2**32 + 5 (row 5),
        # -(2**32) - 2 (two rows ahead) and 15 + 2**32 + 2**31 (far ahead)
        (
            "split_sizes",
            torch.int64,
            (
                [2**32 + 5, 10, 2**31, 7],
                [-(2**32) - 2, 2**32 + 12, 250, 2**32 + 300],
            ),
        ),
        # the clamps run on the 64 bits and their results are narrowed: a
        # start of 2**32 - 3 is positive, so it is not clamped, and starts
        # three rows ahead; a difference of -3 * 2**32 + 38 is clamped to
        # no row; a start of -(2**32) + 5 is clamped to row 0 and takes its
        # five rows from the 2**32 + 14 of the difference, leaving nine
        (
            "clamped_start",
            torch.int64,
            (
                [2**32 - 3, 2**32 + 20, 2**33 + 250, 2**33 + 262, -(2**32) + 300],
                [-(2**32) + 5, 2**32 + 9, 2**32 + 9, 2**31 + 2**32, 2**31 + 2**32 + 3],
            ),
        ),
    ],
)
def test_placed_rows_are_the_rows_of_the_source(
    form: str, dtype: torch.dtype, layouts: tuple[list[int], ...]
) -> None:
    """A placed worklist stores the rows the source stores, from the values
    the source's masked gather gives them, and reads the tables at the
    source's row of the group.

    The source's row loop has the rows of ``a``; row ``m`` of a group reads
    row ``start + m``, as zeros where that is behind the last row of ``a``.
    The worklist keeps those rows (the prologue clips a group in front
    only) and reads them through a row map that ends at the last row of
    ``a``: the map of a group holds the rows it has inside ``a`` and starts
    far enough in front of them to hold the fetch window (256 rows of 256
    elements here), so every box behind it loads zeros.

    A row ahead of ``a`` is an index out of range in the source's gather
    (KNOWN_GAPS.md, ``index-tensor-out-of-bounds``): the compiled source
    bounds a gathered row from above only and reads the memory in front of
    ``a`` there, and reference mode's masked load reads zeros. The worklist
    neither reads nor stores such a row. It counts a group's rows from the
    first one inside ``a``, and the epilogue adds the source rows ahead of
    it (from the group's offset read again, or from its split size read
    again: the clipped size less the rows the group kept) to the rows it
    hands the table reads. A source that clamps its start counts from the
    clamped row itself: nothing is added, unless its row indices are narrower
    than the layout. The source narrows a start and a size where they meet
    the indices, and so do the prologue and the epilogue's second read; a
    clamped start that is negative once narrowed has rows ahead of ``a``
    like any other.

    Both reads load an entry in the type of the bind, the one type of
    layout that a placed worklist is launched on
    (``test_a_placed_worklist_holds_its_layout_to_the_type_of_its_bind``)."""
    require_cute_codegen()
    a, weights, _, *rest = _operands()
    ends = torch.tensor(layouts[-1], dtype=dtype)
    with _target():
        bound = _placed.bind((a, weights, ends, *rest, form, *_ALONE))
        assert bound.config_spec.tcgen05.grouped_row_placement
        source = bound.to_code(bound.config_spec.normalized_config(_config()))
    shifted = (
        "tcgen05_grouped_cta_tile_idx_m * cutlass.Int32(128) + "
        "tcgen05_place_row_shift, routes, owners, first, second, "
        "tcgen05_grouped_group_idx, tcgen05_grouped_problem_m + "
        "tcgen05_place_row_shift, 320, 256, 1024)"
    )
    rows_ahead = None
    if form == "clamped_start" and dtype is torch.int32:
        assert "tcgen05_place_row_shift" not in source
        assert (
            "tcgen05_grouped_cta_tile_idx_m * cutlass.Int32(128), routes, owners, "
            "first, second, tcgen05_grouped_group_idx, tcgen05_grouped_problem_m, "
            "320, 256, 1024)"
        ) in source
    else:
        (rows_ahead,) = re.findall(
            r"^ *tcgen05_place_row_shift = (.+)$", source, re.MULTILINE
        )
        assert source.index(rows_ahead) < source.index(shifted)
    prologue = _GROUP_ROWS.findall(source)
    row_map = _ROW_MAP.findall(source)
    assert [name for name, _ in row_map] == [
        "tcgen05_grouped_tensormap_map_rows",
        "tcgen05_grouped_tensormap_row_shift",
    ]
    assert (
        "cute.local_tile(cute.domain_offset((tcgen05_grouped_tensormap_row_shift,"
        " 0), tma_tensor_a), (128, 64), (tcgen05_grouped_cta_tile_idx_m, None))"
    ) in source
    rows, window_rows = a.size(0), 256
    integers = SimpleNamespace(Int32=np.int32, Int64=np.int64)
    for layout in layouts:
        names: dict[str, object] = {
            "cutlass": integers,
            "ends": _Layout(layout, dtype),
        }
        found = []
        # the offsets are read by a loop over the groups, the split sizes by
        # the statements of one group after the other
        looped = "tcgen05_grouped_metadata_group" in source
        with np.errstate(over="ignore"):
            for group in range(4) if looped else [None]:
                names["tcgen05_grouped_metadata_group"] = group
                for name, expression in prologue:
                    names[name] = eval(expression, names)
                    if name == "tcgen05_grouped_visible_extent":
                        found.append(
                            (
                                int(names["tcgen05_grouped_visible_start"]),  # type: ignore[call-overload]
                                int(names[name]),  # type: ignore[call-overload]
                            )
                        )
        entries = torch.tensor(layout, dtype=dtype)
        assert len(found) == 4
        for group, (first, count) in enumerate(found):
            # the rows the source stores, without those ahead of ``a``
            stored = [
                (m, row)
                for m, row in _source_rows(form, entries, group, rows)
                if row >= 0
            ]
            assert count == len(stored) and 0 <= first <= rows, (layout, group)
            ahead = 0
            if rows_ahead is not None:
                with np.errstate(over="ignore"):
                    ahead = int(
                        eval(
                            rows_ahead,
                            {
                                "cutlass": integers,
                                "ends": _Layout(layout, dtype),
                                "tcgen05_grouped_group_idx": group,
                                "tcgen05_grouped_problem_m": count,
                            },
                        )
                    )
            assert 0 <= ahead <= rows - count, (layout, group)
            # The second read is of one entry, the group's own, and a launch
            # without the guard can store into the layout between the
            # prologue and that read: whatever the entry holds by then (a
            # size below the rows the group kept among them), the rows ahead
            # stay in the range that keeps the table reads inside the tables.
            if rows_ahead is not None:
                for raced in _raced_entries(count, dtype):
                    changed = [*layout]
                    changed[group] = raced
                    with np.errstate(over="ignore"):
                        again = int(
                            eval(
                                rows_ahead,
                                {
                                    "cutlass": integers,
                                    "ends": _Layout(changed, dtype),
                                    "tcgen05_grouped_group_idx": group,
                                    "tcgen05_grouped_problem_m": count,
                                },
                            )
                        )
                    assert 0 <= again <= rows - count, (layout, group, raced)
            # the table rows and the rows of ``a`` (the first row behind it
            # for every row behind its last one) are the source's
            assert [
                (index + ahead, min(first + index, rows)) for index in range(count)
            ] == [(m, min(row, rows)) for m, row in stored], (layout, group)
            # the map of the group's tiles (a group without rows has none):
            # inside ``a``, never empty, with the group's rows inside ``a``
            # at its end, and the window's rows or everything of ``a`` in
            # front of them
            if not count:
                continue
            tile = {
                "cutlass": integers,
                "tcgen05_grouped_problem_m": np.int32(count),
                "tcgen05_grouped_global_m_start": np.int32(first),
            }
            for name, expression in row_map:
                tile[name] = eval(expression, tile)
            inside = int(tile["tcgen05_grouped_tensormap_map_rows"])  # type: ignore[call-overload]
            shift = int(tile["tcgen05_grouped_tensormap_row_shift"])  # type: ignore[call-overload]
            assert inside == len([m for m, row in stored if row < rows])
            assert first - shift >= 0 and first + inside <= rows
            assert inside + shift >= min(window_rows, first + inside), (layout, group)
            assert inside + shift > 0


def test_the_immutable_row_map_keeps_the_rows_behind_the_operand() -> None:
    """Behind the launch guard the packed rows keep one immutable map over
    ``a``: the prologue keeps the rows behind the operand as it does for the
    map of each group, and a tile's box starts at the group's first row,
    wherever that lies."""
    require_cute_codegen()
    with _target():
        bound = _placed.bind((*_operands(), "idiom", *_ALONE))
        sources = [
            bound.to_code(bound.config_spec.normalized_config(_config(**override)))
            for override in ({}, {"tcgen05_grouped_full_allocation_a": True})
        ]
    group_maps, immutable = (_GROUP_ROWS.findall(source) for source in sources)
    assert group_maps == immutable and len(immutable) == 5
    assert not _ROW_MAP.findall(sources[1])
    assert (
        "cute.local_tile(cute.domain_offset((tcgen05_grouped_global_m_start, "
        "cutlass.Int32(0)), tma_tensor_a), (128, 64), "
        "(tcgen05_grouped_cta_tile_idx_m, None))"
    ) in sources[1]


def test_placed_worklists_search_the_mn_orientation() -> None:
    """Only the M,N worklist's lanes hold one row each: the default, the
    seeds and every sampled worklist of a placed kernel are M,N, the seeds
    carry one output ring depth (there is no ring), and an explicit N,M
    worklist, immutable descriptor or D shift is refused.

    The worklist heuristic adds the M,N tile seeds of a bind without the
    output proof of a shifted descriptor, which a placed bind never has,
    only where every effect in the worklist's root loop is the worklist's
    own store. A placed worklist owns its two stores, so the bind has its
    seeds: asked with the first store alone, the second would stand beside
    the worklist and the bind would have no M,N seed."""
    require_cute_codegen()
    orientation = "tcgen05_grouped_worklist_orientation"
    with _target():
        bound = _placed.bind((*_operands(), "idiom", *_ALONE))
        spec = bound.config_spec
        default = spec.default_config()
        assert default[orientation] == "mn"
        assert default["tcgen05_grouped_worklist_mma_n"] == 192
        assert default["tcgen05_grouped_worklist_source_m_tile"] == 128
        assert "_helion_tc_place.store_staged_rows(" in bound.to_code(default)
        worklists = [
            seed
            for seed in spec.compiler_seed_configs
            if seed.get("tcgen05_grouped_mode") == "worklist_nm"
        ]
        assert worklists
        assert {seed.get(orientation) for seed in worklists} == {"mn"}
        assert {seed.get("tcgen05_c_stages", 2) for seed in worklists} == {2}
        widths = {seed["tcgen05_grouped_worklist_mma_n"] for seed in worklists}
        assert {128, 192, 256} <= widths
        # A sample that crosses over to N,M comes back, on a seeded row tile.
        generation = spec.create_config_generation()
        crossed = _config().config | {
            orientation: "nm",
            "tcgen05_grouped_worklist_source_m_tile": 224,
        }
        crossed.pop("tcgen05_grouped_worklist_mma_n")
        sampled = generation.unflatten(
            generation.flatten(
                helion.Config.from_dict(crossed | {"tcgen05_c_stages": 4})
            )
        )
        assert sampled[orientation] == "mn" and sampled["tcgen05_c_stages"] == 2
        assert sampled["tcgen05_grouped_worklist_source_m_tile"] in (128, 256)
        assert "_helion_tc_place.store_staged_rows(" in bound.to_code(sampled)
        # The search does not leave the worklist for the kernel's generic
        # lowering, which an explicit config may still name.
        mode = spec._flat_fields()["tcgen05_grouped_mode"]
        assert isinstance(mode, EnumFragment)
        assert mode.choices == (None, "worklist_nm")
        assert mode.search_choices == ("worklist_nm",)
        random.seed(0)
        assert {
            generation.unflatten(generation.random_flat())["tcgen05_grouped_mode"]
            for _ in range(8)
        } == {"worklist_nm"}
        with pytest.raises(exc.BackendUnsupported, match="M,N-oriented"):
            bound.to_code(helion.Config.from_dict(crossed))
        # There is no output descriptor to shift.
        with pytest.raises(exc.InvalidConfig, match="tcgen05_grouped_d_shift"):
            spec.normalized_config(
                _config(
                    tcgen05_grouped_full_allocation_a=True,
                    tcgen05_grouped_d_shift=True,
                )
            )


def test_placed_seeds_lead_with_one_tile_whatever_the_group_rows() -> None:
    """The 192-column tile on 128 rows is the first seed and the default of a
    placed bind whose shared memory holds it and whose default is promoted
    (``test_groups_past_the_shared_memory_are_not_placed`` binds the
    others), whatever the rows of its groups. Where
    they average 256 rows or more (1,024 rows of four groups) the 256-row
    tiles follow the leader, the longest row runs first
    (``test_tall_placed_groups_lead_with_the_longest_row_runs``): 192 columns
    at seven stages. Below that (768 rows) a 128-row tile follows it."""
    require_cute_codegen()
    _, weights, ends, _routes, owners, first, second = _operands()
    keys = (
        "tcgen05_grouped_worklist_source_m_tile",
        "tcgen05_grouped_worklist_mma_n",
        "tcgen05_ab_stages",
    )

    def bind(rows: int) -> BoundKernel[object]:
        # a route table with a column for every packed row
        a = torch.empty((rows, 256), dtype=torch.bfloat16)
        routes = torch.empty((4, rows), dtype=torch.int32)
        return _placed.bind(
            (a, weights, ends, routes, owners, first, second, "idiom", *_ALONE)
        )

    with _target():
        for rows in (1024, 768):
            spec = bind(rows).config_spec
            assert spec.tcgen05.grouped_row_placement
            assert tuple(spec.default_config()[key] for key in keys) == (128, 192, 10)
            tiles = list(
                dict.fromkeys(
                    tuple(seed[key] for key in keys)
                    for seed in spec.compiler_seed_configs
                    if seed.get("tcgen05_grouped_mode") == "worklist_nm"
                )
            )
            assert tiles[0] == (128, 192, 10)
            assert tiles[1] == (256, 192, 7) if rows == 1024 else tiles[1][0] == 128


def test_footprint_bound_prices_the_staged_subtile_alone() -> None:
    """A placed store keeps one staged epilogue subtile in shared memory, in
    place of the TMA store's output TensorMap and two-subtile ring. The
    footprint that bounds the operand ring prices exactly that (the
    allocations of the rendered kernel, one for one and in order), so 256
    rows by 192 columns take seven operand stages where a ring-priced bound
    stopped at six. The seeds carry both depths of such a tile, and a stage
    more is refused."""
    require_cute_codegen()
    deep = {"tcgen05_grouped_worklist_source_m_tile": 256, "tcgen05_ab_stages": 7}
    with cpu_render_target(GB300, mma_support=default_cute_mma_support()):
        bound = _placed.bind((*_operands(), "idiom", *_ALONE))
        spec = bound.config_spec
        source = bound.to_code(spec.normalized_config(_config(192, **deep)))
        with pytest.raises(exc.InvalidConfig, match="per-CTA SMEM footprint"):
            spec.normalized_config(_config(192, **deep | {"tcgen05_ab_stages": 8}))
    ring = functools.partial(
        tcgen05_grouped_worklist_smem_bytes,
        group_count=4,
        device_split_sizes=True,
        sched_stage_count=1,
        bm=256,
        bn=192,
        bk=64,
        dtype_bytes=2,
        ab_stages=7,
        acc_stages=2,
        c_stages=2,
        cluster_m=2,
        orientation="mn",
    )
    priced, total = priced_smem_allocations(
        functools.partial(ring, output_staging="subtile")
    )
    allocations = smem_allocations(source)
    assert allocations[-1] == ("tcgen05_place_stage_ptr", None, 128)
    # one subtile of 128 rows by 64 columns of BF16
    assert priced[-1] == (128 * 64 * 2, 128)
    assert [alignment for *_, alignment in allocations] == [
        alignment for _, alignment in priced
    ]
    assert all(
        size in (None, expected)
        for (_, size, _), (expected, _) in zip(allocations, priced, strict=True)
    )
    capacity = GB300.smem_capacity_bytes
    assert total <= capacity < ring()
    depths: dict[tuple[int, int], set[int]] = {}
    for seed in spec.compiler_seed_configs:
        if seed.get("tcgen05_cluster_n", 1) == 1:
            tile = (
                seed["tcgen05_grouped_worklist_source_m_tile"],
                seed["tcgen05_grouped_worklist_mma_n"],
            )
            depths.setdefault(tile, set()).add(seed["tcgen05_ab_stages"])
    assert depths[256, 192] == {6, 7} and depths[128, 224] == {9, 10}
    # (128 rows by 192 columns, the default, fit ten stages either way)
    assert depths[128, 192] == {10} and depths[256, 224] == {7}


def test_tall_placed_groups_lead_with_the_longest_row_runs() -> None:
    """Where the groups average a 256-row tile or more, the 256-row seeds of
    a placed worklist follow its default, ranked by what a lane stores at a
    time: the tiles with 64-column subtiles first (128-byte runs of a BF16
    row, which a destination behind a link takes faster than 64-byte ones),
    then the deeper ring, each at the ring the staged subtile leaves room
    for. The default stays 128 rows by 192 columns, and shorter groups keep
    the tile order at the depths that fit beside an output ring."""
    require_cute_codegen()
    row_tile = "tcgen05_grouped_worklist_source_m_tile"
    width = "tcgen05_grouped_worklist_mma_n"

    def head(rows: int) -> list[tuple[int, int, int]]:
        operands = _operands(rows=rows, route_rows=rows)
        spec = _placed.bind((*operands, "idiom", *_ALONE)).config_spec
        default = spec.default_config()
        assert (default[row_tile], default[width]) == (128, 192)
        assert default["tcgen05_ab_stages"] == 10
        return [
            (seed[row_tile], seed[width], seed["tcgen05_ab_stages"])
            for seed in spec.compiler_seed_configs[:8]
        ]

    with _target():
        assert head(4 * 256) == [
            (128, 192, 10),
            (256, 192, 7),
            (256, 256, 6),
            (256, 128, 9),
            (256, 224, 7),
            (128, 128, 13),
            (128, 256, 8),
            (128, 224, 9),
        ]
        assert head(256) == [
            (128, 192, 10),
            (128, 128, 13),
            (128, 224, 9),
            (128, 256, 8),
            (256, 128, 8),
            (256, 192, 6),
            (256, 224, 7),
            (256, 256, 6),
        ]


def test_guarded_placed_rows_keep_immutable_inputs() -> None:
    """The immutable input descriptors (full allocation A) read rows of
    other groups, which nothing observes while both destinations are
    disjoint from each other and from the five reads. The bind proves that
    for its operands and the launch guard keeps it for later ones, with the
    tables and the second destination among its tensors; then no descriptor
    is rewritten when a worker changes group. Destinations that overlap each
    other keep the mutable descriptors, as does a config without the option,
    and a bind with a table in the allocation of a destination is not
    placed."""
    require_cute_codegen()
    operands = _operands()
    a, weights, ends, routes, owners, first, second = operands
    full = "tcgen05_grouped_full_allocation_a"
    config = _config(192, **{full: True})
    with _target():
        # (32-bit row indices, whatever ``HELION_INDEX_DTYPE`` says: no bind is
        # held under 64-bit ones, and the kernel is not placed there)
        kernel = helion.kernel(
            _placed.fn,
            backend="cute",
            static_shapes=True,
            index_dtype=torch.int32,
            config=config,
        )
        good = kernel.bind((*operands, "idiom", *_ALONE))
        facts = good.config_spec.tcgen05
        assert facts.grouped_mn_full_allocation_supported
        assert not facts.grouped_guarded_d_shift_supported
        assert not facts.grouped_d_shift_supported
        source = good.to_code(good.config_spec.normalized_config(config))
        plans = wrapper_plans(source)
        alias, group, ab = plans
        assert [plan["kind"] for plan in plans] == [
            "helion_mma_dag_alias",
            "tcgen05_grouped_static_persistent",
            "tcgen05_ab_tma",
        ]
        assert alias["tensor_names"] == [
            "a",
            "weights",
            "ends",
            "first",
            "routes",
            "owners",
            "second",
        ]
        assert alias["stored"] == [False, False, False, True, False, False, True]
        assert group["row_placement_slots"] == 320
        assert group["row_placement_tag_stride"] == 256
        # 192 columns leave a feature tail on 512: the exact rank-3 weights.
        assert ab["full_allocation_a"] is True and ab["full_allocation_b"] is True
        assert ab["full_allocation_b_rank3"] is True
        assert "update_tensormap(" not in source
        assert "_helion_tc_place.store_staged_rows(" in source
        assert "update_tensormap(" in good.to_code(_config(192))
        # The seeds take the immutable inputs, without a shift.
        worklists = [
            seed
            for seed in good.config_spec.compiler_seed_configs
            if seed.get("tcgen05_grouped_mode") == "worklist_nm"
        ]
        assert worklists and all(seed.get(full) is True for seed in worklists)
        assert not any(seed.get("tcgen05_grouped_d_shift") for seed in worklists)
        assert good.config_spec.default_config()[full] is True

        # A relaunch with other tensors passes the same checks.
        launch = (ends, a, weights, first, routes, owners, second)
        assert [group[key] for key in ("layout_idx", "lhs_idx", "rhs_idx")] == [0, 1, 2]
        assert [
            group[key]
            for key in (
                "d_idx",
                "route_index_idx",
                "inverse_owner_idx",
                "other_out_idx",
            )
        ] == [3, 4, 5, 6]
        marshal_grouped_raw_launch(plans, launch)

        def relaunch(position: int, tensor: torch.Tensor) -> None:
            changed = list(launch)
            changed[position] = tensor
            marshal_grouped_raw_launch(plans, changed)

        for position, wrong in (
            (4, torch.empty((4, 128), dtype=torch.int32)),
            (5, torch.empty((2, 320), dtype=torch.int64)),
            (5, torch.empty((3, 320), dtype=torch.int32)),
            (6, torch.empty((319, 512), dtype=first.dtype)),
            (6, torch.empty((320, 512), dtype=torch.float16)),
        ):
            with pytest.raises(exc.BackendUnsupported, match="placed grouped rows"):
                relaunch(position, wrong)
        with pytest.raises(exc.BackendUnsupported, match="bound device, dtype"):
            relaunch(3, torch.empty((319, 512), dtype=first.dtype))
        # The guard holds the layout to the type of the bind with the other
        # reads, and the plan names no type for it.
        assert "device_layout_dtype" not in group
        assert CuteLaunchDescriptor.of(plans).held_layouts == ()
        with pytest.raises(exc.BackendUnsupported, match="bound device, dtype"):
            relaunch(0, ends.to(torch.int32))
        # Distinct tensors over one address range: a destination inside the
        # other, and a table inside a destination.
        owners_inside = (
            torch.from_numpy(second.view(torch.int16).numpy())
            .view(torch.int32)
            .reshape(-1)[:640]
            .view(2, 320)
        )
        for position, overlapping in ((6, first), (5, owners_inside)):
            with pytest.raises(exc.BackendUnsupported, match="(?i)alias|overlap"):
                relaunch(position, overlapping)

        # A bind whose destinations overlap has no guard: the option is
        # refused and leaves the seeds.
        shared = torch.empty((321, 512), dtype=first.dtype)
        bound = kernel.bind(
            (
                a,
                weights,
                ends,
                routes,
                owners,
                shared[:-1],
                shared[1:],
                "idiom",
                *_ALONE,
            )
        )
        assert bound is not good
        facts = bound.config_spec.tcgen05
        assert facts.grouped_row_placement
        assert not facts.grouped_mn_full_allocation_supported
        with pytest.raises(exc.BackendUnsupported, match="full-allocation"):
            bound.to_code(config)
        assert "_helion_tc_place.store_staged_rows(" in bound.to_code(_config(192))
        assert not any(
            seed.get(full) for seed in bound.config_spec.compiler_seed_configs
        )
        # Its default: destinations that overlap each other are stored
        # tensors alone, and the kernel has no check of them, as its
        # generic lowering has none.
        plans = wrapper_plans(bound.to_code(bound.config_spec.default_config()))
        assert plans[0]["kind"] != "helion_mma_dag_alias"

        # A bind with a table in the allocation of a destination is not
        # placed: the launch of a placed kernel refuses a table inside a
        # destination, as above, and the generic lowering, which the kernel
        # keeps, runs that call. The key of a kernel holds the span of each
        # argument's allocation, not a tensor's own bytes, so a table
        # beside the destination's rows in one allocation is the same bind.
        both = torch.empty((323, 512), dtype=first.dtype)
        owners_beside = (
            torch.from_numpy(both[320:].view(torch.int16).numpy())
            .view(torch.int32)
            .reshape(-1)[:640]
            .view(2, 320)
        )
        for tables in (
            (routes, owners_inside, first, second),
            (routes, owners_beside, first, both[:320]),
        ):
            bound = _kernel().bind((a, weights, ends, *tables, "idiom", *_ALONE))
            _assert_generic_bind(bound)
            code = bound.to_code(bound.config_spec.default_config())
            assert "tcgen05" not in code
        assert kernel.bind((*operands, "idiom", *_ALONE)) is good


def test_a_guarded_launch_takes_the_first_destination_the_bind_takes() -> None:
    """Both destinations are contiguous, at the bind and at the launch. A
    destination of one slot is contiguous under any row stride: the bind
    places its rows, its default takes the launch guard, and the launch takes
    the same tensor. A first destination that is not contiguous is refused."""
    require_cute_codegen()
    a, weights, ends, routes, owners, _first, second = _operands(slots=1)
    first = torch.empty_strided((1, 512), (1024, 1), dtype=second.dtype)
    assert first.is_contiguous() and first.stride() != (512, 1)
    with _target():
        bound = _placed.bind(
            (a, weights, ends, routes, owners, first, second, "idiom", *_ALONE)
        )
        assert bound.config_spec.tcgen05.grouped_row_placement
        default = bound.config_spec.default_config()
        assert default["tcgen05_grouped_full_allocation_a"] is True
        plans = wrapper_plans(bound.to_code(default))
        assert plans[0]["kind"] == "helion_mma_dag_alias"
        marshal_grouped_raw_launch(
            plans, (ends, a, weights, first, routes, owners, second)
        )
        every_other = torch.empty((1, 1024), dtype=second.dtype)[:, ::2]
        with pytest.raises(exc.BackendUnsupported, match="placed grouped rows"):
            marshal_grouped_raw_launch(
                plans, (ends, a, weights, every_other, routes, owners, second)
            )


def test_placed_rows_without_the_guard_check_their_tensors_at_launch() -> None:
    """The kernel reads the tables and stores the rows with the sizes it was
    compiled for, with the launch guard or without it. A config without the
    guard has no alias plan, and its launch checks the two tables and both
    destinations all the same: the bound tensors, a taller route table and
    destinations that overlap launch; a smaller or retyped table or
    destination, or a strided destination, is refused, and so are operands
    of another shape or element type."""
    require_cute_codegen()
    a, weights, ends, routes, owners, first, second = _operands()
    with _target():
        bound = _placed.bind(
            (a, weights, ends, routes, owners, first, second, "idiom", *_ALONE)
        )
        plans = wrapper_plans(
            bound.to_code(bound.config_spec.normalized_config(_config()))
        )
        assert [plan["kind"] for plan in plans] == [
            "tcgen05_grouped_static_persistent",
            "tcgen05_ab_tma",
        ]
        group = plans[0]
        assert "borrowed_d_dtype" not in group
        assert group["row_placement_slots"] == 320
        assert group["row_placement_tag_stride"] == 256
        assert group["row_placement_dtype"] == "torch.bfloat16"
        # The launch arguments, in the order the store epilogue names them.
        launch = (ends, a, weights, routes, owners, first, second)
        assert [
            group[key]
            for key in (
                "layout_idx",
                "lhs_idx",
                "rhs_idx",
                "route_index_idx",
                "inverse_owner_idx",
                "d_idx",
                "other_out_idx",
            )
        ] == list(range(7))
        marshal_grouped_raw_launch(plans, launch)

        def relaunch(changed: dict[int, torch.Tensor]) -> None:
            tensors = list(launch)
            for position, tensor in changed.items():
                tensors[position] = tensor
            marshal_grouped_raw_launch(plans, tensors)

        shared = torch.empty((321, 512), dtype=first.dtype)
        relaunch({3: torch.empty((6, 256), dtype=torch.int32)})
        relaunch({5: shared[:-1], 6: shared[1:]})
        for position, wrong in (
            (3, torch.empty((4, 128), dtype=torch.int32)),
            (3, torch.empty((3, 256), dtype=torch.int32)),
            (4, torch.empty((2, 319), dtype=torch.int32)),
            (4, torch.empty((2, 320), dtype=torch.int64)),
            (5, torch.empty((319, 512), dtype=first.dtype)),
            (5, torch.empty((320, 1024), dtype=first.dtype)[:, ::2]),
            (6, torch.empty((319, 512), dtype=first.dtype)),
            (6, torch.empty((320, 512), dtype=torch.float16)),
        ):
            with pytest.raises(exc.BackendUnsupported, match="placed grouped rows"):
                relaunch({position: wrong})
        # The row maps end at the bound last row of ``a``, behind which a
        # placed row reads zeros, and the weights of every group are
        # addressed at the bound strides: the operands keep their shapes.
        for position, wrong in (
            (1, torch.empty((255, 256), dtype=a.dtype)),
            (1, torch.empty((257, 256), dtype=a.dtype)),
            (2, torch.empty((3, 512, 256), dtype=a.dtype)),
            (2, torch.empty((4, 256, 256), dtype=a.dtype)),
        ):
            with pytest.raises(
                exc.BackendUnsupported, match="shapes it was compiled for"
            ):
                relaunch({position: wrong})
        # And their element type, which the MMA and its staged tiles have.
        for position in (1, 2):
            with pytest.raises(
                exc.BackendUnsupported,
                match="of the element types it was compiled for",
            ):
                relaunch({position: launch[position].to(torch.float16)})


@pytest.mark.parametrize(
    "bound_type", [torch.int64, torch.int32], ids=["int64", "int32"]
)
def test_a_placed_worklist_holds_its_layout_to_the_type_of_its_bind(
    bound_type: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A placed worklist reads its layout on the device: the prologue's
    starts and extents, and the rows ahead of the packed operand that its
    epilogue adds. The kernel loads each entry by the width of the launch's
    type and converts it to the type of its bind, so its plan names the
    bind's type (``device_layout_dtype``) at the layout's argument
    (``layout_idx``), and the launcher refuses a layout of any other
    element type by name (``launcher._validate_held_layouts``), a narrower
    and a wider one alike: no entry is read. A layout of the bind's type
    is launched. That check stands ahead of the stage that builds a
    launch's arguments, and that stage (``marshal_grouped_raw_launch``)
    asks nothing of the layout's type: it takes the other one."""
    require_cute_codegen()
    a, weights, ends, *rest = _operands()
    ends = ends.to(bound_type)
    other_type = torch.int32 if bound_type is torch.int64 else torch.int64
    with _target():
        bound = _placed.bind((a, weights, ends, *rest, "idiom", *_ALONE))
        assert bound.config_spec.tcgen05.grouped_row_placement
        plans = wrapper_plans(
            bound.to_code(bound.config_spec.normalized_config(_config()))
        )
        (grouped,) = (
            plan
            for plan in plans
            if plan["kind"] == "tcgen05_grouped_static_persistent"
        )
        # The layout leads the launch's arguments.
        assert grouped["layout_idx"] == 0
        # The argument-building stage alone: the layout's type is not asked.
        marshal_grouped_raw_launch(plans, (ends.to(other_type), a, weights, *rest))
    compiled = grouped["device_layout_dtype"]
    assert compiled == str(bound_type)
    assert CuteLaunchDescriptor.of(plans).held_layouts == ((0, compiled),)
    # The launcher's own path, whose check of the layout's type stands ahead
    # of that stage.
    launch = marshalled_launch(monkeypatch)
    assert launch(plans, (ends,)) == MARSHALLED_STEPS
    # Every entry of this layout is the same number in both types.
    with pytest.raises(
        exc.BackendUnsupported,
        match=f"has the element type {other_type}, and its kernel was "
        f"compiled for {compiled}",
    ):
        launch(plans, (ends.to(other_type),))


def test_placed_rows_contract_the_transposed_view_of_stored_weights() -> None:
    """Weights whose output dimension is the contiguous one are the M,N
    worklist's physical B in MN-major order: the tiled MMA and the B stages
    take that layout and nothing else of the kernel changes. The descriptors
    stay the ones rewritten per group (the immutable ones are those of a
    K-major contraction), and the launch admits the layout the kernel was
    bound to. An M,N schedule that is not the device worklist is still
    refused it. The compiler seeds this worklist as it seeds the one of
    stored weights, on the mutable descriptors and on the column tiles that
    are whole swizzle units of such weights, each also in panels of eight
    column tiles; the 192-column tile on 128 rows leads and is the default,
    as it is for stored weights.

    The layout is read by the statements of the worklist on stored weights,
    in the type of the source's row indices
    (``test_placed_rows_are_the_rows_of_the_source``): the kernel's generic
    lowering, its only one before, adds a 64-bit offset to its 32-bit row
    indices as the offset's low 32 bits."""
    require_cute_codegen()
    a, weights, ends, routes, owners, first, second = _operands()
    transposed = _transposed(weights)
    assert transposed.shape == weights.shape and not transposed.is_contiguous()
    k_major = "cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K, "
    mn_major = "cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.MN, "
    stage = "make_smem_layout_b(tiled_mma, (128, 192, 64), cutlass.BFloat16, 4"
    stages = (f"{stage}, is_k_major=True)", f"{stage})")
    with _target():
        stored = _placed.bind(
            (a, weights, ends, routes, owners, first, second, "idiom", *_ALONE)
        )
        bound = _placed.bind(
            (a, transposed, ends, routes, owners, first, second, "idiom", *_ALONE)
        )
        assert bound is not stored
        assert bound.config_spec.tcgen05.grouped_row_placement
        config = bound.config_spec.normalized_config(_config(192))
        source = bound.to_code(config)
        reference = stored.to_code(stored.config_spec.normalized_config(_config(192)))
        assert k_major in reference and mn_major not in reference
        assert mn_major in source and k_major not in source
        assert stages[0] in reference and stages[1] in source
        changed = [
            line
            for line in set(source.splitlines()) ^ set(reference.splitlines())
            if "_helion_cute_wrapper_plans" not in line
        ]
        assert len(changed) == 4 and all(
            "make_trivial_tiled_mma(" in line or "make_smem_layout_b(" in line
            for line in changed
        )
        assert "_helion_tc_place.store_staged_rows(" in source
        assert source.count("update_tensormap(") == 1
        # Offsets beyond 32 bits: 2**32 is row 0 and 2**32 + 5 row 5, a
        # difference of 2**31 - 5 is every row of the loop, and those of -5
        # and of -(2**32) are no row.
        beyond = torch.tensor([2**32, 2**32 + 10, 2**32 + 5, 2**32 + 2**31, 2**31])
        assert (
            device_layout_table(source, "ends", beyond, orientation="mn")
            == device_layout_table(reference, "ends", beyond, orientation="mn")
            == [(0, 10), (10, 0), (5, 256), (0, 0)]
        )
        seeds = bound.config_spec.compiler_seed_configs
        assert seeds and all(
            seed.get("tcgen05_grouped_worklist_orientation") == "mn"
            and "tcgen05_grouped_full_allocation_a" not in seed.config
            and "tcgen05_grouped_d_shift" not in seed.config
            for seed in seeds
        )
        tiles = {
            (
                seed.get("tcgen05_grouped_worklist_source_m_tile"),
                seed.get("tcgen05_grouped_worklist_mma_n"),
            )
            for seed in seeds
        }
        # 224 columns of 2-byte elements are no whole 128-byte swizzle unit.
        assert tiles == {(m, n) for m in (128, 256) for n in (128, 192, 256)}
        paneled = [seed for seed in seeds if "tcgen05_l2_swizzle_size" in seed.config]
        assert len(paneled) == len(tiles) and all(
            seed.get("tcgen05_l2_swizzle_size") == 8
            and seed.get("tcgen05_cluster_n", 1) == 1
            and "tcgen05_grouped_l2_swizzle_alternate" not in seed.config
            for seed in paneled
        )
        default = bound.config_spec.default_config()
        assert default.get("tcgen05_grouped_mode") == "worklist_nm"
        assert default.get("tcgen05_grouped_worklist_orientation") == "mn"
        assert default.get("tcgen05_grouped_worklist_mma_n") == 192
        assert default.get("tcgen05_grouped_worklist_source_m_tile") == 128
        assert default.get("tcgen05_l2_swizzle_size", 1) == 1
        placed_default = bound.to_code(default)
        assert "_helion_tc_place.store_staged_rows(" in placed_default
        assert mn_major in placed_default

        # (the launch order of the render without the guard: the tables
        # ahead of the destinations)
        plans = wrapper_plans(source)
        marshal_grouped_raw_launch(
            plans, (ends, a, transposed, routes, owners, first, second)
        )
        # Without the guard the launch on this layout compares the
        # destinations with the bound ones as on stored weights: a second
        # destination of one row would be stored past its end.
        with pytest.raises(exc.BackendUnsupported, match="placed grouped rows"):
            marshal_grouped_raw_launch(
                plans, (ends, a, transposed, routes, owners, first, second[:1])
            )
    # The same layout under an M,N schedule that is no device worklist.
    schedule: dict[str, object] = {
        "fixed_ab_tensormaps": True,
        "dynamic_ab_tensormap_rank": 2,
        "orientation": "mn",
        "lhs_idx": 0,
        "rhs_idx": 1,
    }
    operands = (a.as_subclass(HostStorage), transposed.as_subclass(HostStorage))
    with pytest.raises(exc.BackendUnsupported, match="M,N device worklist"):
        launcher._validate_tcgen05_grouped_dynamic_ab_tensormaps(schedule, operands)
    launcher._validate_tcgen05_grouped_dynamic_ab_tensormaps(
        {**schedule, "orientation": "nm"}, operands
    )


@pytest.mark.parametrize("case", ["print", "padded_weights", "padded_a"])
def test_transposed_weights_are_placed_where_stored_ones_are(case: str) -> None:
    """The placement's proof asks of the weights that they are compact in one
    of their two layouts, and nothing of which one. Beside a statement with
    an effect of its own, or over weights or an ``A`` whose rows lie apart
    in their storage, the kernel on the transposed view is not placed
    either: it has the generic lowering with the collective heuristic's
    seeds and default, as on stored weights
    (``test_a_statement_beside_the_contraction_is_not_placed``,
    ``test_a_placed_worklist_is_offered_where_its_facts_hold``),
    and the printed value is the element the statement loads."""
    require_cute_codegen()
    a, weights, *tables = _operands()
    weights = _transposed(weights)
    beside: tuple[object, ...] = _ALONE
    if case == "print":
        kept, other = torch.empty(512), torch.empty(512)
        beside = (kept, other, "print")
    elif case == "padded_weights":
        # stored [G, K, N] in rows 8 elements apart (16 bytes: a TensorMap
        # addresses them)
        weights = torch.empty((4, 256, 520), dtype=weights.dtype)[:, :, :512]
        weights = weights.transpose(1, 2)
        assert weights.shape == (4, 512, 256) and weights.stride() == (133120, 1, 520)
    else:
        a = torch.empty((256, 264), dtype=a.dtype)[:, :256]
    with _target():
        bound = _placed.bind((a, weights, *tables, "idiom", *beside))
        _assert_generic_bind(bound)
        code = bound.to_code(bound.config_spec.default_config())
        assert "tcgen05" not in code
        if case == "print":
            assert len(_PRINTED_ELEMENT.findall(code)) == 1


@pytest.mark.parametrize(("orientation", "worklist"), [("mn", "M,N"), ("nm", "N,M")])
def test_a_worklist_launches_on_the_weight_layout_it_was_compiled_for(
    orientation: str, worklist: str
) -> None:
    """A device worklist is compiled for one layout of its weights: the MMA's
    major mode (the weights are its B operand in M,N and its A operand in
    N,M), its stages of the weights and the descriptor it rewrites per group.
    A kernel launched again with new tensors, without a bind in between,
    keeps that layout: stored weights for a worklist compiled on stored ones,
    the transposed view for one compiled on it. With an output of the
    kernel's own no guard compares the layouts, so the launch does.

    It keeps the shapes too. The worklist addresses the weights of every
    group its layout names, at the group's stride and over the columns and
    the reduction it was compiled with, and the rows of A and of its output
    over the reduction and the columns: weights of fewer groups at the same
    strides, or a tensor narrower in any dimension, would be addressed past
    its end. (What the output's descriptor can address is
    ``test_a_raw_relaunch_keeps_what_the_worklist_was_compiled_for``.)"""
    require_cute_codegen()
    bf16 = torch.bfloat16
    rows = torch.empty((768, 256), dtype=bf16)
    stored = torch.empty((4, 512, 256), dtype=bf16)
    offsets = torch.tensor(_PLAIN_ENDS)
    out = torch.empty((768, 512), dtype=bf16)
    layouts = {"K-major": stored, "MN-major": _transposed(stored)}
    with _target():
        for compiled, other in (("K-major", "MN-major"), ("MN-major", "K-major")):
            weights = layouts[compiled]
            bound = plain_fresh.bind((rows, weights, offsets))
            config = bound.config_spec.normalized_config(worklist_config(orientation))
            plans = wrapper_plans(bound.to_code(config))
            assert all(plan["kind"] != "helion_mma_dag_alias" for plan in plans)
            marshal_grouped_raw_launch(plans, (offsets, rows, weights, out))
            # (weights along N meet an M,N worklist compiled for stored
            # ones by name; every other pairing meets the axis that the
            # worklist's binding stages)
            refusal = (
                "MN-major grouped B at the launch of an M,N worklist"
                if (orientation, other) == ("mn", "MN-major")
                else "grouped B stored along "
                f"{'K' if compiled == 'K-major' else 'N'}, the axis its binding"
            )
            with pytest.raises(exc.BackendUnsupported, match=refusal):
                marshal_grouped_raw_launch(plans, (offsets, rows, layouts[other], out))
            # One group of the same layout, allocated on its own: the strides
            # of the compiled weights, a quarter of their storage.
            one_group = torch.empty_like(stored[:1])
            if compiled == "MN-major":
                one_group = _transposed(one_group)
            assert one_group.stride() == weights.stride()
            for a, b in (
                (rows, one_group),
                (rows, weights[:, :256]),
                (rows, weights[:, :, :128]),
                (rows[:512], weights),
                (rows[:, :128], weights),
            ):
                with pytest.raises(
                    exc.BackendUnsupported, match="of the shapes it was compiled for"
                ):
                    marshal_grouped_raw_launch(plans, (offsets, a, b, out))
            # (the output is held to the descriptor the device builds for it)
            for d in (out[:512], out[:, :256]):
                with pytest.raises(
                    exc.BackendUnsupported, match="at least the rows and columns"
                ):
                    marshal_grouped_raw_launch(plans, (offsets, rows, weights, d))


_UNADDRESSABLE = (
    "contiguous columns in rows that do not overlap, a 16-byte-aligned base "
    "and a 16-byte row stride"
)


def test_a_raw_relaunch_keeps_what_the_worklist_was_compiled_for() -> None:
    """A device worklist addresses the rows of ``A`` its layout names, clipped
    to the rows it was compiled for, and the weights of every group at the
    compiled strides. A raw launch takes new tensors without a rebind: a
    shorter ``A`` or fewer groups of weights would be addressed past their
    end, so a launch without the guard keeps the compiled shapes of the
    operands, as one behind the guard does. A taller ``A``, whose rows past
    the compiled ones no group reached, is refused with the rest.

    It keeps the element types too: the MMA, the staged tiles and the
    descriptors are those of the type the kernel was compiled for, and
    tensors of another one would be read and stored as its bits.

    The output is stored through a TensorMap over the tensor the launch
    finds, strides included. Where the device builds each group's
    descriptor, the descriptor's own validation holds the output
    (``_validate_tcgen05_grouped_dynamic_d_tensormap``): an output that is
    no matrix, fewer rows or columns than the kernel's, columns that are not
    contiguous and a base or a row stride off the 16-byte grid are refused
    there, and a larger output, or a wider row stride on that grid, is
    launched. This launch adds one refusal to it: rows that overlap, which
    would be stored over each other. A bind refuses them of the output it
    sees where its layout facts show them
    (``tcgen05_tma_store_destination_problems``, in a bind that is held),
    and then only a launch on another output meets that refusal. A traced
    row stride of one element in a kernel without static shapes, which may
    stand for a symbolic stride, and a bind that is not held are left to the
    launch: such a bind keeps its worklist over such rows, and the launch on
    its own output refuses them.

    A worklist with a bounded output shift stores through one fixed
    descriptor over the whole output, which that validation is not for: its
    output keeps the compiled shape and the layout a TensorMap addresses."""
    require_cute_codegen()
    bf16 = torch.bfloat16
    a = torch.empty((512, 128), dtype=bf16)
    weights = torch.empty((8, 128, 128), dtype=bf16)
    out = torch.empty((512, 128), dtype=bf16)
    layout = torch.tensor([64 * group for group in range(9)])
    # Outputs of the compiled shape: rows 136 elements apart (272 bytes),
    # then a base 8 bytes off a 16-byte boundary, rows 130 elements apart
    # (260 bytes), every other column and every eighth column (16 bytes
    # apart) of a wider tensor, the transposed view of a [128, 512] one, one
    # row expanded to all of them and rows 16 bytes apart.
    spaced = torch.empty((512, 136), dtype=bf16)[:, :128]
    off_grid = (
        torch.empty(out.numel() + 4, dtype=bf16)[4:].view(out.shape),
        torch.empty((512, 130), dtype=bf16)[:, :128],
    )
    columns_apart = (
        torch.empty((512, 256), dtype=bf16)[:, ::2],
        torch.empty((512, 1024), dtype=bf16)[:, ::8],
        torch.empty((128, 512), dtype=bf16).T,
    )
    overlapping = (
        torch.empty((1, 128), dtype=bf16).expand(512, 128),
        torch.empty(511 * 8 + 128, dtype=bf16).as_strided((512, 128), (8, 1)),
    )
    unaddressable = (*off_grid, *columns_apart, *overlapping)
    assert off_grid[0].data_ptr() % 16 == 8
    assert [d.shape for d in unaddressable] == [out.shape] * len(unaddressable)
    smaller = (
        torch.empty((511, 128), dtype=bf16),
        torch.empty((512, 64), dtype=bf16),
    )
    larger = torch.empty((520, 136), dtype=bf16)
    # No matrix: the compiled shape under a third axis, one row of it under
    # two (128 elements where the kernel stores 512 rows of them) and its
    # elements as a vector.
    no_matrix = (
        torch.empty((512, 128, 1), dtype=bf16),
        torch.empty((1, 128, 1), dtype=bf16),
        torch.empty((512 * 128,), dtype=bf16),
    )
    shifted = helion.Config.from_dict(
        {
            **_selected_config().config,
            "tcgen05_grouped_worklist_orientation": "mn",
            "tcgen05_grouped_full_allocation_a": True,
            "tcgen05_grouped_d_shift": True,
        }
    )

    def launcher_of(plans: list[dict[str, object]]) -> Callable[..., None]:
        (grouped,) = (
            plan
            for plan in plans
            if plan["kind"] == "tcgen05_grouped_static_persistent"
        )
        (operands,) = (plan for plan in plans if plan["kind"] == "tcgen05_ab_tma")
        (descriptor,) = (plan for plan in plans if plan["kind"] == "tcgen05_d_tma")
        assert "borrowed_d_dtype" not in grouped
        assert operands["input_dtype"] == "cutlass.BFloat16"
        assert descriptor["output_dtype"] == "cutlass.BFloat16"
        positions = {key: grouped[key] for key in ("layout_idx", "lhs_idx", "rhs_idx")}
        positions["d_idx"] = descriptor["d_idx"]
        assert sorted(positions.values()) == [0, 1, 2, 3]

        def launch(**changed: torch.Tensor) -> None:
            tensors = {
                "layout_idx": layout,
                "lhs_idx": a,
                "rhs_idx": weights,
                "d_idx": out,
            }
            arguments = [out] * 4
            for key, tensor in (tensors | changed).items():
                arguments[positions[key]] = tensor
            marshal_grouped_raw_launch(plans, arguments)

        return launch

    with _target():
        bound = _device_offsets_kernel.bind((a, weights, layout))
        plans = wrapper_plans(bound.to_code(_selected_config()))
        shifted_plans = wrapper_plans(bound.to_code(shifted))
        # The device builds the output's descriptor in the one; the other
        # stores through a fixed descriptor with a bounded shift.
        (grouped,) = (
            plan
            for plan in plans
            if plan["kind"] == "tcgen05_grouped_static_persistent"
        )
        (shifted_grouped,) = (
            plan
            for plan in shifted_plans
            if plan["kind"] == "tcgen05_grouped_static_persistent"
        )
        assert grouped["dynamic_d_tensormap"] is True
        assert "bounded_output_shift" not in grouped
        assert shifted_grouped["bounded_output_shift"] is True
        assert "dynamic_d_tensormap" not in shifted_grouped
        launch = launcher_of(plans)
        launch()
        launch(
            lhs_idx=torch.empty_like(a),
            rhs_idx=torch.empty_like(weights),
            d_idx=torch.empty_like(out),
        )
        for changed in (
            {"lhs_idx": torch.empty((511, 128), dtype=bf16)},
            {"lhs_idx": torch.empty((513, 128), dtype=bf16)},
            {"lhs_idx": torch.empty((512, 64), dtype=bf16)},
            {"rhs_idx": torch.empty((7, 128, 128), dtype=bf16)},
            {"rhs_idx": torch.empty((8, 64, 128), dtype=bf16)},
            {"rhs_idx": torch.empty((8, 128, 64), dtype=bf16)},
        ):
            with pytest.raises(
                exc.BackendUnsupported, match="of the shapes it was compiled for"
            ):
                launch(**changed)
        # Each tensor in another element type of the same size, and ``A``
        # in a wider one.
        for changed in (
            {"lhs_idx": a.to(torch.float16)},
            {"lhs_idx": a.to(torch.int16)},
            {"lhs_idx": a.to(torch.float32)},
            {"rhs_idx": weights.to(torch.float16)},
            {"d_idx": out.to(torch.float16)},
        ):
            with pytest.raises(
                exc.BackendUnsupported,
                match="of the element types it was compiled for",
            ):
                launch(**changed)
        # The output of a descriptor that the device builds: the
        # descriptor's validation, the rank among it, then the rows that
        # overlap.
        launch(d_idx=spaced)
        launch(d_idx=larger)
        for refusal, outputs in (
            ("at least the rows and columns", smaller),
            ("16-byte-aligned D base and row stride", off_grid),
            ("requires N-contiguous D", columns_apart),
            ("it launches on an output of two dimensions", no_matrix),
            ("rows that overlap would be stored over each other", overlapping),
        ):
            for d in outputs:
                with pytest.raises(exc.BackendUnsupported, match=refusal):
                    launch(d_idx=d)
        # The output of the fixed descriptor of a bounded output shift.
        launch = launcher_of(shifted_plans)
        launch()
        launch(d_idx=spaced)
        for d in (*smaller, larger, *no_matrix):
            with pytest.raises(
                exc.BackendUnsupported, match="of the shape it was compiled for"
            ):
                launch(d_idx=d)
        for d in unaddressable:
            with pytest.raises(exc.BackendUnsupported, match=_UNADDRESSABLE):
                launch(d_idx=d)


def test_a_raw_relaunch_of_a_worklist_with_two_operand_plans_is_held_too() -> None:
    """A prefix-adaptive worklist holds a second set of operand descriptors
    beside the first: two operand plans of its one matmul, which name the
    same two operands. Its output descriptor is that matmul's all the same,
    so a raw launch holds its output as that of every worklist with a
    bounded output shift: to the compiled shape, to the layout that a
    TensorMap addresses and to the compiled element type. The recipe is
    proposed only where the bounded shift is (``d_shift_proposals``)."""
    require_cute_codegen()
    bf16 = torch.bfloat16
    a = torch.empty((512, 768), dtype=bf16)
    weights = torch.empty((8, 768, 768), dtype=bf16)
    out = torch.empty((512, 768), dtype=bf16)
    layout = torch.tensor([64 * group for group in range(9)])
    with _target(), d_shift_proposals():
        bound = _device_offsets_kernel.bind((a, weights, layout))
        recipe = next(
            seed
            for seed in bound.config_spec.compiler_seed_configs
            if seed.get("tcgen05_grouped_prefix_adaptive_n") is True
        )
        plans = wrapper_plans(bound.to_code(recipe))
    (grouped,) = (
        plan for plan in plans if plan["kind"] == "tcgen05_grouped_static_persistent"
    )
    operands = [plan for plan in plans if plan["kind"] == "tcgen05_ab_tma"]
    (descriptor,) = (plan for plan in plans if plan["kind"] == "tcgen05_d_tma")
    assert grouped["bounded_output_shift"] is True
    assert len(operands) == 2
    assert {(plan["lhs_idx"], plan["rhs_idx"]) for plan in operands} == {
        (grouped["lhs_idx"], grouped["rhs_idx"])
    }
    # A second matmul would name other operands: beside one, the descriptor
    # is not known to be this worklist's.
    find = launcher._tcgen05_grouped_descriptor_plan
    assert find(grouped_raw_launch_kernel(plans, 4)) is descriptor
    second = {"kind": "tcgen05_ab_tma", "lhs_idx": 4, "rhs_idx": 5}
    assert find(grouped_raw_launch_kernel([*plans, second], 6)) is None

    def launch(output: torch.Tensor) -> None:
        arguments = {
            grouped["layout_idx"]: layout,
            grouped["lhs_idx"]: a,
            grouped["rhs_idx"]: weights,
            descriptor["d_idx"]: output,
        }
        marshal_grouped_raw_launch(plans, [arguments[index] for index in range(4)])

    launch(out)
    for other in (
        torch.empty((513, 768), dtype=bf16),
        torch.empty((256, 768), dtype=bf16),
        torch.empty((1, 768, 1), dtype=bf16),
    ):
        with pytest.raises(
            exc.BackendUnsupported, match="of the shape it was compiled for"
        ):
            launch(other)
    for other in (
        torch.empty(511 * 8 + 768, dtype=bf16).as_strided((512, 768), (8, 1)),
        torch.empty((512, 1536), dtype=bf16)[:, ::2],
    ):
        with pytest.raises(exc.BackendUnsupported, match=_UNADDRESSABLE):
            launch(other)
    with pytest.raises(
        exc.BackendUnsupported, match="of the element types it was compiled for"
    ):
        launch(out.to(torch.float16))


def test_a_raw_relaunch_on_one_weights_descriptor_keeps_k_major_weights() -> None:
    """An N,M worklist takes K-major weights and MN-major ones. One with
    ``tcgen05_grouped_full_allocation_a`` addresses the weights of all groups
    through one descriptor over ``[G * N, K]``, built from the two inner
    strides of the launch tensor, and reaches a group at ``g * N`` rows of
    it: the group's matrix in K-major weights, ``g * N`` elements into the
    first group in MN-major ones. The bind gives the descriptor to K-major
    weights alone, and its operand plan stages them along K; a raw launch on
    MN-major weights of the same shape would read the wrong group, and is
    refused for the axis, as the launch of every worklist on weights stored
    along the other one."""
    require_cute_codegen()
    bf16 = torch.bfloat16
    a = torch.empty((512, 128), dtype=bf16)
    weights = torch.empty((4, 256, 128), dtype=bf16)
    out = torch.empty((512, 256), dtype=bf16)
    layout = torch.tensor([128 * group for group in range(5)])
    mn_major = torch.empty((4, 128, 256), dtype=bf16).transpose(1, 2)
    assert mn_major.shape == weights.shape
    assert mn_major.stride() == (256 * 128, 1, 256)
    config = helion.Config.from_dict(
        {**_selected_config().config, "tcgen05_grouped_full_allocation_a": True}
    )
    with _target():
        bound = _device_offsets_kernel.bind((a, weights, layout))
        plans = wrapper_plans(bound.to_code(config))
        (grouped,) = (
            plan
            for plan in plans
            if plan["kind"] == "tcgen05_grouped_static_persistent"
        )
        (operands,) = (plan for plan in plans if plan["kind"] == "tcgen05_ab_tma")
        (descriptor,) = (plan for plan in plans if plan["kind"] == "tcgen05_d_tma")
        assert operands["orientation"] == "nm" and operands["full_allocation_a"] is True
        assert operands.get("a_k_major", True) is True
        assert "borrowed_d_dtype" not in grouped
        positions = {key: grouped[key] for key in ("layout_idx", "lhs_idx", "rhs_idx")}
        positions["d_idx"] = descriptor["d_idx"]
        assert sorted(positions.values()) == [0, 1, 2, 3]

        def launch(new_weights: torch.Tensor) -> None:
            tensors = {
                "layout_idx": layout,
                "lhs_idx": a,
                "rhs_idx": new_weights,
                "d_idx": out,
            }
            arguments = [out] * 4
            for key, tensor in tensors.items():
                arguments[positions[key]] = tensor
            marshal_grouped_raw_launch(plans, arguments)

        launch(weights)
        launch(torch.empty_like(weights))
        with pytest.raises(
            exc.BackendUnsupported,
            match="stored along K, the axis its binding stages",
        ):
            launch(mn_major)


def test_guarded_worklists_name_the_panel_their_tiles_walk() -> None:
    """The order of a group's tiles is free where no tile reads what another
    stores. Placed rows hold that behind the launch guard of both
    destinations and both tables, and a worklist that stores its own rows
    into a caller's output behind the guard of that output, on stored and on
    transposed weights alike: a config may then name the panel the M,N tiles
    walk, and at a panel of every column tile a row tile's column tiles go
    first. The plan emits the guard with the panel, and only with it.
    Destinations that overlap have no guard and are refused the panel, as
    the alternate width is. The policies are neither searched nor seeded;
    transposed weights alone are seeded the plain panel of eight column
    tiles."""
    require_cute_codegen()
    a, weights, ends, routes, owners, first, second = _operands()
    panel = "tcgen05_l2_swizzle_size"
    local = "tcgen05_grouped_panel_local_index"
    selected = "tcgen05_grouped_selected_cta_tile_idx"
    guarded = ["a", "weights", "ends", "first", "routes", "owners", "second"]
    with _target():
        for layout in (weights, _transposed(weights)):
            bound = _placed.bind(
                (a, layout, ends, routes, owners, first, second, "idiom", *_ALONE)
            )
            facts = bound.config_spec.tcgen05
            assert facts.grouped_row_placement
            assert facts.grouped_named_mn_panel_supported
            assert not facts.grouped_device_mn_swizzle_supported
            source = bound.to_code(
                bound.config_spec.normalized_config(_config(192, **{panel: 32}))
            )
            row, column = [
                line.strip() for line in source.splitlines() if local in line
            ][-2:]
            # 512 columns in tiles of 192: three column tiles a row tile.
            assert row == f"{selected}_m = {local} // cutlass.Int32(3)"
            assert column.startswith(f"{selected}_n = {local} % cutlass.Int32(3)")
            assert "_helion_tc_place.store_staged_rows(" in source
            plans = wrapper_plans(source)
            assert plans[0]["kind"] == "helion_mma_dag_alias"
            assert plans[0]["tensor_names"] == guarded
            marshal_grouped_raw_launch(
                plans, (ends, a, layout, first, routes, owners, second)
            )
            with pytest.raises(exc.BackendUnsupported, match="(?i)alias|overlap"):
                marshal_grouped_raw_launch(
                    plans, (ends, a, layout, first, routes, owners, first)
                )
            # The kernel's own order has no panel and needs no guard.
            plain_order = bound.to_code(_config(192))
            assert local not in plain_order
            assert all(
                plan["kind"] != "helion_mma_dag_alias"
                for plan in wrapper_plans(plain_order)
            )
            with pytest.raises(exc.InvalidConfig):
                bound.to_code(_config(192, tcgen05_grouped_l2_swizzle_alternate=2))
            panels = {
                seed.get(panel, 1) for seed in bound.config_spec.compiler_seed_configs
            }
            assert panels == ({1} if layout is weights else {1, 8})
            assert not any(
                "tcgen05_grouped_l2_swizzle_alternate" in seed.config
                for seed in bound.config_spec.compiler_seed_configs
            )
        # Destinations that overlap: no guard, so no panel.
        shared = torch.empty((321, 512), dtype=first.dtype)
        bound = _placed.bind(
            (
                a,
                weights,
                ends,
                routes,
                owners,
                shared[:-1],
                shared[1:],
                "idiom",
                *_ALONE,
            )
        )
        assert not bound.config_spec.tcgen05.grouped_named_mn_panel_supported
        with pytest.raises(exc.InvalidConfig, match="tcgen05_l2_swizzle_size>1"):
            bound.to_code(_config(192, **{panel: 32}))

        # A worklist that stores its own rows into a caller's output.
        rows, stored, offsets, out = (
            torch.empty((768, 256), dtype=torch.bfloat16),
            torch.empty((4, 512, 256), dtype=torch.bfloat16),
            torch.tensor(_PLAIN_ENDS),
            torch.empty((768, 512), dtype=torch.bfloat16),
        )
        for layout in (stored, _transposed(stored)):
            bound = plain.bind((rows, layout, offsets, out))
            facts = bound.config_spec.tcgen05
            assert facts.grouped_named_mn_panel_supported
            config = worklist_config("mn", **{panel: 2})
            source = bound.to_code(bound.config_spec.normalized_config(config))
            assert local in source
            (alias,) = [
                plan
                for plan in wrapper_plans(source)
                if plan["kind"] == "helion_mma_dag_alias"
            ]
            assert alias["stored"] == [False, False, False, True]
            with pytest.raises(exc.InvalidConfig):
                bound.to_code(worklist_config("nm", **{panel: 2}))

        # The pure worklist (an output of its own) needs no guard. On stored
        # weights the panel is one of its searched policies; on transposed
        # ones a config names it and the plain panel of eight column tiles is
        # seeded, and the policies and their seeds stay with stored weights.
        for layout, searched in ((stored, True), (_transposed(stored), False)):
            bound = plain_fresh.bind((rows, layout, offsets))
            facts = bound.config_spec.tcgen05
            assert facts.grouped_named_mn_panel_supported
            assert facts.grouped_device_mn_swizzle_supported is searched
            config = worklist_config("mn", **{panel: 2})
            source = bound.to_code(bound.config_spec.normalized_config(config))
            assert local in source
            assert all(
                plan["kind"] != "helion_mma_dag_alias" for plan in wrapper_plans(source)
            )
            if not searched:
                assert "cute.nvgpu.OperandMajorMode.MN" in source
                seeds = bound.config_spec.compiler_seed_configs
                assert {seed.get(panel, 1) for seed in seeds} == {1, 8}
                assert not any(
                    "tcgen05_grouped_l2_swizzle_alternate" in seed.config
                    or "tcgen05_grouped_full_allocation_a" in seed.config
                    for seed in seeds
                    if seed.get("tcgen05_grouped_worklist_orientation") == "mn"
                )
                with pytest.raises(exc.InvalidConfig):
                    bound.to_code(
                        worklist_config("mn", tcgen05_grouped_l2_swizzle_alternate=2)
                    )


def test_tall_placed_groups_are_seeded_panels_with_mixed_rows() -> None:
    """A placed worklist stores a group's rows in runs of one destination,
    and a panel runs them in that order. Where the groups average eight
    256-row tiles or more, every 256-row tile gets one seed in panels of
    eight column tiles whose row tiles come from the two halves of a group in
    turn, at the ring of the tile's leader, on stored and on transposed
    weights; shorter groups keep their seeds. The search samples the order
    with the panel, a sample without a panel drops it, and the seed renders
    the placed store behind the panel's guard."""
    require_cute_codegen()
    mixed = grouped_panel_raster.GROUPED_MIXED_ROWS_KEY
    panel = "tcgen05_l2_swizzle_size"
    fields = (
        "tcgen05_grouped_worklist_source_m_tile",
        "tcgen05_grouped_worklist_mma_n",
        "tcgen05_ab_stages",
        "tcgen05_cluster_n",
        panel,
    )
    # (tile rows, tile columns, operand ring) of the 256-row leaders; a
    # 224-column tile of transposed 2-byte weights is not seeded.
    leaders = {
        False: [(256, 128, 9), (256, 192, 7), (256, 224, 7), (256, 256, 6)],
        True: [(256, 128, 9), (256, 192, 7), (256, 256, 6)],
    }
    with _target():
        for transposed in (False, True):
            for rows in (8 * 256 * 4, 7 * 256 * 4):
                a, weights, *tables = _operands(rows=rows, route_rows=rows)
                if transposed:
                    weights = _transposed(weights)
                bound = _placed.bind((a, weights, *tables, "idiom", *_ALONE))
                spec = bound.config_spec
                seeds = [seed for seed in spec.compiler_seed_configs if seed.get(mixed)]
                if rows < 8 * 256 * 4:
                    assert not seeds
                    continue
                assert [tuple(seed[field] for field in fields) for seed in seeds] == [
                    (*leader, 1, 8) for leader in leaders[transposed]
                ]
                # the same tile's first seed, in the mixed panels
                for seed in seeds:
                    leader = next(
                        other
                        for other in spec.compiler_seed_configs
                        if all(other[f] == seed[f] for f in fields[:2])
                    )
                    assert seed.config == leader.config | {panel: 8, mixed: True}
                assert isinstance(spec._flat_fields()[mixed], BooleanFragment)
                generation = spec.create_config_generation()
                kept = generation.unflatten(generation.flatten(seeds[0]))
                assert kept[panel] == 8 and kept[mixed] is True
                dropped = generation.unflatten(
                    generation.flatten(
                        helion.Config.from_dict(seeds[0].config | {panel: 1})
                    )
                )
                assert mixed not in dropped.config
                source = bound.to_code(seeds[0])
                assert "tcgen05_grouped_mixed_m_clusters" in source
                assert "_helion_tc_place.store_staged_rows(" in source
                assert wrapper_plans(source)[0]["kind"] == "helion_mma_dag_alias"
                with pytest.raises(exc.InvalidConfig, match=mixed):
                    bound.to_code(_config(192, **{mixed: True}))
                # One device does not see what the order changes (the rows it
                # would wait for are stored elsewhere), so a kernel states the
                # panel and the order for every candidate of its search: each
                # worklist start then carries both, the tile's leader among
                # them, and the fragment default (the kernel's generic
                # lowering, which has no panel) still decodes, without them.
                stated = spec.create_config_generation(
                    overrides={panel: 8, mixed: True}
                )
                starts = [config for _, config in stated.seed_flat_config_pairs()]
                worklists = [
                    start
                    for start in starts
                    if start.get("tcgen05_grouped_mode") == "worklist_nm"
                ]
                assert worklists and len(worklists) == len(starts)
                assert all(
                    start[panel] == 8 and start[mixed] is True for start in worklists
                )
                ((_, own),) = stated.user_seed_flat_config_pairs([seeds[0]])
                assert own in starts
                default = stated.unflatten(stated.default_flat())
                assert default.get("tcgen05_grouped_mode") is None
                assert mixed not in default.config
        # The lowering takes a panel inside the index domain of its raster,
        # rows times columns in a signed 32-bit integer, and the rows of a
        # placement are bounded by nothing else (its destinations have their
        # own row count). One row tile past the domain the binding keeps its
        # seeds in the worklist's order and gets none in panels.
        for rows, paneled in ((131072, True), (262144, False)):
            a, weights, *tables = _operands(rows=rows, route_rows=rows, n=8192)
            for layout in (weights, _transposed(weights)):
                bound = _placed.bind((a, layout, *tables, "idiom", *_ALONE))
                assert bound.config_spec.tcgen05.grouped_named_mn_panel_supported
                seeds = bound.config_spec.compiler_seed_configs
                assert any(seed.get(mixed) for seed in seeds) is paneled
                assert any(seed.get(panel, 1) > 1 for seed in seeds) is paneled
                assert any(
                    seed.get("tcgen05_grouped_worklist_orientation") == "mn"
                    for seed in seeds
                )
                if not paneled:
                    with pytest.raises(exc.BackendUnsupported, match="Int32"):
                        bound.to_code(_config(256, **{panel: 8}))
                # A search's samples stay inside the same domain: one that
                # names a panel past it is repaired to the worklist's order,
                # and the row order of the panel goes with it.
                generation = bound.config_spec.create_config_generation()
                start = next(
                    seed
                    for seed in seeds
                    if seed.get("tcgen05_grouped_worklist_orientation") == "mn"
                )
                sample = generation.unflatten(
                    generation.flatten(
                        helion.Config.from_dict(start.config | {panel: 8, mixed: True})
                    )
                )
                assert sample.get("tcgen05_grouped_worklist_orientation") == "mn"
                assert sample.get(panel, 1) == (8 if paneled else 1)
                assert sample.get(mixed, False) is paneled
        # Destinations that overlap have no guard: no panel, and no order.
        a, weights, ends, routes, owners, first, _ = _operands()
        shared = torch.empty((321, 512), dtype=first.dtype)
        bound = _placed.bind(
            (
                a,
                weights,
                ends,
                routes,
                owners,
                shared[:-1],
                shared[1:],
                "idiom",
                *_ALONE,
            )
        )
        with pytest.raises(exc.InvalidConfig):
            bound.to_code(_config(192, **{panel: 32, mixed: True}))


def _tables(
    groups: list[tuple[int, int]], *, slots: int, route_rows: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor, dict[tuple[int, int], int]]:
    """Routes and owners with every kind of row, and the code of each row
    that is stored, for groups given by their first row and the row past
    their last. A live row has no route, a code out of range, a slot that
    names nobody, a slot that names another row, or its own slot; the three
    rows past a group's end have a route and an owner that would land if
    they were read."""
    generator = torch.Generator().manual_seed(seed)
    codes = iter(torch.randperm(2 * slots, generator=generator).tolist())
    routes = torch.full((len(groups), route_rows), -1, dtype=torch.int32)
    owners = torch.full((2, slots), -1, dtype=torch.int32)
    stored = {}
    for g, (lo, hi) in enumerate(groups):
        for m in range(min(hi - lo + 3, route_rows)):
            live = m < hi - lo
            kind = (g * 7 + m * 13) % 23 if live else 23
            if kind == 0:
                continue
            code = next(codes)
            routes[g, m] = code + 2 * slots if kind == 1 else code
            if kind == 3:
                owners[code // slots, code % slots] = g * route_rows + m + 1
            elif kind > 3:
                owners[code // slots, code % slots] = g * route_rows + m
                if live:
                    stored[g, m] = code
    return routes, owners, stored


# Offsets of five entries: empty, one-row, tile-straddling and full groups,
# a group that starts five rows ahead of ``a``, and groups behind ``a``: one
# that runs 44 rows past its last row and one of 40 rows wholly behind it.
# The last layout leaves 32 bits: the source narrows a start and a size
# where they meet its 32-bit row indices, which makes it the groups of the
# second layout (a difference of 2**32 is no row, one of 2**32 + 167 is 167).
_OFFSETS = (
    _ENDS,
    [0, 33, 33, 34, 201],
    [0] * 5,
    [0, 64, 128, 192, 256],
    [17, 17, 150, 150, 256],
    [-5, 60, 60, 61, 256],
    [200, 230, 230, 300, 340],
    [2**32, 2**32 + 33, 2**33 + 33, 2**33 + 34, 3 * 2**32 + 201],
)
# Sizes of 32 bits: the first four layouts above; then a negative size,
# which puts the next group five rows ahead of ``a``, two sizes whose sum
# leaves 32 bits, so that the third group starts at row 0 again as the
# source's own sum does, and groups behind ``a``: one that runs 14 rows past
# its last row and one of 300 rows wholly behind it, of which the source's
# row loop has 256.
_SIZES = (
    [0, 1, 76, 116],
    [33, 0, 1, 167],
    [0] * 4,
    [64] * 4,
    [-5, 65, 0, 196],
    [-(2**31), -(2**31), 2, 0],
    [250, 20, 0, 300],
)
# Offsets of a source that clamps a group's start at row 0 and takes the
# rows in front of it from the group's size: a negative start, groups behind
# ``a``, and two layouts that leave 32 bits. The clamps run on the 64 bits
# and their results are narrowed where they meet the 32-bit row indices: a
# start of 2**32 - 3 is positive, so it is not clamped, and lies three rows
# ahead of ``a`` (bit 31 of the narrowed start is set), which the placed
# store's row shift counts; a start of -(2**32) + 5 is clamped to row 0; one
# of 2**32 + 2**31 lies wholly ahead of ``a``.
_CLAMPED = (
    _ENDS,
    [-5, 60, 60, 61, 256],
    [200, 230, 230, 300, 340],
    [2**32 - 3, 2**32 + 20, 2**33 + 250, 2**33 + 262, -(2**32) + 300],
    [-(2**32) + 5, 2**32 + 9, 2**32 + 9, 2**31 + 2**32, 2**31 + 2**32 + 3],
)


def _wrapped(value: int) -> int:
    return (value + 2**31) % 2**32 - 2**31


def _owned_rows(
    a: torch.Tensor,
    weights: torch.Tensor,
    groups: list[tuple[int, int]],
    stored: dict[tuple[int, int], int],
    slots: int,
) -> torch.Tensor:
    """Both destinations as the source leaves them: each row of ``stored``
    (``_tables``) at its owner, and the sentinel everywhere else."""
    expected = torch.full(
        (2, slots, weights.size(1)), _SENTINEL, dtype=a.dtype, device=a.device
    )
    for (g, m), code in stored.items():
        row = groups[g][0] + m
        if row < 0:
            # ahead of ``a``: an index out of range in the source
            # (KNOWN_GAPS.md, ``index-tensor-out-of-bounds``: the compiled
            # source reads the memory in front of ``a`` there, reference
            # mode's masked load reads zeros); the worklist does not store
            # the row
            continue
        # behind the last row of ``a`` the source's masked gather reads
        # zeros, and their result is stored
        expected[code // slots, code % slots] = (
            (a[row].float() @ weights[g].float().T).to(a.dtype)
            if row < a.size(0)
            else 0.0
        )
    return expected


def _blackwell_device() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")


# 12 cases: a whole last tile, a partial last tile (192 columns on 512),
# routes wider than the packed rows, the 256-row source tile (224 columns:
# a 64-column last tile), two column tiles to a cluster, the immutable
# inputs on whole column tiles (flat weights) and with a feature tail (the
# rank-3 weights), a layout of split sizes (the others read offsets),
# offsets whose start the source clamps (the placed store then counts rows
# ahead of ``a`` only where the layout is wider than the row indices), the
# tiles in panels (two of the four column tiles a panel, and one panel of
# every column tile with the immutable inputs), and the deepest operand ring
# beside the staged subtile (ten stages of 128 rows by 224 columns, 2,304
# bytes under the capacity of a CTA: a footprint priced too low does not
# launch).
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("width", "route_rows", "override", "form"),
    [
        (128, 256, {}, "idiom"),
        (192, 256, {}, "idiom"),
        (128, 320, {}, "idiom"),
        (224, 256, {"tcgen05_grouped_worklist_source_m_tile": 256}, "idiom"),
        (128, 256, {"tcgen05_cluster_n": 2}, "idiom"),
        (128, 256, {"tcgen05_grouped_full_allocation_a": True}, "idiom"),
        (192, 256, {"tcgen05_grouped_full_allocation_a": True}, "idiom"),
        (128, 256, {}, "split_sizes"),
        (128, 256, {}, "clamped_start"),
        (128, 256, {"tcgen05_l2_swizzle_size": 2}, "idiom"),
        (
            192,
            256,
            {"tcgen05_l2_swizzle_size": 32, "tcgen05_grouped_full_allocation_a": True},
            "idiom",
        ),
        (224, 256, {"tcgen05_ab_stages": 10}, "idiom"),
    ],
)
def test_placed_rows_land_at_their_owners_on_device(
    width: int, route_rows: int, override: dict[str, object], form: str
) -> None:
    _check_placed_rows_on_device(width, route_rows, override, form, transposed=False)


# 6 cases, the tiles and clusters of the cases above on weights that are the
# transposed view of stored ones: a partial last column tile, the 256-row
# source tile, two column tiles to a cluster, routes wider than the packed
# rows, and the tiles in panels: one panel of every column tile, and two of
# the three column tiles a panel under the 256-row source tile. (The
# immutable descriptors are those of K-major weights.)
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("width", "route_rows", "override"),
    [
        (192, 256, {}),
        (224, 256, {"tcgen05_grouped_worklist_source_m_tile": 256}),
        (128, 256, {"tcgen05_cluster_n": 2}),
        (128, 320, {}),
        (192, 256, {"tcgen05_l2_swizzle_size": 32}),
        (
            224,
            256,
            {
                "tcgen05_grouped_worklist_source_m_tile": 256,
                "tcgen05_l2_swizzle_size": 2,
            },
        ),
    ],
)
def test_placed_rows_of_transposed_weights_land_at_their_owners_on_device(
    width: int, route_rows: int, override: dict[str, object]
) -> None:
    _check_placed_rows_on_device(width, route_rows, override, transposed=True)


# 2 cases: the row tiles of groups three and four tiles tall, which a panel
# takes from the two halves of a group in turn: one panel of every column
# tile on stored weights, two panels (two column tiles and one) on
# transposed ones.
@pytest.mark.cuda
@pytest.mark.parametrize(("transposed", "panel"), [(False, 32), (True, 2)])
def test_placed_rows_of_mixed_panels_land_at_their_owners_on_device(
    transposed: bool, panel: int
) -> None:
    _check_placed_rows_on_device(
        192,
        512,
        {
            "tcgen05_l2_swizzle_size": panel,
            grouped_panel_raster.GROUPED_MIXED_ROWS_KEY: True,
        },
        transposed=transposed,
        rows=512,
        layouts=_TALL_GROUPS,
    )


# Offsets of 512 packed rows whose groups are three and four 128-row tiles
# tall (385, 449 and 295 rows), beside empty, one-row and shorter ones, and
# groups behind ``a``: one of four row tiles that runs 188 rows past its
# last row and one of 150 rows wholly behind it.
_TALL_GROUPS = (
    [0, 0, 1, 386, 512],
    [0, 449, 449, 450, 512],
    [0] * 5,
    [5, 5, 300, 300, 512],
    [300, 300, 700, 700, 850],
)


def _check_placed_rows_on_device(
    width: int,
    route_rows: int,
    override: dict[str, object],
    form: str = "idiom",
    *,
    transposed: bool,
    rows: int = 256,
    layouts: tuple[list[int], ...] | None = None,
) -> None:
    _blackwell_device()
    slots, n = 320, 512
    kernel = helion.kernel(
        _placed.fn,
        backend="cute",
        static_shapes=True,
        index_dtype=torch.int32,
        config=_config(width, **override),
    )
    a = torch.randint(-2, 3, (rows, 256), device=DEVICE).bfloat16()
    weights = torch.randint(-2, 3, (4, n, 256), device=DEVICE).bfloat16()
    if transposed:
        weights = _transposed(weights)
    split = form == "split_sizes"
    if layouts is None:
        layouts = {"split_sizes": _SIZES, "clamped_start": _CLAMPED}.get(form, _OFFSETS)
    ends = torch.tensor(
        layouts[0], dtype=torch.int32 if split else torch.int64, device=DEVICE
    )
    routes = torch.full((4, route_rows), -1, dtype=torch.int32, device=DEVICE)
    owners = torch.full((2, slots), -1, dtype=torch.int32, device=DEVICE)
    first, second = (
        torch.full((slots, n), _SENTINEL, dtype=a.dtype, device=DEVICE)
        for _ in range(2)
    )
    kernel(a, weights, ends, routes, owners, first, second, form, *_ALONE)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kernel(a, weights, ends, routes, owners, first, second, form, *_ALONE)
    # the tables change between replays as the layout does
    for seed, layout in enumerate(layouts):
        if split:
            # the source adds the sizes ahead of a group in 32 bits
            starts = [_wrapped(sum(layout[:g])) for g in range(4)]
            groups = [
                (start, start + size)
                for start, size in zip(starts, layout, strict=True)
            ]
        elif form == "clamped_start":
            # the source clamps in the layout's 64 bits and narrows the results
            groups = []
            for lo, hi in pairwise(layout):
                start = _wrapped(max(lo, 0))
                size = _wrapped(max(max(hi - lo, 0) + min(lo, 0), 0))
                groups.append((start, start + size))
        else:
            # the source narrows a 64-bit start and a size to its row indices
            groups = [
                (_wrapped(lo), _wrapped(lo) + _wrapped(hi - lo))
                for lo, hi in pairwise(layout)
            ]
        new_routes, new_owners, stored = _tables(
            groups, slots=slots, route_rows=route_rows, seed=seed
        )
        ends.copy_(torch.tensor(layout, dtype=ends.dtype, device=DEVICE))
        routes.copy_(new_routes)
        owners.copy_(new_owners)
        a.neg_()
        expected = _owned_rows(a, weights, groups, stored, slots)
        first.fill_(_SENTINEL)
        second.fill_(_SENTINEL)
        graph.replay()
        torch.testing.assert_close(first, expected[0], rtol=0, atol=0)
        torch.testing.assert_close(second, expected[1], rtol=0, atol=0)
        assert len(stored) > 0 or not any(layout)


# The rows behind the packed operand, where the pages behind it show what a
# launch touched (``helion._testing.cuda_page_touch``).
# (tile columns, config, transposed weights): the row map of each group and
# the immutable one, and both again as the tall groups of a placement run
# them, in panels of column tiles with the row tiles in the mixed order: the
# map of each group on transposed weights, the immutable one on stored ones.
_BEHIND_CASES: dict[str, tuple[int, dict[str, object], bool]] = {
    "group_maps": (128, {}, False),
    "immutable": (128, {"tcgen05_grouped_full_allocation_a": True}, False),
    "mixed_transposed": (
        192,
        {
            "tcgen05_l2_swizzle_size": 2,
            grouped_panel_raster.GROUPED_MIXED_ROWS_KEY: True,
        },
        True,
    ),
    "mixed_immutable": (
        192,
        {
            "tcgen05_l2_swizzle_size": 32,
            grouped_panel_raster.GROUPED_MIXED_ROWS_KEY: True,
            "tcgen05_grouped_full_allocation_a": True,
        },
        False,
    ),
}


@pytest.mark.cuda
@pytest.mark.parametrize("case", sorted(_BEHIND_CASES))
def test_cuda_rows_behind_the_operand_are_stored_from_zeros(
    case: str, record_property: Callable[[str, object], None]
) -> None:
    """``a`` (16 MiB) ends where a block of managed memory ends, and a page
    behind it that a launch touches is seen. Each layout has a group inside
    ``a``, a group that runs past its last row and a group wholly behind it,
    short ones and ones of four row tiles; a row behind the last row of ``a``
    is stored as the result of zeros, and no launch touches a page there.
    The pages the launches took are recorded with the test's result."""
    _blackwell_device()
    width, override, transposed = _BEHIND_CASES[case]
    rows, slots, n = 32768, 1024, 512
    packed = torch.randint(-2, 3, (rows, 256)).bfloat16()
    weights = torch.randint(-2, 3, (4, n, 256), device=DEVICE).bfloat16()
    if transposed:
        weights = _transposed(weights)
    layouts = (
        [rows - 300, rows - 100, rows + 60, rows + 60, rows + 200],
        [rows - 700, rows - 300, rows + 200, rows + 200, rows + 700],
        [rows - 1, rows, rows + 1, rows + 129, rows + 385],
    )
    tail = rows - 1024
    host_rows, host_weights = packed[tail:].float(), weights.cpu().float()
    ends = torch.tensor([0, 1, 2, 3, 4], device=DEVICE)
    routes = torch.full((4, rows), -1, dtype=torch.int32, device=DEVICE)
    owners = torch.full((2, slots), -1, dtype=torch.int32, device=DEVICE)
    first, second = (
        torch.full((slots, n), _SENTINEL, dtype=packed.dtype, device=DEVICE)
        for _ in range(2)
    )
    kernel = helion.kernel(
        _placed.fn,
        backend="cute",
        static_shapes=True,
        index_dtype=torch.int32,
        config=_config(width, **override),
    )
    with tensor_at_block_end(packed.shape, packed.dtype) as block:
        block.write(packed)
        a = block.tensor
        # Compile, with every group inside ``a``; one observation then takes
        # the launches of every layout.
        kernel(a, weights, ends, routes, owners, first, second, "idiom", *_ALONE)
        block.reset()
        for seed, offsets in enumerate(layouts):
            groups = list(pairwise(offsets))
            new_routes, new_owners, stored = _tables(
                groups, slots=slots, route_rows=rows, seed=seed
            )
            expected = torch.full((2, slots, n), _SENTINEL, dtype=packed.dtype)
            for (g, m), code in stored.items():
                row = groups[g][0] + m
                expected[code // slots, code % slots] = (
                    (host_rows[row - tail] @ host_weights[g].T).to(packed.dtype)
                    if row < rows
                    else 0.0
                )
            assert any(groups[g][0] + m >= rows for g, m in stored)
            ends.copy_(torch.tensor(offsets))
            routes.copy_(new_routes)
            owners.copy_(new_owners)
            first.fill_(_SENTINEL)
            second.fill_(_SENTINEL)
            kernel(a, weights, ends, routes, owners, first, second, "idiom", *_ALONE)
            assert torch.equal(first.cpu(), expected[0]), (case, offsets)
            assert torch.equal(second.cpu(), expected[1]), (case, offsets)
        touches = block.touches()
    record_property("operand_pages_touched", touches.tensor_pages)
    record_property("pages_touched_behind_operand", touches.past_end_pages)
    record_property("bytes_reached_behind_operand", touches.past_end_reach)
    # The launches ran and their rows are right. A page touched behind the
    # operand fails wherever it is seen; that none was touched is proved
    # only where the launches' reads of the operand were seen.
    assert touches.past_end_pages == 0, (
        f"read up to {touches.past_end_reach} bytes behind the packed operand"
    )
    if not touches.observable:
        pytest.skip("the kernel's page touches are not observable here")


# The words of the N,M worklist on the transposed weights of
# ``_plain_operands``, which that worklist has always taken: one launch for
# the M,N cases below.
_NM_WORDS: list[torch.Tensor] = []
_PLAIN_ENDS = [0, 0, 301, 525, 700]


def _plain_operands() -> tuple[torch.Tensor, ...]:
    generator = torch.Generator(device=DEVICE).manual_seed(19)
    a = torch.randn((768, 256), generator=generator, device=DEVICE).bfloat16()
    stored = torch.randn((4, 256, 512), generator=generator, device=DEVICE).bfloat16()
    return a, stored.transpose(1, 2), torch.tensor(_PLAIN_ENDS, device=DEVICE)


def _plain_words(config: helion.Config) -> torch.Tensor:
    a, weights, ends = _plain_operands()
    out = torch.full((768, 512), _SENTINEL, dtype=a.dtype, device=DEVICE)
    # 32-bit row indices named: no bind is held under 64-bit ones, and an
    # M,N worklist on transposed weights is offered to a held bind alone.
    kernel = helion.kernel(
        plain.fn,
        backend="cute",
        static_shapes=True,
        index_dtype=torch.int32,
        config=config,
    )
    kernel(a, weights, ends, out)
    torch.cuda.synchronize()
    return out


# 6 cases: the 256-row source tile with a 64-column last tile, the 128-row
# one with a partial last column tile, two column tiles to a cluster, the
# first two in panels (the caller's output behind the launch guard): two of
# the three column tiles a panel, and one panel of every column tile, and the
# last with its row tiles in the mixed order (a group of three row tiles).
@pytest.mark.cuda
@pytest.mark.parametrize(
    "override",
    [
        {},
        {
            "tcgen05_grouped_worklist_source_m_tile": 128,
            "tcgen05_grouped_worklist_mma_n": 192,
        },
        {
            "tcgen05_grouped_worklist_source_m_tile": 128,
            "tcgen05_grouped_worklist_mma_n": 128,
            "tcgen05_cluster_n": 2,
        },
        {"tcgen05_l2_swizzle_size": 2},
        {
            "tcgen05_grouped_worklist_source_m_tile": 128,
            "tcgen05_grouped_worklist_mma_n": 192,
            "tcgen05_l2_swizzle_size": 32,
        },
        {
            "tcgen05_grouped_worklist_source_m_tile": 128,
            "tcgen05_grouped_worklist_mma_n": 192,
            "tcgen05_l2_swizzle_size": 32,
            grouped_panel_raster.GROUPED_MIXED_ROWS_KEY: True,
        },
    ],
)
def test_mn_worklist_contracts_transposed_weights_on_device(
    override: dict[str, object],
) -> None:
    """The M,N worklist that stores its own rows reads the transposed view
    of stored weights as the N,M worklist does: every element accumulates
    over the same reduction steps, so the words are equal, for an empty
    group, groups shorter and longer than a row tile and rows past the last
    group, which stay as they were."""
    _blackwell_device()
    if not _NM_WORDS:
        _NM_WORDS.append(_plain_words(worklist_config("nm")))
    (reference,) = _NM_WORDS
    a, weights, _ = _plain_operands()
    live = _PLAIN_ENDS[-1]
    expected = torch.cat(
        [
            a[lo:hi].float() @ weights[g].float().T
            for g, (lo, hi) in enumerate(pairwise(_PLAIN_ENDS))
        ]
    )
    torch.testing.assert_close(reference[:live].float(), expected, rtol=2e-2, atol=0.3)
    assert (reference[live:] == _SENTINEL).all()
    words = _plain_words(worklist_config("mn", **override))
    assert torch.equal(words.view(torch.int16), reference.view(torch.int16))


# 2 cases: two of the three column tiles a panel, and one panel of every
# column tile.
@pytest.mark.cuda
@pytest.mark.parametrize("panel", [2, 32])
def test_pure_mn_worklist_walks_panels_on_transposed_weights_on_device(
    panel: int,
) -> None:
    """The worklist with an output of its own walks its tiles in panels on
    transposed weights too: the live rows hold the words of the N,M
    worklist."""
    _blackwell_device()
    if not _NM_WORDS:
        _NM_WORDS.append(_plain_words(worklist_config("nm")))
    (reference,) = _NM_WORDS
    a, weights, ends = _plain_operands()
    live = _PLAIN_ENDS[-1]
    kernel = helion.kernel(
        plain_fresh.fn,
        backend="cute",
        static_shapes=True,
        index_dtype=torch.int32,
        config=worklist_config("mn", tcgen05_l2_swizzle_size=panel),
    )
    out = kernel(a, weights, ends)
    torch.cuda.synchronize()
    assert torch.equal(out[:live].view(torch.int16), reference[:live].view(torch.int16))
