"""Grid vector-loop sinking for serial reductions (``cute_vloop_sink``).

A column sum (``acc += torch.sum(x[tile_m, tile_n], dim=0)`` with the vector
along the grid axis ``tile_n``) used to run its constexpr V-loop OUTSIDE the
serial row loops: every thread walked its row strip V times with 2-byte
scalar loads and paid V cross-thread combines per row tile.  With
``cute_vloop_sink`` the V-loop is distributed over the body and interchanged
with the loops: one V-wide vector load per row, V register accumulators, one
fragment grouped combine per row tile, strength-reduced row addressing and an
optional load-first unroll of the row lane loop (``cute_lane_unroll``).

CPU code generation first; the GPU tests at the end run the kernels.
"""

from __future__ import annotations

import ast
import builtins
from contextlib import ExitStack
from contextlib import contextmanager
import functools
import json
import re
from types import ModuleType
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import cast
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.ast_read_writes import ReadWrites
from helion._compiler.autotuner_heuristics import compiler_seed_specialization_facts
from helion._compiler.backend import Backend
from helion._compiler.compile_environment import HELION_STATIC_DIMS_ATTR
from helion._compiler.cute import device_state
from helion._compiler.cute import kernel_generators
from helion._compiler.cute import sink_vector_loops
from helion._compiler.cute.autotune.heuristics.cute import CuteColumnReductionHeuristic
from helion._compiler.cute.autotune.heuristics.cute import CuteRegisterTileHeuristic
from helion._compiler.cute.autotune.heuristics.cute import (
    CuteSplitColumnReductionHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute import CuteStridedReductionHeuristic
from helion._compiler.cute.autotune.heuristics.cute_nest_storage import (
    accesses_traced_tensors,
)
from helion._compiler.cute.autotune.search_surface import CUTE_EVICTION_POLICIES
from helion._compiler.cute.cache_hint_forms import L1_PRIORITY_QUALIFIERS
from helion._compiler.cute.cache_policy_loads import CachePolicy
from helion._compiler.cute.cutedsl_compat import readonly_packet_load_supported
from helion._compiler.cute.fuse_fma import fuse_fma
from helion._compiler.cute.lane_loops import root_passes
from helion._compiler.cute.lane_loops.placement import ATOMIC_SWEEP_LANES
from helion._compiler.cute.lane_loops.split import split_atomic_sweeps
from helion._compiler.cute.packet_access import match_packet_access
from helion._compiler.cute.sink_vector_loops import VloopSinkNotApplied
from helion._compiler.cute.state import CuteRootPlans
from helion._compiler.cute.state import cute_env_state
from helion._compiler.reduction_strategy import LoopedReductionStrategy
from helion._hardware import HardwareInfo
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import cpu_render_target
from helion._testing import import_example
from helion._testing import onlyBackends
from helion._testing import patch_target_facts
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import multi_shape_fingerprint
from helion._testing.cute_thread_model import execute_thread_program
from helion._testing.cute_vloop_sink_kernels import FRAGMENT_REDUCE
from helion._testing.cute_vloop_sink_kernels import TWO_STAGE_REDUCE
from helion._testing.cute_vloop_sink_kernels import _sink_config
from helion._testing.cute_vloop_sink_kernels import col_reduce_max_dynamic
from helion._testing.cute_vloop_sink_kernels import (
    col_reduce_sum_atomic_then_load_static,
)
from helion._testing.cute_vloop_sink_kernels import col_reduce_sum_dynamic
from helion._testing.cute_vloop_sink_kernels import col_reduce_sum_from8_dynamic
from helion._testing.cute_vloop_sink_kernels import col_reduce_sum_from8_static
from helion._testing.cute_vloop_sink_kernels import (
    col_reduce_sum_gather_then_atomic_static,
)
from helion._testing.cute_vloop_sink_kernels import col_reduce_sum_lower_triangle_static
from helion._testing.cute_vloop_sink_kernels import col_reduce_sum_pair_dynamic
from helion._testing.cute_vloop_sink_kernels import col_reduce_sum_pair_static
from helion._testing.cute_vloop_sink_kernels import col_reduce_sum_rescaled_const_static
from helion._testing.cute_vloop_sink_kernels import col_reduce_sum_rescaled_dynamic
from helion._testing.cute_vloop_sink_kernels import col_reduce_sum_rescaled_static
from helion._testing.cute_vloop_sink_kernels import col_reduce_sum_static
from helion._testing.cute_vloop_sink_kernels import col_reduce_sum_with_policy_dynamic
from helion._testing.cute_vloop_sink_kernels import col_weighted_mean_dynamic
from helion._testing.cute_vloop_sink_kernels import col_weighted_mean_static
from helion._testing.split_reduction_kernels import batched_column_sum
from helion._testing.split_reduction_kernels import broadcast_sum_matmul
from helion.autotuner import LFBOTreeSearch
from helion.autotuner.aot_cache import AOTAutotuneCache
import helion.language as hl
from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, pytest.mark.usefixtures("seeds_by_structure")]

rms_norm_fwd = import_example("rms_norm").rms_norm_fwd
softmax = import_example("softmax").softmax

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence
    from pathlib import Path

    from helion._compiler.generate_ast import GenerateAST
    from helion.autotuner.config_spec import ConfigSpec

cutlass = pytest.importorskip("cutlass")


@pytest.fixture
def cpu_only() -> Iterator[None]:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        yield


def _cpu_code(
    kernel: helion.Kernel, args: tuple[torch.Tensor, ...], **config: object
) -> str:
    bound = cpu_bind(kernel, args)
    return bound.to_code(
        bound.config_spec.normalized_config(helion.Config.from_dict(dict(config)))
    )


def _loop(code: str, target: str) -> ast.For:
    """The (unique) ``for <target> in ...`` loop of the generated kernel."""
    loops = [
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == target
    ]
    assert len(loops) == 1, f"{len(loops)} loops over {target}"
    return loops[0]


def _vector_loads(body: list[ast.stmt]) -> list[ast.stmt]:
    """The packet loads of ``body``: plain ``cute.arch.load`` or, under a
    guard, the predicated ``_cute_load_v*b_if`` helpers."""
    return [
        stmt
        for stmt in body
        if isinstance(stmt, ast.Assign)
        and (
            "cute.arch.load(" in ast.unparse(stmt)
            or "_cute_load_v" in ast.unparse(stmt)
        )
        and "ir.VectorType.get(" in ast.unparse(stmt)
    ]


def _kernel_def(code: str) -> ast.FunctionDef:
    module = ast.parse(code)
    (kernel,) = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    ]
    return kernel


def _assert_defined_before_use(code: str) -> None:
    """Every name the kernel reads was assigned earlier in program order (each
    loop body walked once): no hoisted statement outran its operands."""
    module = ast.parse(code)
    kernel = _kernel_def(code)
    defined = set(dir(builtins)) | {arg.arg for arg in kernel.args.args}
    for node in module.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            defined |= {alias.asname or alias.name for alias in node.names}
        elif isinstance(node, ast.Assign):
            defined |= set(ReadWrites.from_ast(node).writes)

    def visit(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.For):
                assert not set(ReadWrites.from_ast(stmt.iter).reads) - defined
                assert isinstance(stmt.target, ast.Name)
                defined.add(stmt.target.id)
                visit(stmt.body)
            elif isinstance(stmt, ast.If):
                assert not set(ReadWrites.from_ast(stmt.test).reads) - defined
                visit(stmt.body)
                visit(stmt.orelse)
            else:
                rw = ReadWrites.from_ast(stmt)
                undefined = set(rw.reads) - defined
                assert not undefined, (
                    f"{sorted(undefined)} read before assignment in {ast.unparse(stmt)}"
                )
                defined.update(rw.writes)

    visit(kernel.body)


def _scalar_carried_updates_in_vloops(code: str) -> list[str]:
    """Plain-name assignments inside a constexpr V-loop that read their own
    target: a V-invariant accumulator that would be updated V times."""
    found: list[str] = []
    for loop in ast.walk(ast.parse(code)):
        if not (
            isinstance(loop, ast.For)
            and "cutlass.range_constexpr" in ast.unparse(loop.iter)
        ):
            continue
        for stmt in loop.body:
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and stmt.targets[0].id in ReadWrites.from_ast(stmt.value).reads
            ):
                found.append(ast.unparse(stmt))
    return found


def _both(
    kernel: helion.Kernel, args: tuple[torch.Tensor, ...], **config: object
) -> str:
    """The knob-on code, asserted byte-identical to the knob-off code."""
    on = _cpu_code(kernel, args, **{**config, "cute_vloop_sink": True})
    off = _cpu_code(kernel, args, **{**config, "cute_vloop_sink": False})
    assert on == off
    assert "_vsink" not in on
    return on


def test_column_sum_sinks_the_vector_loop_into_the_row_loops(cpu_only: None) -> None:
    x = torch.empty(4096, 4096, dtype=torch.bfloat16)
    code = _cpu_code(
        col_reduce_sum_static,
        (x,),
        **_sink_config(
            block_sizes=[4096, 16], num_threads=[128, 4], vec=[1, 4], unroll=8
        ),
    )
    # Per-lane state lives in V-element register fragments: the carried
    # column accumulator, the per-row-tile lane accumulator and the reduced
    # values.
    assert code.count("cute.make_rmem_tensor(4, cutlass.Float32)") == 3
    # The row lane loop is the outermost loop over the strip: 32 rows per
    # thread unrolled by 8 -> 4 trips, each issuing all 8 vector loads
    # before any constexpr V-loop consumes them.
    lane_loop = _loop(code, "lane_0")
    assert ast.unparse(lane_loop.iter) == "range(4)"
    loads = _vector_loads(lane_loop.body)
    assert len(loads) == 8
    assert all(
        "ir.VectorType.get([4], cutlass.Uint16.mlir_type)" in ast.unparse(stmt)
        for stmt in loads
    )
    first_consume = next(
        index for index, stmt in enumerate(lane_loop.body) if isinstance(stmt, ast.For)
    )
    assert all(lane_loop.body.index(stmt) < first_consume for stmt in loads)
    # Strength-reduced addressing: base pointer + lane * row step, both
    # hoisted before the lane loop, instead of ``row * stride + col`` per row.
    assert "_vsink_ptr = x.iterator + " in code
    assert (
        "_vsink_step = cutlass.Int32(128) * cutlass.Int32(x.layout.stride[0])" in code
    )
    assert "_vsink_ptr + cutlass.Int32(lane_0 * 8 + 7) * _vsink_step" in code
    # The lane loop only accumulates; no per-element cross-thread combine.
    lane_body = ast.unparse(lane_loop)
    assert "_cute_grouped_reduce" not in lane_body
    assert "warp_reduction" not in lane_body
    assert ".load()" not in code
    # One fragment grouped combine per row tile replaces V two-stage reduces.
    assert code.count(FRAGMENT_REDUCE) == 1
    assert TWO_STAGE_REDUCE not in code
    assert "count=4, pre=4, group_span=512, group_count=1" in code
    # Sinking keeps the vectorized grid axis on thread x so adjacent column
    # chunks sit in adjacent threads (the warp-per-row swap is not applied).
    assert "block=(4, 128, 1)" in code
    # The vectorized store of the finished columns is unchanged.
    assert "_cute_store_u16_vec(out.iterator" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_sum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        out[tile_c] = torch.sum(x[:, tile_c].float(), 0)
    return out


_ONE_TILE_COLUMN_SUM = {
    "block_sizes": [4],
    "num_threads": [1, 128],
    "cute_vector_widths": [1, 4],
    "reduction_loops": [1024],
    "cute_lane_unroll": 8,
}


def test_one_block_column_sum_sinks_its_vector_loop(cpu_only: None) -> None:
    """A column sum over a lone ``hl.tile(cols)`` takes the flattened tile
    strategy, whose V-loop the sink never saw: every thread walked its rows
    V times with scalar loads (better-benchmark's RMSNorm weight gradient
    over ``[36000, 512]`` fp32 partials). One packet per row now."""
    x = torch.empty(36000, 512, dtype=torch.float32)
    code = _cpu_code(_column_sum, (x,), **_ONE_TILE_COLUMN_SUM, cute_vloop_sink=True)
    rows = _loop(code, "roffset_1")
    loads = [
        stmt
        for stmt in ast.walk(rows)
        if isinstance(stmt, ast.Assign) and "_cute_load_v16b_if(" in ast.unparse(stmt)
    ]
    assert len(loads) == 8
    assert ".load()" not in code
    assert code.count("cute.make_rmem_tensor(4, cutlass.Float32)") == 2
    assert code.count(FRAGMENT_REDUCE) == 1
    # Resized for the launched block like the knob-off reduce: one group of
    # four warps, which combines in the serial form's order.
    assert "count=4, pre=1, group_span=128, group_count=1)" in code
    assert TWO_STAGE_REDUCE not in code
    assert "_cute_store_u32_vec(out.iterator" in code
    # Without the knob the per-element index keeps its ``offsets`` spelling
    # and the V-loop stays outside the row loop.
    off = _cpu_code(_column_sum, (x,), **_ONE_TILE_COLUMN_SUM, cute_vloop_sink=False)
    assert "indices_0 = offsets_0" in off
    assert "_vsink" not in off


@pytest.mark.parametrize(
    ("columns", "block", "threads"),
    [(520, 16, [1, 128]), (516, 8, [1, 128]), (516, 32, [8, 128])],
)
def test_a_masked_one_block_tile_sinks_its_vector_loop(
    cpu_only: None, columns: int, block: int, threads: list[int]
) -> None:
    """The last tile is partial, but its width is a multiple of V, so every
    chunk lies wholly inside or outside the columns: the tile's mask, spelled
    on the element index under the sink, is evaluated once per chunk."""
    x = torch.empty(3000, columns, dtype=torch.float32)
    config = {**_ONE_TILE_COLUMN_SUM, "block_sizes": [block], "num_threads": threads}
    code = _cpu_code(_column_sum, (x,), **config, cute_vloop_sink=True)
    assert f"mask_0 = lane_base_0 < {columns}" in code
    loads = [
        stmt
        for stmt in ast.walk(_loop(code, "roffset_1"))
        if isinstance(stmt, ast.Assign) and "_cute_load_v16b_if(" in ast.unparse(stmt)
    ]
    assert len(loads) == 8
    assert ".load()" not in code
    assert code.count(FRAGMENT_REDUCE) == 1


def test_a_one_block_tile_that_sinks_nothing_keeps_the_knob_off_code(
    cpu_only: None,
) -> None:
    """518 columns are not a multiple of V: a chunk can straddle the last
    column, nothing sinks, and the index the knob respelled for the sink is
    regenerated with the knob off."""
    x = torch.empty(3000, 518, dtype=torch.float32)
    code = _both(_column_sum, (x,), **{**_ONE_TILE_COLUMN_SUM, "block_sizes": [8]})
    assert "indices_0 = offsets_0" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _doubled(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * 2.0
    return out


def test_a_one_block_tile_without_a_loop_keeps_its_lane_unroll(
    cpu_only: None,
) -> None:
    """A pointwise tile has no loop to sink into: the knob-on code is the
    code of the knob-off config with the lane unroll it asks for, whose
    loads-first unroll of the grid lane loop stays (the knob-off retry used
    to drop the unroll as well)."""
    x = torch.empty(1 << 20, dtype=torch.float32)
    code = _both(
        _doubled,
        (x,),
        block_sizes=[2048],
        num_threads=[128],
        cute_vector_widths=[4],
        cute_lane_unroll=4,
    )
    assert "_lane_unroll_loads" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_atomic_add(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        hl.atomic_add(out, [tile], x[tile] * 2.0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_sum_and_count(x: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """``_column_sum`` that also bumps a per-column counter."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        out[tile_c] = torch.sum(x[:, tile_c].float(), 0)
        hl.atomic_add(count, [tile_c], hl.full([tile_c], 1.0, dtype=torch.float32))
    return out


def test_a_one_block_atomic_adds_in_packets_with_and_without_a_sink(
    cpu_only: None,
) -> None:
    """The lanes of a one-block tile add in one vector atomic, as those of an
    N-D tile do: without a reduction to sink the knob-on code is the knob-off
    code.  Beside a column sum the counter's atomic becomes a vector atomic
    where the sum is sunk; the lanes that hold a whole sum keep theirs."""
    with patch_target_facts(capability=(10, 0)):
        x = torch.empty(4096, dtype=torch.float32)
        code = _both(
            _scaled_atomic_add,
            (x, torch.empty_like(x)),
            block_sizes=[512],
            num_threads=[128],
            cute_vector_widths=[4],
        )
        assert "_cute_red_add_f32_vec(" in code
        columns = (torch.empty(3000, 512, dtype=torch.float32), torch.empty(512))
        code = _cpu_code(
            _column_sum_and_count,
            columns,
            **_ONE_TILE_COLUMN_SUM,
            cute_vloop_sink=True,
        )
        assert "_vsink_vec" in code
        assert "_cute_red_add_f32_vec((count.iterator" in code
        off = _cpu_code(
            _column_sum_and_count,
            columns,
            **_ONE_TILE_COLUMN_SUM,
            cute_vloop_sink=False,
        )
        assert "_cute_red_add_f32_vec(" not in off


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_sum_beside_equal_columns(
    x: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor, filled: torch.Tensor
) -> torch.Tensor:
    """``_column_sum`` that also stores a weight of the row in all of its columns, and
    a constant for each column."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        out[tile_c] = torch.sum(x[:, tile_c].float(), 0)
        rows[:, tile_c] = weight[:, None]
        filled[tile_c] = 5.0
    return out


def _values_in_each_list(code: str) -> dict[str, int]:
    """How many values the kernel appends to each packet's list in one pass."""
    counts: dict[str, int] = {}

    def visit(stmts: list[ast.stmt], times: int) -> None:
        for stmt in stmts:
            append = re.fullmatch(r"(\w+)\.append\(.*\)", ast.unparse(stmt))
            if append is not None:
                counts[append[1]] = counts.get(append[1], 0) + times
            lanes = 1
            if isinstance(stmt, ast.For):
                width = re.fullmatch(
                    r"cutlass\.range_constexpr\((\d+)\)", ast.unparse(stmt.iter)
                )
                lanes = 1 if width is None else int(width[1])
            for field in ("body", "orelse"):
                visit(getattr(stmt, field, []), times * lanes)

    visit(_kernel_def(code).body, 1)
    return counts


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_a_value_that_all_lanes_share_fills_its_packet(
    cpu_only: None, dtype: torch.dtype
) -> None:
    """Beside a sunk column sum, a store of one value for all lanes gets a loop over
    the lanes of its own, which reads no lane coordinate.  Dead code elimination
    took it for a loop that repeats itself and kept one append of the four, so the
    packet stored one column of four."""
    x = torch.empty(3000, 520, dtype=dtype)
    args = (x, torch.empty(3000, dtype=dtype), x.clone(), torch.empty(520, dtype=dtype))
    code = _cpu_code(
        _column_sum_beside_equal_columns,
        args,
        **{**_ONE_TILE_COLUMN_SUM, "block_sizes": [16]},
        cute_vloop_sink=True,
    )
    assert "_vsink_vec" in code
    counts = _values_in_each_list(code)
    for tensor in ("out", "rows", "filled"):
        packet = re.search(
            rf"_cute_store_u\d+_vec\({tensor}\.iterator.*, (\w+)\)", code
        )
        assert packet is not None and counts.get(packet[1]) == 4, code


def test_lane_unroll_one_keeps_the_rolled_lane_loop(cpu_only: None) -> None:
    x = torch.empty(4096, 4096, dtype=torch.bfloat16)
    code = _cpu_code(
        col_reduce_sum_static,
        (x,),
        **_sink_config(
            block_sizes=[4096, 16], num_threads=[256, 2], vec=[1, 8], unroll=1
        ),
    )
    lane_loop = _loop(code, "lane_0")
    assert ast.unparse(lane_loop.iter) == "range(16)"
    loads = _vector_loads(lane_loop.body)
    assert len(loads) == 1
    assert "ir.VectorType.get([8], cutlass.Uint16.mlir_type)" in ast.unparse(loads[0])
    assert "_vsink_ptr + cutlass.Int32(lane_0) * _vsink_step" in code
    assert "count=8, pre=2, group_span=512, group_count=1" in code
    assert "block=(2, 256, 1)" in code


def test_sunk_loads_keep_the_cache_policy(cpu_only: None) -> None:
    """A load's eviction policy applies to the vector form the sinking pass
    emits (the L2 policy helpers exist for 16-byte packets)."""
    x = torch.empty(4096, 4096, dtype=torch.bfloat16)
    code = _cpu_code(
        col_reduce_sum_static,
        (x,),
        load_eviction_policies=["l2_last"],
        **_sink_config(
            block_sizes=[4096, 16], num_threads=[256, 2], vec=[1, 8], unroll=1
        ),
    )
    assert "_vsink_vec = _cute_load_l2_evict_last(_vsink_ptr + " in code
    assert "load_v16b_l2_evict_last as _cute_load_l2_evict_last" in code
    assert "cute.arch.load(" not in code


def test_every_searched_policy_renders_its_own_masked_packets(
    cpu_only: None,
) -> None:
    """No ``load_eviction_policies`` value the search offers is a dead point
    of the sink's predicated packets: each renders loads no other value does,
    with the site's hint as the packet's priority (an L2 family keeps its
    policy, the helper carrying its ``createpolicy`` descriptor, see
    ``test_masked_packet_loads_carry_the_l2_policy``).  ``nc_l2_first`` on this
    source nothing writes reaches the 8-byte predicated packets too, as
    ``.nc`` loads, which the unpredicated 8-byte packets have no helper
    for."""
    x = torch.empty(4000, 4000, dtype=torch.bfloat16)
    bound = cpu_bind(col_reduce_sum_dynamic, (x,))
    values = bound.config_spec.load_eviction_policies.inner.search_values()
    # Every searched value, nc_l2_first only where its read-only gate opens.
    assert values is not None, values
    assert (
        set(CUTE_EVICTION_POLICIES) - {"nc_l2_first"}
        <= set(values)
        <= set(CUTE_EVICTION_POLICIES)
    ), values
    loads: dict[str, str] = {}
    for value in values:
        config = _sink_config(
            block_sizes=[4096, 16], num_threads=[128, 4], vec=[1, 4], unroll=2
        )
        code = bound.to_code(
            bound.config_spec.normalized_config(
                helion.Config.from_dict({**config, "load_eviction_policies": [value]})
            )
        )
        packets = _vector_loads(_loop(code, "lane_0").body)
        priority = CachePolicy.tunable(value).masked_priority
        tail = f", {priority!r})" if priority else "cutlass.Uint16.mlir_type))"
        assert packets and all(
            "_cute_load_v8b_if(_vsink_ptr + " in ast.unparse(load)
            and ast.unparse(load).endswith(tail)
            for load in packets
        ), (value, [ast.unparse(load) for load in packets])
        loads[value] = "\n".join(ast.unparse(load) for load in packets)
    assert len(set(loads.values())) == len(values), loads


def test_dependent_launch_keeps_masked_packets_coherent(cpu_only: None) -> None:
    x = torch.empty(1500, 96, dtype=torch.bfloat16)
    code = _cpu_code(
        col_reduce_sum_dynamic,
        (x,),
        cute_pdl=True,
        cute_pdl_release="launch",
        load_eviction_policies=["nc_l2_first"],
        **_sink_config(
            block_sizes=[2048, 16], num_threads=[128, 2], vec=[1, 8], unroll=2
        ),
    )
    assert "griddepcontrol_wait()" in code
    assert "_cute_load_v16b_if(_vsink_ptr + " in code
    assert "nc_l2_first" not in code


def test_explicit_eviction_policies_reach_the_masked_packets(cpu_only: None) -> None:
    """Every ``hl.load(..., eviction_policy=...)`` spelling reaches the
    sink's predicated packets as their priority (each has a PTX form there,
    see ``test_every_explicit_eviction_policy_has_a_masked_load_form``)."""
    x = torch.empty(4000, 4000, dtype=torch.bfloat16)
    config = _sink_config(
        block_sizes=[4096, 16], num_threads=[128, 4], vec=[1, 4], unroll=2
    )
    for spelling in L1_PRIORITY_QUALIFIERS:
        bound = cpu_bind(col_reduce_sum_with_policy_dynamic, (x, spelling))
        code = bound.to_code(
            bound.config_spec.normalized_config(helion.Config.from_dict(config))
        )
        packets = [
            ast.unparse(load) for load in _vector_loads(_loop(code, "lane_0").body)
        ]
        assert packets and all(
            "_cute_load_v8b_if(_vsink_ptr + " in load
            and load.endswith(f", {spelling!r})")
            for load in packets
        ), (spelling, packets)


def test_an_explicit_l2_family_spelling_is_refused(cpu_only: None) -> None:
    """An ``hl.load(..., eviction_policy=...)`` spelling that is not an L1
    priority is refused: the predicated packets read an L2 policy family's
    name in the same argument, so ``nc_l2_first`` loaded noncoherently from
    a tensor the kernel may write, past the read-only check the tunable
    makes."""
    x = torch.empty(4000, 4000, dtype=torch.bfloat16)
    config = _sink_config(
        block_sizes=[4096, 16], num_threads=[128, 4], vec=[1, 4], unroll=2
    )
    for spelling in ("nc_l2_first", "l2_last", "first"):
        bound = cpu_bind(col_reduce_sum_with_policy_dynamic, (x, spelling))
        with pytest.raises(helion.exc.BackendUnsupported, match="L1 eviction priority"):
            bound.to_code(
                bound.config_spec.normalized_config(helion.Config.from_dict(config))
            )


def test_rows_above_columns_uses_the_interleaved_fragment_reduce(
    cpu_only: None,
) -> None:
    """Row threads above the column threads (pre=8, span=128): the fragment
    reduce keeps the interleaved sibling coordinate apart."""
    x = torch.empty(2048, 64, dtype=torch.bfloat16)
    code = _cpu_code(
        col_reduce_sum_static,
        (x,),
        **_sink_config(
            block_sizes=[2048, 16],
            num_threads=[16, 8],
            vec=[1, 2],
            layouts=["blocked", "blocked"],
            unroll=4,
        ),
    )
    assert code.count(FRAGMENT_REDUCE) == 1
    assert "count=2, pre=8, group_span=128, group_count=1" in code
    assert "_vsink_step = cutlass.Int32(x.layout.stride[0])" in code
    assert len(_vector_loads(_loop(code, "lane_0").body)) == 4


def test_dynamic_shapes_guard_whole_vectors_with_a_uniform_mask(
    cpu_only: None,
) -> None:
    """With ``n % V == 0`` the column mask is the same for all V lanes: it is
    evaluated once at the chunk base, guards the predicated vector transaction
    (masked threads load nothing and see zeros) and still gates every value."""
    x = torch.empty(4000, 4000, dtype=torch.bfloat16)
    code = _cpu_code(
        col_reduce_sum_dynamic,
        (x,),
        **_sink_config(
            block_sizes=[4096, 16], num_threads=[128, 4], vec=[1, 4], unroll=2
        ),
    )
    assert (
        "mask_1 = cutlass.Int32(cute.arch.thread_idx()[0]) < 4 and lane_base_1 < n"
        in code
    )
    assert "indices_1 < n" not in code
    lane_loop = _loop(code, "lane_0")
    loads = _vector_loads(lane_loop.body)
    assert len(loads) == 2
    # Four bf16 lanes: an 8-byte predicated packet at the strength-reduced
    # row pointer, guarded by the row mask and the chunk-base column mask.
    assert "_cute_load_v8b_if(_vsink_ptr + " in ast.unparse(loads[0])
    assert ", mask_0_u0 and mask_1, ir.VectorType" in ast.unparse(loads[0])
    assert "mask_0_u1 = indices_0_u1 < m" in ast.unparse(lane_loop)
    # The predicated load left zeros in the masked lanes; the value needs no
    # select of its own.
    assert "_vsink_vec_u1[vec_lane_1]).bitcast(cutlass.BFloat16)" in ast.unparse(
        lane_loop
    )
    assert "if mask_0_u1 and mask_1 else cutlass.BFloat16(0)" not in ast.unparse(
        lane_loop
    )
    # The finished columns are stored under the same uniform mask.
    assert "if mask_1:" in code
    assert code.count(FRAGMENT_REDUCE) == 1


def test_extent_not_a_multiple_of_the_vector_width_stays_scalar(
    cpu_only: None,
) -> None:
    """4002 columns cannot be covered by whole 4-wide chunks: no load fact is
    recorded, nothing sinks, and the knob-on code (thread layout included)
    is exactly the knob-off code."""
    x = torch.empty(4000, 4002, dtype=torch.bfloat16)
    code = _both(
        col_reduce_sum_dynamic,
        (x,),
        **_sink_config(
            block_sizes=[4096, 16], num_threads=[128, 4], vec=[1, 4], unroll=8
        ),
    )
    assert FRAGMENT_REDUCE not in code
    assert ".load()" in ast.unparse(_loop(code, "lane_0"))
    assert code.count(TWO_STAGE_REDUCE) == 1
    assert "block=(128, 4, 1)" in code


def test_nonzero_grid_origin_keeps_per_element_masks_and_scalar_loads(
    cpu_only: None,
) -> None:
    """``hl.tile(8, n)``: the chunks are not V-aligned and the column mask
    differs per element, so no load fact is recorded and the vector loop
    stays put.  Knob-on regenerates the knob-off code byte for byte."""
    x = torch.empty(1000, 1008, dtype=torch.bfloat16)
    code = _both(
        col_reduce_sum_from8_static,
        (x,),
        **_sink_config(
            block_sizes=[4096, 16], num_threads=[128, 4], vec=[1, 4], unroll=8
        ),
    )
    assert "indices_1 = lane_base_1 + cutlass.Int32(vec_lane_1)" in code
    assert "and indices_1 < 1008" in code
    assert "cute.arch.load(" not in code
    assert ".load() if mask_0 and mask_1 else" in code
    assert "block=(128, 4, 1)" in code


def _strided_view(view: str) -> torch.Tensor:
    if view == "offset_2":
        # Base four bytes into the allocation: misaligned for the 8-byte packet.
        return torch.empty(4096, 4112, dtype=torch.bfloat16)[:, 2:4098]
    if view == "row_stride_4098":
        # 8196-byte rows: every odd row starts four bytes into a packet.
        return torch.empty(4096, 4098, dtype=torch.bfloat16)[:, :4096]
    assert view == "row_stride_4100"
    # 8200-byte rows are 8-byte aligned, so the packet is legal.
    return torch.empty(4096, 4100, dtype=torch.bfloat16)[:, :4096]


@pytest.mark.parametrize("view", ["offset_2", "row_stride_4098"])
def test_misaligned_input_views_stay_scalar_with_the_knob_on(
    cpu_only: None, view: str
) -> None:
    """The sinkable-load fact shares the tile hoist's base and stride proof
    (``cute_reduction_vector_layout_aligned``): a view whose base or row
    stride is not a multiple of the packet records no fact, nothing sinks and
    the knob-on code is the knob-off code, which the hoist had already left
    on scalar loads."""
    code = _both(
        col_reduce_sum_static,
        (_strided_view(view),),
        **_sink_config(
            block_sizes=[4096, 16], num_threads=[128, 4], vec=[1, 4], unroll=8
        ),
    )
    assert "cute.arch.load(" not in code
    assert ".load()" in ast.unparse(_loop(code, "lane_0"))
    assert FRAGMENT_REDUCE not in code
    assert code.count(TWO_STAGE_REDUCE) == 1


def test_an_aligned_row_stride_still_sinks(cpu_only: None) -> None:
    code = _cpu_code(
        col_reduce_sum_static,
        (_strided_view("row_stride_4100"),),
        **_sink_config(
            block_sizes=[4096, 16], num_threads=[128, 4], vec=[1, 4], unroll=8
        ),
    )
    assert len(_vector_loads(_loop(code, "lane_0").body)) == 8
    assert ".load()" not in code


def test_per_element_load_conditions_are_unsupported(cpu_only: None) -> None:
    """A load under a condition that differs per V lane (an ``extra_mask``
    over both axes) has no whole-chunk transaction: the pass raises
    ``_Unsupported`` and the knob-off code is generated instead."""
    x = torch.empty(1024, 1024, dtype=torch.bfloat16)
    declined: list[bool] = []
    original = sink_vector_loops._Sinker.run

    def run(self: sink_vector_loops._Sinker) -> list[ast.stmt] | None:
        try:
            return original(self)
        except sink_vector_loops._Unsupported:
            declined.append(True)
            raise

    # The knob-off code puts the row threads on the z axis, whose launch limit
    # is 64; 128 of them were an unlaunchable ``block=(2, 4, 128)``.
    with patch.object(sink_vector_loops._Sinker, "run", run):
        code = _both(
            col_reduce_sum_lower_triangle_static,
            (x,),
            **_sink_config(
                block_sizes=[1024, 16], num_threads=[64, 4], vec=[1, 4], unroll=8
            ),
        )
    assert declined == [True]
    assert "cute.arch.load(" not in code
    assert "operator.ge(indices_0, indices_1)" in code


def test_row_only_loads_and_accumulators_become_per_lane(cpu_only: None) -> None:
    """``acc += sum(x * w[:, None]); wsum += sum(w)``: the row weight is
    loaded once per row before the V-loop (with its convert), and the
    row-only accumulator lives in a fragment like the column accumulator, so
    its update runs once per lane instead of V times per row."""
    x = torch.empty(1024, 1024, dtype=torch.bfloat16)
    w = torch.empty(1024, dtype=torch.bfloat16)
    code = _cpu_code(
        col_weighted_mean_static,
        (x, w),
        **_sink_config(block_sizes=[1024, 16], num_threads=[128, 4], vec=[1, 4]),
    )
    _assert_defined_before_use(code)
    assert _scalar_carried_updates_in_vloops(code) == []
    lane_loop = _loop(code, "lane_0")
    statements = [ast.unparse(stmt) for stmt in lane_loop.body]
    (row_load,) = [text for text in statements if ".load()" in text]
    assert row_load.startswith("load = (w.iterator + cutlass.Int32(indices_0)")
    assert statements.index("v_0 = cutlass.Float32(load)") > statements.index(row_load)
    assert statements.index("v_0 = cutlass.Float32(load)") < next(
        index for index, stmt in enumerate(lane_loop.body) if isinstance(stmt, ast.For)
    )
    assert len(_vector_loads(lane_loop.body)) == 1
    # acc, wsum, both lane accumulators and both reduced values are per lane.
    assert code.count("cute.make_rmem_tensor(4, cutlass.Float32)") == 6
    assert "wsum_frag[vec_lane_1] = wsum_copy + sum_2" in code
    assert "sum_2_lane_acc_frag[vec_lane_1] = sum_2_lane_acc_frag[vec_lane_1] +" in code
    assert code.count(FRAGMENT_REDUCE) == 2
    assert TWO_STAGE_REDUCE not in code
    assert "v_5 = acc_frag[vec_lane_1] / wsum_frag[vec_lane_1]" in code


def test_sibling_row_loops_sink_independently(cpu_only: None) -> None:
    """Two row loops over the same rows block define the same row index and
    mask names; each loop hoists its own definitions ahead of its vector
    load."""
    x = torch.empty(1000, 1024, dtype=torch.bfloat16)
    y = torch.empty(1000, 1024, dtype=torch.bfloat16)
    code = _cpu_code(
        col_reduce_sum_pair_static,
        (x, y),
        **_sink_config(block_sizes=[4096, 16], num_threads=[128, 4], vec=[1, 4]),
    )
    _assert_defined_before_use(code)
    assert _scalar_carried_updates_in_vloops(code) == []
    lane_loops = [
        node
        for node in ast.walk(_kernel_def(code))
        if isinstance(node, ast.For) and _vector_loads(node.body)
    ]
    assert len(lane_loops) == 2
    for loop, tensor in zip(lane_loops, ("x", "y"), strict=True):
        statements = [ast.unparse(stmt) for stmt in loop.body]
        (load,) = [text for text in statements if "_cute_load_v8b_if(" in text]
        # The strength-reduced row pointer of this loop's loads starts at
        # this loop's tensor.
        (base,) = re.findall(r"_cute_load_v8b_if\((\w+) \+ ", load)
        assert f"{base} = {tensor}.iterator + " in code
        # The row index and the row mask of this loop come first, in the
        # same lane iteration, ahead of the vector transaction they address
        # and guard.
        (row_index,) = [text for text in statements if text.startswith("indices_")]
        (row_mask,) = [text for text in statements if text.startswith("mask_")]
        assert f", {row_mask.split(' = ')[0]}, ir.VectorType" in load
        assert statements.index(row_index) < statements.index(row_mask)
        assert statements.index(row_mask) < statements.index(load)
    assert code.count(FRAGMENT_REDUCE) == 2
    assert ".load()" not in code


@pytest.mark.parametrize(
    ("kernel", "extra_args", "definition"),
    [
        (
            col_reduce_sum_rescaled_static,
            (torch.empty(1, dtype=torch.float32),),
            (
                "s = (scale.iterator + cutlass.Int32(0) * "
                "cutlass.Int32(scale.layout.stride[0])).load()"
            ),
        ),
        (col_reduce_sum_rescaled_const_static, (), "s = cutlass.Float32(1.5)"),
    ],
    ids=["load", "constant"],
)
def test_a_lane_invariant_scalar_redefined_inside_the_segment_stays_per_lane(
    cpu_only: None,
    kernel: helion.Kernel,
    extra_args: tuple[torch.Tensor, ...],
    definition: str,
) -> None:
    """``s = scale[0]; out1 = acc * s; if flag[0]: s = s * 2; out2 = acc * s``:
    ``s`` is lane-invariant but defined twice in the epilogue segment.  Its
    first definition must not run once before the V-loop (lanes after the
    first would see the doubled value in BOTH stores): it stays in the
    V-loop with the ``if``, while the row loop still sinks."""
    x = torch.empty(1024, 1024, dtype=torch.bfloat16)
    flag = torch.empty(1, dtype=torch.int32)
    code = _cpu_code(
        kernel,
        (x, *extra_args, flag),
        **_sink_config(block_sizes=[1024, 16], num_threads=[128, 4], vec=[1, 4]),
    )
    _assert_defined_before_use(code)
    assert "_vsink_vec" in code
    assert code.count(FRAGMENT_REDUCE) == 1
    # The epilogue V-loop holds both definitions of ``s`` and both uses.
    (epilogue,) = [
        loop
        for loop in ast.walk(_kernel_def(code))
        if isinstance(loop, ast.For)
        and "range_constexpr" in ast.unparse(loop.iter)
        and any(isinstance(stmt, ast.If) for stmt in loop.body)
    ]
    statements = [ast.unparse(stmt) for stmt in epilogue.body]
    assert statements[0] == definition
    assert "v_2 = acc_frag[vec_lane_1] * s" in statements
    (conditional,) = [stmt for stmt in epilogue.body if isinstance(stmt, ast.If)]
    assert "s = _cute_join_cast(v_6, s_before_if)" in ast.unparse(conditional)
    assert "v_8 = acc_frag[vec_lane_1] * s" in statements
    assert (
        statements.index("v_2 = acc_frag[vec_lane_1] * s")
        < statements.index("s_before_if = s")
        < epilogue.body.index(conditional)
        < statements.index("v_8 = acc_frag[vec_lane_1] * s")
    )
    # The pure single-definition constant of the ``!= 0`` test is hoisted.
    assert "v_3 = 0" not in statements
    assert "v_3 = 0" in code


def test_a_load_after_a_bound_atomic_waits_at_a_barrier(cpu_only: None) -> None:
    """``old = hl.atomic_add(count, [tile_n], 1); first = count[tile.id * B]``:
    threads 1-3 read the element thread 0's atomic bumps, so a barrier
    separates the atomic from the load.  The reduction's placeholder sits in
    the row loop, whose own lane loop (``lane_0``) the reduction split
    rewrites: the barrier in the tile's lane loop stays where it is placed
    (the config was refused while any placeholder of the nest blocked every
    barrier)."""
    x = torch.empty(1024, 1024, dtype=torch.bfloat16)
    count = torch.empty(1024, dtype=torch.float32)
    code = _cpu_code(
        col_reduce_sum_atomic_then_load_static,
        (x, count),
        **_sink_config(block_sizes=[1024, 16], num_threads=[1, 4], vec=[1, 4]),
    )
    kernel = code[code.index("@cute.kernel") :]
    atomic = kernel.index("cute.arch.atomic_add(")
    barrier = kernel.index("cute.arch.sync_threads()", atomic)
    load = kernel.index("count.layout.stride[0])).load()", atomic)
    assert atomic < barrier < load


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _atomic_then_load_of_the_second_column(
    x: torch.Tensor, count: torch.Tensor
) -> torch.Tensor:
    m, n = x.size()
    out = torch.zeros(n, dtype=torch.float32, device=x.device)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_n in hl.tile(n, block_size=block_n):
        old = hl.atomic_add(
            count, [tile_n], hl.full([tile_n], 1.0, dtype=torch.float32)
        )
        second = count[tile_n.id * block_n + 1]
        acc = old * second
        for tile_m in hl.tile(m, block_size=block_m):
            acc += torch.sum(x[tile_m, tile_n].to(torch.float32), dim=0)
        out[tile_n] = acc
    return out


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", cute_rng_stream="word0"
)
def _dropout_after_atomics(
    x: torch.Tensor, count: torch.Tensor, seeds: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        keep = hl.rand([tile], seed=seeds[0]) > 0.1
        hl.atomic_add(count, [tile], 1.0)
        second = count[tile.begin + 1]
        out[tile] = keep.to(torch.float32) * x[tile] * second
    return out


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", cute_rng_stream="word0"
)
def _two_atomic_reads(
    x: torch.Tensor, y: torch.Tensor, seeds: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        keep = hl.rand([tile], seed=seeds[0]) > 0.1
        old = hl.atomic_add(x, [tile], 1.0)
        one = x[tile.begin + 1]
        old_y = hl.atomic_add(y, [tile], 2.0)
        two = y[tile.begin + 2]
        out[tile] = keep.to(torch.float32) * (old * one + old_y * two)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _packet_before_atomic(
    x: torch.Tensor, count: torch.Tensor, before: torch.Tensor
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty_like(count)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_n in hl.tile(n, block_size=block_n):
        before[tile_n] = tile_n.index.to(torch.float32) * 3
        old = hl.atomic_add(count, [tile_n], 1.0)
        acc = old * count[tile_n.id * block_n + 1]
        for tile_m in hl.tile(m, block_size=block_m):
            acc += torch.sum(x[tile_m, tile_n].to(torch.float32), dim=0)
        out[tile_n] = acc
    return out


def _atomic_rows() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = ((torch.arange(1024 * 32) * 7 + 3) % 9 - 4).reshape(1024, 32).bfloat16()
    count = torch.arange(1, 33).float()
    expected = count * (count[1::16] + 1).repeat_interleave(16) + x.float().sum(0)
    return x, count, expected


@pytest.mark.parametrize(("threads", "width"), [(4, 4), (2, 4), (4, 1), (1, 16)])
def test_a_load_of_a_later_lanes_element_waits_for_the_whole_tile(
    cpu_only: None, threads: int, width: int
) -> None:
    """Keep the old value of each atomic through the read of the second
    element, including when a thread walks several vector packets."""
    x, count, expected = _atomic_rows()
    code = _cpu_code(
        _atomic_then_load_of_the_second_column,
        (x, count),
        **_sink_config(
            block_sizes=[1024, 16], num_threads=[1, threads], vec=[1, width]
        ),
    )
    _assert_defined_before_use(code)
    assert "add = 1 + _BLOCK_SIZE_1 * tile_id" in code
    if width > 1:
        assert "_vsink_vec" in code
    if width == 4:
        assert "_cute_store_u32_vec" in code
    for reverse in (False, True):
        cells = count.clone()
        run = execute_thread_program(code, (x, cells), reverse_threads=reverse)
        torch.testing.assert_close(run.result, expected, atol=0, rtol=0)
        torch.testing.assert_close(cells, count + 1)


def test_an_earlier_packet_store_still_flushes_its_words(cpu_only: None) -> None:
    x, count, expected = _atomic_rows()
    before = torch.full_like(count, -5)
    args = (x, count, before)
    code = _cpu_code(
        _packet_before_atomic,
        args,
        **_sink_config(block_sizes=[1024, 16], num_threads=[1, 4], vec=[1, 4]),
    )
    assert "_cute_store_u32_vec(before.iterator" in code
    run = execute_thread_program(code, args)
    torch.testing.assert_close(run.result, expected, atol=0, rtol=0)
    torch.testing.assert_close(before, torch.arange(32).float() * 3)


def test_a_dropout_mask_survives_the_atomic_sweep(cpu_only: None) -> None:
    x = torch.arange(1, 17).float()
    count = 10 * x - 7
    args = (x, count.clone(), torch.tensor([12345]))
    code = _cpu_code(_dropout_after_atomics, args, block_sizes=[8], num_threads=[1])
    assert code.count("keep = _helion_uniform_all") == 1
    expected = x * (count[1::8] + 1).repeat_interleave(8)
    expected[[1, 6, 14]] = 0
    run = execute_thread_program(code, args)
    torch.testing.assert_close(run.result, expected, atol=0, rtol=0)
    torch.testing.assert_close(args[1], count + 1)


def test_gather_row_survives_the_atomic_sweep(cpu_only: None) -> None:
    @helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        cute_rng_stream="word0",
    )
    def gather_after_atomics(x, count, index, seeds):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            keep = hl.rand([tile], seed=seeds[0]) > 0.1
            saved = x[tile]
            hl.atomic_add(count, [tile], 1.0)
            second = count[tile.begin + 1]
            x[tile] = 0.0
            out[tile] = (
                keep.to(torch.float32) * torch.gather(saved, 0, index[tile]) * second
            )
        return out

    x = torch.arange(1, 9).float()
    count = 10 * x - 7
    args = (x.clone(), count.clone(), torch.arange(8).flip(0), torch.tensor([12345]))
    code = _cpu_code(gather_after_atomics, args, block_sizes=[8], num_threads=[1])
    assert code.count("for gather_pos in") == 1
    assert "gather_row_lanes" not in code
    expected = x.flip(0) * (count[1] + 1)
    expected[[1, 6]] = 0
    run = execute_thread_program(code, args)
    assert torch.equal(run.result, expected)
    assert torch.equal(args[0], torch.zeros_like(x))
    assert torch.equal(args[1], count + 1)


def test_an_atomic_sweep_keeps_distinct_rows(cpu_only: None) -> None:
    @helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        cute_rng_stream="word0",
    )
    def gather_after_atomics(x, count, index, seeds):
        out = torch.empty_like(x)
        for row, col in hl.tile(x.shape):
            keep = hl.rand([row, col], seed=seeds[0]) > 0.1
            saved = x[row, col]
            hl.atomic_add(count, [row, col], 1.0)
            second = count[row.begin + 1, col]
            x[row, col] = index[row, col].float()
            out[row, col] = (
                keep.to(torch.float32)
                * torch.gather(saved, 1, x[row, col].long())
                * second[None, :]
            )
        return out

    x = torch.arange(1, 17).float().view(2, 8)
    count = 10 * x - 7
    args = (
        x.clone(),
        count.clone(),
        torch.arange(8).flip(0).repeat(2, 1),
        torch.tensor([12345]),
    )
    code = _cpu_code(gather_after_atomics, args, block_sizes=[2, 8], num_threads=[1, 8])
    assert "gather_row" in code
    assert "gather_row_lanes" not in code
    expected = x.flip(1) * (count[1] + 1)
    expected.view(-1)[[1, 6, 14]] = 0
    run = execute_thread_program(code, args)
    assert torch.equal(run.result, expected)
    assert torch.equal(args[0], args[2].float())
    assert torch.equal(args[1], count + 1)


def test_compare_exchange_keeps_the_old_integer_through_the_sweep(
    cpu_only: None,
) -> None:
    @helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        cute_rng_stream="word0",
    )
    def compare_exchange(count, seeds):
        out = torch.empty_like(count)
        for tile in hl.tile(count.size(0)):
            keep = hl.rand([tile], seed=seeds[0]) > 0.1
            old = hl.atomic_cas(count, [tile], 1, 2)
            second = count[tile.begin + 1]
            out[tile] = keep.to(torch.int64) * old + second
        return out

    count = torch.arange(8) + 2**40 + 1
    count[1] = 1
    args = (count.clone(), torch.tensor([12345]))
    code = _cpu_code(compare_exchange, args, block_sizes=[8], num_threads=[1])
    assert "old_lanes = cute.make_rmem_tensor(8, cutlass.Int64)" in code
    expected = count + 2
    expected[[1, 6]] = 2
    run = execute_thread_program(code, args)
    assert torch.equal(run.result, expected)
    count[1] = 2
    assert torch.equal(args[0], count)


@pytest.mark.parametrize("lane", ["lane", "removed_lane"])
def test_unplaced_atomic_sweep_is_reported(lane: str) -> None:
    body = ast.parse("for lane in range(2):\n    if enabled:\n        update()")
    (update,) = [stmt for stmt in ast.walk(body) if isinstance(stmt, ast.Expr)]
    setattr(update, ATOMIC_SWEEP_LANES, {lane})
    with pytest.raises(helion.exc.BackendUnsupported, match="atomic sweep"):
        split_atomic_sweeps([*body.body], {}, None)


def test_two_atomic_sweeps_preserve_both_old_values_and_masks(cpu_only: None) -> None:
    x = torch.arange(1, 14).float()
    y = 10 * x - 7
    args = (x.clone(), y.clone(), torch.tensor([12345]))
    code = _cpu_code(_two_atomic_reads, args, block_sizes=[8], num_threads=[1])
    first = (x[1::8] + 1).repeat_interleave(8)[:13]
    second = (y[2::8] + 2).repeat_interleave(8)[:13]
    expected = x * first + y * second
    expected[[1, 6]] = 0
    run = execute_thread_program(code, args)
    torch.testing.assert_close(run.result, expected, atol=0, rtol=0)
    torch.testing.assert_close(args[0], x + 1)
    torch.testing.assert_close(args[1], y + 2)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_column_sum_observes_the_updated_second_element() -> None:
    x, count, expected = _atomic_rows()
    args = (x.to(DEVICE), count.to(DEVICE))
    config = _sink_config(block_sizes=[1024, 16], num_threads=[1, 4], vec=[1, 4])
    _, out = code_and_output(_atomic_then_load_of_the_second_column, args, **config)
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)
    torch.testing.assert_close(args[1].cpu(), count + 1)


def test_a_gathered_value_is_not_recomputed_after_the_atomic(cpu_only: None) -> None:
    """``before = gather(count[tile_n], local_lane)`` then
    ``hl.atomic_add(count, [tile_n], 1)``: the gather lowers to
    ``count[i] if mask else 0``, a subscript read with no load call.  Reading
    a kernel tensor argument is a load, so the value is not recomputed after
    the row loop (past the atomic): it is read once per lane before that
    lane's atomic and carried in a register fragment, while the row loop
    still sinks."""
    x = torch.empty(1024, 1024, dtype=torch.bfloat16)
    count = torch.empty(1024, dtype=torch.float32)
    config = _sink_config(block_sizes=[1024, 16], num_threads=[1, 4], vec=[1, 4])
    # The vector atomic flush is an sm_90+ form (``cute/atomic_ops.py``).
    with (
        patch("helion.runtime.kernel.target_device_capability", return_value=(10, 0)),
        patch(
            "helion._compiler.compile_environment.target_device_capability",
            return_value=(10, 0),
        ),
    ):
        code = _cpu_code(col_reduce_sum_gather_then_atomic_static, (x, count), **config)
    _assert_defined_before_use(code)
    assert "_vsink_vec" in code
    kernel = _kernel_def(code)

    def reads_count(stmt: ast.AST) -> bool:
        return any(
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == "count"
            for node in ast.walk(stmt)
        )

    # ``count[...]`` is read by exactly one statement of the kernel, ...
    (gather,) = [
        stmt
        for stmt in ast.walk(kernel)
        if isinstance(stmt, ast.Assign) and reads_count(stmt)
    ]
    gather_text = ast.unparse(gather)
    assert gather_text.startswith("before_frag[vec_lane_1] = count[")
    # ... in the first V-loop of the lane body, ahead of the atomic: the
    # per-lane adds of ``count`` are collected in that V-loop and flushed as
    # one vector atomic after it (``cute/atomic_ops.py``).
    (lane_loop,) = [
        loop
        for loop in ast.walk(kernel)
        if isinstance(loop, ast.For) and ast.unparse(loop.iter) == "range(1)"
    ]
    statements = [ast.unparse(stmt) for stmt in lane_loop.body]
    prologue = next(text for text in statements if text.startswith("for vec_lane_1 in"))
    assert gather_text in prologue
    assert "_tile_atomic_vals_1_0.append(" in prologue
    (atomic,) = [
        text for text in statements if text.startswith("_cute_red_add_f32_vec(")
    ]
    assert statements.index(prologue) < statements.index(atomic)
    assert "cute.arch.atomic_add(" not in ast.unparse(kernel)
    # ... and the value read there is what the epilogue adds.
    every_statement = [
        ast.unparse(stmt) for stmt in ast.walk(kernel) if isinstance(stmt, ast.stmt)
    ]
    assert "v_3 = acc_frag[vec_lane_1] + before_frag[vec_lane_1]" in every_statement
    # The knob-off code reads ``count[...]`` once as well, before the atomic.
    off = _cpu_code(
        col_reduce_sum_gather_then_atomic_static,
        (x, count),
        **{**config, "cute_vloop_sink": False},
    )
    (off_gather,) = [
        stmt
        for stmt in ast.walk(_kernel_def(off))
        if isinstance(stmt, ast.Assign) and reads_count(stmt)
    ]
    assert ast.unparse(off_gather).startswith("before = count[")


def test_fission_stages_regenerate_the_knob_off_code_when_nothing_sinks(
    cpu_only: None,
) -> None:
    """Materialized fission generates every stage from graphs it builds
    itself.  When the knob shaped a stage's thread layout but nothing was
    sunk, the driver rebuilds that stage from knob-off graphs, so the knob-on
    code is exactly the knob-off code here as well."""

    def pointwise_pair(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rows, columns = x.shape
        middle = torch.empty_like(x)
        out = torch.empty_like(x)
        for row in hl.tile(rows):
            for column in hl.tile(columns):
                middle[row, column] = x[row, column] + 1
            for column in hl.tile(columns):
                out[row, column] = middle[row, column] * 2
        return out, middle

    with ExitStack() as stack:
        for name, value in (
            ("helion.runtime.kernel.target_device_capability", (10, 0)),
            ("helion._compiler.compile_environment.target_device_capability", (10, 0)),
            ("helion.runtime.get_num_sm", 148),
            ("helion._compat._is_hip", False),
        ):
            stack.enter_context(patch(name, return_value=value))
        kernel = helion.kernel(
            pointwise_pair,
            backend="cute",
            static_shapes=True,
            autotune_effort="none",
            cute_region_fission=True,
            cute_full_slice_matmul_tiling=False,
        )
        bound = kernel._bind_isolated((torch.empty(64, 256, dtype=torch.bfloat16),))
        assert cute_env_state(bound.env).fission_plan is not None
        spec = bound.config_spec
        base = spec.default_config().config

        def code(sink: bool) -> str:
            return bound.to_code(
                spec.normalized_config(
                    helion.Config.from_dict({**base, "cute_vloop_sink": sink})
                )
            )

        off = code(False)
        assert off.count("_helion_cute_region_") > 0
        # Nothing to sink: the knob-on code is the knob-off code as it is.
        assert code(True) == off
        # Each stage that reports an unsunk knob-shaped layout is regenerated
        # with the knob off.
        restarts: list[bool] = []

        def not_applied(codegen: GenerateAST) -> None:
            restarts.append(True)
            raise VloopSinkNotApplied

        with patch.object(root_passes, "sink_root_vector_loops", not_applied):
            retried = code(True)
        assert restarts == [True, True]
        assert retried == off


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scale_columns(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_r, tile_c in hl.tile(x.size()):
        out[tile_r, tile_c] = (
            x[tile_r, tile_c].to(torch.float32) * w[tile_c].to(torch.float32)
        ).to(x.dtype)
    return out


def test_a_guarded_row_store_lets_the_row_loads_sink(cpu_only: None) -> None:
    """500 rows end the 32-row tiles ragged, so each row's store is guarded
    by its row mask.  A plain ``if mask: ptr.store(v)`` is a store into
    ``out`` (``_segment_stored_tensors``), so the vector loop sinks: each
    row's ``x`` loads as one predicated packet.  The guarded store used to be
    a statement substituted for a template line, wrapped in a second
    ``Expr``: an effect the pass could not name, which kept the knob-off code
    (a 2-byte load per element of each row)."""
    args = (
        torch.empty(500, 384, dtype=torch.bfloat16),
        torch.empty(384, dtype=torch.bfloat16),
    )
    code = _cpu_code(
        _scale_columns,
        args,
        block_sizes=[32, 32],
        num_threads=[8, 4],
        loop_orders=[[1, 0]],
        cute_vector_widths=[1, 8],
        cute_lane_layouts=["blocked", "strided"],
        cute_vloop_sink=True,
    )
    rows = _loop(code, "lane_0")
    assert len(_vector_loads(rows.body)) == 1, code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transposed_copy(xt: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    # ``xt`` is contiguous along the grid's first axis and ``out`` along its
    # second.
    n, m = xt.shape
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = xt[tile_n, tile_m].transpose(0, 1)
    return out


_TRANSPOSED_COPY_CONFIGS: list[dict[str, object]] = [
    {"block_sizes": [64, 64], "num_threads": [4, 4], "cute_vector_widths": [4, 2]},
    {"block_sizes": [64, 64], "num_threads": [4, 4], "cute_vector_widths": [4, 4]},
    {"block_sizes": [16, 256], "num_threads": [1, 64], "cute_vector_widths": [4, 4]},
]


@pytest.mark.parametrize("config", _TRANSPOSED_COPY_CONFIGS)
def test_a_packet_list_of_the_inner_axis_keeps_the_vector_loop_unsunk(
    cpu_only: None, config: dict[str, object]
) -> None:
    """The second axis's lanes collect ``out``'s packet in a trace-time list
    that is created, filled and flushed once per lane of the first axis's
    vector loop, and ``xt``'s rows are contiguous along that loop.  Sinking
    it into the second axis's lanes would create the list once, fill it with
    every lane's values and flush it once per lane: a store four times as
    wide as the packet, at each lane's address.  The pass declines a body
    that creates a trace-time list, and the knob-off code runs."""
    args = (torch.empty(256, 64), torch.empty(64, 256))
    code = _both(_transposed_copy, args, **config)
    # Each lane of the first axis creates the list, fills it with the second
    # axis's lanes and flushes it.
    (lanes,) = (
        node
        for node in ast.walk(_loop(code, "vec_lane_0"))
        if isinstance(node, ast.For) and ast.unparse(node.target) == "lane_1"
    )
    statements = [ast.unparse(statement) for statement in lanes.body]
    (created,) = (
        index
        for index, statement in enumerate(statements)
        if statement == "_tile_store_vals_1_0 = []"
    )
    (filled,) = (
        index
        for index, statement in enumerate(statements)
        if statement.startswith("for vec_lane_1 in cutlass.range_constexpr(")
    )
    (flushed,) = (
        index
        for index, statement in enumerate(statements)
        if statement.startswith("_cute_store_u32_vec(out.iterator")
    )
    assert created < filled < flushed
    assert statements[filled].count("_tile_store_vals_1_0.append(") == 1


def test_trace_list_appends_outside_one_segment_are_unsupported() -> None:
    """``_check_trace_list_order`` on the bodies of a vector loop: a
    collector created outside the loop may take its appends in one segment
    of the body; an append inside a loop of the body, appends in two
    segments and a list the body creates are refused."""

    def check(body: str, *, lists: tuple[str, ...] = ("vals",)) -> bool:
        loop = ast.parse(f"for vec_lane in cutlass.range_constexpr(4):\n{body}")
        sinker = sink_vector_loops._Sinker(
            cast("ast.For", loop.body[0]),
            cast("Any", SimpleNamespace(vec_lane_var="vec_lane", vec_width=4)),
            {},
            {},
            lambda *args, **kwargs: "unused",
            1,
            {},
            trace_lists=frozenset(lists),
        )
        try:
            sinker._check_trace_list_order(sinker.body)
        except sink_vector_loops._Unsupported:
            return False
        return True

    def body(*lines: str) -> str:
        return "".join(f"    {line}\n" for line in lines)

    # The loop's own collector: its lanes append one after another, also
    # with two sibling appends per lane and under a guard.
    assert check(body("a = f(vec_lane)", "vals.append(a)"))
    assert check(body("a = f(vec_lane)", "vals.append(a)", "vals.append(a + 1)"))
    assert check(body("if mask:", "    vals.append(f(vec_lane))"))
    # A reduction loop before the append leaves it in one segment.
    assert check(body("for row in range(8):", "    acc = acc + 1", "vals.append(acc)"))
    # Appends in a loop of the body: the interchange would make them
    # loop-major.
    assert not check(
        body("for component in cutlass.range_constexpr(2):", "    vals.append(1)")
    )
    # Sibling appends on both sides of a loop: each segment would run all
    # the lanes before the next.
    assert not check(
        body("vals.append(1)", "for row in range(8):", "    acc = acc + 1")
        + body("vals.append(acc)")
    )
    # A list the body creates, at its top level or inside a loop.
    assert not check(body("inner = []", "inner.append(1)", "flush(pointer, inner)"))
    assert not check(
        body("for lane in range(8):", "    inner = []", "    inner.append(1)"),
        lists=("vals", "inner"),
    )
    # An append to a name that is no trace-time list is not judged here.
    assert check(body("for lane in range(8):", "    other.append(1)"), lists=("vals",))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _masked_column_sum(
    mask: torch.Tensor, x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    # better-benchmark sum_8a2f10cdd825: where(mask, 0, x) stored and summed
    # over each split's 128 rows.
    for tile_s, tile_c in hl.tile([mask.size(0), mask.size(2)]):
        acc = hl.zeros([tile_s, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(mask.size(1)):
            v = torch.where(
                mask[tile_s, tile_r, tile_c],
                0.0,
                x[tile_s, tile_r, tile_c].to(torch.float32),
            )
            y[tile_s, tile_r, tile_c] = v.to(y.dtype)
            acc = acc + torch.sum(v, -2)
        out[tile_s, tile_c] = acc


def _masked_column_sum_args(
    device: str, columns: int = 512, rows: int = 128
) -> tuple[torch.Tensor, ...]:
    mask = torch.rand(8, rows, columns, device=device) < 0.3
    x = torch.randn(8, rows, columns, device=device, dtype=torch.bfloat16)
    return mask, x, torch.empty_like(x), torch.empty(8, columns, device=device)


def _masked_sum_seed(vec: int) -> dict[str, object]:
    # The column reduction's second seed (CuteColumnReductionHeuristic).
    return {
        "block_sizes": [1, 32, 128],
        "num_threads": [1, 32 // vec, 32],
        "cute_vector_widths": [1, vec, 1],
        "cute_lane_layouts": ["blocked", "blocked", "strided"],
        "cute_vloop_sink": True,
        "cute_lane_unroll": 8,
    }


@pytest.mark.parametrize(("vec", "word"), [(8, "Uint64"), (4, "Uint32"), (2, "Uint16")])
def test_sunk_bool_loads_read_byte_packets(cpu_only: None, vec: int, word: str) -> None:
    # A bool load joins the sunk V-loop as one packed integer of its V bytes,
    #     _vsink_vec_u0 = cute.arch.load(_vsink_ptr + ..., cutlass.Uint64)
    #     tmp0 = cutlass.Uint8(_vsink_vec_u0 >> 8 * vec_lane_1 & 255) != cutlass.Uint8(0)
    # where each lane loaded its own byte before.
    code = _cpu_code(
        _masked_column_sum, _masked_column_sum_args("cpu"), **_masked_sum_seed(vec)
    )
    assert re.search(rf"cute\.arch\.load\(_vsink_ptr[^\n]*cutlass\.{word}\)", code), (
        code
    )
    assert re.search(r">> 8 \* vec_lane_\d+ & 255\) != cutlass\.Uint8\(0\)", code), code


def test_masked_bool_loads_stay_scalar(cpu_only: None) -> None:
    # An rdim of 100 that the 128-row tile does not fill: the bf16 input
    # sinks into predicated packets, while the bool, whose packed integer has
    # no predicated load here, keeps its per-lane loads.  (Refusing the
    # segment for the bool kept the bf16 input scalar as well.)
    code = _cpu_code(
        _masked_column_sum,
        _masked_column_sum_args("cpu", rows=100),
        **_masked_sum_seed(8),
    )
    assert re.search(r"_vsink_vec\w* = _cute_load_v\w*_if\(", code), code
    assert not re.search(
        r"cute\.arch\.load\(_vsink_ptr[^\n]*cutlass\.Uint(64|32)\)", code
    ), code
    assert re.search(r"= \(mask\.iterator \+ [^\n]*\.load\(\)", code), code


def _store_and_read_again(x, u, y, z, rows, out) -> None:
    for tile_m, tile_n in hl.tile([64, 16]):
        y[tile_m, tile_n] = x[tile_m, tile_n] + 1.0
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(4, block_size=1):
            acc = acc + u[tile_k, tile_n]
        first = y[tile_m, tile_n]
        for tile_k in hl.tile(4, block_size=1):
            acc = acc + first * u[tile_k, tile_n]
        second = y[tile_m, tile_n]
        out[tile_m, tile_n] = acc + second * z[tile_m, tile_n]


def _store_ahead_of_other_loads(x, u, y, z, rows, out) -> None:
    for tile_m, tile_n in hl.tile([64, 16]):
        acc = x[tile_m, tile_n]
        y[tile_m, tile_n] = acc + 1.0
        for tile_k in hl.tile(4, block_size=1):
            acc = acc + u[tile_k, tile_n]
        row = rows[tile_m]
        acc = acc + z[row, tile_n] - 2.0 * z[tile_m, tile_n]
        for tile_k in hl.tile(4, block_size=1):
            acc = acc + u[tile_k, tile_n]
        out[tile_m, tile_n] = acc


def _load_a_row_beside_a_store(x, u, y, z, rows, out) -> None:
    for tile_m, tile_n in hl.tile([64, 16]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(4, block_size=1):
            acc = acc + u[tile_k, tile_n]
        row = rows[tile_m]
        y[tile_m, tile_n] = y[tile_m, tile_n] + tile_n.index
        for tile_k in hl.tile(4, block_size=1):
            acc = acc + row[:, None] * u[tile_k, tile_n]
        out[tile_m, tile_n] = acc + z[row, tile_n]


def _load_a_row_behind_a_second_name(x, u, y, z, rows, out) -> None:
    other = y if _limits.which else x.new_zeros(x.shape)
    for tile_m, tile_n in hl.tile([64, 16]):
        other[tile_m, tile_n] = x[tile_m, tile_n] + 1
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(4, block_size=1):
            acc = acc + u[tile_k, tile_n]
        row = rows[tile_m]
        y[tile_m, tile_n] = y[tile_m, tile_n] + tile_n.index
        for tile_k in hl.tile(4, block_size=1):
            acc = acc + row[:, None] * u[tile_k, tile_n]
        out[tile_m, tile_n] = acc + z[row, tile_n]


def _update_at_a_loaded_mask(x, u, y, z, rows, out) -> None:
    for tile_m, tile_n in hl.tile([64, 16]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(4, block_size=1):
            acc = acc + u[tile_k, tile_n]
        row = rows[tile_m]
        old = hl.load(y, [tile_m, tile_n], extra_mask=(row < 32)[:, None])
        y[tile_m, tile_n] = old + tile_n.index
        for tile_k in hl.tile(4, block_size=1):
            acc = acc + row[:, None] * u[tile_k, tile_n]
        out[tile_m, tile_n] = acc + z[row, tile_n]


def _store_at_a_loaded_mask(x, u, y, z, rows, out) -> None:
    for tile_m, tile_n in hl.tile([64, 16]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(4, block_size=1):
            acc = acc + u[tile_k, tile_n]
        row = rows[tile_m]
        new = y[tile_m, tile_n] + tile_n.index
        hl.store(y, [tile_m, tile_n], new, extra_mask=(row < 32)[:, None])
        for tile_k in hl.tile(4, block_size=1):
            acc = acc + row[:, None] * u[tile_k, tile_n]
        out[tile_m, tile_n] = acc + z[row, tile_n]


def _load_a_row_beside_an_add(x, u, y, z, rows, out) -> None:
    for tile_m, tile_n in hl.tile([64, 16]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(4, block_size=1):
            acc = acc + u[tile_k, tile_n]
        row = rows[tile_m]
        hl.atomic_add(y, [tile_m, tile_n], acc)
        for tile_k in hl.tile(4, block_size=1):
            acc = acc + row[:, None] * u[tile_k, tile_n]
        out[tile_m, tile_n] = acc + z[row, tile_n]


def _flip_a_row_in_a_branch(x, u, y, z, rows, out) -> None:
    for tile_m, tile_n in hl.tile([64, 16]):
        row = rows[tile_m]
        if u[0, 0] < 4.0:
            row = 63 - row
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(4, block_size=1):
            acc = acc + u[tile_k, tile_n]
        value = x[tile_m, tile_n]
        for tile_k in hl.tile(4, block_size=1):
            acc = acc + value * u[tile_k, tile_n]
        out[tile_m, tile_n] = acc + z[row, tile_n]


def _add_ahead_of_a_load(x, u, y, z, rows, out) -> None:
    for tile_m, tile_n in hl.tile([64, 16]):
        acc = x[tile_m, tile_n]
        for tile_k in hl.tile(4, block_size=1):
            acc = acc + u[tile_k, tile_n]
        hl.atomic_add(y, [tile_m, tile_n], 1.0)
        for tile_k in hl.tile(4, block_size=1):
            acc = acc + u[tile_k, tile_n]
        out[tile_m, tile_n] = acc + z[tile_m, tile_n]


def _acquire_ahead_of_a_load(x, u, y, z, rows, out) -> None:
    for tile_m, tile_n in hl.tile([64, 16]):
        acc = x[tile_m, tile_n]
        for tile_k in hl.tile(4, block_size=1):
            acc = acc + u[tile_k, tile_n]
        hl.atomic_add(y, [tile_m, tile_n], 1.0, "acquire")
        for tile_k in hl.tile(4, block_size=1):
            acc = acc + u[tile_k, tile_n]
        out[tile_m, tile_n] = acc + z[tile_m, tile_n]


def _asm_ahead_of_a_load(x, u, y, z, rows, out) -> None:
    for tile_m, tile_n in hl.tile([64, 16]):
        acc = x[tile_m, tile_n]
        for tile_k in hl.tile(4, block_size=1):
            acc = acc + u[tile_k, tile_n]
        acc = hl.inline_asm_elementwise(
            "mov.f32 $0, $1;", "=f,f", [acc], torch.float32, is_pure=False, pack=1
        )
        for tile_k in hl.tile(4, block_size=1):
            acc = acc + u[tile_k, tile_n]
        out[tile_m, tile_n] = acc + z[tile_m, tile_n]


# Two rows for each thread.
_TWO_ROWS = {
    "block_sizes": [64, 16],
    "num_threads": [32, 4],
    "loop_orders": [[1, 0]],
    "cute_vector_widths": [1, 4, 1, 1],
    "cute_vloop_sink": True,
    "cute_lane_unroll": 2,
    "cute_pair_lane_math": False,
}


def _two_rows_args(device: str, shared: bool = False) -> tuple[torch.Tensor, ...]:
    """``x, u, y, z, rows, out``; with ``shared``, ``z`` is ``y``."""
    generator = torch.Generator().manual_seed(0)
    x, u, y, z = (
        torch.randint(-3, 4, (rows, 16), generator=generator).float().to(device)
        for rows in (64, 4, 64, 64)
    )
    rows = torch.randperm(64, generator=generator).to(device)
    if shared:
        z, rows = y, torch.arange(64, device=device)
    return x, u, y, z, rows, torch.empty_like(x)


def _memory_order(loop: ast.For, bases: dict[str, str]) -> list[str]:
    """The loads, stores, atomics and barriers of ``loop``, line by line, with
    their tensors (``bases``: those of the base pointers).  ``packet_add`` is one
    atomic add for all vector lanes."""
    found = []
    for node in ast.walk(loop):
        if not isinstance(node, ast.Call):
            continue
        kind = ast.unparse(node.func).removeprefix("cute.arch.")
        access = match_packet_access(node)
        if kind == "sync_threads":
            found.append((node.lineno, "barrier"))
        elif access is not None or kind.startswith(("atomic", "_cute_red_add_")):
            pointer = node.args[0] if access is None else access.pointer
            name = ast.unparse(pointer).lstrip("(").split(" ")[0].split(".")[0]
            if kind.startswith("_cute_red_add_"):
                kind = "packet_add"
            kind = kind if access is None else access.kind
            found.append((node.lineno, f"{kind} {bases.get(name, name)}"))
    return [text for _, text in sorted(found)]


@pytest.mark.parametrize(
    ("function", "shared", "first", "row"),
    [
        (
            _store_and_read_again,
            False,
            "packet x",
            "flush y, packet u, barrier, load y, packet u, packet y, packet z, flush out",
        ),
        (
            _store_ahead_of_other_loads,
            False,
            "packet x, load rows, masked_packet z, packet z",
            "flush y, packet u, packet u, flush out",
        ),
        (
            _store_ahead_of_other_loads,
            True,
            "packet x",
            "flush y, packet u, load rows, masked_packet z, packet z, packet u, flush out",
        ),
        (
            _load_a_row_beside_a_store,
            False,
            "packet y",
            "packet u, load rows, flush y, packet u, masked_packet z, flush out",
        ),
        # The wrapper can make other a second name of y. Its placement
        # is unknown, so the lanes store it one by one before reading y.
        (
            _load_a_row_behind_a_second_name,
            False,
            "packet x",
            (
                "store other, packet u, load rows, load y, store y, packet u, "
                "masked_packet z, flush out"
            ),
        ),
        # The lanes load ``y`` behind the row number that their mask needs, and the
        # packet store follows them all.
        (
            _update_at_a_loaded_mask,
            False,
            "",
            "packet u, load rows, load y, flush y, packet u, masked_packet z, flush out",
        ),
        # And the packet of ``y`` goes ahead of stores that stay in their lanes.
        (
            _store_at_a_loaded_mask,
            False,
            "packet y",
            "packet u, load rows, store y, packet u, masked_packet z, flush out",
        ),
        (
            _load_a_row_beside_an_add,
            False,
            "",
            "packet u, load rows, packet_add y, packet u, masked_packet z, flush out",
        ),
        (
            _flip_a_row_in_a_branch,
            False,
            "packet x",
            "load rows, packet u, packet u, masked_packet z, flush out",
        ),
        (
            _add_ahead_of_a_load,
            False,
            "packet x, packet z",
            "packet u, packet_add y, packet u, flush out",
        ),
        (
            _add_ahead_of_a_load,
            True,
            "packet x",
            "packet u, packet_add y, packet u, packet z, flush out",
        ),
        (
            _acquire_ahead_of_a_load,
            False,
            "packet x",
            "packet u, atomic_add y, barrier, packet u, packet z, flush out",
        ),
        (
            _asm_ahead_of_a_load,
            False,
            "packet x",
            "packet u, packet u, packet z, flush out",
        ),
    ],
)
def test_an_unrolled_row_keeps_its_loads_behind_what_they_need(
    cpu_only: None, function: Callable[..., None], shared: bool, first: str, row: str
) -> None:
    """The packets that nothing ahead of them in their row can change are loaded
    for both rows first, with the row numbers that they need: not behind a store
    or an atomic of their tensor under either name, a barrier or asm that may
    store, nor at a ``row`` that a vector loop computes.  Without such a packet
    the loop is left as it is.

    Each case is one of these rules; the store and the atomic have two, since a
    packet passes them where ``z`` is a tensor of its own and waits where it is
    ``y``."""
    code = _cpu_code(
        helion.kernel(function, backend="cute", static_shapes=True),
        _two_rows_args("cpu", shared),
        **_TWO_ROWS,
    )
    _assert_defined_before_use(code)
    loop = _loop(code, "lane_0")
    order = _memory_order(loop, dict(re.findall(r"(_vsink_ptr\w*) = (\w+)", code)))
    expected = [first, first, row, row] if first else [row]
    assert ", ".join(order) == ", ".join(expected)
    assert ast.unparse(loop.iter) == ("range(1)" if first else "range(2)")


def test_knob_off_keeps_the_original_nest(cpu_only: None) -> None:
    x = torch.empty(4096, 4096, dtype=torch.bfloat16)
    code = _cpu_code(
        col_reduce_sum_static,
        (x,),
        **_sink_config(
            block_sizes=[4096, 16], num_threads=[128, 4], vec=[1, 4], sink=False
        ),
    )
    assert "_vsink" not in code
    assert ".load()" in ast.unparse(_loop(code, "lane_0"))
    assert code.count(TWO_STAGE_REDUCE) == 1
    assert FRAGMENT_REDUCE not in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _spatial_mean(x: torch.Tensor) -> torch.Tensor:
    """The squeeze-excite pool of a channels-last activation, as its
    ``[N, H*W, C]`` view: each output reduces a column ``C`` elements apart."""
    batch, _, channels = x.shape
    out = torch.empty([batch, channels], dtype=x.dtype, device=x.device)
    for tile_n, tile_c in hl.tile([batch, channels]):
        out[tile_n, tile_c] = torch.mean(
            x[tile_n, :, tile_c].to(torch.float32), dim=1
        ).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _relu_and_spatial_mean(
    x: torch.Tensor, shift: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A BatchNorm-ReLU epilogue's shape: every element is stored inside the
    rolled reduction that pools it."""
    batch, rows, channels = x.shape
    act = torch.empty_like(x)
    pooled = torch.empty([batch, channels], dtype=x.dtype, device=x.device)
    for tile_n, tile_c in hl.tile([batch, channels]):
        y = torch.relu(
            x[tile_n, :, tile_c].to(torch.float32) - shift[tile_c][None, None, :]
        )
        act[tile_n, :, tile_c] = y.to(act.dtype)
        pooled[tile_n, tile_c] = torch.mean(y, dim=1).to(pooled.dtype)
    return act, pooled


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _relu_then_zero_even_channels(
    x: torch.Tensor, shift: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_relu_and_spatial_mean`` with a later masked store of the same
    elements: the even channels of ``act`` end up zero."""
    batch, rows, channels = x.shape
    act = torch.empty_like(x)
    pooled = torch.empty([batch, channels], dtype=x.dtype, device=x.device)
    for tile_n, tile_c in hl.tile([batch, channels]):
        y = torch.relu(
            x[tile_n, :, tile_c].to(torch.float32) - shift[tile_c][None, None, :]
        )
        act[tile_n, :, tile_c] = y.to(act.dtype)
        even = tile_c.index % 2 == 0
        hl.store(
            act,
            [tile_n, slice(None), tile_c],
            torch.zeros_like(y).to(act.dtype),
            extra_mask=even[None, None, :],
        )
        pooled[tile_n, tile_c] = torch.mean(y, dim=1).to(pooled.dtype)
    return act, pooled


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _spatial_argmax(x: torch.Tensor) -> torch.Tensor:
    """``_spatial_mean`` as an argmax: the rolled argreduce's finalize folds
    consecutive lanes, so it cannot combine across interleaved threads."""
    batch, _, channels = x.shape
    out = torch.empty([batch, channels], dtype=torch.int64, device=x.device)
    for tile_n, tile_c in hl.tile([batch, channels]):
        out[tile_n, tile_c] = torch.argmax(x[tile_n, :, tile_c], dim=1)
    return out


def _strided_reduction_config(
    bound: BoundKernel,
    *,
    sink: bool,
    block_sizes: tuple[int, int] = (1, 64),
    grid_threads: tuple[int, int] = (1, 8),
    reduction_threads: int = 16,
    rows: int | None = 32,
    loop_orders: list[list[int]] | None = None,
) -> helion.Config:
    """By default a ``[1, 64]`` tile of rows: eight vectors of eight channels
    on one axis and sixteen reduction threads over 32-row chunks (``rows``
    None: the persistent reduction)."""
    spec = bound.config_spec
    (reduction,) = spec.reduction_loops.valid_block_ids()
    widths = {reduction: 1, 0: 1, 1: 8}
    threads = {0: grid_threads[0], 1: grid_threads[1], reduction: reduction_threads}
    config = helion.Config(
        block_sizes=list(block_sizes),
        num_threads=[threads[b] for b in spec.num_threads.valid_block_ids()],
        cute_vector_widths=[
            widths[b] for b in spec.cute_vector_widths.valid_block_ids()
        ],
        reduction_loops=[rows],
        cute_vloop_sink=sink,
    )
    if loop_orders is not None:
        config.config["loop_orders"] = loop_orders
    return spec.normalized_config(config)


def _thread_axis_of(code: str, name: str) -> int | None:
    match = re.search(rf"{name} = .*?thread_idx\(\)\[(\d)\]", code)
    return None if match is None else int(match.group(1))


def test_strided_reduction_lays_the_vectorized_tile_on_thread_x(
    cpu_only: None,
) -> None:
    """Sinking the channel vector into the rolled spatial reduction puts the
    channel vectors on ``thread_idx[0]``, so a warp's lanes load adjacent
    16-byte chunks of one row instead of 16 rows ``C`` elements apart; the
    reduction threads move to ``thread_idx[1]`` and combine across the
    interleaved channel threads in shared memory, all eight channels of a
    vector in one fragment combine (one pair of barriers, not eight)."""
    x = torch.empty(8, 784, 120, dtype=torch.bfloat16)
    bound = cpu_bind(_spatial_mean, (x,))
    code = bound.to_code(_strided_reduction_config(bound, sink=True))
    assert _thread_axis_of(code, "lane_base_1") == 0, code
    assert _thread_axis_of(code, r"rindex_\d") == 1, code
    assert "_cute_load_v16b_if(" in code
    assert code.count(FRAGMENT_REDUCE) == 1, code
    assert TWO_STAGE_REDUCE not in code
    assert "block=(8, 16, 1)" in code


def test_strided_reduction_keeps_its_layout_with_the_knob_off(cpu_only: None) -> None:
    x = torch.empty(8, 784, 120, dtype=torch.bfloat16)
    bound = cpu_bind(_spatial_mean, (x,))
    code = bound.to_code(_strided_reduction_config(bound, sink=False))
    assert _thread_axis_of(code, r"rindex_\d") == 0, code
    assert "_vsink" not in code


@pytest.mark.parametrize(
    ("loop_orders", "launch", "vector_axis"),
    [
        # ``tile_n`` first: its two threads would sit below the channel
        # vectors, so the default layout stays.
        (None, "block=(16, 2, 8)", 2),
        # ``tile_c`` first: the vectors take thread_idx[0].
        ([[1, 0]], "block=(8, 2, 16)", 0),
    ],
)
def test_threads_on_both_grid_dims_lay_the_vectors_first_only_in_loop_order(
    cpu_only: None,
    loop_orders: list[list[int]] | None,
    launch: str,
    vector_axis: int,
) -> None:
    """The plan orders whole strategies, and the grid strategy numbers its
    own threaded blocks in loop order, so with threads on both grid dims the
    channel vectors come first only when the loop order reaches ``tile_c``
    first; otherwise the default layout stays.  The V-loop sinks either way,
    and no layout is regenerated."""
    x = torch.empty(8, 784, 120, dtype=torch.bfloat16)
    bound = cpu_bind(_spatial_mean, (x,))
    config = _strided_reduction_config(
        bound,
        sink=True,
        block_sizes=(2, 64),
        grid_threads=(2, 8),
        loop_orders=loop_orders,
    )
    with _regenerations() as signals:
        code = bound.to_code(config)
    assert signals == []
    assert launch in code, code
    assert _thread_axis_of(code, "lane_base_1") == vector_axis, code
    assert "_vsink_vec" in code, code


def test_a_persistent_strided_reduction_keeps_the_default_layout(
    cpu_only: None,
) -> None:
    """Only a rolled reduction takes the tile-first layout: a persistent one
    (64 rows on 16 threads) keeps its threads on thread_idx[0] and its warp
    shuffles rather than a shared-memory combine across the channel
    threads."""
    x = torch.empty(8, 64, 120, dtype=torch.bfloat16)
    bound = cpu_bind(_spatial_mean, (x,))
    code = bound.to_code(_strided_reduction_config(bound, sink=True, rows=None))
    assert "block=(16, 8, 1)" in code, code
    assert _thread_axis_of(code, "lane_base_1") == 1, code
    assert TWO_STAGE_REDUCE not in code
    assert FRAGMENT_REDUCE not in code


def test_a_tile_store_inside_the_sunk_reduction_flushes_as_one_packet(
    cpu_only: None,
) -> None:
    """The ReLU output of each row is stored inside the reduction loop; its
    eight lanes leave as one 16-byte store after the sunk V-loop instead of
    eight 2-byte stores."""
    x = torch.empty(8, 784, 120, dtype=torch.bfloat16)
    shift = torch.empty(120, dtype=torch.float32)
    bound = cpu_bind(_relu_and_spatial_mean, (x, shift))
    code = bound.to_code(_strided_reduction_config(bound, sink=True))
    assert "_cute_store_u16_vec(act.iterator" in code, code
    assert not re.search(r"\(act\.iterator[^\n]*\)\.store\(", code), code


def test_a_later_masked_store_of_the_same_elements_keeps_both_stores_in_order(
    cpu_only: None,
) -> None:
    """The even channels are zeroed by a masked store after the ReLU store.
    Its per-lane mask cannot predicate a packet, and flushing the ReLU store
    as one after the V-loop would overwrite the zeros the masked store wrote
    inside it: both stay per lane, in order."""
    x = torch.empty(8, 784, 120, dtype=torch.bfloat16)
    shift = torch.empty(120, dtype=torch.float32)
    bound = cpu_bind(_relu_then_zero_even_channels, (x, shift))
    code = bound.to_code(_strided_reduction_config(bound, sink=True))
    assert "_vsink_vec" in code, code
    assert "_cute_store_u16_vec(act.iterator" not in code, code
    assert len(re.findall(r"\(act\.iterator[^\n]*\)\.store\(", code)) == 2, code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_repeating_the_vector_index(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``out[c, r, c]`` addresses dim 0 with the vectorized channel index too,
    beside a channel sum over the rows."""
    rows, channels = x.shape
    out = torch.empty([channels, rows, channels], dtype=x.dtype, device=x.device)
    pooled = torch.empty([channels], dtype=x.dtype, device=x.device)
    for c in hl.tile(channels):
        acc = hl.full([c], 0, dtype=torch.float32)
        for r in hl.tile(rows):
            y = x[r, c]
            out[c, r, c] = y[None, :, :]
            acc += y.float().sum(0)
        pooled[c] = acc.to(x.dtype)
    return out, pooled


def test_a_store_addressing_another_dim_by_the_vector_index_stays_per_lane(
    cpu_only: None,
) -> None:
    """Consecutive lanes of ``out[c, r, c]`` lie ``out.stride(0) + 1`` elements
    apart: under the sink the store keeps its per-lane form, as with the knob
    off, rather than one packet along the last dim.  ``check_repeated_block_ids``
    refuses the store first (per lane it reaches only the tile's diagonal), so
    the test turns that refusal off to reach the sink's own check."""
    x = torch.empty(784, 64, dtype=torch.bfloat16)
    with patch(
        "helion._compiler.cute.repeated_block_ids.check_repeated_block_ids",
        return_value=None,
    ):
        code = _cpu_code(
            _store_repeating_the_vector_index,
            (x,),
            block_sizes=[64, 32],
            num_threads=[8, 16],
            cute_vector_widths=[8, 1],
            cute_vloop_sink=True,
        )
    assert "_vsink" in code, code
    assert "_cute_store_u16_vec(out.iterator" not in code, code
    assert re.search(r"\(out\.iterator[^\n]*\)\.store\(", code), code


@contextmanager
def _regenerations() -> Iterator[list[str]]:
    """The signals ``CuteRegeneration`` repairs while the block runs."""
    signals: list[str] = []
    repair = kernel_generators.CuteRegeneration.repair

    def recording(
        self: kernel_generators.CuteRegeneration,
        signal: BaseException,
        config: helion.Config,
        *,
        caller_graphs: bool,
    ) -> helion.Config | None:
        signals.append(type(signal).__name__)
        return repair(self, signal, config, caller_graphs=caller_graphs)

    with patch.object(kernel_generators.CuteRegeneration, "repair", recording):
        yield signals


def test_a_strided_argmax_regenerates_with_the_default_layout(cpu_only: None) -> None:
    """The rolled argmax refuses the tile-first layout, so the kernel is
    generated again with the default one, where nothing sinks: the knob-on
    code is the knob-off code."""
    x = torch.empty(8, 784, 120, dtype=torch.bfloat16)
    bound = cpu_bind(_spatial_argmax, (x,))
    with _regenerations() as signals:
        code = bound.to_code(_strided_reduction_config(bound, sink=True))
    assert signals == ["VloopSinkLayoutRefused"]
    assert code == bound.to_code(_strided_reduction_config(bound, sink=False))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _spatial_argmax_then_copy(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_spatial_argmax``, then an ``hl.barrier()`` and a copy: ordered
    phases, generated as materialized fission stages."""
    batch, _, channels = x.shape
    out = torch.empty([batch, channels], dtype=torch.int64, device=x.device)
    copy = torch.empty_like(y)
    for tile_n, tile_c in hl.tile([batch, channels]):
        out[tile_n, tile_c] = torch.argmax(x[tile_n, :, tile_c], dim=1)
    hl.barrier()
    for tile in hl.tile(y.size(0)):
        copy[tile] = y[tile]
    return out, copy


def test_an_ordered_phase_argmax_regenerates_with_the_default_layout(
    cpu_only: None,
) -> None:
    """Each phase is a stage generated from graphs materialized fission
    supplies, which carry the layout plan: the stage's refusal of the
    tile-first layout reaches the fission driver, which rebuilds the stage's
    graphs with the default layout."""
    x = torch.empty(8, 784, 120, dtype=torch.bfloat16)
    y = torch.empty(1024, dtype=torch.bfloat16)
    bound = cpu_bind(_spatial_argmax_then_copy, (x, y))
    spec = bound.config_spec

    def config(sink: bool) -> helion.Config:
        (reduction,) = spec.reduction_loops.valid_block_ids()
        threads = {0: 1, 1: 8, reduction: 16}
        widths = {1: 8}
        return spec.normalized_config(
            helion.Config(
                block_sizes=[1, 64, 256],
                num_threads=[
                    threads.get(b, 0) for b in spec.num_threads.valid_block_ids()
                ],
                cute_vector_widths=[
                    widths.get(b, 1) for b in spec.cute_vector_widths.valid_block_ids()
                ],
                reduction_loops=[32],
                pid_type="flat",
                cute_vloop_sink=sink,
            )
        )

    with _regenerations() as signals:
        code = bound.to_code(config(True))
    assert signals == ["VloopSinkLayoutRefused"]
    assert code == bound.to_code(config(False))


def test_a_refused_sibling_lane_combine_regenerates_with_the_default_layout(
    cpu_only: None,
) -> None:
    """Under the tile-first layout the rolled sum combines its lanes across
    the vector tile's interleaved threads and refuses where their group is
    not provable under the launch (one wider on x than the tile, as other
    sections sharing it make).  The refusal regenerates the kernel with the
    default layout, like the argmax's, instead of failing it; the planned
    launch is widened on x here to stand in for such sections."""
    x = torch.empty(8, 784, 120, dtype=torch.bfloat16)
    bound = cpu_bind(_spatial_mean, (x,))
    planned = LoopedReductionStrategy._planned_thread_dims

    def wider_on_x(self: LoopedReductionStrategy) -> tuple[int, int, int]:
        dims = planned(self)
        return (dims[0] * 2, dims[1], dims[2])

    with (
        patch.object(LoopedReductionStrategy, "_planned_thread_dims", wider_on_x),
        _regenerations() as signals,
    ):
        code = bound.to_code(_strided_reduction_config(bound, sink=True))
    assert signals == ["VloopSinkLayoutRefused"]
    # The default layout: sixteen reduction threads on x, the vectors on y.
    assert "block=(16, 8, 1)" in code, code
    assert "_vsink_vec" in code, code


def test_a_capacity_decline_passes_the_layout_refusal_through(cpu_only: None) -> None:
    """Once the computed-fragment owner declines a root for its shared
    memory, a refusal of the generic lowering becomes the config's
    InvalidConfig, but the planned layout's refusal is a regeneration signal
    and passes through: the kernel is generated again with the default
    layout."""
    bound = cpu_bind(_spatial_mean, (torch.empty(8, 784, 120, dtype=torch.bfloat16),))
    root_plans = CuteRootPlans(fragment_capacity_decline=(300000, 232448))
    codegen = cast(
        "GenerateAST",
        SimpleNamespace(
            device_function=SimpleNamespace(
                cute_state=SimpleNamespace(root_plans=root_plans)
            )
        ),
    )
    explain = bound.env.backend.explain_root_failure
    refusal = kernel_generators.VloopSinkLayoutRefused("cute", "rolled argmax")
    other = helion.exc.BackendUnsupported("cute", "a lane restore")
    with bound.env:
        assert explain(codegen, refusal) is refusal
        assert isinstance(explain(codegen, other), helion.exc.InvalidConfig)


def test_a_strided_reduction_past_the_z_launch_limit_keeps_the_default_layout(
    cpu_only: None,
) -> None:
    """Two threads on each grid axis and 128 reduction threads: the
    tile-first order would launch ``(2, 2, 128)``, past the 64 threads the z
    axis allows, so the default ``(128, 2, 2)`` stays and the V-loop still
    sinks."""
    x = torch.empty(8, 784, 120, dtype=torch.bfloat16)
    bound = cpu_bind(_spatial_mean, (x,))
    config = _strided_reduction_config(
        bound,
        sink=True,
        block_sizes=(2, 16),
        grid_threads=(2, 2),
        reduction_threads=128,
        rows=256,
    )
    with _regenerations() as signals:
        code = bound.to_code(config)
    assert signals == []
    assert "block=(128, 2, 2)" in code, code
    assert _thread_axis_of(code, r"rindex_\d") == 0, code
    assert "_vsink_vec" in code, code


@pytest.mark.parametrize(
    ("unroll", "retries"),
    [
        (1, ["VloopSinkNotApplied"]),
        # The knob-off retry keeps the unroll, which no lane loop of the
        # default layout takes either: that retry turns it off.
        (8, ["VloopSinkNotApplied", "LaneUnrollNotApplied"]),
    ],
)
def test_a_strided_reduction_that_sinks_nothing_regenerates_the_knob_off_code(
    cpu_only: None, unroll: int, retries: list[str]
) -> None:
    """248-byte rows put every other row's chunks off the 16-byte packet
    alignment: no load fact is recorded and nothing sinks, so the layout the
    knob shaped goes with the knob and the knob-on code is the knob-off
    code at the same ``cute_lane_unroll``."""
    x = torch.empty(8, 784, 124, dtype=torch.bfloat16)[..., :120]
    bound = cpu_bind(_spatial_mean, (x,))

    def config(sink: bool) -> helion.Config:
        config = _strided_reduction_config(bound, sink=sink)
        config.config["cute_lane_unroll"] = unroll
        return bound.config_spec.normalized_config(config)

    with _regenerations() as signals:
        code = bound.to_code(config(True))
    assert signals == retries
    assert code == bound.to_code(config(False))


_OUT_POINTER = (
    "out.iterator + cutlass.Int32(indices_1) * cutlass.Int32(out.layout.stride[0])"
)


def _packs_the_store(
    segment: list[str],
    *,
    disjoint: bool = True,
    varying: str = "indices_1",
    traced_tensors: bool = True,
    behind: tuple[str, ...] = (),
) -> bool:
    """Whether the sink flushes the per-lane store into ``out`` that ends a
    V-loop segment (one statement per string) as one packet; ``x`` is proven
    disjoint from ``out`` or not, ``varying`` differs from lane to lane, every
    launch has both as in the trace (``traced_tensors``) or not, and the
    statements ``behind`` follow the store."""
    sinker = sink_vector_loops._Sinker(
        cast("ast.For", ast.parse("for vec_lane_1 in range(4):\n    pass").body[0]),
        device_state.CuteVloopWrapperFact(
            block_id=1,
            vec_width=4,
            lane_var="lane_1",
            vec_lane_var="vec_lane_1",
            base_index_var="lane_base_1",
            index_var="indices_1",
            mask_var=None,
            uniform_vector_mask=True,
        ),
        loads={},
        rename_groups={},
        new_var=lambda name, **_: name,
        lane_unroll=1,
        tensor_dtypes={"out": torch.float32, "x": torch.float32},
        proven_disjoint_tensor_pairs=[frozenset(("out", "x"))] if disjoint else [],
        stores={
            _OUT_POINTER: device_state.CuteVloopStoreFact(
                "vec_lane_1", "out", 4, torch.float32
            )
        },
        traced_tensors=traced_tensors,
    )
    sinker.analysis = sink_vector_loops._Analysis(
        varying={varying},
        expanded={},
        fragment_dtypes={},
        rematerialized={},
        definition_counts={},
    )
    statements = [
        ast.parse(text).body[0]
        for text in [
            *segment,
            f"({_OUT_POINTER}).store(cutlass.Float32(v))",
            *behind,
        ]
    ]
    return bool(sinker._packable_store_statements(statements, frozenset({"out"}), True))


def test_an_update_in_place_packs() -> None:
    load = f"v = ({_OUT_POINTER}).load()"
    assert _packs_the_store([load])
    assert _packs_the_store([load, load])
    # Another element, another index, or an address that holds another name that
    # differs from lane to lane (here its own ``out``).
    assert not _packs_the_store([load, "v = v + out[indices_1 - 1]"])
    assert not _packs_the_store([load.replace("indices_1", "indices_1 + 1")])
    assert not _packs_the_store([load, "indices_1 = indices_1 + 1"])
    assert not _packs_the_store([load], varying="out")
    # The value that the store of this lane has just put there.
    assert not _packs_the_store([load], behind=(load,))
    # A tensor that may overlap ``out``, and one that another launch may have.
    beside = "v = v + x[indices_1]"
    assert _packs_the_store([load, beside])
    assert not _packs_the_store([load, beside], disjoint=False)
    assert not _packs_the_store([load, beside], traced_tensors=False)
    assert not _packs_the_store([load], traced_tensors=False)


@helion.kernel(static_shapes=True)
def _update_and_sum_into(
    delta: torch.Tensor, out: torch.Tensor, x: torch.Tensor
) -> None:
    for n, c in hl.tile([delta.size(0), delta.size(2)]):
        v = (x[n, :, c].float() + delta[n, :, c].float()).to(x.dtype)
        x[n, :, c] = v
        out[n, c] = torch.sum(v.float(), dim=1)


def test_an_update_beside_its_sum_packs(cpu_only: None) -> None:
    x = torch.empty(4, 129, 128, dtype=torch.bfloat16)
    args = (torch.empty_like(x), torch.empty(4, 128), x)
    bound = cpu_bind(_update_and_sum_into, args)
    code = bound.to_code(_strided_reduction_config(bound, sink=True))
    assert "_cute_store_u16_vec(x.iterator" in code, code
    assert "x.layout.stride[2])).load()" not in code, code
    # A bundle without versions runs this code for an x at any address, too.
    held = cpu_bind(_update_and_sum_into, args)
    held.config_spec.unversioned_aot_owner = True
    code = held.to_code(_strided_reduction_config(held, sink=True))
    assert "_cute_store_u16_vec(x.iterator" not in code, code
    assert re.search(r"\(x\.iterator [^=]*\)\.load\(\)", code), code
    assert re.search(r"\(x\.iterator [^=]*\)\.store\(", code), code
    # So does a stage of that kernel, a binding of its own that is rendered while
    # the kernel's environment waits.
    assert not bound.config_spec.unversioned_aot_code
    with held.env, held.env.suspend():
        assert bound.to_code(_strided_reduction_config(bound, sink=True)) == code


@pytest.mark.parametrize("kind", ["view", "clone", "moved"])
def test_an_update_of_a_tensor_that_the_wrapper_places(
    cpu_only: None, kind: str
) -> None:
    # The trace has a stand-in for the input: it does not tell where a view that
    # the wrapper makes of it begins.
    @helion.kernel(
        static_shapes=True,
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    def update(
        flat: torch.Tensor, delta: torch.Tensor, kind: hl.constexpr
    ) -> torch.Tensor:
        strides = (16512, 128, 1)
        if kind == "moved":
            flat.as_strided_(flat.size(), flat.stride(), flat.storage_offset() // 4)
            x = flat
        elif kind == "clone":
            x = flat.clone().as_strided((4, 129, 128), strides, flat.storage_offset())
        else:
            x = flat.as_strided((4, 129, 128), strides, 5)
        result = torch.empty((4, 128), device=x.device, dtype=torch.float32)
        for n, c in hl.tile([4, 128]):
            v = (x[n, :, c].float() + delta[n, :, c].float()).to(x.dtype)
            x[n, :, c] = v
            result[n, c] = torch.sum(v.float(), dim=1)
        return result

    delta = torch.empty(4, 129, 128, dtype=torch.bfloat16)
    storage = torch.empty(delta.numel() + 8, dtype=delta.dtype)
    flat = storage[8:].view_as(delta) if kind == "moved" else storage[3:]
    bound = cpu_bind(update, (flat, delta, kind))
    code = bound.to_code(_strided_reduction_config(bound, sink=True))
    assert "_cute_store_u16_vec(" not in code, code
    name = "flat" if kind == "moved" else "x"
    assert re.search(rf"\({name}\w*\.iterator [^=]*\)\.load\(\)", code), code
    assert re.search(rf"\({name}\w*\.iterator [^=]*\)\.store\(", code), code


# The wrappers below read these at each call. The trace has what it read as literals, and
# the key of the binding does not hold it.
_limits: Any = ModuleType("limits")
_limits.dtype = torch.int32
_limits.which = 0
_ROW = torch.zeros(768)


@helion.kernel(static_shapes=True)
def _update_wide_rows(
    delta: torch.Tensor, out: torch.Tensor, width: int
) -> torch.Tensor:
    batch, rows, channels = delta.shape
    x = delta.new_ones((batch, rows, max(width, channels)))
    for n, c in hl.tile([batch, channels]):
        v = (x[n, :, c].float() + delta[n, :, c].float()).to(x.dtype)
        x[n, :, c] = v
        out[n, c] = torch.sum(v.float(), dim=1)
    return x


@helion.kernel(static_shapes=True)
def _update_in_a_type(delta: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    x = torch.ones(delta.shape, dtype=_limits.dtype, device=delta.device)
    for n, c in hl.tile([delta.size(0), delta.size(2)]):
        v = (x[n, :, c].float() + delta[n, :, c].float()).to(x.dtype)
        x[n, :, c] = v
        out[n, c] = torch.sum(v.float(), dim=1)
    return x


@helion.kernel(static_shapes=True)
def _update_one_of(
    delta: torch.Tensor, out: torch.Tensor, pair: tuple[torch.Tensor, torch.Tensor]
) -> torch.Tensor:
    x = pair[_limits.which]
    for n, c in hl.tile([delta.size(0), delta.size(2)]):
        v = (x[n, :, c].float() + delta[n, :, c].float()).to(x.dtype)
        x[n, :, c] = v
        out[n, c] = torch.sum(v.float(), dim=1)
    return x


@helion.kernel(static_shapes=True)
def _update_behind_a_second_name(
    delta: torch.Tensor, out: torch.Tensor, x: torch.Tensor
) -> None:
    other = x if _limits.which else delta.new_ones(delta.shape)
    for n, c in hl.tile([delta.size(0), delta.size(2)]):
        other[n, :, c] = delta[n, :, c]
        v = (x[n, :, c].float() + delta[n, :, c].float()).to(x.dtype)
        x[n, :, c] = v
        out[n, c] = torch.sum(v.float(), dim=1)


@helion.kernel(static_shapes=True)
def _update_a_new_one(delta: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    x = torch.ones_like(delta)
    for n, c in hl.tile([delta.size(0), delta.size(2)]):
        v = (x[n, :, c].float() + delta[n, :, c].float()).to(x.dtype)
        x[n, :, c] = v
        out[n, c] = torch.sum(v.float(), dim=1)
    return x


def test_an_update_of_a_tensor_that_is_no_argument(cpu_only: None) -> None:
    # Of these the wrapper makes one with the layout of ``delta``, which the key of the
    # binding holds.  A packet of the next ones stops the GPU where a call makes the rows
    # longer or picks a tensor at another address, and has wrong values where it makes
    # another type.  ``other`` can be a second name of ``x`` at a later call.
    delta = torch.empty(4, 129, 128, dtype=torch.bfloat16)
    x, out = torch.empty_like(delta), torch.empty(4, 128)
    with patch.multiple(_limits, dtype=delta.dtype):
        for kernel, more, packs in (
            (_update_and_sum_into, (x,), True),
            (_update_a_new_one, (), True),
            (_update_wide_rows, (2,), False),
            (_update_in_a_type, (), False),
            (_update_one_of, ((x, x.clone()),), False),
            (_update_behind_a_second_name, (x,), False),
        ):
            bound = cpu_bind(kernel, (delta, out, *more))
            code = bound.to_code(_strided_reduction_config(bound, sink=True))
            assert ("_cute_store_u16_vec(x.iterator" in code) == packs, code
            for access in ("load", "store"):
                by_element = re.search(rf"\(x\.iterator [^=]*\)\.{access}\(", code)
                assert (by_element is None) == packs, code


def test_a_store_read_back_through_a_gather_stays_per_lane() -> None:
    """A gather lowers to a bare subscript (``t[i] if mask else 0``) with no
    load call.  Reading the stored tensor that way in the store's segment
    keeps the store per lane: a later lane must see the earlier lanes'
    stores, which the packet flush would only write after the V-loop.  A
    tensor proven disjoint from it may be gathered."""
    load = "v = (x.iterator + cutlass.Int32(indices_1)).load()"
    assert _packs_the_store([load])
    assert not _packs_the_store([load], disjoint=False)
    assert not _packs_the_store([load, "back = out[indices_1]"])
    assert _packs_the_store(["v = x[indices_1]"])
    assert not _packs_the_store(["v = x[indices_1]"], disjoint=False)


@pytest.mark.parametrize(
    "load",
    [
        # A predicated packet of the sink itself and an L2-policy helper.
        "v = _cute_load_v16b_if(x.iterator + cutlass.Int32(indices_1), mask_1)",
        "v = _cute_load_l1_l2_evict_first(x.iterator + cutlass.Int32(indices_1))",
    ],
    ids=["packet", "policy_helper"],
)
def test_a_store_beside_an_unresolved_load_stays_per_lane(load: str) -> None:
    """The segment analysis does not resolve the tensor of a packet or
    helper load, so a segment holding one packs no store."""
    assert not _packs_the_store([load])


def test_strided_reduction_heuristic_seeds_the_tile_first_layout(
    cpu_only: None,
) -> None:
    """The reduction over the strided middle dim gets coalesced seeds: the
    120 channels on 16 vector threads (128 columns), 8 reduction threads over
    128-row chunks and an 8-deep lane unroll, and the seeded layout sinks."""
    x = torch.empty(8, 784, 120, dtype=torch.bfloat16)
    shift = torch.empty(120, dtype=torch.float32)
    bound = cpu_bind(_relu_and_spatial_mean, (x, shift))
    spec = bound.config_spec
    assert "cute_strided_reduction" in spec.autotuner_heuristics
    seeds = [
        seed.config
        for seed in spec.compiler_seed_configs
        if seed.config.get("cute_vloop_sink")
    ]
    assert seeds
    (reduction,) = spec.reduction_loops.valid_block_ids()
    threads = dict(
        zip(spec.num_threads.valid_block_ids(), seeds[0]["num_threads"], strict=True)
    )
    widths = dict(
        zip(
            spec.cute_vector_widths.valid_block_ids(),
            seeds[0]["cute_vector_widths"],
            strict=True,
        )
    )
    assert seeds[0]["block_sizes"] == [1, 128]
    assert threads == {0: 1, 1: 16, reduction: 8}
    assert widths[1] == 8
    assert seeds[0]["reduction_loops"] == [128]
    assert seeds[0]["cute_lane_unroll"] == 8
    code = bound.to_code(spec.normalized_config(helion.Config(**seeds[0])))
    assert _thread_axis_of(code, "lane_base_1") == 0, code
    assert "_cute_store_u16_vec(act.iterator" in code
    assert re.search(r"_vsink_store_vals\w*\.append\(", code)


def _bind_with_sink_seeds(
    kernel: helion.Kernel, args: tuple[torch.Tensor, ...]
) -> tuple[BoundKernel, list[dict[str, object]]]:
    """``kernel`` bound on CPU, with the strided heuristic's (vloop-sink)
    seed configs, of which there must be some; the twins that
    ``CuteStridedLaunchBoundHeuristic`` appends under a launch bound are not
    among them."""
    bound = cpu_bind(kernel, args)
    seeds = [
        seed.config
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("cute_vloop_sink")
        and not seed.config.get("cute_min_blocks_per_mp")
    ]
    assert seeds
    return bound, seeds


def _seed_spans_a_line(seed: dict[str, object], itemsize: int) -> bool:
    """Whether the seed's CTA rows cover at least one 128-byte L2 line."""
    block_sizes = seed["block_sizes"]
    assert isinstance(block_sizes, list)
    return max(block_sizes) * itemsize >= 128


def test_strided_reduction_seeds_stream_their_input_evict_first(
    cpu_only: None,
) -> None:
    """A column sum streams its input through once (each CTA reads its own
    columns, once): the strided seeds give its load slot the evict-first L2
    policy, which the sink's predicated packets carry (1000 columns leave a
    partial tile).  The narrow seed's CTA rows, under one 128-byte line,
    share their lines with the neighboring CTAs and keep the default."""
    bound, seeds = _bind_with_sink_seeds(
        _column_sum, (torch.empty(2048, 1000, dtype=torch.bfloat16),)
    )
    wide = [seed for seed in seeds if _seed_spans_a_line(seed, 2)]
    assert wide and len(wide) < len(seeds), seeds
    for seed in seeds:
        policies = seed.get("load_eviction_policies") or [""]
        assert isinstance(policies, list)
        assert policies[0] == ("l1_l2_first" if seed in wide else ""), seed
    code = bound.to_code(bound.config_spec.normalized_config(helion.Config(**wide[0])))
    assert re.search(r"_cute_load_v16b_if\(_vsink_ptr \+ .*'l1_l2_first'\)", code), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_sum_past_a_branch(x: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """A column sum with a per-column operand loaded on either side of a
    branch that the tile's block size decides, ahead of the stream."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    block = hl.register_block_size(x.size(1))
    for tile_c in hl.tile(x.size(1), block_size=block):
        if block >= 64:
            offset = shift[tile_c].to(torch.float32)
        else:
            offset = shift[tile_c].to(torch.float32) * 2.0
        out[tile_c] = torch.sum(x[:, tile_c].float(), 0) + offset
    return out


def test_strided_reduction_seeds_hint_the_slot_their_code_gives_the_stream(
    cpu_only: None,
) -> None:
    """The lowering emits only the branch that a config's block sizes take
    and numbers the loads as it emits them, so the stream's slot is the one
    behind that branch's load: the facts that count the loads of both
    branches put the policy one slot later, on no load of the seed's code
    (and on another tensor's, in a kernel with more loads)."""
    bound, seeds = _bind_with_sink_seeds(
        _column_sum_past_a_branch,
        (torch.empty(2048, 1000, dtype=torch.bfloat16), torch.empty(1000)),
    )
    assert bound.config_spec.load_eviction_policies.length == 4
    wide = [seed for seed in seeds if _seed_spans_a_line(seed, 2)]
    assert wide, seeds
    for seed in wide:
        assert seed["load_eviction_policies"] == ["", "l1_l2_first", "", ""], seed
    code = bound.to_code(bound.config_spec.normalized_config(helion.Config(**wide[0])))
    assert re.search(r"_cute_load_v16b_if\(_vsink_ptr \+ .*'l1_l2_first'\)", code), code
    shift_loads = [line for line in code.splitlines() if "shift.iterator" in line]
    assert shift_loads and not any("first" in line for line in shift_loads), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _spatial_mean_of_sum(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The mean of each ``[N, H*W, C]`` column of ``x + y``."""
    batch, _, channels = x.shape
    out = torch.empty([batch, channels], dtype=torch.float32, device=x.device)
    for tile_n, tile_c in hl.tile([batch, channels]):
        out[tile_n, tile_c] = torch.mean(
            x[tile_n, :, tile_c] + y[tile_n, :, tile_c].to(torch.float32), dim=1
        )
    return out


def test_strided_reduction_seeds_check_each_inputs_lines(cpu_only: None) -> None:
    """Each streamed input's CTA rows must cover a line in its own dtype:
    the narrow seed's 32 columns span 128 bytes of the float32 ``x`` but 64
    of the bfloat16 ``y``, which keeps the default policy there."""
    _, seeds = _bind_with_sink_seeds(
        _spatial_mean_of_sum,
        (
            torch.empty(256, 784, 128),
            torch.empty(256, 784, 128, dtype=torch.bfloat16),
        ),
    )
    spans = [
        (_seed_spans_a_line(seed, 4), _seed_spans_a_line(seed, 2)) for seed in seeds
    ]
    assert (True, False) in spans and (True, True) in spans, seeds
    for seed, (x_spans, y_spans) in zip(seeds, spans, strict=True):
        policies = seed.get("load_eviction_policies") or ["", ""]
        assert isinstance(policies, list)
        assert policies[:2] == [
            "l1_l2_first" if x_spans else "",
            "l1_l2_first" if y_spans else "",
        ], seed


def test_strided_reduction_seeds_need_the_tile_on_each_inputs_stride_1_dim(
    cpu_only: None,
) -> None:
    """An input whose stride-1 dim the batch indexes, not the channel tile,
    has each CTA read its tile's elements one per line (a ``y`` permuted to
    strides (1, 256, 200704)): it keeps the default policy, where ``x`` takes
    evict-first as before."""
    x = torch.empty(256, 784, 128)
    y = torch.empty(128, 784, 256).permute(2, 1, 0)
    _, seeds = _bind_with_sink_seeds(_spatial_mean_of_sum, (x, y))
    hinted = [seed for seed in seeds if seed.get("load_eviction_policies")]
    assert hinted, seeds
    for seed in seeds:
        policies = seed.get("load_eviction_policies") or ["", ""]
        assert isinstance(policies, list)
        assert policies[1] == "", seed
    for seed in hinted:
        policies = seed["load_eviction_policies"]
        assert isinstance(policies, list)
        assert policies[0] == "l1_l2_first", seed


def test_strided_reduction_seeds_keep_the_lines_of_unaligned_rows(
    cpu_only: None,
) -> None:
    """A CTA row of one 128-byte line owns it only if it starts on a line
    boundary: the narrow seed's 32 float32 columns of 120-channel rows (480
    bytes apart) straddle lines they share with the neighboring channel
    tile and keep the default policy, those of 128-channel rows (512 bytes
    apart) take evict-first.  Rows of two lines or more keep it either way."""
    for channels, aligned in ((120, False), (128, True)):
        _, seeds = _bind_with_sink_seeds(
            _spatial_mean, (torch.empty(256, 784, channels),)
        )
        widths = []
        for seed in seeds:
            block_sizes = seed["block_sizes"]
            assert isinstance(block_sizes, list)
            widths.append(max(block_sizes))
            policies = seed.get("load_eviction_policies") or [""]
            assert isinstance(policies, list)
            hinted = aligned or max(block_sizes) * 4 >= 256
            assert policies[0] == ("l1_l2_first" if hinted else ""), (channels, seed)
        assert 32 in widths, seeds


def test_strided_reduction_search_space_is_the_same_at_every_extent(
    cpu_only: None,
) -> None:
    """The strided seeds that sink a spatial mean fit some reduction extents
    only (none over 4 rows), but its strided full slice opens
    ``cute_vloop_sink`` and ``cute_lane_unroll`` at every extent:
    ``autotune_multi`` needs one search space (``structural_fingerprint``)
    across shapes."""
    fingerprints = []
    sinking = []
    for rows in (4, 16, 784):
        spec = cpu_bind(
            _spatial_mean, (torch.empty(256, rows, 128, dtype=torch.bfloat16),)
        ).config_spec
        fingerprints.append(spec.structural_fingerprint())
        sinking.append(
            any(
                seed.config.get("cute_vloop_sink")
                for seed in spec.compiler_seed_configs
            )
        )
    assert sinking == [False, True, True], sinking
    assert fingerprints[0] == fingerprints[1] == fingerprints[2]


def test_strided_reduction_seeds_record_what_runs(cpu_only: None) -> None:
    """A chunk clamped to a short reduction keeps its seed only where the
    single pass stays a rolled loop: from 8 rows, so a 7-row spatial mean,
    which runs persistent, gets no sinking seed.  A kept seed records the
    threads and lane unroll its code runs: at most one reduction thread a row
    and an unroll no deeper than each thread's rows (the narrow seed of a
    49-row spatial mean over 4 images: 64 threads, no unroll, the block its
    code launches)."""
    spec = cpu_bind(
        _spatial_mean, (torch.empty(128, 7, 256, dtype=torch.bfloat16),)
    ).config_spec
    assert not any(
        seed.config.get("cute_vloop_sink") for seed in spec.compiler_seed_configs
    )
    bound, seeds = _bind_with_sink_seeds(
        _spatial_mean, (torch.empty(4, 49, 256, dtype=torch.bfloat16),)
    )
    (reduction,) = bound.config_spec.reduction_loops.valid_block_ids()
    slot = list(bound.config_spec.num_threads.valid_block_ids()).index(reduction)
    rows = []
    for seed in seeds:
        threads = seed["num_threads"]
        chunks = seed["reduction_loops"]
        assert isinstance(threads, list) and isinstance(chunks, list)
        unroll = seed.get("cute_lane_unroll", 1)
        assert isinstance(unroll, int)
        assert threads[slot] * unroll <= chunks[0], seed
        rows.append(threads[slot])
    assert 64 in rows, seeds


def test_strided_reduction_seeds_take_a_views_offset_as_line_aligned(
    cpu_only: None,
) -> None:
    """The line check reads the strides: the channel slice ``[..., 4:124]`` of
    a float32 [256, 784, 128] activation keeps 512-byte rows, so the narrow
    seed's 32 columns take evict-first though the slice starts each row 16
    bytes into a line.  The binding does not key on the storage offset, so a
    check of the example's offset could leave a stale hint; the policy costs
    bandwidth, never a value."""
    _, seeds = _bind_with_sink_seeds(
        _spatial_mean, (torch.empty(256, 784, 128)[..., 4:124],)
    )
    narrow = []
    for seed in seeds:
        block_sizes = seed["block_sizes"]
        assert isinstance(block_sizes, list)
        if max(block_sizes) == 32:
            narrow.append(seed)
    assert narrow, seeds
    for seed in narrow:
        policies = seed.get("load_eviction_policies") or [""]
        assert isinstance(policies, list)
        assert policies[0] == "l1_l2_first", seed


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _spatial_variance(x: torch.Tensor) -> torch.Tensor:
    """The variance of each ``[N, H*W, C]`` column, its mean first: a
    reduction that reads its input twice."""
    batch, _, channels = x.shape
    out = torch.empty([batch, channels], dtype=torch.float32, device=x.device)
    for tile_n, tile_c in hl.tile([batch, channels]):
        xt = x[tile_n, :, tile_c].to(torch.float32)
        mean = torch.mean(xt, dim=1, keepdim=True)
        out[tile_n, tile_c] = torch.mean((xt - mean) * (xt - mean), dim=1)
    return out


def test_strided_reduction_seeds_keep_the_lines_of_inputs_read_again(
    cpu_only: None,
) -> None:
    """No evict-first for an input other CTAs or later passes read again: a
    per-channel shift every CTA of a channel tile shares (the seeds' rolled
    reduction lowers it ahead of its loop, into the first slot, while the
    streamed ``x`` keeps the policy), an input broadcast over the batch
    (every batch CTA reads the same lines), and the input of a mean then a
    variance, which the rolled reduction reads in two passes."""
    bound, seeds = _bind_with_sink_seeds(
        _relu_and_spatial_mean,
        (
            torch.empty(8, 784, 120, dtype=torch.bfloat16),
            torch.empty(120, dtype=torch.float32),
        ),
    )
    wide = [seed for seed in seeds if _seed_spans_a_line(seed, 2)]
    assert wide
    for seed in wide:
        policies = seed["load_eviction_policies"]
        assert isinstance(policies, list)
        assert policies[:2] == ["", "l1_l2_first"], seed
    code = bound.to_code(bound.config_spec.normalized_config(helion.Config(**wide[0])))
    shift_loads = [line for line in code.splitlines() if "shift.iterator" in line]
    assert shift_loads, code
    assert not any("first" in line for line in shift_loads), shift_loads
    for kernel, x in (
        (
            _spatial_mean,
            torch.empty(1, 784, 120, dtype=torch.bfloat16).expand(128, 784, 120),
        ),
        (_spatial_variance, torch.empty(8, 3136, 256, dtype=torch.bfloat16)),
    ):
        _, seeds = _bind_with_sink_seeds(kernel, (x,))
        for seed in seeds:
            policies = seed.get("load_eviction_policies") or ()
            assert isinstance(policies, (list, tuple))
            assert not any(policies), (kernel.name, seed)


def test_strided_reduction_heuristic_seeds_beside_the_register_tile(
    cpu_only: None,
) -> None:
    """512 rows fit the register tile's persistent layout, whose seeds beat
    the measured shapes of the strided ones on such column sums: only shapes of a
    grid of few CTAs, or the one for a grid of many, join it.  128 rows are one chunk of
    those, and none does.  2048 rows do not fit the register tile."""
    fields = ("block_sizes", "num_threads", "reduction_loops", "cute_lane_unroll")
    for x, register_tile, expected in (
        (torch.empty(128, 65536), True, []),
        (torch.empty(512, 65536), True, [([64], [16, 16], [128], 8)]),
        # Rows that are only 4-byte aligned: packets of two elements, a full CTA.
        (
            torch.empty(256, 163842, dtype=torch.bfloat16)[:, :163840],
            True,
            [([128], [64, 16], [128], 8)],
        ),
        (
            torch.empty(1024, 16384),
            True,
            [
                ([16], [4, 32], [256], 8),
                ([128], [32, 32], [256], 8),
                ([64], [16, 32], [256], 8),
            ],
        ),
        (torch.empty(2048, 1024), False, [([64], [16, 8], [128], 8)]),
    ):
        spec = cpu_bind(_column_sum, (x,)).config_spec
        heuristics = spec.autotuner_heuristics
        assert ("cute_register_tile" in heuristics) == register_tile, x.shape
        assert ("cute_strided_reduction" in heuristics) == bool(expected), x.shape
        seeds = _sunk_seeds(spec, *fields)
        if register_tile:
            assert seeds == expected, x.shape
        else:
            assert seeds[0] == expected[0]


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _column_sum_of_a_placed_view(flat: torch.Tensor) -> torch.Tensor:
    """``_column_sum`` of 512 rows that the wrapper places in the storage of ``flat``."""
    x = flat.as_strided((512, 8224), (8226, 1), 5)
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        out[tile_c] = torch.sum(x[:, tile_c], 0)
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _column_sum_of_a_placed_copy(flat: torch.Tensor) -> torch.Tensor:
    """``_column_sum`` of 512 rows that the wrapper places in a copy of ``flat``."""
    x = flat.clone().as_strided((512, 8224), (8226, 1), flat.storage_offset())
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        out[tile_c] = torch.sum(x[:, tile_c], 0)
    return out


@pytest.mark.parametrize(
    "kernel", [_column_sum_of_a_placed_view, _column_sum_of_a_placed_copy]
)
def test_no_packet_seed_beside_the_register_tile_for_a_view_of_the_wrapper(
    cpu_only: None, kernel: helion.Kernel
) -> None:
    """Where such a view starts is what codegen's proof can get wrong
    (see ``input_view_layout.record_view_placements``), and no other seed of
    this kernel loads packets."""
    flat = torch.empty(512 * 8226 + 16)[1:]
    spec = cpu_bind(kernel, (flat,)).config_spec
    assert "cute_register_tile" in spec.autotuner_heuristics
    assert not _sunk_seeds(spec, "block_sizes")
    x = torch.empty(512, 8226)[:, :8224]
    assert _sunk_seeds(cpu_bind(_column_sum, (x,)).config_spec, "block_sizes")


@pytest.mark.parametrize(
    ("rows", "dtype"), [(512, torch.float32), (512, torch.int32), (64, torch.int32)]
)
def test_no_packet_seed_where_a_kernel_has_no_other_in_an_aot_bundle(
    cpu_only: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    rows: int,
    dtype: torch.dtype,
) -> None:
    """A bundle's code runs for inputs at any address.  A cache that takes the binding
    after its seeds were ranked has them ranked again.  (Up to 128 rows
    ``_shapes_by_the_grid`` plants no seed, so only the match of integers asks for
    that.)"""
    args = (torch.empty(rows, 8226, dtype=dtype)[:, :8224], torch.empty(8224))
    bound = cpu_bind(_column_sum_into, args)
    assert _sunk_seeds(bound.config_spec, "block_sizes")
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path / "aot"))
    hardware = HardwareInfo("cuda", "NVIDIA B200", "13.0", "sm100")
    with patch("helion.autotuner.aot_cache.get_hardware_info", return_value=hardware):
        AOTAutotuneCache(LFBOTreeSearch(bound, args))
    settings = _column_sum_into.settings
    monkeypatch.setattr(settings, "autotune_cache", "AOTAutotuneCache")
    bundled = cpu_bind(_column_sum_into, args).config_spec
    assert bundled.unversioned_aot_bundle
    assert not _sunk_seeds(bundled, "block_sizes")
    assert bound.config_spec.compiler_seed_configs == bundled.compiler_seed_configs


def test_no_packet_seed_of_integers_for_a_stage_of_an_aot_bundle(
    cpu_only: None,
) -> None:
    """The match of integers plants its seeds on tensors that every launch has as the
    trace has them (``accesses_traced_tensors``), which a bundle's code is not
    launched with.  Nor is the code of a stage of its kernel, a binding of its own
    that is planned while the kernel's environment waits."""
    args = (torch.empty(64, 8226, dtype=torch.int32)[:, :8224], torch.empty(8224))
    held, stage = (cpu_bind(_column_sum_into, args) for _ in range(2))
    held.config_spec.unversioned_aot_owner = True
    assert not stage.config_spec.unversioned_aot_code
    device_ir = stage.host_function.device_ir
    with stage.env, stage.host_function:
        assert accesses_traced_tensors(device_ir)
    with held.env, held.env.suspend(), stage.env, stage.host_function:
        assert not accesses_traced_tensors(device_ir)
    with held.env, held.env.suspend():
        planned = cpu_bind(_column_sum_into, args).config_spec
    assert _sunk_seeds(stage.config_spec, "block_sizes")
    assert not _sunk_seeds(planned, "block_sizes")


def _sunk_seeds(spec: ConfigSpec, *fields: str) -> list[tuple[Any, ...]]:
    """``fields`` of each compiler seed of ``spec`` that sinks its V-loop
    (the strided-reduction seeds, without the twins that
    ``CuteStridedLaunchBoundHeuristic`` appends under a launch bound),
    ``reduction_threads`` naming the ``num_threads`` entry of the rolled
    reduction."""
    (reduction,) = spec.reduction_loops.valid_block_ids()

    def value(seed: helion.Config, field: str) -> object:
        if field == "reduction_threads":
            return spec.num_threads.config_get(seed.config["num_threads"], reduction)
        return seed.config[field]

    return [
        tuple(value(seed, field) for field in fields)
        for seed in spec.compiler_seed_configs
        if seed.config.get("cute_vloop_sink")
        and not seed.config.get("cute_min_blocks_per_mp")
    ]


def test_strided_reduction_heuristic_seeds_narrow_tiles_for_a_small_grid(
    cpu_only: None,
) -> None:
    """128 images of 144 channels: the 128-column seeds launch 256 CTAs that
    each walk 3136 rows, so a 16-column seed (1152 CTAs) with 64 reduction
    threads joins them.  That grid has nearly twice the 4 CTAs per SM the
    narrow tile was sized for, so a twin with half the reduction threads
    (the target's threads over the grid's CTAs) follows the narrow seed."""
    x = torch.empty(128, 3136, 144, dtype=torch.bfloat16)
    shift = torch.empty(144, dtype=torch.float32)
    bound = cpu_bind(_relu_and_spatial_mean, (x, shift))
    spec = bound.config_spec
    seeds = _sunk_seeds(
        spec, "block_sizes", "reduction_threads", "reduction_loops", "cute_lane_unroll"
    )
    assert ([1, 128], 8, [128], 8) in seeds, seeds
    narrow = seeds.index(([1, 16], 64, [512], 8))
    assert seeds[narrow + 1] == ([1, 16], 32, [256], 8), seeds


@pytest.mark.parametrize(
    ("rows", "threads", "chunk"),
    [
        (200, 128, 256),
        (300, 128, 512),
        (1000, 128, 1024),
        (2048, 128, 1024),
        (3000, 256, 2048),
        (4096, 256, 2048),
        (36000, 512, 4096),
    ],
)
def test_strided_reduction_heuristic_widens_the_narrow_seed_on_a_tiny_grid(
    cpu_only: None, rows: int, threads: int, chunk: int
) -> None:
    """512 fp32 columns over a lone grid axis: even one 4-wide vector per CTA
    launches only 128 CTAs, so the narrow seed takes up to 512 reduction
    threads (the thread count of the 4 CTAs per SM it cannot launch), as many
    as keep its chunk of 8 rows a thread shorter than the reduction.  Up to
    1024 rows, the chunk of its 128 threads alone reaches the reduction's
    length, and the seed runs the reduction in one pass of a chunk clamped
    to the next power of two."""
    x = torch.empty(rows, 512, dtype=torch.float32)
    bound = cpu_bind(_column_sum, (x,))
    spec = bound.config_spec
    seeds = _sunk_seeds(spec, "block_sizes", "reduction_threads", "reduction_loops")
    assert ([4], threads, [chunk]) in seeds, seeds


@pytest.mark.parametrize(
    ("shape", "dtype", "blocks"),
    [
        ((4096, 4096), torch.float32, [([32], 128, [1024]), ([16], 128, [1024])]),
        ((2048, 2048), torch.float32, [([16], 256, [2048]), ([8], 256, [2048])]),
        ((8192, 8192), torch.bfloat16, [([64], 128, [1024]), ([32], 128, [1024])]),
        # A CTA for each SM would take 256 columns, and takes 128.
        ((2048, 32768), torch.float32, [([128], 32, [256]), ([64], 32, [256])]),
        # The narrow tile is the block of 512 threads already.
        ((8192, 512), torch.float32, [([4], 1024, [8192])]),
    ],
)
def test_strided_reduction_heuristic_seeds_a_block_for_each_sm(
    cpu_only: None,
    shape: tuple[int, int],
    dtype: torch.dtype,
    blocks: list[tuple[list[int], int, list[int]]],
) -> None:
    """Beside a narrow tile: about one CTA of 1024 threads for each of the 148 SMs, and
    CTAs of 512 threads on half the columns."""
    spec = cpu_bind(_column_sum, (torch.empty(shape, dtype=dtype),)).config_spec
    seeds = _sunk_seeds(spec, "block_sizes", "reduction_threads", "reduction_loops")
    first = seeds.index(blocks[0])
    assert seeds[first : first + len(blocks)] == blocks, seeds


@pytest.mark.parametrize("channels", [64])
def test_an_empty_batch_keeps_the_strided_seeds(cpu_only: None, channels: int) -> None:
    """An empty batch launches no CTA: no narrow tile (64 channels, where
    the first seed has several tile threads) is planted, and the heuristic's
    other seeds stay, those of a batch of 4 whose tile holds every channel.
    The narrow tile counted its reduction threads by dividing by the CTAs,
    and the runner of the heuristics drops a heuristic that raises with
    every seed of it."""
    fields = ("block_sizes", "num_threads", "reduction_loops", "cute_vector_widths")
    seeds = {}
    for batch in (0, 4):
        x = torch.empty(batch, 25088, channels, dtype=torch.bfloat16)
        spec = cpu_bind(_spatial_mean, (x,)).config_spec
        assert "cute_strided_reduction" in spec.autotuner_heuristics, batch
        seeds[batch] = _sunk_seeds(spec, *fields)
    assert seeds[0]
    assert seeds[0] == [seed for seed in seeds[4] if seed[0] == [1, channels]]


def test_strided_reduction_heuristic_seeds_a_grid_with_an_empty_axis(
    cpu_only: None,
) -> None:
    """A batch of no images launches no CTA at any tile width, so it is not
    short of CTAs: no narrow seed joins the three measured shapes, which
    are the seeds of a batch large enough to need none.  The narrow shape
    must not divide by the grid's CTAs there: the ranked pass skips a
    heuristic whose builder raises, which would leave the kernel without
    its strided seeds.  Where the rows are empty too, no seed fits, and the
    builder returns none rather than raising."""
    spec = cpu_bind(
        _spatial_mean, (torch.empty(0, 3136, 144, dtype=torch.bfloat16),)
    ).config_spec
    assert "cute_strided_reduction" in spec.autotuner_heuristics
    assert _sunk_seeds(
        spec, "block_sizes", "reduction_threads", "reduction_loops", "cute_lane_unroll"
    ) == [
        ([1, 128], 8, [128], 8),
        ([1, 256], 8, [64], 8),
        ([1, 128], 16, [128], 4),
    ]
    bound = cpu_bind(_spatial_mean, (torch.empty(0, 0, 144, dtype=torch.bfloat16),))
    assert bound.host_function is not None
    with bound.env:
        assert (
            CuteStridedReductionHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )
            == []
        )


def _spatial_sum_of_a_count(x: torch.Tensor, n: int) -> torch.Tensor:
    """The column sums of the first ``n`` images of an ``[N, H*W, C]``
    input: a grid axis that an argument sizes."""
    out = torch.empty([n, x.size(2)], dtype=torch.float32, device=x.device)
    for tile_n, tile_c in hl.tile([n, x.size(2)]):
        out[tile_n, tile_c] = torch.sum(x[tile_n, :, tile_c], 1)
    return out


def test_strided_reduction_heuristic_seeds_a_binding_made_at_a_count_of_zero(
    cpu_only: None,
) -> None:
    """A grid axis sized by an ``int`` argument is keyed by the argument's
    type, so the binding made at a count of 0 serves the calls with a grid
    as well.  It has the strided seeds, which the narrow shape's division
    by no CTAs used to cost it."""
    kernel = helion.kernel(
        _spatial_sum_of_a_count,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    x = torch.empty(4, 2048, 768)
    with cpu_render_target(
        fake_device_sm_count=148, num_sm=148, reduction_smem_budget_bytes=232448
    ):
        bound = kernel.bind((x, 0))
        assert kernel.bind((x, 1)) is bound
    spec = bound.config_spec
    assert "cute_strided_reduction" in spec.autotuner_heuristics
    assert _sunk_seeds(spec, "block_sizes")


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_sum_on_a_registered_block(x: torch.Tensor) -> torch.Tensor:
    """``_column_sum`` with its tile on a registered block size, whose size
    hint an empty extent does not replace."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    block = hl.register_block_size(256)
    for tile_c in hl.tile(x.size(1), block_size=block):
        out[tile_c] = torch.sum(x[:, tile_c].float(), 0)
    return out


def test_reduction_seed_builders_return_on_an_empty_tile_axis(cpu_only: None) -> None:
    """A tile axis of no columns has no fragment to give a thread, so the
    register tile declines the kernel (512 rows, which it takes of a tile
    with columns), and the strided reduction, whose match asks the register
    tile first, finds no seed that fits.  Both builders return rather than
    raise, which the ranked pass would hide by skipping the heuristic.  The
    strided seeds are sized by the size hint, which a registered block size
    keeps over an empty extent: there the register tile declines the empty
    tile all the same, and the strided seeds are planted."""
    x = torch.empty_strided((512, 0), (8, 1), dtype=torch.bfloat16)
    bound = cpu_bind(_column_sum, (x,))
    assert bound.host_function is not None
    device_ir = bound.host_function.device_ir
    with bound.env:
        assert not CuteRegisterTileHeuristic.is_eligible(bound.env, device_ir)
        assert (
            CuteStridedReductionHeuristic.get_seed_configs(bound.env, device_ir) == []
        )
    spec = cpu_bind(_column_sum_on_a_registered_block, (x,)).config_spec
    assert "cute_register_tile" not in spec.autotuner_heuristics
    assert "cute_strided_reduction" in spec.autotuner_heuristics
    assert _sunk_seeds(spec, "block_sizes")


def test_strided_reduction_heuristic_seeds_a_short_reduction_in_one_chunk(
    cpu_only: None,
) -> None:
    """129 to 256 rows fit one 256-row chunk: beside the 128-row chunks, a
    seed gives each of 16 reduction threads 16 rows in one pass with the
    deepest lane unroll.  Up to 256 rows, a seed whose chunk would be longer
    than the rows runs them in one pass of a chunk clamped to the next power
    of two (40 and 64 rows get 64-row chunks, 100 and 128 rows 128-row chunks
    beside the 64-row ones); 3136 rows get no one-chunk seed."""
    for rows in (40, 64, 100, 128, 196, 256, 3136):
        expected = 128 < rows <= 256
        x = torch.empty(8, rows, 120, dtype=torch.bfloat16)
        shift = torch.empty(120, dtype=torch.float32)
        spec = cpu_bind(_relu_and_spatial_mean, (x, shift)).config_spec
        seeds = _sunk_seeds(
            spec, "reduction_loops", "cute_lane_unroll", "reduction_threads"
        )
        one_pass = 1 << (rows - 1).bit_length()
        assert all(
            seed[0][0] < rows or (seed[0][0] == one_pass and rows <= 256)
            for seed in seeds
        ), (rows, seeds)
        # The narrow seed's threads walk one row each of a clamped chunk, so
        # it records no unroll.
        if rows <= 64:
            assert [seed[:2] for seed in seeds] == [([64], 8), ([64], 4), ([64], 1)]
        elif rows <= 128:
            assert [seed[:2] for seed in seeds] == [
                ([128], 8),
                ([64], 8),
                ([128], 4),
                ([128], 1),
            ], (rows, seeds)
        assert (([256], 16, 16) in seeds) is expected, (rows, seeds)


def _line_warp_twins(
    kernel: helion.Kernel, args: tuple[torch.Tensor, ...]
) -> tuple[BoundKernel, list[dict[str, object]], list[dict[str, object]]]:
    """``kernel`` bound on CPU, with its strided seeds split into the other
    shapes and the line-per-warp twins: a warp of tile threads whose CTA row
    is one 128-byte line of ``args[0]``."""
    bound, seeds = _bind_with_sink_seeds(kernel, args)
    spec = bound.config_spec
    (tile,) = (
        block
        for block in spec.block_sizes.valid_block_ids()
        if any(
            spec.cute_vector_widths.config_get(seed["cute_vector_widths"], block, 1) > 1
            for seed in seeds
        )
    )
    line_columns = 128 // args[0].dtype.itemsize

    def is_twin(seed: dict[str, object]) -> bool:
        return (
            spec.num_threads.config_get(seed["num_threads"], tile) == 32
            and spec.block_sizes.config_get(seed["block_sizes"], tile) == line_columns
        )

    twins = [seed for seed in seeds if is_twin(seed)]
    # The twins close the list: the seeds before them are the ones without.
    assert seeds[len(seeds) - len(twins) :] == twins, seeds
    return bound, seeds[: len(seeds) - len(twins)], twins


def test_strided_reduction_heuristic_seeds_line_per_warp_twins(
    cpu_only: None,
) -> None:
    """Token sums over 196 rows of 768 bf16 channels (rows 1536 bytes apart,
    on line boundaries): beside the 16-byte seeds, two twins put a warp along
    the tile with one 4-byte packet a thread, so the block is the warp's 64
    columns, one 128-byte line of a row.  Their rows are the 16-thread
    shapes': the measured 128-row chunks at a 4-deep unroll and the one-chunk
    seed's 256 rows at 16.  Both streamed inputs go evict-first, and the twin
    sinks predicated 4-byte packets with the tile on ``thread_idx[0]``."""
    x = torch.empty(8, 196, 768, dtype=torch.bfloat16)
    y = torch.empty(8, 196, 768, dtype=torch.bfloat16)
    bound, wide, twins = _line_warp_twins(_spatial_mean_of_sum, (x, y))
    spec = bound.config_spec
    (reduction,) = spec.reduction_loops.valid_block_ids()
    assert all(max(seed["cute_vector_widths"]) == 8 for seed in wide), wide
    assert [
        (
            seed["block_sizes"],
            max(seed["cute_vector_widths"]),
            spec.num_threads.config_get(seed["num_threads"], reduction),
            seed["reduction_loops"],
            seed["cute_lane_unroll"],
        )
        for seed in twins
    ] == [([1, 64], 2, 16, [128], 4), ([1, 64], 2, 16, [256], 16)]
    for seed in (wide[0], *twins):
        policies = seed["load_eviction_policies"]
        assert isinstance(policies, list)
        assert policies[:2] == ["l1_l2_first", "l1_l2_first"], seed
    code = bound.to_code(spec.normalized_config(helion.Config(**twins[0])))
    assert "block=(32, 16, 1)" in code, code
    assert code.count("_cute_load_v4b_if(") == 2 * 4, code
    assert _thread_axis_of(code, "lane_base_1") == 0, code
    # A reduction past the one-chunk seed's 256 rows keeps the rolled twin.
    long_rows = torch.empty(8, 324, 768, dtype=torch.bfloat16)
    _, _, twins = _line_warp_twins(_spatial_mean_of_sum, (long_rows, long_rows))
    assert [seed["reduction_loops"] for seed in twins] == [[128]], twins


def test_line_per_warp_twins_take_their_hints_at_their_own_width(
    cpu_only: None,
) -> None:
    """A second streamed input whose rows start inside a line (769 elements
    apart).  CTA rows of two lines or more own all but their end lines, so
    the 16-byte seeds' 128 columns hint it; the twins' one-line rows share
    both of the lines they straddle, and the twins hint the first input
    alone."""
    x = torch.empty(8, 196, 768, dtype=torch.bfloat16)
    inside = torch.empty(8, 196, 769, dtype=torch.bfloat16)[:, :, :768]
    _, wide, twins = _line_warp_twins(_spatial_mean_of_sum, (x, inside))

    def hints(seed: dict[str, object]) -> list[str]:
        policies = seed["load_eviction_policies"]
        assert isinstance(policies, list)
        return policies[:2]

    assert hints(wide[0]) == ["l1_l2_first", "l1_l2_first"], wide[0]
    assert [hints(seed) for seed in twins] == [["l1_l2_first", ""]] * 2, twins


def test_line_per_warp_twins_follow_the_first_load(cpu_only: None) -> None:
    """The twins' line rule reads the input of the first load the reduction
    matches, as the seeds' packet width does.  Rows 776 elements apart are
    16-byte aligned and start inside a line: as the second input they leave
    the kernel its twins, as the first they leave it the 16-byte seeds
    alone."""
    x = torch.empty(8, 196, 768, dtype=torch.bfloat16)
    inside = torch.empty(8, 196, 776, dtype=torch.bfloat16)[:, :, :768]
    _, wide, twins = _line_warp_twins(_spatial_mean_of_sum, (x, inside))
    assert len(twins) == 2, twins
    _, swapped, no_twins = _line_warp_twins(_spatial_mean_of_sum, (inside, x))
    assert no_twins == [], no_twins
    assert len(swapped) == len(wide), swapped
    assert all(max(seed["cute_vector_widths"]) == 8 for seed in swapped), swapped


def test_short_strided_reductions_get_a_single_thread_line_twin(
    cpu_only: None,
) -> None:
    """A squeeze-excite pool over 49 positions of 960 bf16 channels (rows
    1920 bytes apart, on line boundaries), the shape of better-benchmark's
    channels-last BatchNorm-ReLU means: the reduction fits one 64-row chunk,
    so the last twin gives each thread of a warp along the channels its two
    columns' 49 rows in lanes of 8, with one reduction thread.  The CTA is
    that warp, and it combines nothing across threads: no shared memory and
    no barrier.  81 rows keep the 16-thread twin alone."""
    x = torch.empty(8, 49, 960, dtype=torch.bfloat16)
    bound, _, twins = _line_warp_twins(_spatial_mean, (x,))
    spec = bound.config_spec
    (reduction,) = spec.reduction_loops.valid_block_ids()
    single = twins[-1]
    assert len(twins) == 2, twins
    assert (
        single["block_sizes"],
        spec.num_threads.config_get(single["num_threads"], reduction),
        spec.cute_vector_widths.config_get(single["cute_vector_widths"], reduction),
        max(
            spec.cute_vector_widths.config_get(single["cute_vector_widths"], block)
            for block in spec.block_sizes.valid_block_ids()
        ),
        single["reduction_loops"],
        single["cute_lane_unroll"],
    ) == ([1, 64], 1, 8, 2, [64], 1), single
    code = bound.to_code(spec.normalized_config(helion.Config(**single)))
    assert "block=(32, 1, 1)" in code, code
    assert "_cute_load_v4b_if(" in code, code
    assert _thread_axis_of(code, "lane_base_1") == 0, code
    assert "smem" not in code and "sync_threads" not in code, code
    _, _, longer = _line_warp_twins(
        _spatial_mean, (torch.empty(8, 81, 960, dtype=torch.bfloat16),)
    )
    assert [
        spec.num_threads.config_get(seed["num_threads"], reduction) for seed in longer
    ] == [16], longer


@pytest.mark.parametrize(
    ("args", "twins"),
    [
        # fp32: the line's share of a thread is one element, which nothing
        # sinks.
        pytest.param((torch.empty(8, 196, 768),), 0, id="fp32"),
        # Rows 240 bytes apart start inside a line: a warp's packets would
        # straddle two lines, shared with the neighboring CTA.  49 rows would
        # get both twins on line boundaries (rows 256 bytes apart).
        pytest.param(
            (torch.empty(8, 49, 120, dtype=torch.bfloat16),),
            0,
            id="rows_inside_a_line",
        ),
        # A channel slice of rows on line boundaries: 66 columns align only
        # two-element vectors, the packet every seed already has.
        pytest.param(
            (torch.empty(8, 196, 128, dtype=torch.bfloat16)[:, :, :66],),
            0,
            id="two_element_rows",
        ),
        # 32 columns of rows on line boundaries: no 64-column block.
        pytest.param(
            (torch.empty(8, 196, 64, dtype=torch.bfloat16)[:, :, :32],),
            0,
            id="tile_under_a_line",
        ),
        # 32 rows leave the 16-thread twin's threads two rows each, under its
        # 4-deep unroll: the single-thread twin alone.  From 33 rows (one
        # clamped 64-row chunk) both fit, and past 64 rows the 16-thread twin
        # alone.
        pytest.param(
            (torch.empty(8, 32, 768, dtype=torch.bfloat16),), 1, id="short_reduction"
        ),
        pytest.param(
            (torch.empty(8, 33, 768, dtype=torch.bfloat16),), 2, id="one_clamped_chunk"
        ),
        pytest.param(
            (torch.empty(8, 65, 768, dtype=torch.bfloat16),),
            1,
            id="past_single_thread_rows",
        ),
    ],
)
def test_strided_reduction_heuristic_declines_line_per_warp_twins(
    cpu_only: None, args: tuple[torch.Tensor, ...], twins: int
) -> None:
    """Each condition of a line-per-warp twin, at a shape that fails it
    alone: the other strided seeds stay."""
    _, wide, found = _line_warp_twins(_spatial_mean, args)
    assert wide and len(found) == twins, (wide, found)


# better-benchmark's channels-last BatchNorm training chain
# (var_mean_var_mean_mean_0efb69a14422): Welford partials over 49 blocks of
# 128 rows, their combine over the 49 blocks, and a spatial mean over 49
# positions.


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bn_welford_partials(
    x_rows: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    splits, rows, channels = x_rows.shape
    mean_p = torch.empty([splits, channels], dtype=torch.float32, device=x_rows.device)
    m2_p = torch.empty([splits, channels], dtype=torch.float32, device=x_rows.device)
    weight_p = torch.empty(
        [splits, channels], dtype=torch.float32, device=x_rows.device
    )
    for tile_s, tile_c in hl.tile([splits, channels]):
        values = x_rows[tile_s, :, tile_c].to(torch.float32)
        block_mean = torch.mean(values, dim=1)
        centered = values - block_mean[:, None, :]
        mean_p[tile_s, tile_c] = block_mean
        m2_p[tile_s, tile_c] = torch.sum(centered * centered, dim=1)
        weight_p[tile_s, tile_c] = hl.full([tile_s, tile_c], rows, torch.float32)
    return mean_p, m2_p, weight_p


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bn_welford_combine(
    mean_p: torch.Tensor, m2_p: torch.Tensor, weight_p: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    splits, channels = mean_p.shape
    mean_out = torch.empty([channels], dtype=torch.float32, device=mean_p.device)
    rstd_out = torch.empty([channels], dtype=torch.float32, device=mean_p.device)
    for tile_c in hl.tile(channels):
        means = mean_p[:, tile_c]
        weights = weight_p[:, tile_c]
        total = torch.sum(weights, dim=0)
        mean = torch.sum(means * weights, dim=0) / total
        delta = means - mean[None, :]
        m2 = torch.sum(m2_p[:, tile_c] + weights * delta * delta, dim=0)
        rstd_out[tile_c] = torch.rsqrt(m2 / total + 1e-05)
        mean_out[tile_c] = mean
    return mean_out, rstd_out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bn_relu_spatial_mean(
    x_rows: torch.Tensor, mean: torch.Tensor, rstd: torch.Tensor
) -> torch.Tensor:
    batch, hw, channels = x_rows.shape
    pooled = torch.empty([batch, channels], dtype=x_rows.dtype, device=x_rows.device)
    for tile_n, tile_c in hl.tile([batch, channels]):
        y = (
            x_rows[tile_n, :, tile_c].to(torch.float32) - mean[tile_c][None, None, :]
        ) * rstd[tile_c][None, None, :]
        pooled[tile_n, tile_c] = torch.mean(torch.relu(y), dim=1).to(pooled.dtype)
    return pooled


def test_strided_reduction_heuristic_seeds_every_kernel_of_a_batchnorm_chain(
    cpu_only: None,
) -> None:
    """The 128-row partials keep their 128-row chunks clamped to one pass
    beside the 64-row ones, and the 49-row combine and spatial mean get
    64-row single-pass seeds: 4, 4 and 3, with ``cute_vloop_sink`` and
    ``cute_lane_unroll`` open to the search.  The configs a cold autotune
    found from these seeds ran the chain in 25.3 us, against 32.3 us for
    those found without them (B200).  The two kernels over bf16 rows (1408
    channels, on line boundaries) each add one line-per-warp twin, and the
    49-row spatial mean a second one with a single reduction thread.  The
    partials' narrow tile (64 columns: 1078 CTAs for the 592 it was sized
    for) also adds its twin with half the reduction threads."""
    partials = torch.empty(49, 1408, dtype=torch.float32)
    channels = torch.empty(1408, dtype=torch.float32)
    for kernel, args, count in (
        (_bn_welford_partials, (torch.empty(49, 128, 1408, dtype=torch.bfloat16),), 6),
        (_bn_welford_combine, (partials, partials, partials), 4),
        (
            _bn_relu_spatial_mean,
            (torch.empty(128, 49, 1408, dtype=torch.bfloat16), channels, channels),
            5,
        ),
    ):
        spec = cpu_bind(kernel, args).config_spec
        seeds = _sunk_seeds(spec, "reduction_loops")
        assert len(seeds) == count, (kernel.name, seeds)
        fields = spec._flat_fields()
        assert set(fields["cute_vloop_sink"].search_choices) == {False, True}
        assert set(fields["cute_lane_unroll"].search_choices) == {1, 2, 4, 8, 16}


@pytest.mark.parametrize(
    ("width", "vec", "columns", "tile_threads", "packet_load"),
    (
        # Rows of 1026 bf16 elements are only 4-byte aligned (the BERT
        # vocabulary gradient's 30522 too): 2-element vectors, four times
        # the tile threads of a 16-byte vector, the wider tile first.
        (1026, 2, 256, 128, "_cute_load_v4b_if("),
        # 8-byte aligned rows of 1028: 4-element vectors, twice the tile
        # threads of a 16-byte vector, the wider tile first.
        (1028, 4, 256, 64, "_cute_load_v8b_if("),
        # 16-byte aligned rows: the measured shape.
        (1032, 8, 128, 16, "_cute_load_v16b_if("),
    ),
)
def test_strided_reduction_heuristic_seeds_the_widest_aligned_vector(
    cpu_only: None,
    width: int,
    vec: int,
    columns: int,
    tile_threads: int,
    packet_load: str,
) -> None:
    """A column sum over a lone grid axis: the first seed's tile leaves a
    jagged last tile, whose bounds mask on the vector fact's index the sink
    evaluates at the vector's base, and the seeded config sinks predicated
    packets with the vector threads on ``thread_idx[0]``."""
    x = torch.empty(2048, width, dtype=torch.bfloat16)
    bound = cpu_bind(_column_sum, (x,))
    spec = bound.config_spec
    seeds = [
        seed.config
        for seed in spec.compiler_seed_configs
        if seed.config.get("cute_vloop_sink")
    ]
    assert seeds
    (reduction,) = spec.reduction_loops.valid_block_ids()
    (tile,) = spec.block_sizes.valid_block_ids()
    threads = dict(
        zip(spec.num_threads.valid_block_ids(), seeds[0]["num_threads"], strict=True)
    )
    widths = dict(
        zip(
            spec.cute_vector_widths.valid_block_ids(),
            seeds[0]["cute_vector_widths"],
            strict=True,
        )
    )
    assert seeds[0]["block_sizes"] == [columns]
    assert threads == {tile: tile_threads, reduction: 8}
    assert widths[tile] == vec
    code = bound.to_code(spec.normalized_config(helion.Config(**seeds[0])))
    assert code.count(packet_load) == 8, code
    assert _thread_axis_of(code, "offsets_base_0") == 0, code
    assert _thread_axis_of(code, "_vsink_ptr") == 1, code


@pytest.mark.parametrize(
    ("dtype", "float_dtype"),
    [(torch.int32, torch.float32), (torch.int16, torch.bfloat16)],
)
def test_strided_reduction_heuristic_seeds_integers_as_floats_of_their_size(
    cpu_only: None, dtype: torch.dtype, float_dtype: torch.dtype
) -> None:
    """Packets of integers load like those of a float of the same size.  (Fewer
    columns get seeds of ``CuteColumnPerSmHeuristic`` too, which are fp32's alone.)"""
    for rows, columns in ((2048, 4096), (300, 65538)):
        x, y = (torch.empty(rows, columns, dtype=t) for t in (dtype, float_dtype))
        out = torch.empty(columns)
        bound, seeds = _bind_with_sink_seeds(_column_sum_into, (x, out))
        _, expected = _bind_with_sink_seeds(_column_sum_into, (y, out))
        assert seeds == expected
    code = bound.to_code(bound.config_spec.normalized_config(helion.Config(**seeds[0])))
    assert "_vsink_vec" in code, code


def test_strided_reduction_heuristic_seeds_the_float_of_a_mixed_sum(
    cpu_only: None,
) -> None:
    """A kernel that loads an integer, maybe an index or a mask, ahead of a float
    keeps the seeds of the float."""
    x = torch.empty(256, 784, 128, dtype=torch.int32)
    y = torch.empty(256, 784, 128, dtype=torch.bfloat16)
    _, seeds = _bind_with_sink_seeds(_spatial_mean_of_sum, (x, y))
    _, expected = _bind_with_sink_seeds(_spatial_mean_of_sum, (y, y))
    assert [seed["cute_vector_widths"] for seed in seeds] == [
        seed["cute_vector_widths"] for seed in expected
    ]


def test_strided_reduction_heuristic_skips_rows_without_a_vector(
    cpu_only: None,
) -> None:
    """Rows of an odd number of bf16 elements align no 2-element vector."""
    bound = cpu_bind(_column_sum, (torch.empty(2048, 1025, dtype=torch.bfloat16),))
    assert "cute_strided_reduction" not in bound.config_spec.autotuner_heuristics


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_sum_of_a_plane(x: torch.Tensor) -> torch.Tensor:
    """``_column_sum`` of the first plane of a ``[rows, columns, planes]``
    input."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        out[tile_c] = torch.sum(x[:, tile_c, 0], 0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_sum_behind_a_dim(x: torch.Tensor) -> torch.Tensor:
    """``_column_sum`` of a ``[rows, 1, columns]`` input."""
    out = torch.empty([x.size(2)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(2)):
        out[tile_c] = torch.sum(x[:, 0, tile_c], 0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_sum_of_one_column(x: torch.Tensor) -> torch.Tensor:
    """The sum of the one column of a ``[rows, 1]`` input, for each of 768
    outputs: the tile indexes a dim of one element."""
    out = torch.empty([768], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(768):
        out[tile_c] = torch.sum(x[:, tile_c], 0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_sum_of_a_buffer(x: torch.Tensor) -> torch.Tensor:
    """``_column_sum`` of a tensor that the kernel allocates."""
    buffer = torch.zeros_like(x)
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        out[tile_c] = torch.sum(buffer[:, tile_c], 0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_sum_scaled_by_a_row(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``_column_sum`` of ``x`` times the one row of a ``[1, columns]``
    ``scale``, which is loaded outside the row loop."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        out[tile_c] = torch.sum(x[:, tile_c] * scale[:, tile_c], 0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_sum_with_a_gather(
    x: torch.Tensor, flat: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    """``_column_sum`` of ``x`` plus the same elements of ``flat``, which
    are gathered by a flat index along the tile."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        index = (rows[:] * x.size(1))[:, None] + tile_c.index[None, :]
        out[tile_c] = torch.sum(x[:, tile_c] + hl.load(flat, [index]).float(), 0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_sum_where(x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """``_column_sum`` of the elements of ``x`` that the bool ``keep``
    marks."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        out[tile_c] = torch.sum(torch.where(keep[:, tile_c], x[:, tile_c], 0.0), 0)
    return out


@helion.kernel(
    backend="cute",
    static_shapes=False,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _any_positive_in_a_column(flat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Whether a column of ``x + y`` holds a positive element, ``x`` being
    2048 rows of 768 columns that the host code views in ``flat`` from its
    second element on, 772 elements apart."""
    x = flat.as_strided((2048, 768), (772, 1), 1)
    out = torch.empty([768], dtype=torch.bool, device=flat.device)
    for tile_c in hl.tile(768):
        out[tile_c] = torch.any(x[:, tile_c] + y[:, tile_c] > 0, 0)
    return out


def _column_sum_on_narrow_blocks(x: torch.Tensor, out: torch.Tensor) -> None:
    """``_column_sum_into`` with its tile on blocks of at most 8 columns."""
    block = hl.register_block_size(8)
    for tile_c in hl.tile(x.size(1), block_size=block):
        out[tile_c] = torch.sum(x[:, tile_c].to(out.dtype), 0)


def _unpacked_column_sum(
    view: str,
) -> tuple[helion.Kernel, tuple[torch.Tensor, ...]]:
    """An fp32 column sum over 2048 rows that are a multiple of the 16-byte
    packet apart, none of whose loads in the row loop codegen takes as
    16-byte packets."""
    if view == "unfold_windows":
        # Strides (772, 1, 1): the second dim of unit stride moves each load
        # by one element.
        x = torch.empty(2048, 772).unfold(1, 2, 1)[:, :768]
        return _column_sum_of_a_plane, (x,)
    if view == "unit_stride_dim_ahead":
        # Strides (768, 1, 1): codegen takes packets along the first dim of
        # unit stride, which the load indexes with 0, not along the tile's.
        return _column_sum_behind_a_dim, (torch.empty(2048, 768, 1).transpose(1, 2),)
    if view == "one_element_tile_dim":
        # The tile's index into a dim of one element is rendered as 0.
        return _column_sum_of_one_column, (torch.empty_strided((2048, 1), (4, 1)),)
    if view == "odd_base":
        # The base is four bytes into the allocation.
        return _column_sum, (torch.empty(2048, 772)[:, 1:769],)
    if view == "half_packet_base":
        # Eight bytes in: an 8-byte packet would load, which is not seeded.
        return _column_sum, (torch.empty(2048, 772)[:, 2:770],)
    assert view == "one_row_operand"
    # The aligned operand's one-row slice is no loop: its packets do not
    # sink the tile's vector loop, and the slab from an odd column has none.
    x = torch.empty(2048, 772)[:, 1:769]
    return _column_sum_scaled_by_a_row, (x, torch.empty(1, 768))


@pytest.mark.parametrize(
    "view",
    [
        "unfold_windows",
        "unit_stride_dim_ahead",
        "one_element_tile_dim",
        "odd_base",
        "half_packet_base",
        "one_row_operand",
    ],
)
def test_strided_reduction_heuristic_skips_a_load_codegen_takes_no_packet_of(
    cpu_only: None, view: str
) -> None:
    """The seeds lay the tile out as packets, so they are for a load that
    codegen takes as packets (``_cute_sinkable_tile_wrapper``).  These
    inputs used to get them on their row stride alone, and each seed then
    rendered the code of its config without ``cute_vloop_sink``."""
    kernel, args = _unpacked_column_sum(view)
    bound = cpu_bind(kernel, args)
    assert "cute_strided_reduction" not in bound.config_spec.autotuner_heuristics
    # The narrow seed these inputs got: codegen sinks none of its loads.
    code = bound.to_code(
        bound.config_spec.normalized_config(
            helion.Config(**_ONE_TILE_COLUMN_SUM, cute_vloop_sink=True)
        )
    )
    assert "_vsink" not in code
    assert ".load()" in code


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.int32])
def test_strided_reduction_heuristic_keeps_the_seeds_another_load_sinks(
    cpu_only: None, dtype: torch.dtype
) -> None:
    """A seed is for a kernel that has a packet load of the tile's columns
    at the seed's width, whichever load it is: with the first input a view
    from an odd column on, the loads of the second, which need not be the one
    the heuristic matches (int32 beside a float), still sink."""
    x = torch.empty(256, 784, 132)[..., 1:129]
    y = torch.empty(256, 784, 128, dtype=dtype)
    bound, seeds = _bind_with_sink_seeds(_spatial_mean_of_sum, (x, y))
    spec = bound.config_spec
    assert "cute_strided_reduction" in spec.autotuner_heuristics
    code = bound.to_code(spec.normalized_config(helion.Config(**seeds[0])))
    assert "_vsink_vec" in code, code


def test_strided_reduction_heuristic_keeps_the_seeds_a_bool_load_sinks(
    cpu_only: None,
) -> None:
    """A bool load of the tile's columns is a packet load too: the seed's
    four bytes load as one packed integer.  With the fp32 input a view from
    an odd column on, the seeds stay for the mask's loads, which the first
    seed renders as packets; with the mask a view from an odd byte on as
    well, no load is a packet's and the kernel gets no seed."""
    x = torch.empty(2048, 772)[:, 1:769]
    keep = torch.empty(2048, 768, dtype=torch.bool)
    bound, seeds = _bind_with_sink_seeds(_column_sum_where, (x, keep))
    spec = bound.config_spec
    assert "cute_strided_reduction" in spec.autotuner_heuristics
    code = bound.to_code(spec.normalized_config(helion.Config(**seeds[0])))
    assert re.search(
        r"_vsink_vec\w* = cute\.arch\.load\([^\n]*, cutlass\.Uint32\)\n", code
    ), code
    odd = torch.empty(2048, 772, dtype=torch.bool)[:, 1:769]
    unpacked = cpu_bind(_column_sum_where, (x, odd)).config_spec
    assert "cute_strided_reduction" not in unpacked.autotuner_heuristics


def test_strided_reduction_heuristic_reads_a_symbolic_stride_by_its_residue(
    cpu_only: None,
) -> None:
    """Codegen proves a packet's layout from the residues that the binding
    keys of its inputs, and the seeds are asked on the same residues, taken
    from the example inputs.  ``y`` has dynamic columns, so its row stride
    is a symbol, and no exact input metadata is keyed to give that symbol a
    value: at 780 columns its rows are a whole number of 16-byte packets
    apart and the seeds stay for its loads, beside a slab from an odd
    column on; at 782 they are not, and no load is a packet's."""
    flat = torch.empty(2048 * 772 + 8)
    y = torch.empty(2048, 780)
    setattr(y, HELION_STATIC_DIMS_ATTR, frozenset({0}))
    bound, seeds = _bind_with_sink_seeds(_any_positive_in_a_column, (flat, y))
    assert "input_tensor_metadata" not in bound.env.compiler_fact_specialization_facts
    spec = bound.config_spec
    assert "cute_strided_reduction" in spec.autotuner_heuristics
    code = bound.to_code(spec.normalized_config(helion.Config(**seeds[0])))
    assert "_vsink_vec" in code, code
    y = torch.empty(2048, 782)
    setattr(y, HELION_STATIC_DIMS_ATTR, frozenset({0}))
    unpacked = cpu_bind(_any_positive_in_a_column, (flat, y)).config_spec
    assert "cute_strided_reduction" not in unpacked.autotuner_heuristics


@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
@pytest.mark.parametrize(
    "order", [(114, 132), (132, 114)], ids=["fewer-sms-first", "more-sms-first"]
)
def test_strided_reduction_binds_apart_by_the_sm_count(
    cpu_only: None, order: tuple[int, int], dtype: torch.dtype
) -> None:
    """Blocks of at most 8 columns are below every measured shape, so only
    the narrow seed can fit, and the SM count sizes it: 8192 fp32 or int32 columns
    get it on 132 SMs, at 8 columns, and none on 114, at 16.  The binding
    is keyed on the count with or without the seed, so in either order the
    second device binds for itself, and each device gets its binding
    again."""
    kernel = helion.kernel(
        _column_sum_on_narrow_blocks,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    args = (torch.empty(2048, 8192, dtype=dtype), torch.empty(8192))
    bounds = {}
    for num_sm in order:
        with cpu_render_target(
            fake_device_sm_count=num_sm,
            num_sm=num_sm,
            reduction_smem_budget_bytes=232448,
        ):
            bounds[num_sm] = kernel.bind(args)
            assert kernel.bind(args) is bounds[num_sm]
    assert bounds[114] is not bounds[132]
    name = CuteStridedReductionHeuristic.name
    assert name not in bounds[114].config_spec.autotuner_heuristics
    assert name in bounds[132].config_spec.autotuner_heuristics
    for bound in bounds.values():
        assert "device_num_sm" in [
            extractor.fact
            for extractor in bound._compiler_seed_specialization_extractors
        ]


def test_strided_reduction_heuristic_keeps_the_twins_whose_packets_load(
    cpu_only: None,
) -> None:
    """Each seed is asked at its own packet: a bf16 view that starts 4
    bytes into a packet (the third of 832 columns, 13 lines a row) loses
    the 16-byte seeds, none of which loaded a packet, and keeps the
    line-per-warp twins, whose 4-byte packets load."""
    x = torch.empty(8, 196, 832, dtype=torch.bfloat16)[..., 2:770]
    bound, seeds = _bind_with_sink_seeds(_spatial_mean, (x,))
    spec = bound.config_spec
    assert "cute_strided_reduction" in spec.autotuner_heuristics
    *_, tile = spec.block_sizes.valid_block_ids()
    widths = spec.cute_vector_widths.valid_block_ids()
    for seed in seeds:
        packets = seed["cute_vector_widths"]
        assert isinstance(packets, list)
        assert dict(zip(widths, packets, strict=True))[tile] == 2, seed
    # Both twins: the 16-thread shape's rows and the one-chunk seed's.
    assert [seed["reduction_loops"] for seed in seeds] == [[128], [256]]
    code = bound.to_code(spec.normalized_config(helion.Config(**seeds[0])))
    assert "_cute_load_v4b_if(" in code, code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_sum_with_a_window(
    x: torch.Tensor, y: torch.Tensor, start: int
) -> torch.Tensor:
    """``_column_sum`` of ``x`` plus the rows of ``y`` from ``start`` on: a
    slice whose bounds the trace holds as nodes."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        window = hl.load(y, [slice(start, start + x.size(0)), tile_c])
        out[tile_c] = torch.sum(x[:, tile_c] + window, 0)
    return out


def test_strided_reduction_heuristic_keeps_the_seeds_beside_a_traced_slice(
    cpu_only: None,
) -> None:
    """A slice whose bounds are traced has no extent to compute before the
    seeds are made: it is taken for a loop, and the kernel keeps its seeds
    on that load, beside a slab from an odd column on, which is no packet
    load."""
    args = (torch.empty(2048, 772)[:, 1:769], torch.empty(2064, 768), 7)
    bound = cpu_bind(_column_sum_with_a_window, args)
    assert "cute_strided_reduction" in bound.config_spec.autotuner_heuristics


def test_strided_reduction_heuristic_keeps_the_seeds_beside_a_gather(
    cpu_only: None,
) -> None:
    """Codegen takes a gather along the tile as packets by proofs of its
    own, which the heuristic does not repeat: a kernel with a load that it
    does not read keeps the seeds it had, here beside a slab from an odd
    column on, which is no packet load."""
    args = (
        torch.empty(2048, 772)[:, 1:769],
        torch.empty(2048 * 768, dtype=torch.int32),
        torch.arange(2048),
    )
    bound = cpu_bind(_column_sum_with_a_gather, args)
    assert "cute_strided_reduction" in bound.config_spec.autotuner_heuristics


def test_a_gather_that_cannot_pack_leaves_the_loads_beside_it_their_packets(
    cpu_only: None,
) -> None:
    """The rows of the gather are loaded, so that nothing shows that the lanes of a
    packet agree on whether they lie within ``flat``, and each asks for its own::

        v_1 = rows[r] * 768
        x_packet = load(x + r * 768 + lane_base_0)
        for v in range_constexpr(4):
            gathered = flat[v_1 + i] if v_1 + i < 1572864 else 0
    """
    args = (torch.empty(2048, 768), torch.empty(2048 * 768), torch.arange(2048))
    code = _cpu_code(
        _column_sum_with_a_gather, args, **_ONE_TILE_COLUMN_SUM, cute_vloop_sink=True
    )
    assert "_vsink_ptr = x.iterator" in code and "_vsink_vec" in code
    assert "(x.iterator" not in code
    assert "(flat.iterator" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_sum_into(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_c in hl.tile(x.size(1)):
        out[tile_c] = torch.sum(x[:, tile_c].to(out.dtype), 0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_sum_in_a_type(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(1)], dtype=_limits.dtype, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        out[tile_c] = torch.sum(x[:, tile_c], 0).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_sum_into_one_of(
    x: torch.Tensor, pair: tuple[torch.Tensor, torch.Tensor]
) -> torch.Tensor:
    out = pair[_limits.which]
    for tile_c in hl.tile(x.size(1)):
        out[tile_c] = torch.sum(x[:, tile_c].to(out.dtype), 0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_sum_and_wide_rows(
    x: torch.Tensor, out: torch.Tensor, width: int
) -> torch.Tensor:
    rows = x.new_empty((x.size(0), max(width, 768)))
    for tile_c in hl.tile(x.size(1)):
        slab = x[:, tile_c]
        rows[:, tile_c] = slab
        out[tile_c] = torch.sum(slab.to(out.dtype), 0)
    return rows


def test_strided_reduction_heuristic_takes_integers_of_traced_tensors_only(
    cpu_only: None,
) -> None:
    """The key of a binding holds the type, the strides and the alignment of each
    argument, and so what the wrapper makes by their sizes.  It holds nothing of a tensor
    that the wrapper places, picks or makes by what it reads at each call.  A packet of one
    is wrong at a call where it has another type, or stops the GPU at one where its rows
    are longer."""

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def into_either(x: torch.Tensor, out: torch.Tensor, other: torch.Tensor) -> None:
        out = other if _limits.which else out
        for tile_c in hl.tile(x.size(1)):
            out[tile_c] = torch.sum(x[:, tile_c].to(out.dtype), 0)

    @helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    def into_a_moved_row(x: torch.Tensor, out: torch.Tensor) -> None:
        out.as_strided_(out.size(), out.stride(), out.storage_offset() // 4)
        for tile_c in hl.tile(x.size(1)):
            out[tile_c] = torch.sum(x[:, tile_c].to(out.dtype), 0)

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def and_an_add(x: torch.Tensor, out: torch.Tensor) -> None:
        for tile_c in hl.tile(x.size(1)):
            total = torch.sum(x[:, tile_c], 0).to(out.dtype)
            out[tile_c] = total
            hl.atomic_add(_ROW, [tile_c], total)

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def and_a_row(x: torch.Tensor, row: torch.Tensor, out: torch.Tensor) -> None:
        for tile_c in hl.tile(x.size(1)):
            out[tile_c] = torch.sum(x[:, tile_c], 0) + row[tile_c]

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def and_a_row_of_the_module(x: torch.Tensor, out: torch.Tensor) -> None:
        for tile_c in hl.tile(x.size(1)):
            out[tile_c] = torch.sum(x[:, tile_c], 0) + _ROW[tile_c]

    def seeded(kernel: helion.Kernel, *args: object) -> bool:
        heuristics = cpu_bind(kernel, args).config_spec.autotuner_heuristics
        return "cute_strided_reduction" in heuristics

    x, out = torch.empty(2048, 768, dtype=torch.int32), torch.empty(768)
    assert seeded(_column_sum_into, x, out)
    assert seeded(_column_sum, x)
    assert not seeded(_column_sum_in_a_type, x)
    assert not seeded(_column_sum_into_one_of, x, (out, out.clone()))
    assert not seeded(_column_sum_and_wide_rows, x, out, 2)
    assert not seeded(into_either, x, out, out.clone())
    assert not seeded(into_a_moved_row, x, out)
    assert not seeded(and_an_add, x, out)
    # And a tensor that it only loads.
    assert seeded(and_a_row, x, out.clone(), out)
    assert not seeded(and_a_row_of_the_module, x, out)


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _column_sum_and_a_first(
    x: torch.Tensor, out: torch.Tensor, more: torch.Tensor | tuple[int, ...]
) -> None:
    """``_column_sum_into`` with a name for ``more[0]``, a number or a view."""
    _first = more[0]
    for tile_c in hl.tile(x.size(1)):
        out[tile_c] = torch.sum(x[:, tile_c].to(out.dtype), 0)


def test_a_sum_of_integers_keeps_the_search_space(cpu_only: None) -> None:
    """A search starts from the sunk seeds of a sum of int32, but it varies what it
    varies for int64, whose sum has none: ``autotune_multi`` takes both together.  It
    launches the seeds of its first input on all of them, so it starts without those
    of integers, which are known to be right only for an input that matches.  Here the
    second one does not, as the wrapper makes a view for it.  A later search of the
    first one alone has them again."""
    slab, out = torch.empty(2048, 768, dtype=torch.int32), torch.empty(768)
    spec, other = (
        cpu_bind(_column_sum_into, (x, out)).config_spec for x in (slab, slab.long())
    )
    assert spec.structural_fingerprint() == other.structural_fingerprint()
    pairs = spec.create_config_generation().seed_flat_config_pairs()
    assert any(config.config["cute_vloop_sink"] for _, config in pairs)

    numbers, tensor = (slab, out, (2, 3)), (slab, out, slab)
    searched = []
    first_inputs = []

    def autotune(
        self: Backend, bound: BoundKernel, args: Sequence[object], **options: object
    ) -> helion.Config:
        seeds = bound.config_spec.compiler_seed_configs
        searched.append(any(seed.config.get("cute_vloop_sink") for seed in seeds))
        first_inputs.append(bound)
        return bound.config_spec.default_config()

    alone = cpu_bind(_column_sum_and_a_first, numbers)
    assert not cpu_bind(
        _column_sum_and_a_first, tensor
    ).config_spec.cute_strided_integer_sites
    with (
        patch(
            "helion.runtime.kernel._canonicalize_multi_shape_device",
            return_value=torch.device("cuda", 0),
        ),
        patch("helion.runtime.kernel._current_device_index", return_value=0),
        patch.object(Backend, "autotune", autotune),
        patch.object(BoundKernel, "compile_config"),
        patch.object(BoundKernel, "_install_config"),
    ):
        for sets in ([numbers, tensor], [tensor, numbers]):
            _column_sum_and_a_first.autotune_multi(sets, cache_tag="test")
        for bound in (first_inputs[0], alone):
            bound.env.backend.autotune(bound, numbers)
    assert searched == [False, False, True, True]


def test_strided_reduction_heuristic_seeds_a_tensor_the_kernel_allocates(
    cpu_only: None,
) -> None:
    """The base pointer of a tensor that is no kernel argument is proven
    through the host function, which the seed heuristics do not have
    current (``get_seed_configs`` enters it): without it the proof raises,
    and the kernel would lose its seeds."""
    bound = cpu_bind(_column_sum_of_a_buffer, (torch.empty(2048, 768),))
    assert "cute_strided_reduction" in bound.config_spec.autotuner_heuristics


def test_strided_reduction_heuristic_skips_a_contiguous_row(cpu_only: None) -> None:
    """A row reduction over the stride-1 dim is already coalesced on the
    reduction threads: no strided-reduction seed."""
    bound = cpu_bind(
        rms_norm_fwd,
        (
            torch.empty(256, 4096, dtype=torch.bfloat16),
            torch.empty(4096, dtype=torch.bfloat16),
        ),
    )
    assert "cute_strided_reduction" not in bound.config_spec.autotuner_heuristics


def test_strided_reduction_adds_half_packet_twin_when_maxed_narrow_underfills_sms(
    cpu_only: None,
) -> None:
    """When the narrow 1-thread-per-column seed already hits 1024 reduction
    threads and still launches fewer than num_sm // 2 CTAs (e.g. 116 bf16
    columns at vec=4 -> 29 CTAs on 152 SMs), add a half-packet (vec=2) twin."""
    with patch_target_facts(
        capability=(10, 3), num_sm=152, smem_capacity_bytes=232448, is_hip=False
    ):
        long_spec = cpu_bind(
            _column_sum, (torch.empty(25088, 116, dtype=torch.bfloat16),)
        ).config_spec
        long_seeds = _sunk_seeds(
            long_spec, "block_sizes", "reduction_threads", "cute_vector_widths"
        )
        assert ([4], 1024, [1, 4]) in long_seeds or ([4], 1024, [4, 1]) in long_seeds
        assert ([2], 1024, [1, 2]) in long_seeds or ([2], 1024, [2, 1]) in long_seeds

        # Shorter reduction does not max out reduction_threads at 1024: no twin.
        short_spec = cpu_bind(
            _column_sum, (torch.empty(2048, 116, dtype=torch.bfloat16),)
        ).config_spec
        short_blocks = [
            seed.config["block_sizes"]
            for seed in short_spec.compiler_seed_configs
            if seed.config.get("cute_vloop_sink")
        ]
        assert [2] not in short_blocks


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channel_affine_relu(
    x: torch.Tensor,
    mean: torch.Tensor,
    var: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """A BatchNorm-inference epilogue on a channels-last ``[rows, C]`` view:
    every element reads its channel's statistics and affine parameters."""
    out = torch.empty_like(x)
    for tile_r, tile_c in hl.tile(x.size()):
        y = x[tile_r, tile_c].to(torch.float32) - mean[tile_c].to(torch.float32)
        y = y * torch.rsqrt(var[tile_c].to(torch.float32) + 1e-05)
        y = y * weight[tile_c].to(torch.float32) + bias[tile_c].to(torch.float32)
        out[tile_r, tile_c] = torch.relu(y).to(out.dtype)
    return out


def _channel_affine_args(
    device: str = "cpu", rows: int = 512
) -> tuple[torch.Tensor, ...]:
    x = torch.randn(rows, 384, dtype=torch.bfloat16, device=device)
    mean, weight, bias = (
        torch.randn(384, dtype=torch.bfloat16, device=device) for _ in range(3)
    )
    var = torch.rand(384, dtype=torch.bfloat16, device=device) + 0.5
    return x, mean, var, weight, bias


def _channel_affine_config(*, sink: bool, vector: int = 8) -> helion.Config:
    """Four rows per thread on 8 row threads, one ``vector``-channel vector
    per thread on 4 channel threads."""
    return helion.Config(
        block_sizes=[32, 32],
        num_threads=[8, 4],
        loop_orders=[[1, 0]],
        flatten_loops=[False],
        cute_vector_widths=[1, vector],
        cute_lane_layouts=["blocked", "strided"],
        cute_vloop_sink=sink,
    )


@functools.cache
def _channel_affine_bound(rows: int) -> BoundKernel:
    return cpu_bind(_channel_affine_relu, _channel_affine_args(rows=rows))


@functools.cache
def _channel_affine_render(rows: int, config: str) -> str:
    bound = _channel_affine_bound(rows)
    return bound.to_code(
        bound.config_spec.normalized_config(helion.Config(**json.loads(config)))
    )


def _channel_affine_code(rows: int, config: dict[str, Any]) -> str:
    """``_channel_affine_relu``'s code for ``config`` on ``rows`` rows,
    rendered once per module: several tests read the same configs' code."""
    return _channel_affine_render(rows, json.dumps(config, sort_keys=True))


def _value_statements(code: str) -> set[str]:
    """The kernel's ``v_N = ...`` statements, each element of a sunk fragment
    read as the per-lane value it holds and unrolled copies merged: two
    renders with equal sets do the same arithmetic, contractions included."""
    statements = set()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Assign):
            text = re.sub(r"_frag\[vec_lane_\d+\]", "", ast.unparse(node))
            text = re.sub(r"\b(\w+?)_u\d+\b", r"\1", text)
            if re.match(r"v_\d+ = ", text):
                statements.add(text)
    return statements


def test_channel_parameters_load_once_per_thread_beside_the_row_loop(
    cpu_only: None,
) -> None:
    """Sinking the channel vector into the rows' lane loop computes each
    channel's statistics (and its ``rsqrt``) once per thread into register
    fragments; each of the thread's four rows then loads one 16-byte chunk of
    ``x`` and stores one 16-byte packet."""
    code = _channel_affine_code(512, dict(_channel_affine_config(sink=True).config))
    rows = _loop(code, "lane_0")
    assert "rsqrt" not in ast.unparse(rows), code
    assert code.count("cute.math.rsqrt(") == 1
    assert code.count("ir.VectorType.get([8], cutlass.Uint16.mlir_type)") == 5
    assert "_cute_store_u16_vec(out.iterator" in ast.unparse(rows)
    assert ".load()" not in code


def test_channel_parameters_keep_the_per_element_form_with_the_knob_off(
    cpu_only: None,
) -> None:
    code = _channel_affine_code(512, dict(_channel_affine_config(sink=False).config))
    assert "_vsink" not in code
    assert "rsqrt" in ast.unparse(_loop(code, "vec_lane_1"))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_rows(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_r, tile_c in hl.tile(x.size()):
        out[tile_r, tile_c] = x[tile_r, tile_c] + y[tile_r, tile_c]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gather_rows(idx: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Embedding: each output row gathers one ``weight`` row."""
    out = torch.empty(
        [idx.size(0), weight.size(1)], dtype=weight.dtype, device=weight.device
    )
    for tile_b, tile_e in hl.tile(out.size()):
        out[tile_b, tile_e] = weight[idx[tile_b], tile_e]
    return out


def _hoist_seeds(bound: Any) -> list[dict[str, Any]]:
    return [
        seed.config
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("cute_vloop_sink")
        and not seed.config.get("cute_proven_bounds")
    ]


def test_pointwise_heuristic_seeds_rows_per_thread_for_channel_operands(
    cpu_only: None,
) -> None:
    """Per-channel operands get a seed giving each of 128 threads 8 rows of
    one 8-channel vector at three CTAs per SM, with the vector loop sunk and
    eight rows' loads issued together, plus its proven-bounds copy (a packet
    prefetch twin would render the same); the seeded config computes the
    channel terms once per thread and issues all of a thread's row loads at
    once."""
    bound = _channel_affine_bound(4096)
    seeds = _hoist_seeds(bound)
    assert [
        (seed["block_sizes"], seed["num_threads"], seed.get("cute_min_blocks_per_mp"))
        for seed in seeds
    ] == [([64, 128], [8, 16], 3)]
    (seed,) = seeds
    assert seed["cute_vector_widths"] == [1, 8]
    assert seed["cute_lane_layouts"] == ["blocked", "strided"]
    assert seed["loop_orders"] == [[1, 0]]
    assert seed["cute_lane_unroll"] == 8
    sunk = [
        seed.config
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("cute_vloop_sink")
    ]
    assert len(sunk) == 2
    assert not any(config.get("cute_packet_prefetch") for config in sunk)
    code = _channel_affine_code(4096, seeds[0])
    rows = _loop(code, "lane_0")
    assert code.count("cute.math.rsqrt(") == 1
    assert "rsqrt" not in ast.unparse(rows)
    # One rolled trip: the thread's eight rows load before any is consumed.
    assert ast.unparse(rows.iter) == "range(1)", code
    assert re.search(r"_vsink_vec_\d+_u7", ast.unparse(rows)), code


def test_pointwise_heuristic_skips_the_hoist_without_channel_operands(
    cpu_only: None,
) -> None:
    rows = torch.empty(4096, 384, dtype=torch.bfloat16)
    assert _hoist_seeds(cpu_bind(_add_rows, (rows, rows))) == []


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bias_add(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_r, tile_c in hl.tile(x.size()):
        out[tile_r, tile_c] = x[tile_r, tile_c] + bias[tile_c]
    return out


def test_pointwise_heuristic_skips_the_hoist_for_one_packet_rows(
    cpu_only: None,
) -> None:
    """Eight bf16 channels are one 16-byte packet: a thread's row has no
    vector loop to sink, so no seed; sixteen channels are two packets."""
    for channels, expected in ((8, 0), (16, 1)):
        x = torch.empty(4096, channels, dtype=torch.bfloat16)
        bias = torch.empty(channels, dtype=torch.bfloat16)
        assert len(_hoist_seeds(cpu_bind(_bias_add, (x, bias)))) == expected


def test_pointwise_heuristic_skips_the_hoist_for_a_gathered_row(
    cpu_only: None,
) -> None:
    """``weight[idx[tile_b], tile_e]`` is indexed by the contiguous axis and a
    gather, not by the contiguous axis alone: the sinking pass leaves such a
    nest unsunk, so the seeds would only cost search time."""
    idx = torch.zeros(4096, dtype=torch.int32)
    weight = torch.empty(4096, 384, dtype=torch.bfloat16)
    assert _hoist_seeds(cpu_bind(_gather_rows, (idx, weight))) == []


def test_hoist_seed_with_a_ragged_row_tile_masks_each_rows_packets(
    cpu_only: None,
) -> None:
    """500 rows end the seed's 64-row tiles ragged: the channel operands still
    load as one 16-byte packet each per thread before the row loop, and each
    of the thread's eight rows loads ``x`` and stores ``out`` as one 16-byte
    packet under that row's mask, its loads issued with the others'.  (The
    sinking pass packs a row's masked store, ``if mask: store``, as it packs
    an unmasked one.)"""
    seed = _hoist_seeds(_channel_affine_bound(500))[0]
    assert seed["block_sizes"] == [64, 128]
    code = _channel_affine_code(500, seed)
    rows = _loop(code, "lane_0")
    packet = "ir.VectorType.get([8], cutlass.Uint16.mlir_type)"
    assert ast.unparse(rows.iter) == "range(1)", code
    assert code.count(packet) == 12
    assert ast.unparse(rows).count(packet) == 8
    assert "rsqrt" not in ast.unparse(rows)
    stores = [
        node
        for node in ast.walk(rows)
        if isinstance(node, ast.If)
        and any("_cute_store_u16_vec(" in ast.unparse(stmt) for stmt in node.body)
    ]
    assert [ast.unparse(store.test) for store in stores] == [
        f"mask_0_u{row}" for row in range(8)
    ], code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channel_scale_shift(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_r, tile_c in hl.tile(x.size()):
        out[tile_r, tile_c] = (
            torch.sqrt(x[tile_r, tile_c]) * weight[tile_c] + bias[tile_c]
        )
    return out


def test_sunk_float32_channel_operands_contract_like_the_unsunk_kernel(
    cpu_only: None,
) -> None:
    """With float32 operands neither form contracts ``sqrt(x) * weight +
    bias``: a plain fp32 load is not proven fp32, whether a per-lane
    ``.load()`` (knob off) or the packet lane that fills a fragment (knob
    on), so the knob cannot change the rounding here either."""
    args = (torch.empty(512, 384), torch.empty(384), torch.empty(384))
    bound = cpu_bind(_channel_scale_shift, args)
    sunk, unsunk = (
        bound.to_code(
            bound.config_spec.normalized_config(
                _channel_affine_config(sink=sink, vector=4)
            )
        )
        for sink in (True, False)
    )
    assert "_vsink_vec" in sunk
    assert "_vsink" not in unsunk
    assert "cute.math.fma(" not in sunk, sunk
    assert _value_statements(sunk) == _value_statements(unsunk)


@pytest.mark.parametrize(
    ("rows", "config"),
    [(512, "test"), (4096, "seed"), (500, "seed")],
    ids=["test_config", "seed_unrolled_rows", "seed_ragged_rows"],
)
def test_sunk_channel_operands_contract_like_the_unsunk_kernel(
    cpu_only: None, rows: int, config: str
) -> None:
    """``y * weight + bias`` contracts into one FMA whether ``weight`` and
    ``bias`` are per-lane names (knob off) or elements of the fragments the
    sinking pass fills before the row loop (knob on), so the knob cannot
    change the rounding: the 32x32 test config, and the first broadcast-hoist
    seed with its eight rows unrolled and with a ragged row tile."""
    values = (
        dict(_channel_affine_config(sink=True).config)
        if config == "test"
        else _hoist_seeds(_channel_affine_bound(rows))[0]
    )
    sunk, unsunk = (
        _channel_affine_code(
            rows, values | {"cute_vloop_sink": sink, "cute_pair_lane_math": False}
        )
        for sink in (True, False)
    )
    assert "_vsink_vec" in sunk
    assert "_vsink" not in unsunk
    assert "cute.math.fma(" in ast.unparse(_loop(sunk, "lane_0")), sunk
    assert _value_statements(sunk) == _value_statements(unsunk)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _grn_apply(
    x: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    gx: torch.Tensor,
    denom: torch.Tensor,
) -> torch.Tensor:
    """ConvNeXt-V2's GRN apply on a channels-last ``[n, hw, c]`` view: each
    element reads its channel's ``beta`` and ``gamma``, its image's channel
    of ``gx`` and its image's ``denom``, none of them per spatial row."""
    out = torch.empty_like(x)
    for tile_n, tile_hw, tile_c in hl.tile(x.size()):
        v = x[tile_n, tile_hw, tile_c].to(torch.float32)
        nx = gx[tile_n, tile_c] / denom[tile_n][:, None]
        y = torch.addcmul(beta[tile_c], gamma[tile_c], v * nx[:, None, :])
        out[tile_n, tile_hw, tile_c] = (v + y).to(out.dtype)
    return out


def _grn_args(
    device: str = "cpu", images: int = 8, rows: int = 196, channels: int = 256
) -> tuple[torch.Tensor, ...]:
    # 196 spatial rows end the seed's 64-row tiles ragged.
    x = torch.randn(images, rows, channels, dtype=torch.bfloat16, device=device)
    beta, gamma = (torch.randn(channels, device=device) for _ in range(2))
    gx = torch.rand(images, channels, device=device)
    denom = torch.rand(images, device=device) + 0.5
    return x, beta, gamma, gx, denom


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_channel_bias(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_n, tile_hw, tile_c in hl.tile(x.size()):
        out[tile_n, tile_hw, tile_c] = x[tile_n, tile_hw, tile_c] + bias[tile_c]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_volumes(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_n, tile_hw, tile_c in hl.tile(x.size()):
        out[tile_n, tile_hw, tile_c] = (
            x[tile_n, tile_hw, tile_c] + y[tile_n, tile_hw, tile_c]
        )
    return out


def test_pointwise_heuristic_seeds_spatial_rows_beside_image_and_channel_operands(
    cpu_only: None,
) -> None:
    """Three tile axes: the spatial rows, which only ``x`` indexes, take the
    seed's rows, and the image axis its smallest tile with a thread per
    image.  ``gx / denom``, ``beta`` and ``gamma`` load (and divide) once
    per thread before the rows; each of the thread's eight rows loads and
    stores one 16-byte packet under its mask."""
    bound = cpu_bind(_grn_apply, _grn_args())
    seeds = _hoist_seeds(bound)
    assert [
        (seed["block_sizes"], seed["num_threads"], seed.get("cute_min_blocks_per_mp"))
        for seed in seeds
    ] == [([1, 64, 128], [1, 8, 16], 3)]
    (seed,) = seeds
    assert seed["cute_vector_widths"] == [1, 1, 8]
    assert seed["cute_lane_layouts"] == ["blocked", "blocked", "strided"]
    assert seed["loop_orders"] == [[2, 1, 0]]
    assert seed["cute_lane_unroll"] == 8
    code = bound.to_code(bound.config_spec.normalized_config(helion.Config(**seed)))
    rows = ast.unparse(_loop(code, "lane_1"))
    assert ast.unparse(_loop(code, "lane_1").iter) == "range(1)", code
    assert " / " in code
    assert " / " not in rows
    for operand in ("gx", "beta", "gamma", "denom"):
        assert f"{operand}.iterator" not in rows
    assert rows.count("ir.VectorType.get([8], cutlass.Uint16.mlir_type)") == 8
    assert rows.count("_cute_store_u16_vec(") == 8


def test_pointwise_heuristic_hoists_image_operands_with_images_on_threads(
    cpu_only: None,
) -> None:
    """At GRN's batch of 128 images the seed puts four images on threads
    beside the spatial rows: ``gx / denom``, which vary over the images,
    still load and divide once per thread, before its rows."""
    bound = cpu_bind(_grn_apply, _grn_args(images=128))
    (seed,) = _hoist_seeds(bound)
    assert (seed["block_sizes"], seed["num_threads"]) == ([4, 16, 128], [4, 2, 16])
    code = bound.to_code(bound.config_spec.normalized_config(helion.Config(**seed)))
    assert "_vsink_vec" in code
    rows = ast.unparse(_loop(code, "lane_1"))
    assert " / " not in rows
    for operand in ("gx", "beta", "gamma", "denom"):
        assert f"{operand}.iterator" not in rows


@pytest.mark.parametrize(
    ("shape", "block_sizes", "num_threads"),
    [
        # A 512-image batch's smallest image tile, 16 images on a thread each,
        # leaves the spatial rows no thread: the images take the rows, the
        # spatial axis its smallest tile of 2.
        ((512, 64, 256), [32, 2, 128], [4, 2, 16]),
        # One spatial row cannot hold 16 rows: the images take them.
        ((512, 1, 256), [64, 1, 128], [8, 1, 16]),
    ],
)
def test_pointwise_heuristic_moves_the_hoist_rows_where_the_smallest_tiles_fit(
    cpu_only: None,
    shape: tuple[int, int, int],
    block_sizes: list[int],
    num_threads: list[int],
) -> None:
    """The occupancy floor of a large grid raises the smallest tile of the
    axes beside the rows; the seed moves its rows to the next outer axis
    where they fit."""
    x = torch.empty(shape, dtype=torch.bfloat16)
    bias = torch.empty(shape[-1], dtype=torch.bfloat16)
    bound = cpu_bind(_add_channel_bias, (x, bias))
    (seed,) = _hoist_seeds(bound)
    assert (seed["block_sizes"], seed["num_threads"]) == (block_sizes, num_threads)
    code = bound.to_code(bound.config_spec.normalized_config(helion.Config(**seed)))
    assert "_vsink_vec" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _shift_rows_exp(
    scores: torch.Tensor, mask: torch.Tensor, row_max: torch.Tensor
) -> torch.Tensor:
    """The shape of gpt-oss's sink softmax normalize: ``mask`` does not vary
    over the heads, ``row_max`` not over the columns."""
    out = torch.empty_like(scores)
    for tile_h, tile_q, tile_k in hl.tile(scores.size()):
        x = scores[tile_h, tile_q, tile_k] + mask[tile_q, tile_k][None, :, :]
        out[tile_h, tile_q, tile_k] = torch.exp(x - row_max[tile_h, tile_q][:, :, None])
    return out


def test_pointwise_heuristic_skips_the_hoist_where_no_rows_fit(
    cpu_only: None,
) -> None:
    """When no outer axis fits the hoist (on gpt-oss's sink softmax normalize,
    16 query rows beside 16 column lanes leave no thread for the heads, and on
    ``outer[-1]`` both ``scores`` and ``mask[tile_q, tile_k]`` vary over
    ``tile_q`` so no column operand is row-invariant), there is no seed."""
    scores = torch.empty(64, 1000, 1000, dtype=torch.bfloat16)
    mask = torch.empty(1000, 1000, dtype=torch.bfloat16)
    row_max = torch.empty(64, 1000, dtype=torch.float32)
    assert _hoist_seeds(cpu_bind(_shift_rows_exp, (scores, mask, row_max))) == []


def test_pointwise_heuristic_falls_back_to_min_size_batch_for_3d_broadcast_hoist(
    cpu_only: None,
) -> None:
    """On a 3-D tile where the search floor ``fragments[other].low`` leaves no
    room for the rows (e.g. 16 images on a 512-image batch),
    ``_broadcast_hoist_seeds`` retries the innermost outer axis ``outer[-1]``
    with the batch axis at its true ``min_size`` (one image per CTA)."""
    grn = (
        torch.empty(512, 196, 256, dtype=torch.bfloat16),
        torch.empty(256),
        torch.empty(256),
        torch.empty(512, 256),
        torch.empty(512),
    )
    grn_bound = cpu_bind(_grn_apply, grn)
    (grn_seed,) = _hoist_seeds(grn_bound)
    assert (
        grn_seed["block_sizes"],
        grn_seed["num_threads"],
        grn_seed.get("cute_min_blocks_per_mp"),
    ) == ([1, 64, 128], [1, 8, 16], 3)
    grn_code = grn_bound.to_code(
        grn_bound.config_spec.normalized_config(helion.Config(**grn_seed))
    )
    assert "_vsink_vec" in grn_code
    grn_rows = ast.unparse(_loop(grn_code, "lane_1"))
    for operand in ("gx", "beta", "gamma", "denom"):
        assert f"{operand}.iterator" not in grn_rows

    # Non-power-of-two channel count (``C=72``) on a 512-image batch also falls
    # back to ``block_sizes[0] == 1`` with consecutive spatial rows.
    grn72 = (
        torch.empty(512, 784, 72, dtype=torch.bfloat16),
        torch.empty(72),
        torch.empty(72),
        torch.empty(512, 72),
        torch.empty(512),
    )
    grn72_bound = cpu_bind(_grn_apply, grn72)
    (grn72_seed,) = _hoist_seeds(grn72_bound)
    assert (grn72_seed["block_sizes"], grn72_seed["num_threads"]) == (
        [1, 128, 64],
        [1, 16, 8],
    )
    grn72_code = grn72_bound.to_code(
        grn72_bound.config_spec.normalized_config(helion.Config(**grn72_seed))
    )
    assert "_vsink_vec" in grn72_code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bn_silu_2d(
    x: torch.Tensor,
    mean: torch.Tensor,
    var: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_c in hl.tile(x.size()):
        xv = x[tile_m, tile_c].to(torch.float32)
        mv = mean[tile_c].to(torch.float32)
        vv = var[tile_c].to(torch.float32)
        wv = weight[tile_c].to(torch.float32)
        bv = bias[tile_c].to(torch.float32)
        y = (xv - mv) * torch.rsqrt(vv + 1e-5) * wv + bv
        out[tile_m, tile_c] = (y / (1.0 + torch.exp(-y))).to(x.dtype)
    return out


def test_pointwise_heuristic_paired_broadcast_hoist_seed(cpu_only: None) -> None:
    """When a broadcast-hoist kernel has pairable exp/division math on SM100+,
    ``_broadcast_hoist_seeds`` appends a ``cute_pair_lane_math=True`` sibling
    at half the per-thread unroll and uncapped ``cute_min_blocks_per_mp``."""
    with cpu_render_target(capability=(10, 3)):
        for rows, cols, expected_bs, expected_nt in (
            (2097152, 64, [64, 64], [16, 8]),
            (524288, 160, [32, 128], [8, 16]),
        ):
            args = (
                torch.empty(rows, cols, dtype=torch.bfloat16),
                torch.empty(cols, dtype=torch.bfloat16),
                torch.empty(cols, dtype=torch.bfloat16),
                torch.empty(cols, dtype=torch.bfloat16),
                torch.empty(cols, dtype=torch.bfloat16),
            )
            bound = cpu_bind(_bn_silu_2d, args, capability=(10, 3), num_sm=160)
            seeds = _hoist_seeds(bound)
            assert len(seeds) == 2
            orig, paired = seeds
            assert orig.get("cute_lane_unroll") == 8
            assert orig.get("cute_min_blocks_per_mp") == 3
            assert not orig.get("cute_pair_lane_math")
            assert paired["block_sizes"] == expected_bs
            assert paired["num_threads"] == expected_nt
            assert paired["cute_lane_unroll"] == 4
            assert paired["cute_pair_lane_math"] is True
            assert "cute_min_blocks_per_mp" not in paired
            code = bound.to_code(
                bound.config_spec.normalized_config(helion.Config(**paired))
            )
            assert "_cute_exp_f32x2_parts" in code
            assert "_vsink_vec" in code
        # Non-exp/div kernel keeps only the single original hoist seed.
        plain_bound = cpu_bind(
            _channel_affine_relu,
            _channel_affine_args("cpu", rows=4096),
            capability=(10, 3),
            num_sm=160,
        )
        assert len(_hoist_seeds(plain_bound)) == 1


def test_broadcast_hoist_seed_beside_a_paired_sibling_renders_scalar_lanes(
    cpu_only: None,
) -> None:
    """``cute_pair_lane_math`` is on where a config leaves it out, so the
    hoist seed that has a paired sibling turns it off.  Its eight rows per
    thread under the CTAs-per-SM hint render a scalar exp in each row's lane
    loop, the code that layout was measured with; the sibling renders a
    packed exp in each of its four rows' loops of lane pairs.  The
    proven-bounds copies of the two say the same, and the kernel offers the
    knob, so its search space keeps the key."""
    args = (
        torch.empty(524288, 160, dtype=torch.bfloat16),
        *(torch.empty(160, dtype=torch.bfloat16) for _ in range(4)),
    )
    with cpu_render_target(capability=(10, 3)):
        bound = cpu_bind(_bn_silu_2d, args, capability=(10, 3), num_sm=160)
        spec = bound.config_spec
        family = [
            seed.config
            for seed in spec.compiler_seed_configs
            if seed.config.get("cute_vloop_sink")
        ]
        original, sibling = (
            spec.normalized_config(helion.Config(**seed)) for seed in family[:2]
        )
        assert (original["cute_lane_unroll"], sibling["cute_lane_unroll"]) == (8, 4)
        original_code, sibling_code = bound.to_code(original), bound.to_code(sibling)
    assert "_packed_f32x2(" not in original_code
    assert "_cute_exp_f32x2_parts(" not in original_code
    assert original_code.count("cute.math.exp(") == 8
    assert sibling_code.count("_cute_exp_f32x2_parts(") == 4
    assert "cute.math.exp(" not in sibling_code
    assert spec.cute_pair_lane_math_sites
    assert original.config.get("cute_pair_lane_math") is False
    assert {
        (seed["cute_lane_unroll"], seed.get("cute_pair_lane_math")) for seed in family
    } == {(8, False), (4, True)}


def test_pointwise_heuristic_skips_the_hoist_when_every_operand_varies_by_row(
    cpu_only: None,
) -> None:
    x = torch.empty(8, 196, 256, dtype=torch.bfloat16)
    assert _hoist_seeds(cpu_bind(_add_volumes, (x, x))) == []


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_channel_bias_in_a_loop(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_n, tile_hw in hl.tile([x.size(0), x.size(1)]):
        for tile_c in hl.tile(x.size(2)):
            out[tile_n, tile_hw, tile_c] = x[tile_n, tile_hw, tile_c] + bias[tile_c]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_row_bias_in_a_loop(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_n in hl.tile(x.size(0)):
        for tile_c in hl.tile(x.size(1)):
            out[tile_n, tile_c] = x[tile_n, tile_c] + bias[tile_c]
    return out


def test_pointwise_heuristic_skips_the_hoist_for_an_inner_device_loop(
    cpu_only: None,
) -> None:
    """The channels an inner device loop tiles are no grid axis, whose
    vector loop the sinking pass sinks: a hoist seed would run the knob-off
    code."""
    x = torch.empty(8, 196, 256, dtype=torch.bfloat16)
    bias = torch.empty(256, dtype=torch.bfloat16)
    assert _hoist_seeds(cpu_bind(_add_channel_bias_in_a_loop, (x, bias))) == []
    rows = torch.empty(4096, 256, dtype=torch.bfloat16)
    assert _hoist_seeds(cpu_bind(_add_row_bias_in_a_loop, (rows, bias))) == []


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_bias_4d(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_a, tile_b, tile_c, tile_d in hl.tile(x.size()):
        out[tile_a, tile_b, tile_c, tile_d] = (
            x[tile_a, tile_b, tile_c, tile_d] + bias[tile_d]
        )
    return out


def test_pointwise_heuristic_keeps_the_hoist_within_three_thread_axes(
    cpu_only: None,
) -> None:
    """Over four axes every fit threads the rows, the columns and both other
    outer axes (their smallest tiles are 2 here): a CTA has three thread
    axes, and the fourth would run as a serial lane loop that the lane unroll
    takes, so there is no seed."""
    x = torch.empty(32, 32, 32, 256, dtype=torch.bfloat16)
    bound = cpu_bind(_add_bias_4d, (x, torch.empty(256)))
    assert [
        bound.config_spec.block_sizes.block_id_lookup(block_id)
        ._fragment(bound.config_spec)
        .low
        for block_id in range(3)
    ] == [2, 2, 2]
    assert _hoist_seeds(bound) == []


_FILLED_FRAGMENTS = """
w_frag = cute.make_rmem_tensor(8, cutlass.Float32)
b_frag = cute.make_rmem_tensor(8, cutlass.Float32)
for vec_lane in cutlass.range_constexpr(8):
    w_frag[vec_lane] = cutlass.Float32(w)
    b_frag[vec_lane] = cutlass.Float32(b)
"""


@pytest.mark.parametrize(
    ("source", "contracted"),
    [
        (
            _FILLED_FRAGMENTS
            + """
for row in range(4):
    for vec_lane in cutlass.range_constexpr(8):
        y = cutlass.Float32(x)
        t = y * w_frag[vec_lane]
        out = t + b_frag[vec_lane]
""",
            "out = cute.math.fma(y, w_frag[vec_lane], b_frag[vec_lane])",
        ),
        (
            """
shift_frag = cute.make_rmem_tensor(8, cutlass.Float32)
for vec_lane in cutlass.range_constexpr(8):
    m = cutlass.Float32(mean)
    s = cutlass.Float32(scale)
    b = cutlass.Float32(bias)
    t = m * s
    shift_frag[vec_lane] = b - t
""",
            "shift_frag[vec_lane] = cute.math.fma(-m, s, b)",
        ),
        (
            """
acc_frag = cute.make_rmem_tensor(8, cutlass.Float32)
for vec_lane in cutlass.range_constexpr(8):
    acc_frag[vec_lane] = 0.0
for row in range(4):
    for vec_lane in cutlass.range_constexpr(8):
        y = cutlass.Float32(x)
        t = y * y
        acc_frag[vec_lane] = acc_frag[vec_lane] + t
""",
            None,
        ),
        (
            """
w_frag = cute.make_rmem_tensor(8, cutlass.Float32)
for vec_lane in cutlass.range_constexpr(8):
    y = cutlass.Float32(x)
    t = y * w_frag[vec_lane]
    w_frag[vec_lane] = cutlass.Float32(w)
    out = t + 1.0
""",
            None,
        ),
        (
            _FILLED_FRAGMENTS
            + """
for i in range(4):
    y = cutlass.Float32(x)
    t = y * w_frag[i]
    for i in range(2):
        pass
    out = t + b_frag[i]
""",
            None,
        ),
        (
            """
w_frag = cute.make_rmem_tensor(8, cutlass.Float32)
w_frag.fill(2.0)
for vec_lane in cutlass.range_constexpr(8):
    y = cutlass.Float32(x)
    t = y * w_frag[vec_lane]
    out = t + 1.0
""",
            None,
        ),
        (
            _FILLED_FRAGMENTS
            + """
for vec_lane in cutlass.range_constexpr(8):
    y = cutlass.Float32(x)
    t = y * w_frag[vec_lane]
    cute.autovec_copy(src, w_frag[None])
    out = t + 1.0
""",
            None,
        ),
        (
            _FILLED_FRAGMENTS
            + """
view_index = None
for vec_lane in cutlass.range_constexpr(8):
    y = cutlass.Float32(x)
    t = y * w_frag[vec_lane]
    cute.autovec_copy(src, w_frag[view_index])
    out = t + 1.0
""",
            None,
        ),
        (
            """
w_frag = cute.make_rmem_tensor(8, cutlass.BFloat16)
for vec_lane in cutlass.range_constexpr(8):
    w_frag[vec_lane] = cutlass.BFloat16(w)
for vec_lane in cutlass.range_constexpr(8):
    y = cutlass.Float32(x)
    t = y * w_frag[vec_lane]
    out = t + 1.0
""",
            None,
        ),
        (
            """
w_frag = cute.make_rmem_tensor(8, cutlass.Float32)
w_vec = cute.arch.load(w_ptr, ir.VectorType.get([8], cutlass.Uint32.mlir_type))
for vec_lane in cutlass.range_constexpr(8):
    w_frag[vec_lane] = cutlass.Uint32(w_vec[vec_lane]).bitcast(cutlass.Float32)
for vec_lane in cutlass.range_constexpr(8):
    y = cutlass.Float32(x)
    t = y * w_frag[vec_lane]
    out = t + 1.0
""",
            None,
        ),
    ],
    ids=[
        "filled_before_the_row_loop",
        "fragment_element_consumer",
        "accumulator",
        "stored_before_the_consumer",
        "index_rebound_before_the_consumer",
        "escaped",
        "escaped_through_a_view",
        "escaped_through_a_named_index",
        "bf16_fragment",
        "filled_with_a_value_not_proven_fp32",
    ],
)
def test_fma_contraction_reads_single_store_fragments_like_names(
    source: str, contracted: str | None
) -> None:
    """An element of an fp32 fragment that one statement fills with a value
    proven fp32, used only through element subscripts (an int literal or a
    ``range`` loop's variable), contracts like the single-assignment name the
    sinking pass moved into it; an accumulator, a store or index change
    between the product and its consumer, a fragment that escapes (also
    through a view, ``f[None]``, or an index that may hold one), a non-fp32
    one or one filled with a packet lane's bitcast (a plain load is not
    proven fp32 either) do not.  Generated loops do not always mark their
    target as a store, so every case also runs with each loop target a
    load."""
    for load_targets in (False, True):
        body = ast.parse(source).body
        if load_targets:
            for node in ast.walk(ast.Module(body=body, type_ignores=[])):
                if isinstance(node, ast.For):
                    node.target.ctx = ast.Load()
        text = ast.unparse(ast.Module(body=fuse_fma(body), type_ignores=[]))
        if contracted is None:
            assert "cute.math.fma" not in text, text
        else:
            assert contracted in text, text
            assert text.count("cute.math.fma") == 1


def test_kernels_without_the_pattern_generate_identical_code(cpu_only: None) -> None:
    def example(fn: Callable[..., Any]) -> helion.Kernel:
        return helion.kernel(
            fn,
            backend="cute",
            static_shapes=True,
            autotune_effort="none",
            ignore_warnings=[helion.exc.TensorOperationInWrapper],
        )

    def both(
        kernel: helion.Kernel, args: tuple[torch.Tensor, ...], **config: object
    ) -> None:
        on = _cpu_code(kernel, args, cute_vloop_sink=True, **config)
        off = _cpu_code(kernel, args, cute_vloop_sink=False, **config)
        assert on == off
        assert "_vsink" not in on

    def row_config(
        kernel: helion.Kernel, args: tuple[torch.Tensor, ...]
    ) -> dict[str, object]:
        """One 1024-wide row per CTA on 128 threads with V=8 (the persistent
        one-vector-per-thread layout of a row reduction)."""
        bound = cpu_bind(kernel, args)
        spec = bound.config_spec
        (reduction,) = [
            block.block_id for block in bound.env.block_sizes if block.reduction
        ]
        return {
            "block_sizes": [1 for _ in spec.block_sizes.valid_block_ids()],
            "num_threads": [
                128 if block_id == reduction else 0
                for block_id in spec.num_threads.valid_block_ids()
            ],
            "cute_vector_widths": [
                8 if block_id == reduction else 1
                for block_id in spec.cute_vector_widths.valid_block_ids()
            ],
        }

    rows = torch.empty(256, 1024, dtype=torch.bfloat16)
    weight = torch.empty(1024, dtype=torch.bfloat16)
    rms_norm = example(rms_norm_fwd.fn)
    both(rms_norm, (rows, weight), **row_config(rms_norm, (rows, weight)))
    softmax_kernel = example(softmax.fn)
    both(softmax_kernel, (rows,), **row_config(softmax_kernel, (rows,)))
    x = torch.empty(4096, 4096, dtype=torch.bfloat16)
    # A scalar grid axis has no vector loop to sink.
    both(
        col_reduce_sum_static,
        (x,),
        block_sizes=[4096, 4],
        num_threads=[32, 4],
        cute_vector_widths=[1, 1],
        cute_lane_layouts=["strided", "blocked"],
    )
    # A vector along the reduced (device-loop) axis is not a grid wrapper.
    both(
        col_reduce_sum_static,
        (x,),
        block_sizes=[4096, 4],
        num_threads=[32, 4],
        cute_vector_widths=[8, 1],
        cute_lane_layouts=["blocked", "blocked"],
    )


def test_lane_unroll_requires_sinking_or_a_grid_lane_loop(cpu_only: None) -> None:
    x = torch.empty(4096, 4096, dtype=torch.bfloat16)
    bound = cpu_bind(col_reduce_sum_static, (x,))

    def normalized_unroll(block_sizes: list[int], num_threads: list[int]) -> int:
        config = bound.config_spec.normalized_config(
            helion.Config(
                block_sizes=block_sizes,
                num_threads=num_threads,
                cute_vector_widths=[1, 4],
                cute_vloop_sink=False,
                cute_lane_unroll=8,
            )
        )
        return config.config["cute_lane_unroll"]

    # Without sinking the unroll belongs to the loads-first lane unroll
    # (``cute/unroll_lane_loads.py``), which needs a lane loop on some tile
    # axis, of the grid or of a device loop: four threads over 16 columns
    # form one, as do 128 threads over 4096 rows; one thread per element on
    # every axis does not.
    assert normalized_unroll([4096, 16], [128, 4]) == 8
    assert normalized_unroll([4096, 16], [128, 16]) == 8
    assert normalized_unroll([128, 16], [128, 16]) == 1
    with pytest.raises(helion.exc.InvalidConfig):
        bound.config_spec.normalize(
            helion.Config(
                block_sizes=[4096, 16],
                num_threads=[128, 4],
                cute_vector_widths=[1, 4],
                cute_vloop_sink=True,
                cute_lane_unroll=3,
            )
        )


def test_column_reduction_heuristic_seeds_the_coalesced_layout(
    cpu_only: None,
) -> None:
    x = torch.empty(4096, 4096, dtype=torch.bfloat16)
    bound = cpu_bind(col_reduce_sum_dynamic, (x,))
    spec = bound.config_spec
    assert "cute_column_reduction" in spec.autotuner_heuristics
    seeds = [
        seed
        for seed in spec.compiler_seed_configs
        if seed.config.get("cute_vloop_sink")
    ]
    assert seeds
    primary = seeds[0].config
    assert primary["block_sizes"] == [4096, 16]
    assert primary["num_threads"] == [256, 2]
    assert primary["cute_vector_widths"] == [1, 8]
    assert primary["cute_lane_layouts"] == ["strided", "blocked"]
    assert primary["cute_lane_unroll"] == 8
    assert {tuple(seed.config["num_threads"]) for seed in seeds} == {
        (256, 2),
        (128, 4),
        (128, 2),
    }
    # The half-width vector seed: four grid threads owning 8-byte vectors.
    assert any(
        seed.config["block_sizes"] == [4096, 16]
        and seed.config["num_threads"] == [128, 4]
        and seed.config["cute_vector_widths"] == [1, 4]
        for seed in seeds
    )
    # Every coalesced seed overlaps its launch with the output's zero fill.
    assert all(seed.config["cute_pdl"] is True for seed in seeds)
    # The seeded knobs are searchable and normalize unchanged.
    normalized = spec.normalized_config(seeds[0])
    assert normalized.config["cute_vloop_sink"] is True
    assert normalized.config["cute_lane_unroll"] == 8
    assert normalized.config["cute_pdl"] is True
    # The seeded layout actually sinks.
    assert FRAGMENT_REDUCE in bound.to_code(normalized)
    # Dynamic extents are proven through the exact input metadata; static
    # ones need no such specialization.  Either registers the SM count,
    # which can decide whether the heuristic fires
    # (test_column_reduction_binds_apart_by_the_sm_count).
    assert CuteColumnReductionHeuristic.register_facts(
        bound.env, bound.host_function.device_ir
    ) == {"input_tensor_metadata", "device_num_sm"}
    static_bound = cpu_bind(col_reduce_sum_static, (x,))
    assert "cute_column_reduction" in static_bound.config_spec.autotuner_heuristics
    assert CuteColumnReductionHeuristic.register_facts(
        static_bound.env, static_bound.host_function.device_ir
    ) == {"device_num_sm"}
    # The seed only enables sinking where the pass can fire: a zero-origin
    # grid tile whose extent is a multiple of an aligned vector width (>= 2).
    for kernel, shape in (
        (col_reduce_sum_dynamic, (4000, 4001)),
        (col_reduce_sum_from8_static, (1000, 1008)),
        (col_reduce_sum_from8_dynamic, (1000, 1008)),
    ):
        declined = cpu_bind(kernel, (torch.empty(*shape, dtype=torch.bfloat16),))
        assert "cute_column_reduction" not in declined.config_spec.autotuner_heuristics
        assert not any(
            seed.config.get("cute_vloop_sink")
            for seed in declined.config_spec.compiler_seed_configs
        )
        if kernel is col_reduce_sum_dynamic:
            # Only the aligned shape opens the sink. Both orders of a joint
            # search see the same choices without changing either binding.
            assert multi_shape_fingerprint(bound) != multi_shape_fingerprint(declined)
            joint = multi_shape_fingerprint(bound, declined)
            assert joint == multi_shape_fingerprint(declined, bound)
    # Even column extents that do not divide 8 take the widest aligned sub-16B
    # vector width (2 for 4002, 4 for 4004), scale grid threads to keep 32-64B
    # per row, and still sink.
    for cols, expected_vec, expected_grid_threads in (
        (4002, 2, 8),
        (4004, 4, 4),
    ):
        sub_bound = cpu_bind(
            col_reduce_sum_dynamic,
            (torch.empty(4000, cols, dtype=torch.bfloat16),),
        )
        assert "cute_column_reduction" in sub_bound.config_spec.autotuner_heuristics
        sub_seeds = [
            seed
            for seed in sub_bound.config_spec.compiler_seed_configs
            if seed.config.get("cute_vloop_sink")
        ]
        assert sub_seeds
        assert sub_seeds[0].config["cute_vector_widths"] == [1, expected_vec]
        assert sub_seeds[0].config["num_threads"][1] == expected_grid_threads
        assert FRAGMENT_REDUCE in sub_bound.to_code(
            sub_bound.config_spec.normalized_config(sub_seeds[0])
        )
    # What no metadata could change (a nonzero grid origin, a grid dim that
    # is not contiguous) registers no exact-metadata specialization, so such
    # dynamic kernels keep one binding across shapes.
    for kernel, x in (
        (col_reduce_sum_from8_dynamic, torch.empty(1000, 1008, dtype=torch.bfloat16)),
        (col_reduce_sum_dynamic, torch.empty(4096, 4096, dtype=torch.bfloat16).t()),
    ):
        declined = cpu_bind(kernel, (x,))
        assert (
            CuteColumnReductionHeuristic.register_facts(
                declined.env, declined.host_function.device_ir
            )
            == frozenset()
        )
    # Row reductions are not column reductions.
    rows_bound = cpu_bind(
        helion.kernel(
            rms_norm_fwd.fn,
            backend="cute",
            static_shapes=True,
            autotune_effort="none",
            ignore_warnings=[helion.exc.TensorOperationInWrapper],
        ),
        (
            torch.empty(256, 1024, dtype=torch.bfloat16),
            torch.empty(1024, dtype=torch.bfloat16),
        ),
    )
    assert "cute_column_reduction" not in rows_bound.config_spec.autotuner_heuristics


def test_column_reduction_heuristic_matches_transformed_nd_and_narrow_grids(
    cpu_only: None,
) -> None:

    assert "device_num_sm" in compiler_seed_specialization_facts(
        "cute", ["cute_column_reduction"]
    )

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def sum_tree_3d(x: torch.Tensor) -> torch.Tensor:
        s, r = x.size()
        out = torch.empty([r], dtype=torch.float32, device=x.device)
        q = s // 4
        head = x[: q * 4].view(q, 4, r)
        for tile_x in hl.tile(r):
            acc = hl.zeros([tile_x], dtype=torch.float64)
            for tile_r in hl.tile(q):
                p0 = head[tile_r, 0, tile_x] + head[tile_r, 1, tile_x]
                p1 = head[tile_r, 2, tile_x] + head[tile_r, 3, tile_x]
                acc = acc + torch.sum((p0 + p1).to(torch.float64), 0)
            out[tile_x] = acc.to(torch.float32)
        return out

    # Transformed 3-D view with stride-1 last dim matches and sinks. On a
    # 114-SM GPU (512 // 8 = 64 < 114, 512 // 4 = 128 >= 114), only the
    # 4-column seed joins (5 total); on 152 SMs, both 4- and 2-column seeds
    # join (6 total), keying the binding on device_num_sm.
    x_512 = torch.empty(4096, 512, dtype=torch.float32)
    bound_114 = cpu_bind(sum_tree_3d, (x_512,), num_sm=114)
    sunk_114 = [
        seed
        for seed in bound_114.config_spec.compiler_seed_configs
        if seed.config.get("cute_vloop_sink")
    ]
    assert len(sunk_114) == 5

    bound_152 = cpu_bind(sum_tree_3d, (x_512,), num_sm=152)
    assert "cute_column_reduction" in bound_152.config_spec.autotuner_heuristics
    sunk_152 = [
        seed
        for seed in bound_152.config_spec.compiler_seed_configs
        if seed.config.get("cute_vloop_sink")
    ]
    assert len(sunk_152) == 6
    narrow4 = [
        seed
        for seed in sunk_152
        if seed.config["block_sizes"][0] == 4
        and seed.config["num_threads"] == [2, 128]
        and seed.config["cute_vector_widths"] == [2, 1]
    ]
    narrow2 = [
        seed
        for seed in sunk_152
        if seed.config["block_sizes"][0] == 2
        and seed.config["num_threads"] == [1, 256]
        and seed.config["cute_vector_widths"] == [2, 1]
    ]
    assert len(narrow4) == 1
    assert len(narrow2) == 1
    for seed in (narrow4[0], narrow2[0]):
        assert FRAGMENT_REDUCE in bound_152.to_code(
            bound_152.config_spec.normalized_config(seed)
        )

    # Without a reported SM count, only the four base shapes are emitted.
    with patch(
        "helion._compiler.cute.autotune.heuristics.cute._device_num_sm",
        return_value=None,
    ):
        no_sm = cpu_bind(sum_tree_3d, (x_512,))
        no_sm_seeds = [
            seed
            for seed in no_sm.config_spec.compiler_seed_configs
            if seed.config.get("cute_vloop_sink")
        ]
        assert len(no_sm_seeds) == 4

    # Wide column grids (4096 bf16 cols: 256 CTAs >= 152 SMs) keep only the
    # four base shapes.
    wide = cpu_bind(
        col_reduce_sum_static,
        (torch.empty(4096, 4096, dtype=torch.bfloat16),),
        num_sm=152,
    )
    wide_seeds = [
        seed
        for seed in wide.config_spec.compiler_seed_configs
        if seed.config.get("cute_vloop_sink")
    ]
    assert len(wide_seeds) == 4

    # Short reduced extents (rows < 32) clamp row_threads down so
    # rows % row_threads == 0 and every emitted seed has >= 1 warp.
    short = cpu_bind(
        col_reduce_sum_static,
        (torch.empty(12, 256, dtype=torch.float32),),
        num_sm=152,
    )
    short_seeds = [
        seed
        for seed in short.config_spec.compiler_seed_configs
        if seed.config.get("cute_vloop_sink")
    ]
    assert short_seeds
    for seed in short_seeds:
        assert seed.config["block_sizes"][0] % seed.config["num_threads"][0] == 0
        assert seed.config["block_sizes"][1] % seed.config["num_threads"][1] == 0
        assert seed.config["num_threads"][0] * seed.config["num_threads"][1] >= 32
    assert short.to_code(short.config_spec.normalized_config(short_seeds[0]))

    # An unaligned earlier load does not mask the reduction's own aligned
    # direct 2-D source.
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def copy_aux_and_sum(
        aux: torch.Tensor, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, n = x.size()
        out_aux = torch.empty([m, n], dtype=aux.dtype, device=aux.device)
        out_sum = torch.empty([n], dtype=torch.float32, device=x.device)
        for tile_x in hl.tile(n):
            acc = hl.zeros([tile_x], dtype=torch.float32)
            for tile_r in hl.tile(m):
                out_aux[tile_r, tile_x] = aux[tile_r, tile_x]
                acc = acc + torch.sum(x[tile_r, tile_x].to(torch.float32), 0)
            out_sum[tile_x] = acc
        return out_aux, out_sum

    aux_unaligned = torch.empty(4096, 513, dtype=torch.float32)[:, :512]
    aux_bound = cpu_bind(copy_aux_and_sum, (aux_unaligned, x_512), num_sm=152)
    assert "cute_column_reduction" in aux_bound.config_spec.autotuner_heuristics
    assert any(
        seed.config.get("cute_vloop_sink")
        for seed in aux_bound.config_spec.compiler_seed_configs
    )

    # A 2-D column reduction over an elementwise product also matches.
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def sum_prod_2d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        m, n = a.size()
        out = torch.empty([n], dtype=torch.float32, device=a.device)
        for tile_x in hl.tile(n):
            acc = hl.zeros([tile_x], dtype=torch.float32)
            for tile_r in hl.tile(m):
                acc = acc + torch.sum(
                    (a[tile_r, tile_x] * b[tile_r, tile_x]).to(torch.float32), 0
                )
            out[tile_x] = acc
        return out

    prod_bound = cpu_bind(
        sum_prod_2d,
        (
            torch.empty(1024, 512, dtype=torch.bfloat16),
            torch.empty(1024, 512, dtype=torch.bfloat16),
        ),
        num_sm=152,
    )
    assert "cute_column_reduction" in prod_bound.config_spec.autotuner_heuristics
    assert any(
        seed.config.get("cute_vloop_sink")
        for seed in prod_bound.config_spec.compiler_seed_configs
    )


def _col_reduce_sum_on_narrow_blocks(x: torch.Tensor) -> torch.Tensor:
    """``_col_reduce_sum_fn`` with its column tile on blocks of at most 8."""
    m, n = x.size()
    out = torch.zeros(n, dtype=x.dtype, device=x.device)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(8)
    for tile_n in hl.tile(n, block_size=block_n):
        col_acc = hl.zeros([tile_n], dtype=torch.float32)
        for tile_m in hl.tile(m, block_size=block_m):
            col_acc += torch.sum(x[tile_m, tile_n].to(torch.float32), dim=0)
        out[tile_n] = col_acc.to(out.dtype)
    return out


@pytest.mark.parametrize(
    "order", [(114, 132), (132, 114)], ids=["fewer-sms-first", "more-sms-first"]
)
def test_column_reduction_binds_apart_by_the_sm_count(
    cpu_only: None, order: tuple[int, int]
) -> None:
    """Blocks of at most 8 bf16 columns are below the four measured shapes,
    so only a narrow-grid tile can fit, and the SM count decides whether it
    is seeded: 1920 columns are 120 tiles of 16, which leave SMs idle on 132
    SMs, where the 8-column tile joins, and not on 114.  The binding is
    keyed on the count with or without the seed, so in either order the
    second device binds for itself, and each device gets its binding
    again."""
    kernel = helion.kernel(
        _col_reduce_sum_on_narrow_blocks,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    args = (torch.empty(4096, 1920, dtype=torch.bfloat16),)
    bounds = {}
    for num_sm in order:
        with cpu_render_target(
            fake_device_sm_count=num_sm,
            num_sm=num_sm,
            reduction_smem_budget_bytes=232448,
        ):
            bounds[num_sm] = kernel.bind(args)
            assert kernel.bind(args) is bounds[num_sm]
    assert bounds[114] is not bounds[132]
    name = CuteColumnReductionHeuristic.name
    assert name not in bounds[114].config_spec.autotuner_heuristics
    assert name in bounds[132].config_spec.autotuner_heuristics
    narrow = [
        seed.config["num_threads"]
        for seed in bounds[132].config_spec.compiler_seed_configs
        if seed.config["block_sizes"] == [4096, 8]
    ]
    assert narrow == [[128, 2]]
    for bound in bounds.values():
        assert "device_num_sm" in [
            extractor.fact
            for extractor in bound._compiler_seed_specialization_extractors
        ]
    # With the heuristics disabled nothing seeds, and no count is keyed.
    plain = helion.kernel(
        _col_reduce_sum_on_narrow_blocks,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        disable_autotuner_heuristics=True,
    )
    with cpu_render_target(
        fake_device_sm_count=132, num_sm=132, reduction_smem_budget_bytes=232448
    ):
        unseeded = plain.bind(args)
    assert "device_num_sm" not in [
        extractor.fact
        for extractor in unseeded._compiler_seed_specialization_extractors
    ]


def _split_column_sum_fn(x: torch.Tensor, rows_per_split: hl.constexpr) -> torch.Tensor:
    """Column sums of ``x``'s blocks of ``rows_per_split`` rows, the last one
    partial: the serial loop walks a split's rows with an explicit tile and
    masked loads, as Inductor's looped split reductions do."""
    rows, n = x.size()
    splits = (rows + rows_per_split - 1) // rows_per_split
    out = torch.empty([splits, n], dtype=torch.float32, device=x.device)
    for tile_s, tile_n in hl.tile([splits, n]):
        acc = hl.zeros([tile_s, tile_n], dtype=torch.float32)
        for tile_r in hl.tile(rows_per_split):
            row = tile_s.index[:, None] * rows_per_split + tile_r.index[None, :]
            valid = (row < rows) & (tile_r.index[None, :] < rows_per_split)
            vals = hl.load(x, [row, tile_n], extra_mask=valid[:, :, None])
            acc = acc + torch.sum(vals.to(torch.float32), dim=1)
        out[tile_s, tile_n] = acc
    return out


split_column_sum_static = helion.kernel(
    _split_column_sum_fn, backend="cute", static_shapes=True, autotune_effort="none"
)
split_column_sum_dynamic = helion.kernel(
    _split_column_sum_fn, backend="cute", static_shapes=False, autotune_effort="none"
)


# Eight columns of each split on one thread (``num_threads`` 1 along the column
# tile, 32 threads along the rows).
_ONE_THREAD_COLUMNS = {
    "block_sizes": [1, 8, 256],
    "num_threads": [1, 1, 32],
    "cute_vector_widths": [1, 8, 1],
    "cute_lane_layouts": ["blocked", "blocked", "strided"],
    "cute_vloop_sink": True,
    "cute_lane_unroll": 8,
}


def test_a_one_thread_column_tile_sinks_its_vector_loop(cpu_only: None) -> None:
    """A column tile on one thread walks its block as V-wide vector lanes,
    as a thread's blocked span does: the row loop loads one 8-column packet
    per row instead of eight 2-byte scalars."""
    x = torch.empty(4700, 64, dtype=torch.bfloat16)
    code = _cpu_code(split_column_sum_static, (x, 600), **_ONE_THREAD_COLUMNS)
    _assert_defined_before_use(code)
    assert "_vsink_vec" in code
    lane_loop = _loop(code, "lane_2")
    loads = _vector_loads(lane_loop.body)
    assert len(loads) == 8
    assert all(
        "ir.VectorType.get([8], cutlass.Uint16.mlir_type)" in ast.unparse(stmt)
        for stmt in loads
    )
    assert ".load()" not in ast.unparse(lane_loop)
    assert "block=(32, 1, 1)" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_4d(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_a, tile_b, tile_c, tile_d in hl.tile(x.size()):
        out[tile_a, tile_b, tile_c, tile_d] = (
            x[tile_a, tile_b, tile_c, tile_d] + y[tile_a, tile_b, tile_c, tile_d]
        )
    return out


# Threads on all four axes: the first three take the launch's x/y/z axes, and
# the fourth is demoted to one thread whose lane loop walks its 64 elements.
_DEMOTED_FOURTH_AXIS = {
    "block_sizes": [2, 2, 2, 64],
    "num_threads": [2, 2, 2, 8],
    "cute_vector_widths": [1, 1, 1, 8],
}


def test_a_block_demoted_past_the_third_thread_axis_loads_packets(
    cpu_only: None,
) -> None:
    """A block that loses its thread axis to the launch's three walks its
    block as V-wide lanes, as a configured one-thread axis does: one 8-wide
    packet per operand instead of scalar loads."""
    x = torch.empty(4, 4, 4, 128, dtype=torch.bfloat16)
    code = _cpu_code(_add_4d, (x, x), **_DEMOTED_FOURTH_AXIS)
    assert "block=(2, 2, 2)" in code
    assert code.count("ir.VectorType.get([8], cutlass.Uint16.mlir_type)") == 2
    assert ".load()" not in code


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _col_reduce_sum_dim_minus_2(x: torch.Tensor) -> torch.Tensor:
    """``col_reduce_sum_dynamic`` with the rows summed as ``dim=-2``."""
    m, n = x.size()
    out = torch.zeros(n, dtype=x.dtype, device=x.device)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_n in hl.tile(n, block_size=block_n):
        col_acc = hl.zeros([tile_n], dtype=torch.float32)
        for tile_m in hl.tile(m, block_size=block_m):
            col_acc += torch.sum(x[tile_m, tile_n].to(torch.float32), dim=-2)
        out[tile_n] = col_acc.to(out.dtype)
    return out


def test_column_reduction_heuristic_takes_the_rows_summed_as_dim_minus_2(
    cpu_only: None,
) -> None:
    """``dim=-2`` names the rows of the ``[tile_m, tile_n]`` tile as ``dim=0``
    does: the column heuristic seeds that sum the same coalesced layouts."""
    x = torch.empty(4096, 4096, dtype=torch.bfloat16)
    seeds = [
        [
            seed.config
            for seed in cpu_bind(kernel, (x,)).config_spec.compiler_seed_configs
            if seed.config.get("cute_vloop_sink")
        ]
        for kernel in (col_reduce_sum_dynamic, _col_reduce_sum_dim_minus_2)
    ]
    assert seeds[0] and seeds[1] == seeds[0]


def test_split_column_reduction_heuristic_seeds_the_coalesced_layout(
    cpu_only: None,
) -> None:
    """Splits of 600 rows of 64 contiguous bf16 columns, walked by an explicit
    row loop: warp-sized CTAs that walk a split in chunks with a shuffle
    combine (the first seed's once, after the chunks), and whole-split
    chunks with one cross-warp combine, both sinking the column vector."""
    x = torch.empty(4700, 64, dtype=torch.bfloat16)
    bound = cpu_bind(split_column_sum_static, (x, 600))
    spec = bound.config_spec
    assert "cute_split_column_reduction" in spec.autotuner_heuristics
    seeds = [seed.config for seed in spec.compiler_seed_configs]
    assert [(seed["block_sizes"], seed["num_threads"]) for seed in seeds] == [
        ([1, 16, 128], [1, 2, 16]),
        ([1, 32, 1024], [1, 4, 128]),
        ([1, 32, 128], [1, 4, 8]),
    ]
    # The first chunked seed defers its combine to the end of the row loop.
    assert [seed.get("cute_defer_tile_reduce", False) for seed in seeds] == [
        True,
        False,
        False,
    ]
    for seed in seeds:
        assert seed["cute_vector_widths"] == [1, 8, 1]
        assert seed["cute_lane_layouts"] == ["blocked", "blocked", "strided"]
        assert seed["cute_vloop_sink"] is True
        assert seed["cute_lane_unroll"] == 8
    # One seed of each family sinks: the shuffle combine and the cross-warp
    # fragment combine.
    chunked = bound.to_code(spec.normalized_config(spec.compiler_seed_configs[0]))
    assert "_vsink_vec" in chunked
    assert "_cute_grouped_reduce_warp(" in chunked
    assert FRAGMENT_REDUCE not in chunked
    whole = bound.to_code(spec.normalized_config(spec.compiler_seed_configs[1]))
    assert "_vsink_vec" in whole
    assert FRAGMENT_REDUCE in whole
    # Static extents and strides need no specialization; dynamic ones are
    # proven through the exact input metadata.
    heuristic = CuteSplitColumnReductionHeuristic
    assert (
        heuristic.register_facts(bound.env, bound.host_function.device_ir)
        == frozenset()
    )
    dynamic = cpu_bind(split_column_sum_dynamic, (x, 600))
    assert "cute_split_column_reduction" in dynamic.config_spec.autotuner_heuristics
    assert heuristic.register_facts(dynamic.env, dynamic.host_function.device_ir) == {
        "input_tensor_metadata"
    }
    # A column dim that is not contiguous, or an odd column extent (61 of 64
    # contiguous columns), gets no seed; a one-axis grid is the column
    # heuristic's.  Sub-16B aligned extents (60 -> vec=4, 58 -> vec=2) take
    # scaled column threads and still sink.
    for kernel, args in (
        (
            split_column_sum_static,
            (torch.empty(64, 4700, dtype=torch.bfloat16).t(), 600),
        ),
        (
            split_column_sum_static,
            (torch.empty(4700, 64, dtype=torch.bfloat16)[:, :61], 600),
        ),
        (col_reduce_sum_static, (torch.empty(4096, 4096, dtype=torch.bfloat16),)),
    ):
        declined = cpu_bind(kernel, args)
        assert (
            "cute_split_column_reduction"
            not in declined.config_spec.autotuner_heuristics
        )
    for cols, expected_vec, expected_shapes in (
        (
            60,
            4,
            [
                ([1, 16, 128], [1, 4, 8]),
                ([1, 32, 1024], [1, 8, 64]),
                ([1, 32, 128], [1, 8, 4]),
            ],
        ),
        (
            58,
            2,
            [
                ([1, 16, 128], [1, 8, 4]),
                ([1, 32, 1024], [1, 16, 32]),
                ([1, 32, 128], [1, 16, 2]),
            ],
        ),
    ):
        sub = cpu_bind(
            split_column_sum_static,
            (torch.empty(4700, cols, dtype=torch.bfloat16), 600),
        )
        sub_spec = sub.config_spec
        assert "cute_split_column_reduction" in sub_spec.autotuner_heuristics
        sub_seeds = [
            s.config
            for s in sub_spec.compiler_seed_configs
            if s.config.get("cute_vloop_sink")
        ]
        assert [
            (s["block_sizes"], s["num_threads"]) for s in sub_seeds
        ] == expected_shapes
        assert all(s["cute_vector_widths"] == [1, expected_vec, 1] for s in sub_seeds)
        assert "_vsink_vec" in sub.to_code(
            sub_spec.normalized_config(sub_spec.compiler_seed_configs[0])
        )

    # Stride-only alignment: 64 columns (16B-aligned extent) with row stride 66
    # (4B-aligned) forces vec=2.
    strided = cpu_bind(
        split_column_sum_static,
        (torch.empty(4700, 66, dtype=torch.bfloat16)[:, :64], 600),
    )
    assert "cute_split_column_reduction" in strided.config_spec.autotuner_heuristics
    strided_seeds = [
        s.config
        for s in strided.config_spec.compiler_seed_configs
        if s.config.get("cute_vloop_sink")
    ]
    assert strided_seeds and all(
        s["cute_vector_widths"] == [1, 2, 1] for s in strided_seeds
    )

    # Sub-16B seeds decline heavy multi-accumulator carried loops (> 2
    # loop-carried states, such as Welford var_mean), while 16B-aligned
    # bindings keep their seeds.
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def _three_acc_split(x: torch.Tensor) -> torch.Tensor:
        split, rows, cols = x.size()
        out = x.new_empty([split, cols], dtype=torch.float32)
        for tile_s, tile_c in hl.tile([split, cols]):
            a0 = hl.zeros([tile_s, tile_c], dtype=torch.float32)
            a1 = hl.zeros([tile_s, tile_c], dtype=torch.float32)
            a2 = hl.zeros([tile_s, tile_c], dtype=torch.float32)
            for tile_r in hl.tile(rows):
                v = x[tile_s, tile_r, tile_c].to(torch.float32)
                a0 = a0 + torch.sum(v, 1)
                a1 = a1 + torch.sum(v * v, 1)
                a2 = a2 + torch.sum(v * v * v, 1)
            out[tile_s, tile_c] = a0 + a1 + a2
        return out

    heavy_sub = cpu_bind(
        _three_acc_split, (torch.empty(8, 600, 60, dtype=torch.bfloat16),)
    )
    assert (
        "cute_split_column_reduction" not in heavy_sub.config_spec.autotuner_heuristics
    )
    heavy_full = cpu_bind(
        _three_acc_split, (torch.empty(8, 600, 64, dtype=torch.bfloat16),)
    )
    assert "cute_split_column_reduction" in heavy_full.config_spec.autotuner_heuristics


def test_split_column_reduction_folds_threads_into_a_one_packet_column_tile(
    cpu_only: None,
) -> None:
    """A column tile one packet wide, narrower than every main seed shape's
    columns (8 bf16 or 4 fp32 columns, as GhostNet's channels-last BatchNorm
    backward over 8 channels), takes those shapes with their column threads
    folded into the row threads: one column thread over 32 row threads in
    chunks of 128 rows, and over 128 row threads in whole splits; the
    folded seeds render the sunk vector loop. A tile of two packets keeps
    the shape that fits it, unfolded."""
    for dtype, columns in ((torch.bfloat16, 8), (torch.float32, 4)):
        x = torch.empty(4700, columns, dtype=dtype)
        bound = cpu_bind(split_column_sum_static, (x, 600))
        spec = bound.config_spec
        seeds = [
            s.config
            for s in spec.compiler_seed_configs
            if s.config.get("cute_vloop_sink")
        ]
        assert [(s["block_sizes"], s["num_threads"]) for s in seeds] == [
            ([1, columns, 128], [1, 1, 32]),
            ([1, columns, 1024], [1, 1, 128]),
        ], (dtype, seeds)
        for seed in seeds:
            assert seed["cute_vector_widths"] == [1, columns, 1]
        assert "_vsink_vec" in bound.to_code(spec.normalized_config(seeds[0]))
    x = torch.empty(4700, 16, dtype=torch.bfloat16)
    spec = cpu_bind(split_column_sum_static, (x, 600)).config_spec
    seeds = [
        s.config for s in spec.compiler_seed_configs if s.config.get("cute_vloop_sink")
    ]
    assert [(s["block_sizes"], s["num_threads"]) for s in seeds] == [
        ([1, 16, 128], [1, 2, 16])
    ]


def test_split_column_reduction_heuristic_takes_batched_and_broadcast_sums(
    cpu_only: None,
) -> None:
    """The match takes any grid of two or more axes whose row loop reduces
    the column tile's rows: a batched column sum and a broadcast-sum
    contraction get the three seeds too, and a seed sinks the column
    vector."""
    a = torch.empty(64, 256, dtype=torch.bfloat16)
    b = torch.empty(256, 64, dtype=torch.bfloat16)
    for kernel, args in (
        (batched_column_sum, (torch.empty(8, 600, 64, dtype=torch.bfloat16),)),
        (broadcast_sum_matmul, (a, b)),
    ):
        bound = cpu_bind(kernel, args)
        spec = bound.config_spec
        assert "cute_split_column_reduction" in spec.autotuner_heuristics
        sunk = [
            seed
            for seed in spec.compiler_seed_configs
            if seed.config.get("cute_vloop_sink")
        ]
        assert len(sunk) == 3
        assert "_vsink_vec" in bound.to_code(spec.normalized_config(sunk[0]))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _split_column_store_sum(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """y = x + 1 stored and summed over the rows of each [z, s] split (a
    fused producer, its store and Inductor's split channel sum)."""
    zs, splits, rows, n = x.size()
    out = torch.empty([zs, splits, n], dtype=torch.float32, device=x.device)
    for tile_z, tile_s, tile_c in hl.tile([zs, splits, n]):
        acc = hl.zeros([tile_z, tile_s, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            v = x[tile_z, tile_s, tile_r, tile_c].to(torch.float32) + 1
            y[tile_z, tile_s, tile_r, tile_c] = v
            acc = acc + torch.sum(v, dim=-2)
        out[tile_z, tile_s, tile_c] = acc
    return out


def test_split_column_reduction_seeds_two_splits_per_thread(cpu_only: None) -> None:
    """The split axis the loop nest tiles last (s, not z) takes a block of 2
    as a vector of two in the fourth seed, over 4 column threads of fp32
    packets and 16 row threads in chunks of 64 rows, when the grid keeps
    1024 CTAs (64 x 4 x 5 here); it sinks the column vector, and the
    accumulate-stores witness covers it.  A grid of fewer CTAs (8 x 4 x 5),
    or a split axis of one element, gets no such seed."""
    x = torch.empty(64, 8, 96, 80, dtype=torch.float32)
    bound = cpu_bind(_split_column_store_sum, (x, torch.empty_like(x)))
    spec = bound.config_spec
    seed = spec.compiler_seed_configs[3].config
    assert seed["block_sizes"] == [1, 2, 16, 64]
    assert seed["num_threads"] == [1, 1, 4, 16]
    assert seed["cute_vector_widths"] == [1, 2, 4, 1]
    code = bound.to_code(spec.normalized_config(spec.compiler_seed_configs[3]))
    assert "_vsink_vec" in code
    (group,) = [
        g for g in spec._compiler_coverage_groups if g.key == "cute_accumulate_stores"
    ]
    assert any('"block_sizes":[1,2,16,64]' in w._carrier_json for w in group.witnesses)
    for shape in ((8, 8, 96, 80), (1024, 1, 96, 80)):
        small = torch.empty(*shape, dtype=torch.float32)
        declined = cpu_bind(_split_column_store_sum, (small, torch.empty_like(small)))
        sunk = [
            s.config["block_sizes"]
            for s in declined.config_spec.compiler_seed_configs
            if s.config.get("cute_vloop_sink")
        ]
        assert len(sunk) == 3, (shape, sunk)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _split_gelu_backward_erf(
    x: torch.Tensor, g: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """The exact GELU backward stored and summed over the rows of each split:
    the first kernel of Inductor's split of the gradient's column sum, the
    pointwise producer fused into it."""
    splits, rows, n = x.size()
    out = torch.empty([splits, n], dtype=torch.float32, device=x.device)
    for tile_s, tile_c in hl.tile([splits, n]):
        acc = hl.zeros([tile_s, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            v = x[tile_s, tile_r, tile_c].to(torch.float32)
            cdf = 0.5 * (1.0 + torch.erf(v * 0.7071067811865476))
            pdf = torch.exp(v * v * -0.5) * 0.3989422804014327
            d = g[tile_s, tile_r, tile_c].to(torch.float32) * (cdf + v * pdf)
            y[tile_s, tile_r, tile_c] = d.to(y.dtype)
            acc = acc + torch.sum(d, dim=-2)
        out[tile_s, tile_c] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _split_gelu_backward_tanh(
    x: torch.Tensor, g: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """The tanh-approximated GELU backward, stored and split-summed."""
    splits, rows, n = x.size()
    out = torch.empty([splits, n], dtype=torch.float32, device=x.device)
    for tile_s, tile_c in hl.tile([splits, n]):
        acc = hl.zeros([tile_s, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            v = x[tile_s, tile_r, tile_c].to(torch.float32)
            t = torch.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v))
            inner = 0.7978845608028654 * (1.0 + 3.0 * 0.044715 * v * v)
            dt = 0.5 * v * (1.0 - t * t) * inner
            d = g[tile_s, tile_r, tile_c].to(torch.float32) * (0.5 * (1.0 + t) + dt)
            y[tile_s, tile_r, tile_c] = d.to(y.dtype)
            acc = acc + torch.sum(d, dim=-2)
        out[tile_s, tile_c] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _split_gelu_tanh_forward(
    x: torch.Tensor, g: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """``F.gelu(x, approximate="tanh") * g`` stored and split-summed: device
    code sees one ``_gelu_tanh_approx`` node, not ``aten.tanh``."""
    splits, rows, n = x.size()
    out = torch.empty([splits, n], dtype=torch.float32, device=x.device)
    for tile_s, tile_c in hl.tile([splits, n]):
        acc = hl.zeros([tile_s, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            v = torch.nn.functional.gelu(
                x[tile_s, tile_r, tile_c].to(torch.float32), approximate="tanh"
            )
            d = v * g[tile_s, tile_r, tile_c].to(torch.float32)
            y[tile_s, tile_r, tile_c] = d.to(y.dtype)
            acc = acc + torch.sum(d, dim=-2)
        out[tile_s, tile_c] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _split_silu_backward(
    x: torch.Tensor, g: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """The SiLU backward, stored and split-summed."""
    splits, rows, n = x.size()
    out = torch.empty([splits, n], dtype=torch.float32, device=x.device)
    for tile_s, tile_c in hl.tile([splits, n]):
        acc = hl.zeros([tile_s, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            v = x[tile_s, tile_r, tile_c].to(torch.float32)
            s = torch.sigmoid(v)
            d = g[tile_s, tile_r, tile_c].to(torch.float32) * s * (1.0 + v * (1.0 - s))
            y[tile_s, tile_r, tile_c] = d.to(y.dtype)
            acc = acc + torch.sum(d, dim=-2)
        out[tile_s, tile_c] = acc
    return out


_POLYNOMIAL_SEED_KNOBS = {
    "cute_pair_lane_math": True,
    "cute_defer_tile_reduce": True,
    "cute_accumulate_stores": True,
}


@pytest.mark.parametrize(
    ("form", "dtype", "layout"),
    [
        # bf16 erf form over 128-row splits (the GELU backward of
        # better-benchmark's sum_139a3020e8bf_58ff2bc5); 600 columns in
        # 16-column tiles leave a partial one.
        ("erf", torch.bfloat16, "contiguous"),
        # The tanh form, fp32 (8-byte packets of two), over a split view of
        # [rows, splits, n] storage (non-contiguous splits).
        ("tanh", torch.float32, "permuted"),
        # F.gelu's single-node tanh form, bf16.
        ("gelu_fn", torch.bfloat16, "contiguous"),
    ],
)
def test_erf_and_tanh_split_sums_get_the_half_width_seed(
    cpu_only: None, form: str, dtype: torch.dtype, layout: str
) -> None:
    """A split column sum whose loop evaluates erf or tanh gets one more
    seed: 8-byte packets on 4 column threads, 8 row threads over chunks of
    64 rows, the column vector sunk, packed fp32 pairs, the tile sum combined
    once and the stores in the accumulating pass."""
    splits, rows, n = (64, 128, 600) if layout == "contiguous" else (16, 96, 256)
    if layout == "contiguous":
        x = torch.empty(splits, rows, n, dtype=dtype)
    else:
        x = torch.empty(rows, splits, n, dtype=dtype).permute(1, 0, 2)
    kernel = {
        "erf": _split_gelu_backward_erf,
        "tanh": _split_gelu_backward_tanh,
        "gelu_fn": _split_gelu_tanh_forward,
    }[form]
    bound = cpu_bind(kernel, (x, torch.empty_like(x), torch.empty_like(x)))
    spec = bound.config_spec
    half = 4 if dtype == torch.bfloat16 else 2
    (seed,) = [
        s
        for s in spec.compiler_seed_configs
        if s.config.get("cute_vector_widths") == [1, half, 1]
    ]
    assert seed.config["block_sizes"] == [1, 4 * half, 64]
    assert seed.config["num_threads"] == [1, 4, 8]
    normalized = spec.normalized_config(seed)
    assert {k: normalized.get(k) for k in _POLYNOMIAL_SEED_KNOBS} == (
        _POLYNOMIAL_SEED_KNOBS
    )
    assert "_vsink_vec" in bound.to_code(normalized)


@pytest.mark.parametrize("case", ["sigmoid", "erf_fast_math"])
def test_split_sums_without_polynomial_math_get_no_half_width_seed(
    cpu_only: None, case: str
) -> None:
    """A SiLU backward's sigmoid is no polynomial of erf's or tanh's cost (it
    loses with 8-byte packets), and under fast_math erf takes its
    approximate form: those split sums keep the 16-byte seeds."""
    x = torch.empty(64, 128, 384, dtype=torch.bfloat16)
    kernel = (
        _split_silu_backward
        if case == "sigmoid"
        else helion.kernel(
            _split_gelu_backward_erf.fn,
            backend="cute",
            static_shapes=True,
            autotune_effort="none",
            fast_math=True,
        )
    )
    bound = cpu_bind(kernel, (x, torch.empty_like(x), torch.empty_like(x)))
    assert "cute_split_column_reduction" in bound.config_spec.autotuner_heuristics
    seeds = bound.config_spec.compiler_seed_configs
    assert seeds
    assert all(s.config.get("cute_vector_widths", [1, 8, 1])[1] == 8 for s in seeds), [
        s.config.get("cute_vector_widths") for s in seeds
    ]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gated_col_sum_kernel(
    x: torch.Tensor, g: torch.Tensor, gate: torch.Tensor
) -> torch.Tensor:
    n, r, c = x.size()
    out = torch.empty([n, c], dtype=x.dtype, device=x.device)
    for tile_y, tile_x in hl.tile([n, c]):
        s = (
            x[tile_y, :, tile_x].to(torch.float32)
            * g[tile_y, :, tile_x].to(torch.float32)
        ).sum(-2)
        gv = gate[tile_y, tile_x].to(torch.float32)
        out[tile_y, tile_x] = torch.where((gv > -3.0) & (gv < 3.0), s, 0.0).to(x.dtype)
    return out


_GATED_COL_SUM_CONFIG: dict[str, Any] = {
    "block_sizes": [1, 128],
    "num_threads": [1, 16, 8],
    "reduction_loops": [64],
    "cute_vector_widths": [1, 1, 8],
    "cute_vloop_sink": True,
}


def test_operator_comparison_fragment_sinks_across_reduction(
    cpu_only: None,
) -> None:
    """``operator.gt`` / ``operator.lt`` values live across a reduction loop
    resolve to ``cutlass.Boolean`` fragments so ``cute_vloop_sink`` widens
    the reduction loads instead of falling back to scalar loads."""
    x = torch.empty(16, 64, 72, dtype=torch.bfloat16)
    g = torch.empty_like(x)
    gate = torch.empty(16, 72, dtype=torch.bfloat16)
    bound = cpu_bind(_gated_col_sum_kernel, (x, g, gate))
    cfg = helion.Config.from_dict(_GATED_COL_SUM_CONFIG)
    code = bound.to_code(bound.config_spec.normalized_config(cfg))
    assert "cute.make_rmem_tensor(8, cutlass.Boolean)" in code
    assert "_cute_load_v16b_if(" in code
    assert ".load()" not in code


def test_two_split_and_half_width_seeds_keep_the_default_grid_order(
    cpu_only: None,
) -> None:
    """Where the three shape seeds put the column tile first in the grid
    order (grids of more CTAs than the SMs hold at once), the two-split seed
    and the half-width seed behind them keep the default order, the form each
    was measured in, the half-width one on a grid that outnumbers the SMs'
    CTAs as the first shape's does."""

    def sunk(bound: BoundKernel) -> list[dict[str, object]]:
        return [
            seed.config
            for seed in bound.config_spec.compiler_seed_configs
            if seed.config.get("cute_vloop_sink")
        ]

    # 512 splits of 80 fp32 columns on 148 SMs, which hold 4736 one-warp
    # CTAs or 2368 of four warps: 5120 warps of 8 columns, 2560 CTAs of
    # four warps and of one warp on 16 columns, 1280 of the two-split seed.
    x = torch.empty(64, 8, 96, 80, dtype=torch.float32)
    seeds = sunk(cpu_bind(_split_column_store_sum, (x, torch.empty_like(x))))
    assert [
        (seed["block_sizes"], seed["num_threads"], seed.get("loop_orders"))
        for seed in seeds
    ] == [
        ([1, 1, 8, 128], [1, 1, 2, 16], [[2, 1, 0]]),
        ([1, 1, 16, 128], [1, 1, 4, 32], [[2, 1, 0]]),
        ([1, 1, 16, 128], [1, 1, 4, 8], None),
        ([1, 2, 16, 64], [1, 1, 4, 16], None),
    ]
    assert not seeds[3].get("cute_defer_tile_reduce")
    # 64 splits of 600 bf16 columns on 64 SMs, which hold 2048 one-warp
    # CTAs or 1024 of four warps: 2432 warps of 16 columns for the first
    # shape and for the half-width seed, 1216 CTAs of 32 columns.
    x = torch.empty(64, 128, 600, dtype=torch.bfloat16)
    seeds = sunk(
        cpu_bind(
            _split_gelu_backward_erf,
            (x, torch.empty_like(x), torch.empty_like(x)),
            num_sm=64,
        )
    )
    assert [
        (seed["block_sizes"], seed["num_threads"], seed.get("loop_orders"))
        for seed in seeds
    ] == [
        ([1, 16, 128], [1, 2, 16], [[1, 0]]),
        ([1, 32, 128], [1, 4, 32], [[1, 0]]),
        ([1, 32, 128], [1, 4, 8], None),
        ([1, 16, 64], [1, 4, 8], None),
    ]


def test_the_half_width_seed_carries_witnesses_in_the_form_that_does_not_defer(
    cpu_only: None,
) -> None:
    """The half-width seed sets ``cute_defer_tile_reduce`` itself, and a
    coverage carrier holds the knob at its default: the candidate carrier is
    the seed without the knob (``_carrier_seeds``), so the knob's witness is
    the seed again, as for the first chunked seed where that one defers."""
    x = torch.empty(64, 128, 600, dtype=torch.bfloat16)
    bound = cpu_bind(
        _split_gelu_backward_erf, (x, torch.empty_like(x), torch.empty_like(x))
    )
    spec = bound.config_spec
    generation = spec.create_config_generation()
    (half,) = [
        seed.config
        for _flat, seed in generation.seed_flat_config_pairs()
        if seed.config["cute_vector_widths"] == [1, 4, 1]
    ]
    assert half["cute_defer_tile_reduce"] is True
    # The three shapes walk a 128-row split in one chunk: no combine to
    # defer, so the half-width seed is the knob's one carrier.
    (group,) = [
        group
        for group in spec.compiler_coverage_groups
        if group.key == "cute_defer_tile_reduce"
    ]
    (witness,) = group.witnesses
    assert witness.carrier.config == {**half, "cute_defer_tile_reduce": False}
    assert witness.value is True


# GPU numerics for grid vector-loop sinking (``cute_vloop_sink``).
#
# Partial tiles on both axes, the interleaved (rows above columns) thread
# layout, static shapes with several unroll depths, a max reduction and an
# fp32 input; see ``test_cute_vloop_sink.py`` for the code-shape assertions.


def _col_sum(t: torch.Tensor) -> torch.Tensor:
    return t.float().sum(0).to(t.dtype)


def _col_max(t: torch.Tensor) -> torch.Tensor:
    return t.float().amax(0).to(t.dtype)


@pytest.mark.cuda
@skipIfNotCUDA()
@onlyBackends(["cute"])
class TestCuteVloopSink(TestCase):
    def test_an_update_beside_its_sum(self) -> None:
        x = torch.randn(4, 129, 128, dtype=torch.bfloat16, device=DEVICE)
        delta = torch.randn_like(x)
        out = torch.empty(4, 128, device=DEVICE)
        expected = x + delta
        bound = _update_and_sum_into.bind((delta, out, x))
        bound.set_config(_strided_reduction_config(bound, sink=True))
        bound(delta, out, x)
        torch.testing.assert_close(x, expected, rtol=0, atol=0)
        torch.testing.assert_close(out, expected.float().sum(1))

    def test_an_update_of_a_tensor_that_the_wrapper_makes(self) -> None:
        delta = torch.randn(4, 129, 128, dtype=torch.bfloat16, device=DEVICE)
        out = torch.empty(4, 128, device=DEVICE)
        bound = _update_a_new_one.bind((delta, out))
        config = _strided_reduction_config(bound, sink=True)
        self.assertIn("_cute_store_u16_vec(x.iterator", bound.to_code(config))
        bound.set_config(config)
        x = bound(delta, out)
        torch.testing.assert_close(x, delta + 1, rtol=0, atol=0)
        torch.testing.assert_close(out, x.float().sum(1))

    def test_an_update_at_a_call_with_another_tensor(self) -> None:
        # One binding serves both calls. Packets of ``x`` would have the rows, the type
        # and the alignment of the first one at the second.
        # (With a last chunk of rows that is not full, main compiles no other type.)
        delta = torch.randint(0, 9, (4, 128, 128), device=DEVICE).to(torch.bfloat16)
        out = torch.empty(4, 128, device=DEVICE)
        wide = torch.ones(4, 128, 129, dtype=delta.dtype, device=DEVICE)[..., :128]
        pair = (torch.ones_like(delta), wide)
        first = {"dtype": delta.dtype, "which": 0}
        for kernel, more, changed in (
            (_update_wide_rows, ((2,), (129,)), {}),
            (_update_in_a_type, ((), ()), {"dtype": torch.float32}),
            (_update_one_of, ((pair,), (pair,)), {"which": 1}),
        ):
            with patch.multiple(_limits, **first):
                bound = kernel.bind((delta, out, *more[0]))
            bound.set_config(_strided_reduction_config(bound, sink=True))
            for args, values in ((more[0], first), (more[1], {**first, **changed})):
                with (
                    self.subTest(kernel=kernel.name, values=values),
                    patch.multiple(_limits, **values),
                ):
                    self.assertIs(kernel.bind((delta, out, *args)), bound)
                    out.zero_()
                    x = bound(delta, out, *args)
                    self.assertIs(x.dtype, values["dtype"])
                    if kernel is _update_one_of:
                        self.assertIs(x, pair[values["which"]])
                    elif kernel is _update_wide_rows:
                        self.assertEqual(x.size(-1), max(args[0], 128))
                    expected = delta.float() + 1
                    self.assertTrue(torch.equal(x[..., :128].float(), expected))
                    self.assertTrue(torch.equal(out, expected.sum(1)))

    def _check(
        self,
        kernel: helion.Kernel,
        ref: Callable[[torch.Tensor], torch.Tensor],
        x: torch.Tensor,
        **config: object,
    ) -> str:
        code, out = code_and_output(kernel, (x,), **config)  # pyrefly: ignore
        torch.testing.assert_close(out, ref(x), atol=2e-2, rtol=2e-2)
        # A second, different input must produce a different (correct) output.
        y = torch.randn_like(x) * 3
        _, out_y = code_and_output(kernel, (y,), **config)  # pyrefly: ignore
        torch.testing.assert_close(out_y, ref(y), atol=5e-2, rtol=2e-2)
        self.assertFalse(torch.allclose(out.float(), out_y.float()))
        self.assertIn("_vsink_vec", code)
        self.assertIn(FRAGMENT_REDUCE, code)
        return code

    def test_one_block_column_sum_matches_the_knob_off_bits(self) -> None:
        """The sunk one-block column sum adds each column's rows, and then the
        threads' sums, in the knob-off form's order; 3000 rows leave a partial
        row chunk, and 520 columns in 16-column blocks a partial tile."""
        for columns, block in ((512, 4), (520, 16)):
            with self.subTest(columns=columns):
                x = torch.randn(3000, columns, device=DEVICE, dtype=torch.float32)
                config = {**_ONE_TILE_COLUMN_SUM, "block_sizes": [block]}
                code, sunk = code_and_output(
                    _column_sum, (x,), **config, cute_vloop_sink=True
                )
                self.assertIn("_vsink_vec", code)
                _, plain = code_and_output(
                    _column_sum, (x,), **config, cute_vloop_sink=False
                )
                torch.testing.assert_close(sunk, x.sum(0), atol=1e-3, rtol=1e-4)
                self.assertTrue(torch.equal(sunk, plain))

    def test_an_unrolled_row_reads_what_it_stored(self) -> None:
        x, u, y, z, rows, _ = _two_rows_args(DEVICE)
        total = u.sum(0)
        columns = torch.arange(16, device=DEVICE)
        summed = x + total * 2
        for function, shared, want in (
            (
                _store_and_read_again,
                False,
                {"y": x + 1, "out": total * (x + 2) + (x + 1) * z},
            ),
            (
                _store_ahead_of_other_loads,
                False,
                {"y": x + 1, "out": summed + z[rows] - 2 * z},
            ),
            (
                _store_ahead_of_other_loads,
                True,
                {"y": x + 1, "out": summed - (x + 1)},
            ),
            (
                _load_a_row_beside_a_store,
                False,
                {"y": y + columns, "out": total * (1 + rows[:, None]) + z[rows]},
            ),
            (
                _update_at_a_loaded_mask,
                False,
                {
                    "y": torch.where(rows[:, None] < 32, y, 0) + columns,
                    "out": total * (1 + rows[:, None]) + z[rows],
                },
            ),
            (
                _store_at_a_loaded_mask,
                False,
                {
                    "y": torch.where(rows[:, None] < 32, y + columns, y),
                    "out": total * (1 + rows[:, None]) + z[rows],
                },
            ),
            (
                _load_a_row_beside_an_add,
                False,
                {"y": y + total, "out": total * (1 + rows[:, None]) + z[rows]},
            ),
            (_flip_a_row_in_a_branch, False, {"out": total * (x + 1) + z[63 - rows]}),
            (_add_ahead_of_a_load, False, {"y": y + 1, "out": summed + z}),
            (_add_ahead_of_a_load, True, {"y": y + 1, "out": summed + y + 1}),
            (_acquire_ahead_of_a_load, False, {"y": y + 1, "out": summed + z}),
            (_asm_ahead_of_a_load, False, {"out": summed + z}),
        ):
            with self.subTest(function=function.__name__, shared=shared):
                kernel = helion.kernel(function, backend="cute", static_shapes=True)
                kernel.configs = [helion.Config.from_dict(_TWO_ROWS)]
                args = _two_rows_args(DEVICE, shared)
                kernel(*args)
                named = dict(
                    zip(("x", "u", "y", "z", "rows", "out"), args, strict=True)
                )
                got = {name: named[name] for name in want}
                torch.testing.assert_close(got, want, atol=0, rtol=0)

    def test_an_update_behind_a_store_into_a_second_name(self) -> None:
        # At the second call of one binding ``other`` is the updated tensor ``y``.
        args = _two_rows_args(DEVICE)
        x, _, y, *_ = args
        columns = torch.arange(16, device=DEVICE).float()
        bound = helion.kernel(static_shapes=True, autotune_effort="none")(
            _load_a_row_behind_a_second_name
        ).bind(args)
        bound.set_config(helion.Config.from_dict(_TWO_ROWS))
        for which, expected in enumerate((y + columns, x + 1 + columns)):
            with self.subTest(which=which), patch.object(_limits, "which", which):
                launched = [arg.clone() for arg in args]
                bound(*launched)
                torch.testing.assert_close(launched[2], expected, rtol=0, atol=0)

    def test_a_vector_atomic_beside_a_sunk_column_sum(self) -> None:
        """Each column's counter is bumped once per call, from sm_90 on by the
        vector atomic that flushes the one-block tile's V lanes."""
        x = torch.randn(3000, 512, device=DEVICE, dtype=torch.float32)
        count = torch.zeros(512, device=DEVICE, dtype=torch.float32)
        code, out = code_and_output(
            _column_sum_and_count,
            (x, count),
            **_ONE_TILE_COLUMN_SUM,
            cute_vloop_sink=True,
        )
        self.assertIn("_vsink_vec", code)
        if torch.cuda.get_device_capability() >= (9, 0):
            self.assertIn("_cute_red_add_f32_vec(", code)
        torch.testing.assert_close(out, x.sum(0), atol=1e-3, rtol=1e-4)
        torch.testing.assert_close(count, torch.ones_like(count))

    def test_equal_columns_beside_a_sunk_column_sum(self) -> None:
        """A constant and a weight of the row reach every column, those of the last,
        partial tile too."""
        config = {**_ONE_TILE_COLUMN_SUM, "block_sizes": [16]}
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = torch.randn(3000, 520, device=DEVICE, dtype=dtype)
                weight = torch.randn(3000, device=DEVICE, dtype=dtype)
                rows = torch.zeros_like(x)
                filled = torch.zeros(520, device=DEVICE, dtype=dtype)
                code, out = code_and_output(
                    _column_sum_beside_equal_columns,
                    (x, weight, rows, filled),
                    **config,
                    cute_vloop_sink=True,
                )
                self.assertIn("_vsink_vec", code)
                torch.testing.assert_close(out, x.float().sum(0), atol=1e-3, rtol=1e-4)
                self.assertTrue(torch.equal(rows, weight[:, None].expand_as(x)))
                self.assertTrue(torch.equal(filled, torch.full_like(filled, 5.0)))

    def test_split_column_sum_seeds(self) -> None:
        """A chunked seed and a whole-split one over 4700 rows in splits of
        600: the last split and the last chunk of each split are partial."""
        x = torch.randn(4700, 64, device=DEVICE, dtype=torch.bfloat16)
        expected = torch.stack(
            [x[row : row + 600].float().sum(0) for row in range(0, 4700, 600)]
        )
        bound = split_column_sum_static.bind((x, 600))
        # This heuristic's chunked seed and its whole-split one, picked by
        # shape: other heuristics may seed this kernel on a real device too.
        wanted = [([1, 16, 128], [1, 2, 16]), ([1, 32, 1024], [1, 4, 128])]
        seeds = [
            seed
            for seed in bound.config_spec.compiler_seed_configs
            if (seed.config["block_sizes"], seed.config["num_threads"]) in wanted
        ]
        self.assertEqual(len(seeds), 2)
        for seed in seeds:
            with self.subTest(block_sizes=seed.config["block_sizes"]):
                out = bound.compile_config(seed)(x, 600)
                torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-3)

    def test_half_width_seed_of_a_gelu_backward_split_sum(self) -> None:
        """The erf form's half-width seed (8-byte packets, packed fp32 pairs,
        the tile sum combined once, the stores in the accumulating pass)
        stores and sums what eager computes, over 600 columns in 16-column
        tiles (a partial last tile)."""
        x = torch.randn(32, 128, 600, device=DEVICE, dtype=torch.bfloat16)
        g = torch.randn_like(x)
        y = torch.empty_like(x)
        bound = _split_gelu_backward_erf.bind((x, g, y))
        (seed,) = [
            s
            for s in bound.config_spec.compiler_seed_configs
            if s.config.get("cute_vector_widths") == [1, 4, 1]
        ]
        out = bound.compile_config(seed)(x, g, y)
        v = x.float()
        cdf = 0.5 * (1.0 + torch.erf(v * 0.7071067811865476))
        d = g.float() * (cdf + v * torch.exp(v * v * -0.5) * 0.3989422804014327)
        torch.testing.assert_close(y, d.to(y.dtype), rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(out, d.sum(1), rtol=1e-4, atol=1e-3)

    def test_explicit_eviction_policies_load_the_unhinted_bits(self) -> None:
        """The spellings a predicated packet had no PTX form for (a KeyError
        as the kernel traced) assemble, and their packets load the same
        values as without a hint: ``hl.load(..., eviction_policy=...)``
        through the sink's 8-byte packets over partial tiles."""
        x = torch.randn(1000, 1000, device=DEVICE, dtype=torch.bfloat16)
        config = _sink_config(
            block_sizes=[4096, 16], num_threads=[128, 4], vec=[1, 4], unroll=8
        )
        _, plain = code_and_output(
            col_reduce_sum_with_policy_dynamic, (x, ""), **config
        )
        torch.testing.assert_close(plain, _col_sum(x), atol=2e-2, rtol=2e-2)
        for spelling in ("evict_normal", "evict_unchanged", "evict_no_allocate"):
            with self.subTest(spelling=spelling):
                code, hinted = code_and_output(
                    col_reduce_sum_with_policy_dynamic, (x, spelling), **config
                )
                self.assertIn(f", {spelling!r})", code)
                self.assertTrue(torch.equal(hinted, plain))

    def test_masked_l2_policy_loads_match_the_unhinted_bits(self) -> None:
        """A masked row strip's predicated packets under an L2 policy family
        (the ``createpolicy`` + ``.L2::cache_hint`` form) load the same values
        as without a hint: the partial tiles leave masked lanes zero.  8-byte
        packets (V=4) and 16-byte packets (V=8), each family at least once."""
        x = torch.randn(1000, 1000, device=DEVICE, dtype=torch.bfloat16)
        readonly = readonly_packet_load_supported(
            torch.cuda.get_device_capability(), torch.version.cuda
        )
        for config, policies in (
            (
                _sink_config(
                    block_sizes=[4096, 16], num_threads=[128, 4], vec=[1, 4], unroll=8
                ),
                ["l1_l2_first", "l2_last"],
            ),
            (
                _sink_config(
                    block_sizes=[4096, 16], num_threads=[256, 2], vec=[1, 8], unroll=4
                ),
                # The noncoherent form of a source nothing writes.
                ["l1_l2_first", "l1_l2_last", *(["nc_l2_first"] if readonly else [])],
            ),
        ):
            _, plain = code_and_output(
                col_reduce_sum_dynamic, (x,), **config, load_eviction_policies=[""]
            )
            for policy in policies:
                with self.subTest(policy=policy, vec=config["cute_vector_widths"]):
                    code, hinted = code_and_output(
                        col_reduce_sum_dynamic,
                        (x,),
                        **config,
                        load_eviction_policies=[policy],
                    )
                    self.assertIn(f", {policy!r})", code)
                    self.assertTrue(torch.equal(hinted, plain))
            torch.testing.assert_close(plain, _col_sum(x), atol=2e-2, rtol=2e-2)

    def test_one_thread_column_tile_matches_the_scalar_bits(self) -> None:
        """Eight columns per thread as one vector lane against the same
        layout without the vector: the column sums add the same rows in the
        same order.  60 columns leave a partial last column tile."""
        for columns in (64, 60):
            with self.subTest(columns=columns):
                x = torch.randn(4700, columns, device=DEVICE, dtype=torch.bfloat16)
                bound = split_column_sum_static.bind((x, 600))
                vector = bound.compile_config(helion.Config(**_ONE_THREAD_COLUMNS))(
                    x, 600
                )
                scalar = bound.compile_config(
                    helion.Config(
                        **{**_ONE_THREAD_COLUMNS, "cute_vector_widths": [1, 1, 1]}
                    )
                )(x, 600)
                self.assertTrue(torch.equal(vector, scalar))
                expected = torch.stack(
                    [x[row : row + 600].float().sum(0) for row in range(0, 4700, 600)]
                )
                torch.testing.assert_close(vector, expected, rtol=1e-4, atol=1e-3)

    def test_demoted_fourth_axis_packets_match_torch(self) -> None:
        """The demoted block's 8-wide packets add the same elements as
        torch, with a partial last block on the demoted axis: 100 of 128
        elements of 256-byte rows, so the packets stay aligned."""
        x = torch.randn(4, 4, 4, 128, device=DEVICE, dtype=torch.bfloat16)[..., :100]
        y = torch.randn(4, 4, 4, 128, device=DEVICE, dtype=torch.bfloat16)[..., :100]
        code, out = code_and_output(_add_4d, (x, y), **_DEMOTED_FOURTH_AXIS)
        self.assertIn("ir.VectorType.get([8], cutlass.Uint16.mlir_type)", code)
        self.assertTrue(torch.equal(out, x + y))

    def test_partial_tiles_on_both_axes(self) -> None:
        """1000 rows against a 4096-row block and 1000 columns against
        16-column blocks: row and column masks, V=4 and V=8."""
        x = torch.randn(1000, 1000, device=DEVICE, dtype=torch.bfloat16)
        self._check(
            col_reduce_sum_dynamic,
            _col_sum,
            x,
            **_sink_config(
                block_sizes=[4096, 16], num_threads=[128, 4], vec=[1, 4], unroll=8
            ),
        )
        self._check(
            col_reduce_sum_dynamic,
            _col_sum,
            x,
            **_sink_config(
                block_sizes=[4096, 16], num_threads=[256, 2], vec=[1, 8], unroll=4
            ),
        )

    def test_rows_above_columns_partial_tiles(self) -> None:
        x = torch.randn(1000, 56, device=DEVICE, dtype=torch.bfloat16)
        code = self._check(
            col_reduce_sum_dynamic,
            _col_sum,
            x,
            **_sink_config(
                block_sizes=[2048, 16],
                num_threads=[16, 8],
                vec=[1, 2],
                layouts=["blocked", "blocked"],
                unroll=4,
            ),
        )
        self.assertIn("pre=8, group_span=128", code)

    def test_interleaved_fragment_combine_matches_the_knob_off_bits(self) -> None:
        """The fragment combine of eight interleaved column threads over four
        warps adds the threads' fp32 sums in the order of the per-lane reduces
        it replaces."""
        x = torch.randn(1000, 56, device=DEVICE, dtype=torch.float32)
        layout = {
            "block_sizes": [2048, 16],
            "num_threads": [16, 8],
            "vec": [1, 2],
            "layouts": ["blocked", "blocked"],
        }
        code, sunk = code_and_output(
            col_reduce_sum_dynamic, (x,), **_sink_config(**layout, unroll=4)
        )
        self.assertIn("count=2, pre=8, group_span=128", code)
        _, plain = code_and_output(
            col_reduce_sum_dynamic, (x,), **_sink_config(**layout, sink=False)
        )
        self.assertTrue(torch.equal(sunk, plain))

    def test_static_shapes_and_unroll_depths(self) -> None:
        x = torch.randn(2048, 512, device=DEVICE, dtype=torch.bfloat16)
        for unroll in (1, 2, 16):
            self._check(
                col_reduce_sum_static,
                _col_sum,
                x,
                **_sink_config(
                    block_sizes=[2048, 16],
                    num_threads=[128, 2],
                    vec=[1, 8],
                    unroll=unroll,
                ),
            )

    def test_max_reduction(self) -> None:
        x = torch.randn(1000, 1000, device=DEVICE, dtype=torch.bfloat16)
        code = self._check(
            col_reduce_max_dynamic,
            _col_max,
            x,
            **_sink_config(
                block_sizes=[4096, 16], num_threads=[128, 4], vec=[1, 4], unroll=8
            ),
        )
        self.assertIn("'max', cutlass.Float32(float('-inf'))", code)
        # The sunk per-lane combine keeps torch.amax's NaN propagation.
        x[17, 5] = float("nan")
        x[900, 640] = float("nan")
        _, out = code_and_output(
            col_reduce_max_dynamic,
            (x,),
            **_sink_config(
                block_sizes=[4096, 16], num_threads=[128, 4], vec=[1, 4], unroll=8
            ),
        )
        torch.testing.assert_close(out, _col_max(x), equal_nan=True)

    def test_float32_input(self) -> None:
        x = torch.randn(1000, 1000, device=DEVICE, dtype=torch.float32)
        code = self._check(
            col_reduce_sum_dynamic,
            _col_sum,
            x,
            **_sink_config(
                block_sizes=[4096, 8], num_threads=[128, 2], vec=[1, 4], unroll=4
            ),
        )
        self.assertIn("ir.VectorType.get([4], cutlass.Uint32.mlir_type)", code)

    def test_a_guarded_row_store_sinks_bitwise(self) -> None:
        """``test_a_guarded_row_store_lets_the_row_loads_sink``'s ragged row
        tiles: the sunk kernel's output is bitwise the knob-off kernel's."""
        x = torch.randn(500, 384, device=DEVICE, dtype=torch.bfloat16)
        w = torch.randn(384, device=DEVICE, dtype=torch.bfloat16)
        outputs = {}
        for sink in (True, False):
            code, outputs[sink] = code_and_output(
                _scale_columns,
                (x, w),
                block_sizes=[32, 32],
                num_threads=[8, 4],
                loop_orders=[[1, 0]],
                cute_vector_widths=[1, 8],
                cute_lane_layouts=["blocked", "strided"],
                cute_vloop_sink=sink,
            )
            self.assertEqual("_vsink" in code, sink)
        torch.testing.assert_close(outputs[True], outputs[False], atol=0, rtol=0)
        expected = (x.float() * w.float()).to(x.dtype)
        torch.testing.assert_close(outputs[True], expected, atol=0, rtol=0)

    def test_a_packet_list_of_the_inner_axis_matches_eager_under_the_knob(self) -> None:
        """``test_a_packet_list_of_the_inner_axis_keeps_the_vector_loop_unsunk``
        on the GPU: the sunk form stored every lane's values at each lane's
        address (a misaligned-address fault at widths [4, 2]); the knob-off
        code runs instead.  NaN marks a missed store."""
        xt = torch.randn(256, 64, device=DEVICE)
        for config in _TRANSPOSED_COPY_CONFIGS:
            with self.subTest(config=config):
                out = torch.full((64, 256), float("nan"), device=DEVICE)
                code, result = code_and_output(
                    _transposed_copy, (xt, out), **config, cute_vloop_sink=True
                )
                self.assertNotIn("_vsink", code)
                self.assertIn("_cute_store_u32_vec(out.iterator", code)
                torch.testing.assert_close(result, xt.t(), atol=0, rtol=0)

    def test_nonzero_grid_origin_declines_and_stays_correct(self) -> None:
        """``hl.tile(8, n)`` keeps per-element column masks: the pass declines
        (no out-of-bounds vector transaction) and the knob-off code runs."""
        x = torch.randn(1000, 1008, device=DEVICE, dtype=torch.bfloat16)
        code, out = code_and_output(
            col_reduce_sum_from8_dynamic,
            (x,),
            **_sink_config(
                block_sizes=[4096, 16], num_threads=[128, 4], vec=[1, 4], unroll=8
            ),
        )
        expected = torch.zeros_like(out)
        expected[8:] = _col_sum(x[:, 8:])
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
        self.assertNotIn("_vsink", code)
        self.assertNotIn(FRAGMENT_REDUCE, code)

    def test_a_misaligned_input_view_declines_and_stays_correct(self) -> None:
        """A view whose base is four bytes into its allocation cannot take the
        8-byte sunk packet: the pass declines (it shares the tile hoist's base
        proof) and the knob-off code runs instead of faulting on a misaligned
        address."""
        x = torch.randn(4096, 4112, device=DEVICE, dtype=torch.bfloat16)[:, 2:4098]
        self.assertEqual(x.data_ptr() % 8, 4)
        config = _sink_config(
            block_sizes=[4096, 16], num_threads=[128, 4], vec=[1, 4], unroll=8
        )
        code, out = code_and_output(col_reduce_sum_static, (x,), **config)
        code_off, out_off = code_and_output(
            col_reduce_sum_static, (x,), **{**config, "cute_vloop_sink": False}
        )
        torch.testing.assert_close(out, _col_sum(x), atol=2e-2, rtol=2e-2)
        self.assertEqual(code, code_off)
        self.assertTrue(torch.equal(out, out_off))
        self.assertNotIn("_vsink", code)

    def test_row_weighted_mean(self) -> None:
        """A row-only weight load and a row-only sum next to the column sum:
        both become per-lane state; partial tiles on both axes."""
        x = torch.randn(1000, 1000, device=DEVICE, dtype=torch.bfloat16)
        w = torch.rand(1000, device=DEVICE, dtype=torch.bfloat16) + 0.5
        code, out = code_and_output(
            col_weighted_mean_dynamic,
            (x, w),
            **_sink_config(
                block_sizes=[4096, 16], num_threads=[128, 4], vec=[1, 4], unroll=8
            ),
        )
        expected = (x.float() * w.float()[:, None]).sum(0) / w.float().sum()
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
        self.assertIn("_vsink_vec", code)
        self.assertEqual(code.count(FRAGMENT_REDUCE), 2)
        self.assertIn("wsum_frag", code)

    def test_lane_invariant_scalar_redefined_by_an_if(self) -> None:
        """``s = scale[0]`` feeds one store, an ``if flag[0]`` doubles ``s``
        and a second store uses it: with the flag set, every column of both
        outputs must see one ``scale`` (not a value compounded over the V
        lanes), and with it clear the second output equals the first."""
        x = torch.randn(1000, 1000, device=DEVICE, dtype=torch.bfloat16)
        scale = torch.full((1,), 1.5, device=DEVICE, dtype=torch.float32)
        column_sum = x.float().sum(0)
        for flag_value, factor in ((1, 2.0), (0, 1.0)):
            flag = torch.full((1,), flag_value, device=DEVICE, dtype=torch.int32)
            code, (out1, out2) = code_and_output(
                col_reduce_sum_rescaled_dynamic,
                (x, scale, flag),
                **_sink_config(
                    block_sizes=[4096, 16], num_threads=[128, 4], vec=[1, 4], unroll=8
                ),
            )
            torch.testing.assert_close(out1, column_sum * 1.5, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(
                out2, column_sum * (1.5 * factor), atol=2e-2, rtol=2e-2
            )
            self.assertIn("_vsink_vec", code)
            self.assertIn(FRAGMENT_REDUCE, code)

    def test_a_gathered_value_is_read_before_the_atomic(self) -> None:
        """Each lane gathers its own element of ``count`` and then bumps it,
        unguarded (static shapes, one thread along the rows), so one thread
        alone touches that element: the gathered value is the initial 2.0,
        never the 3.0 the atomic leaves behind, with the knob on as with it
        off.  Recomputing the gather after the row loop read 3.0."""
        x = torch.randn(1024, 1024, device=DEVICE, dtype=torch.bfloat16)
        outputs: dict[bool, torch.Tensor] = {}
        for sink in (False, True):
            count = torch.full((1024,), 2.0, device=DEVICE, dtype=torch.float32)
            code, out = code_and_output(
                col_reduce_sum_gather_then_atomic_static,
                (x, count),
                **_sink_config(
                    block_sizes=[1024, 16],
                    num_threads=[1, 4],
                    vec=[1, 4],
                    unroll=8,
                    sink=sink,
                ),
            )
            self.assertEqual("_vsink_vec" in code, sink)
            torch.testing.assert_close(count, torch.full_like(count, 3.0))
            before = out - x.float().sum(0)
            torch.testing.assert_close(
                before, torch.full_like(before, 2.0), atol=5e-2, rtol=0
            )
            outputs[sink] = out
        torch.testing.assert_close(outputs[True], outputs[False])

    def test_sibling_row_loops(self) -> None:
        x = torch.randn(1000, 1024, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(1000, 1024, device=DEVICE, dtype=torch.bfloat16) * 2
        code, out = code_and_output(
            col_reduce_sum_pair_dynamic,
            (x, y),
            **_sink_config(
                block_sizes=[4096, 16], num_threads=[128, 4], vec=[1, 4], unroll=8
            ),
        )
        expected = (x.float().sum(0) + y.float().sum(0)).to(torch.bfloat16)
        torch.testing.assert_close(out, expected, atol=5e-2, rtol=2e-2)
        # Each row loop strength-reduces and vectorizes its own tensor.
        self.assertIn("_vsink_ptr = x.iterator", code)
        self.assertIn("_vsink_ptr_1 = y.iterator", code)
        self.assertEqual(code.count(FRAGMENT_REDUCE), 2)

    def test_a_later_masked_store_of_the_same_elements_lands_last(self) -> None:
        """The even channels the masked store zeroes after the ReLU store
        stay zero: the ReLU store is not flushed after the V-loop."""
        x = torch.randn(4, 784, 120, device=DEVICE, dtype=torch.bfloat16)
        shift = torch.randn(120, device=DEVICE, dtype=torch.float32)
        bound = _relu_then_zero_even_channels.bind((x, shift))
        config = _strided_reduction_config(bound, sink=True)
        bound.set_config(config)
        self.assertIn("_vsink_vec", bound.to_code(config))
        act, pooled = cast("tuple[torch.Tensor, torch.Tensor]", bound(x, shift))
        y = torch.relu(x.float() - shift)
        torch.testing.assert_close(pooled, y.mean(1).to(x.dtype), atol=1e-2, rtol=1e-2)
        y[..., ::2] = 0
        torch.testing.assert_close(act, y.to(x.dtype), atol=0, rtol=0)

    def test_a_strided_reduction_past_the_z_launch_limit_sinks_in_place(
        self,
    ) -> None:
        """Two threads on each grid axis and 128 reduction threads keep the
        default ``(128, 2, 2)`` layout, where the V-loop still sinks."""
        x = torch.randn(8, 784, 120, device=DEVICE, dtype=torch.bfloat16)
        bound = _spatial_mean.bind((x,))
        config = _strided_reduction_config(
            bound,
            sink=True,
            block_sizes=(2, 16),
            grid_threads=(2, 2),
            reduction_threads=128,
            rows=256,
        )
        bound.set_config(config)
        code = bound.to_code(config)
        self.assertIn("_vsink_vec", code)
        self.assertIn("block=(128, 2, 2)", code)
        torch.testing.assert_close(
            bound(x), x.float().mean(1).to(x.dtype), atol=1e-2, rtol=1e-2
        )

    def test_strided_reductions_with_threads_on_both_grid_dims(self) -> None:
        """Threads on both grid dims in both loop orders (the default layout
        with ``tile_n`` first, the tile-first one with ``tile_c`` first),
        then a persistent reduction, against eager."""
        for rows, loop_orders in ((784, None), (784, [[1, 0]]), (64, None)):
            x = torch.randn(8, rows, 120, device=DEVICE, dtype=torch.bfloat16)
            bound = _spatial_mean.bind((x,))
            config = (
                _strided_reduction_config(
                    bound,
                    sink=True,
                    block_sizes=(2, 64),
                    grid_threads=(2, 8),
                    loop_orders=loop_orders,
                )
                if rows == 784
                else _strided_reduction_config(bound, sink=True, rows=None)
            )
            bound.set_config(config)
            torch.testing.assert_close(
                bound(x), x.float().mean(1).to(x.dtype), atol=1e-2, rtol=1e-2
            )

    def test_strided_reductions_with_the_tile_on_thread_x(self) -> None:
        """Partial channel vectors (120 of a 64-wide tile's second block) and
        a partial last row chunk (784 rows in 32-row chunks of 16 threads),
        with the ReLU output stored inside the reduction as packets; then the
        heuristic's first seed and its 64-row seed (16 vector threads, 8
        reduction threads over 128- and 64-row chunks, the row loop unrolled
        8 deep with a packet flush per copy)."""
        x = torch.randn(4, 784, 120, device=DEVICE, dtype=torch.bfloat16)
        shift = torch.randn(120, device=DEVICE, dtype=torch.float32)
        spec = _relu_and_spatial_mean.bind((x, shift)).config_spec
        seeds = [
            spec.normalized_config(helion.Config(**seed.config))
            for seed in spec.compiler_seed_configs
            if seed.config.get("cute_vloop_sink")
        ]
        (rows64,) = [seed for seed in seeds if seed.reduction_loops == [64]]
        for kernel, args, seed in (
            (_spatial_mean, (x,), None),
            (_relu_and_spatial_mean, (x, shift), None),
            (_relu_and_spatial_mean, (x, shift), seeds[0]),
            (_relu_and_spatial_mean, (x, shift), rows64),
        ):
            bound = kernel.bind(args)
            config = (
                _strided_reduction_config(bound, sink=True) if seed is None else seed
            )
            bound.set_config(config)
            self.assertIn("_vsink_vec", bound.to_code(config))
            result = bound(*args)
            if kernel is _spatial_mean:
                expected = x.float().mean(1).to(x.dtype)
                torch.testing.assert_close(result, expected, atol=1e-2, rtol=1e-2)
                continue
            act, pooled = cast("tuple[torch.Tensor, torch.Tensor]", result)
            y = torch.relu(x.float() - shift)
            torch.testing.assert_close(act, y.to(x.dtype), atol=0, rtol=0)
            torch.testing.assert_close(
                pooled, y.mean(1).to(x.dtype), atol=1e-2, rtol=1e-2
            )

    def test_an_empty_batch_runs_the_first_strided_seed(self) -> None:
        """A batch of no images keeps the strided seeds, and the first one
        runs: it launches nothing and returns no rows."""
        x = torch.randn(0, 784, 120, device=DEVICE, dtype=torch.bfloat16)
        bound = _spatial_mean.bind((x,))
        spec = bound.config_spec
        seed = next(
            spec.normalized_config(helion.Config(**seed.config))
            for seed in spec.compiler_seed_configs
            if seed.config.get("cute_vloop_sink")
        )
        bound.set_config(seed)
        self.assertIn("_vsink_vec", bound.to_code(seed))
        self.assertEqual(bound(x).shape, (0, 120))

    def test_a_column_sum_over_4_byte_aligned_rows(self) -> None:
        """The heuristic's first seed for rows of 1026 bf16 elements: 2-element
        packets on 128 vector threads, the last 256-column tile jagged."""
        x = torch.randn(2048, 1026, device=DEVICE, dtype=torch.bfloat16)
        bound = _column_sum.bind((x,))
        spec = bound.config_spec
        seed = next(
            spec.normalized_config(helion.Config(**seed.config))
            for seed in spec.compiler_seed_configs
            if seed.config.get("cute_vloop_sink")
        )
        bound.set_config(seed)
        self.assertIn("_cute_load_v4b_if(", bound.to_code(seed))
        torch.testing.assert_close(bound(x), x.float().sum(0), atol=1e-2, rtol=1e-3)

    def test_a_column_sum_of_integers(self) -> None:
        # Packets of 16 bytes, of two int32 with a last tile and chunk that are not
        # full (into a tensor that the wrapper makes), and of int16.
        for kernel, dtype, rows, columns in (
            (_column_sum_into, torch.int32, 2048, 1024),
            (_column_sum, torch.int32, 300, 4098),
            (_column_sum_into, torch.int16, 1000, 4100),
        ):
            x = torch.randint(-99, 99, (rows, columns), device=DEVICE, dtype=dtype)
            args = (x, torch.empty(columns, device=DEVICE))
            args = args[:1] if kernel is _column_sum else args
            bound = kernel.bind(args)
            spec = bound.config_spec
            seed = next(
                spec.normalized_config(helion.Config(**seed.config))
                for seed in spec.compiler_seed_configs
                if seed.config.get("cute_vloop_sink")
            )
            bound.set_config(seed)
            self.assertIn("_vsink", bound.to_code(seed))
            out = bound(*args)
            out = args[-1] if out is None else out
            torch.testing.assert_close(out, x.float().sum(0), atol=0, rtol=0)

    def test_a_column_sum_of_integers_at_a_call_with_another_tensor(self) -> None:
        # One binding serves both calls. The seeds that sink would store packets of the
        # first call's type, alignment and rows at the second one.
        x = torch.randint(-99, 99, (2048, 768), device=DEVICE, dtype=torch.int32)
        out = torch.empty(768, device=DEVICE)
        pair = (out, torch.empty(769, device=DEVICE)[1:])
        first = {"dtype": torch.int32, "which": 0}
        for kernel, calls in (
            (_column_sum_in_a_type, (((x,), {}), ((x,), {"dtype": torch.float32}))),
            (_column_sum_into_one_of, (((x, pair), {}), ((x, pair), {"which": 1}))),
            (_column_sum_and_wide_rows, (((x, out, 2), {}), ((x, out, 769), {}))),
        ):
            with patch.multiple(_limits, **first):
                bound = kernel.bind(calls[0][0])
            seeds = bound.config_spec.compiler_seed_configs
            sunk = [seed for seed in seeds if seed.config.get("cute_vloop_sink")]
            bound.set_config(sunk[0] if sunk else seeds[0])
            for args, changed in calls:
                with (
                    self.subTest(kernel=kernel.name),
                    patch.multiple(_limits, **{**first, **changed}),
                ):
                    self.assertIs(kernel.bind(args), bound)
                    for output in pair:
                        output.zero_()
                    result = bound(*args)
                    dtype = torch.float32
                    if kernel is _column_sum_in_a_type:
                        dtype = _limits.dtype
                    elif kernel is _column_sum_into_one_of:
                        self.assertIs(result, pair[_limits.which])
                    else:
                        self.assertEqual(result.shape, (2048, max(args[-1], 768)))
                        rows = result[:, :768]
                        torch.testing.assert_close(rows, x, rtol=0, atol=0)
                        result = out
                    self.assertIs(result.dtype, dtype)
                    self.assertTrue(torch.equal(result, x.sum(0).to(dtype)))

    def test_a_column_sum_of_a_view_from_an_odd_column_gets_no_packet_seeds(
        self,
    ) -> None:
        """The heuristic reads the base pointer on the device: of two
        views of one fp32 tensor with 772-column rows, the one from the
        first column on gets its seeds and the one from the second, which
        starts 4 bytes into a packet, gets none."""
        backing = torch.randn(2048, 772, device=DEVICE)
        aligned = _column_sum.bind((backing[:, :768],))
        self.assertIn(
            "cute_strided_reduction", aligned.config_spec.autotuner_heuristics
        )
        odd = _column_sum.bind((backing[:, 1:769],))
        self.assertNotIn("cute_strided_reduction", odd.config_spec.autotuner_heuristics)

    def _check_hoist(
        self,
        kernel: helion.Kernel,
        args: tuple[torch.Tensor, ...],
        config: dict[str, Any],
        expected: torch.Tensor,
    ) -> None:
        """``config`` matches ``expected``, and its output with the operands
        hoisted out of the row loop (``cute_vloop_sink``) is bitwise the
        knob-off kernel's."""
        outputs = []
        for sink in (True, False):
            code, out = code_and_output(
                kernel, args, **(config | {"cute_vloop_sink": sink})
            )
            self.assertEqual("_vsink_vec" in code, sink)
            outputs.append(out)
        sunk, unsunk = outputs
        torch.testing.assert_close(sunk, unsunk, atol=0, rtol=0)
        torch.testing.assert_close(
            sunk, expected.to(torch.bfloat16), atol=1e-2, rtol=1e-2
        )

    def test_sunk_bool_packets_match_the_scalar_loads(self) -> None:
        # The byte packets of a bool mask select the same elements as its
        # per-lane loads: y bitwise, the sums within their rounding.
        for vec in (8, 4):
            args = _masked_column_sum_args(DEVICE)
            mask, x, y, out = args
            outputs = []
            for sink in (True, False):
                code, _ = code_and_output(
                    _masked_column_sum,
                    args,
                    **(_masked_sum_seed(vec) | {"cute_vloop_sink": sink}),
                )
                packed = re.search(
                    r"cute\.arch\.load\([^\n]*cutlass\.Uint(64|32)\)", code
                )
                self.assertEqual(packed is not None, sink)
                outputs.append((y.clone(), out.clone()))
            (y_sunk, out_sunk), (y_scalar, out_scalar) = outputs
            expected = torch.where(mask, 0.0, x.float())
            torch.testing.assert_close(y_sunk, y_scalar, atol=0, rtol=0)
            torch.testing.assert_close(
                y_sunk, expected.to(torch.bfloat16), atol=0, rtol=0
            )
            torch.testing.assert_close(out_sunk, expected.sum(1), atol=1e-3, rtol=1e-4)
            torch.testing.assert_close(out_sunk, out_scalar, atol=1e-4, rtol=1e-5)

    def test_guarded_bool_lanes_beside_sunk_packets_match_the_scalar_loads(
        self,
    ) -> None:
        # An rdim of 100 that the 128-row tile does not fill: the bf16 input
        # sinks as predicated packets while the guarded bool keeps its
        # per-lane loads.  y bitwise and the sums as the unsunk kernel's.
        args = _masked_column_sum_args(DEVICE, rows=100)
        mask, x, y, out = args
        outputs = []
        for sink in (True, False):
            code, _ = code_and_output(
                _masked_column_sum,
                args,
                **(_masked_sum_seed(8) | {"cute_vloop_sink": sink}),
            )
            predicated = re.search(r"_vsink_vec\w* = _cute_load_v\w*_if\(", code)
            self.assertEqual(predicated is not None, sink)
            outputs.append((y.clone(), out.clone()))
        (y_sunk, out_sunk), (y_scalar, out_scalar) = outputs
        expected = torch.where(mask, 0.0, x.float())
        torch.testing.assert_close(y_sunk, y_scalar, atol=0, rtol=0)
        torch.testing.assert_close(y_sunk, expected.to(torch.bfloat16), atol=0, rtol=0)
        torch.testing.assert_close(out_sunk, expected.sum(1), atol=1e-3, rtol=1e-4)
        torch.testing.assert_close(out_sunk, out_scalar, atol=1e-4, rtol=1e-5)

    def _check_channel_affine(self, rows: int, config: dict[str, Any]) -> None:
        args = _channel_affine_args(DEVICE, rows=rows)
        x, mean, var, weight, bias = (t.float() for t in args)
        expected = torch.relu((x - mean) * torch.rsqrt(var + 1e-05) * weight + bias)
        self._check_hoist(_channel_affine_relu, args, config, expected)

    def test_channel_affine_with_parameters_hoisted_out_of_the_row_loop(self) -> None:
        self._check_channel_affine(512, dict(_channel_affine_config(sink=True).config))

    def test_channel_affine_hoist_seed(self) -> None:
        """The first broadcast-hoist seed (64x128 tiles, eight unrolled rows
        per thread, three CTAs per SM), on whole and on ragged row tiles."""
        for rows in (4096, 500):
            bound = _channel_affine_relu.bind(_channel_affine_args(DEVICE, rows=rows))
            self._check_channel_affine(rows, _hoist_seeds(bound)[0])

    def test_grn_apply_hoist_seed(self) -> None:
        """The three-axis seeds match eager, and their output is bitwise the
        knob-off kernel's: on ragged spatial rows, with four images on
        threads beside them (128 images), with the rows moved to the
        images (512 images of 64 rows), and with the ``min_size`` fallback
        putting one image per CTA (512 images of 196 rows)."""
        for images, rows, channels in (
            (8, 196, 256),
            (128, 196, 256),
            (512, 64, 512),
            (512, 196, 256),
        ):
            args = _grn_args(DEVICE, images=images, rows=rows, channels=channels)
            seed = _hoist_seeds(_grn_apply.bind(args))[0]
            x, beta, gamma, gx, denom = (t.float() for t in args)
            nx = (gx / denom[:, None])[:, None, :]
            expected = x + torch.addcmul(beta, gamma, x * nx)
            self._check_hoist(_grn_apply, args, seed, expected)

    def test_operator_comparison_fragment_sink_gpu_numerics(self) -> None:
        """GPU numerics for ``operator.*`` boolean fragment sinking across a
        column reduction."""
        x = torch.randn(16, 64, 72, dtype=torch.bfloat16, device=DEVICE)
        g = torch.randn_like(x)
        gate = torch.randn(16, 72, dtype=torch.bfloat16, device=DEVICE) * 4.0
        bound = _gated_col_sum_kernel.bind((x, g, gate))
        cfg = helion.Config.from_dict(_GATED_COL_SUM_CONFIG)
        code = bound.to_code(bound.config_spec.normalized_config(cfg))
        assert "cute.make_rmem_tensor(8, cutlass.Boolean)" in code
        assert "_cute_load_v16b_if(" in code
        out = bound.compile_config(cfg)(x, g, gate)
        s_ref = (x.float() * g.float()).sum(dim=1)
        gv = gate.float()
        ref = torch.where((gv > -3.0) & (gv < 3.0), s_ref, 0.0).to(x.dtype)
        torch.testing.assert_close(out, ref, atol=2e-1, rtol=2e-2)
