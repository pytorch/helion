"""The axis plan and the generated code of the register layout, without a GPU."""

from __future__ import annotations

import ast
import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute import computed_fragment
from helion._compiler.cute import target_facts
from helion._compiler.cute.fragment_registers import place_barriers
from helion._compiler.cute.register_layout import ANYWHERE
from helion._compiler.cute.register_layout import AxisReduction
from helion._compiler.cute.register_layout import AxisTrace
from helion._compiler.cute.register_layout import HeldRead
from helion._compiler.cute.register_layout import HeldValue
from helion._compiler.cute.register_layout import Spread
from helion._compiler.cute.register_layout import plan_axes
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import stage_sources
from helion._testing.cute_register_kernels import LANES
from helion._testing.cute_register_kernels import SUMS
from helion._testing.cute_register_kernels import THREADS
from helion._testing.cute_register_kernels import balanced_rows
from helion._testing.cute_register_kernels import delta_rule
from helion._testing.cute_register_kernels import delta_rule_inputs
from helion._testing.cute_register_kernels import shrinking_sweeps
from helion._testing.cute_register_kernels import sliding_sums
from helion._testing.cute_register_kernels import slot_memory
from helion._testing.cute_register_kernels import slot_memory_inputs
from helion._testing.cute_register_kernels import solver
from helion._testing.cute_register_kernels import solver_inputs
from helion._testing.cute_register_kernels import stacked_sums
from helion._testing.cute_register_kernels import sweeps_by_stage
from helion._testing.cute_register_kernels import whole_sweeps
from helion.autotuner.compiler_coverage import append_compiler_coverage
import helion.language as hl

if TYPE_CHECKING:
    from helion._compiler.generate_ast import GenerateAST

pytestmark = pytest.mark.cpu_only

SYNC = "cute.arch.sync_threads()"


def _held(trace: AxisTrace, *shape: int, weight: int = 1) -> tuple[int, tuple]:
    variables = trace.variables(shape)
    trace.walk(variables)
    trace.values.append(HeldValue(variables, weight))
    return len(trace.values) - 1, variables


def _solver_trace() -> AxisTrace:
    """``y = (m * p[:, None]).sum(0)`` and ``(p * y).sum()``, thirty times each,
    with ``p`` updated from ``y``."""
    trace = AxisTrace()
    matrix, _ = _held(trace, 64, 64)
    product, (column,) = _held(trace, 64, weight=30)
    (row,) = trace.variables([64])
    trace.walk((row, column))
    trace.reductions.append(AxisReduction(row, (column,), 30))
    vector, (own,) = _held(trace, 64, weight=30)
    (element,) = trace.variables([64])
    trace.reductions.append(AxisReduction(element, (), 30))
    trace.reads += [
        HeldRead(matrix, (row, column), 30),
        HeldRead(vector, (row,), 30),
        HeldRead(product, (own,), 30),
        HeldRead(product, (element,), 30),
        HeldRead(vector, (element,), 30),
    ]
    return trace


def test_a_vector_stays_where_its_sums_cross_no_warp() -> None:
    plan = plan_axes(_solver_trace(), 16, 8)
    # Matrix rows are summed: 16 lanes.  Columns take the rest and the warps.
    rows, columns = plan.axis[:2]
    assert plan.spreads[rows] == Spread(64, 16, 1, 1, 8)
    assert plan.spreads[columns] == Spread(64, 2, 16, 8, 1)
    # The vector stays with the rows that read it: only the product crosses.
    assert plan.axis[4] == rows
    assert plan.published == {1}


def test_the_warps_can_take_the_summed_axis() -> None:
    plan = plan_axes(_solver_trace(), 1, 8, reduce_over_warps=True)
    rows, columns = plan.axis[:2]
    assert plan.spreads[rows] == Spread(64, 1, 1, 8, 1)
    assert plan.spreads[columns] == Spread(64, 32, 1, 1, 8)


@pytest.mark.parametrize(
    ("lanes", "warps", "sums", "reason"),
    [
        # 4 warps fit beside 16 lanes on the rows, 32 beside 2 on the columns.
        (16, 256, False, "do not divide 256 warps"),
        (16, 1, True, "only one axis can take the warps"),
    ],
)
def test_a_layout_without_work_for_every_lane_is_refused(
    lanes: int, warps: int, sums: bool, reason: str
) -> None:
    with pytest.raises(exc.InvalidConfig, match=reason):
        plan_axes(_solver_trace(), lanes, warps, reduce_over_warps=sums)


def test_a_lone_axis_takes_every_lane() -> None:
    trace = AxisTrace()
    (row,) = trace.variables([64])
    trace.reductions.append(AxisReduction(row, (), 1))
    assert plan_axes(trace, 32, 2).spreads == (Spread(64, 32, 1, 2, 1),)
    with pytest.raises(exc.InvalidConfig, match="single axis"):
        plan_axes(trace, 16, 1)


def test_a_flattened_coordinate_publishes_its_value() -> None:
    trace = _solver_trace()
    trace.reads.append(HeldRead(0, (ANYWHERE, ANYWHERE), 1))
    assert plan_axes(trace, 16, 8).published == {0, 1}


def test_axes_that_never_meet_share_their_lanes() -> None:
    """Two loops tile different axes against the same slots."""
    trace = AxisTrace()
    first, slots = trace.variables([8, 64])
    trace.walk((first, slots))
    trace.reductions.append(AxisReduction(first, (slots,), 4))
    total, (own,) = _held(trace, 64)
    again, second = trace.variables([64, 16])
    trace.walk((again, second))
    trace.reductions.append(AxisReduction(again, (second,), 1))
    trace.reads += [HeldRead(total, (slots,), 4), HeldRead(total, (again,), 1)]
    plan = plan_axes(trace, 2, 4)
    assert plan.published == frozenset()
    assert plan.axis[slots] == plan.axis[again] == plan.axis[own]
    assert plan.spreads[plan.axis[first]] == Spread(8, 2, 1, 1, 4)
    assert plan.spreads[plan.axis[second]] == Spread(16, 2, 1, 1, 4)


def test_readers_of_a_shared_matrix_agree_on_its_axes() -> None:
    trace = AxisTrace()
    row, column = trace.variables([64, 32])
    trace.walk((row, column))
    trace.reductions.append(AxisReduction(row, (column,), 1))
    other = trace.variables([64, 32])
    trace.walk(other)
    trace.copies.append({(row, column): 1, other: 1})
    plan = plan_axes(trace, 8, 1)
    assert plan.axes(other) == plan.axes((row, column))


def _placed(source: str) -> str:
    module = ast.parse(source)
    place_barriers(module.body, {"a", "b"})
    return ast.unparse(module).replace(SYNC, "SYNC").replace("    ", " ")


def test_one_barrier_serves_every_pending_write() -> None:
    source = "a[0] = x\nb[0] = x\ny = a[1] + b[1]\nz = a[2]"
    # The root may run again in the block: its first write waits as well.
    assert _placed(source) == (
        "SYNC\na[0] = x\nb[0] = x\nSYNC\ny = a[1] + b[1]\nz = a[2]"
    )


@pytest.mark.parametrize("trips", ["3", "range_constexpr_trips"])
def test_a_step_waits_for_the_readers_of_the_last_one(trips: str) -> None:
    source = f"for t in range({trips}):\n    a[0] = x\n    x = a[1]"
    assert _placed(source) == (
        f"for t in range({trips}):\n SYNC\n a[0] = x\n SYNC\n x = a[1]"
    )


def test_another_buffers_barrier_already_separates_the_steps() -> None:
    source = (
        "for t in range(3):\n"
        "    a[0] = x\n    x = a[1]\n    if t & 1 == 0:\n        b[0] = x\n    y = b[1]"
    )
    assert _placed(source).count("SYNC") == 2


def test_an_unrolled_walk_is_one_access() -> None:
    source = (
        "for s in cutlass.range_constexpr(4):\n    a[s] = x\n"
        "for s in cutlass.range_constexpr(4):\n    y = a[s]"
    )
    assert _placed(source).splitlines().count("SYNC") == 2


def test_no_shared_value_needs_no_barrier() -> None:
    assert _placed("c[0] = x\ny = c[1]") == "c[0] = x\ny = c[1]"


def _render(bound: helion.runtime.kernel.BoundKernel, **fields: object) -> str:
    config = dict(bound.config_spec.default_config().config) | fields
    return bound.to_triton_code(helion.Config.from_dict(config))


def test_a_recurrence_keeps_its_matrix_out_of_shared_memory() -> None:
    bound = cpu_bind(delta_rule, delta_rule_inputs())
    assert bound.config_spec.cute_fragment_register_lanes_root_ids
    code = _render(bound, block_sizes=[8], **{LANES: 16, THREADS: 32})
    assert SYNC not in code and "SmemAllocator" not in code
    # Two sums over 16 lanes: four distances each, for the four columns a lane holds.
    offsets = re.findall(r"shuffle_sync_bfly\(.*?offset=(\d+)", code)
    assert offsets == ["8", "4", "2", "1"] * 2
    # The step's loads come before its first shuffle.
    step = code[code.index("for fragment_tile") :]
    assert step.rindex("cute.copy(") > step.index("shuffle_sync_bfly")  # the store
    loads = [step.index(f"{name}.iterator") for name in ("q", "k", "v")]
    assert max(loads) < step.index("shuffle_sync_bfly")
    staged = _render(bound, block_sizes=[8])
    assert SYNC in staged


def test_a_solver_step_waits_twice() -> None:
    a, b = solver_inputs()
    bound = cpu_bind(solver, (a, b, 4))
    code = _render(bound, **{LANES: 16, THREADS: 64})
    step = code[code.index("for fragment_tile") :]
    # The matrix-vector product is published and read; nothing else is.
    assert step.count(SYNC) == 2
    warps = _render(bound, **{LANES: 1, THREADS: 64, SUMS: True})
    assert re.findall(r"offset=(\d+)", warps)[:5] == ["16", "8", "4", "2", "1"]


def test_two_loops_over_the_same_slots_exchange_only_their_sums() -> None:
    bound = cpu_bind(slot_memory, slot_memory_inputs())
    code = _render(bound, block_sizes=[8, 8], **{LANES: 32, THREADS: 32})
    assert SYNC not in code
    # Two warps share the slots: the softmax's maximum and sum and the output's
    # sum cross them, and the scores and weights never leave their lanes.
    code = _render(bound, block_sizes=[8, 8], **{LANES: 16, THREADS: 64, SUMS: True})
    assert len(re.findall(r"register_shared\w* = .*allocate_tensor", code)) == 3


@pytest.mark.parametrize("fields", [{LANES: 3}, {SUMS: True}])
def test_values_outside_the_domain_are_refused(fields: dict[str, object]) -> None:
    bound = cpu_bind(delta_rule, delta_rule_inputs())
    with pytest.raises(exc.InvalidConfig):
        _render(bound, **fields)


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        (None, None, "a planned root cannot share"),
        (
            "cute_reduction_schedule",
            "resident",
            "resident reduction schedules cannot share",
        ),
        (
            "cute_affine_scan_schedule",
            "direct_m16n8_v1",
            "direct affine schedules cannot share",
        ),
    ],
)
def test_another_owner_of_the_root_refuses_registers(
    field: str | None,
    value: str | None,
    reason: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    emit = computed_fragment.codegen_computed_fragment_root

    def claimed(cg: GenerateAST) -> bool:
        df = cg.device_function
        if field is None:
            monkeypatch.setattr(df.cute_state.root_plans, "topk_plan", object())
        else:
            # The normalization of a config admits no kernel with both.
            fields = dict(df.config.config) | {field: value}
            monkeypatch.setattr(df, "config", helion.Config.from_dict(fields))
        return emit(cg)

    monkeypatch.setattr(computed_fragment, "codegen_computed_fragment_root", claimed)
    bound = cpu_bind(delta_rule, delta_rule_inputs())
    with pytest.raises(exc.InvalidConfig, match=reason):
        _render(bound, block_sizes=[8], **{LANES: 16, THREADS: 32})


def test_registers_replace_the_modes_of_the_staged_phases() -> None:
    bound = cpu_bind(delta_rule, delta_rule_inputs())
    with pytest.raises(exc.InvalidConfig, match="replaces the phases"):
        _render(bound, **{LANES: 16, "cute_fragment_reduction": "warp"})


def _measured(bound: helion.runtime.kernel.BoundKernel) -> list[tuple[object, object]]:
    """The lanes and the warp sums of the configs that a search starts with."""
    generation = bound.config_spec.create_config_generation()
    _, outcomes = append_compiler_coverage(
        [], generation, cached_configs=list, pin=lambda _: None
    )
    return [
        (config[LANES], config.get(SUMS, False))
        for outcome in outcomes
        if outcome.outcome == "added"
        and outcome.effective is not None
        and LANES in (config := outcome.effective.config)
    ]


def test_the_search_offers_a_block_that_holds_the_matrix() -> None:
    a, b = solver_inputs(128)
    bound = cpu_bind(solver, (a, b, 4))
    assert sorted(_measured(bound)) == [(1, True), (4, False), (16, False), (32, False)]
    groups = {g.key: g for g in bound.config_spec.compiler_coverage_groups}
    witnesses = groups[LANES].witnesses
    # 128 x 128 fp32 elements at 64 registers a lane.
    assert {w.carrier.config[THREADS] for w in witnesses} == {256}
    # They follow every other group, in the order of their registration.
    assert list(groups)[-2:] == [LANES, SUMS]


def test_a_root_past_the_shared_memory_offers_both_tiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capacity = 232448
    monkeypatch.setattr(target_facts, "per_cta_smem_capacity_bytes", lambda _: capacity)
    bound = cpu_bind(balanced_rows, (torch.zeros(64, 32, 32),))
    groups = {g.key: g for g in bound.config_spec.compiler_coverage_groups}
    lanes = groups[LANES]
    (resident,) = lanes.supplemental_witnesses
    # The staged phases need a smaller tile.  Both run on the same block.
    (staged,) = resident.carrier.config["block_sizes"]
    (tile,) = lanes.witnesses[0].carrier.config["block_sizes"]
    assert staged < tile
    threads = {w.carrier.config[THREADS] for w in (*lanes.witnesses, resident)}
    assert len(threads) == 1
    # Four lanes, 16 on both tiles, 32, and the sums over warps.
    assert len(_measured(bound)) == 5


def test_a_rolled_reduction_is_held_whole() -> None:
    bound = cpu_bind(whole_sweeps, (torch.zeros(3, 32, 64), torch.zeros(5, 32)))
    assert bound.config_spec.default_config().config["reduction_loops"] == [32]
    assert len(_measured(bound)) == 4
    fields: dict[str, object] = {"block_sizes": [16], LANES: 16, THREADS: 64}
    whole = _render(bound, reduction_loops=[None], **fields)
    assert whole == _render(bound, reduction_loops=[8], **fields)


def test_a_rolled_reduction_of_a_stage_is_held_whole() -> None:
    bound = cpu_bind(sweeps_by_stage, (torch.zeros(3, 32, 64), torch.zeros(5, 32)))
    fields = {"block_sizes": [16, 4], "pid_type": "flat", LANES: 16, THREADS: 64}
    whole, chunks = (
        stage_sources(_render(bound, reduction_loops=[loop], **fields))[0]
        for loop in (None, 8)
    )
    assert "register_tile" in whole and whole == chunks


@helion.kernel(static_shapes=True)
def _in_place(state: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    for value in hl.tile(state.size(1)):
        tile = state[:, value]
        state[:, value] = tile - k[:, None] * (tile * k[:, None]).sum(0)[None, :]
    return state


@helion.kernel(static_shapes=True)
def _two_stores(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), x.size(1)], dtype=x.dtype, device=x.device)
    for i in hl.grid(x.size(0)):
        tile = x[i, :, :]
        out[i, :] = tile.sum(1)
        out[i, :] = tile.sum(0)
    return out


@pytest.mark.parametrize(
    ("kernel", "shapes"),
    [
        # A lane would load what another lane already wrote.
        (_in_place, [(32, 32), (32,)]),
        # Two lanes would store one element without an order: in one step, or
        # in two steps of a loop that moves the stored window.
        (_two_stores, [(2, 32, 32)]),
        (sliding_sums, [(2, 32, 32), (3, 32)]),
        (shrinking_sweeps, [(2, 32, 64), (3, 32)]),
    ],
)
def test_overlapping_memory_keeps_the_staged_phases(
    kernel: helion.Kernel, shapes: list[tuple[int, ...]]
) -> None:
    bound = cpu_bind(kernel, tuple(torch.zeros(shape) for shape in shapes))
    assert not bound.config_spec.cute_fragment_register_lanes_root_ids


def test_rows_that_share_addresses_keep_the_staged_phases() -> None:
    x, w, rows = torch.zeros(2, 32, 64), torch.zeros(3, 32), torch.zeros(2, 3, 64)
    assert cpu_bind(
        stacked_sums, (x, w, rows)
    ).config_spec.cute_fragment_register_lanes_root_ids
    # Column 1 of one step is column 0 of the next.
    shared = torch.zeros(132).as_strided((2, 3, 64), (66, 1, 1))
    assert not cpu_bind(
        stacked_sums, (x, w, shared)
    ).config_spec.cute_fragment_register_lanes_root_ids
