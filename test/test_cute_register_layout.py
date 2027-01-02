"""The axis plan and the generated code of the register layout, without a GPU."""

from __future__ import annotations

import ast
import contextlib
import itertools
import math
import re
from typing import TYPE_CHECKING
from typing import cast

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute import computed_fragment
from helion._compiler.cute import target_facts
from helion._compiler.cute.fragment_registers import RegisterFragmentCompiler
from helion._compiler.cute.fragment_registers import place_barriers
from helion._compiler.cute.register_layout import ANYWHERE
from helion._compiler.cute.register_layout import AxisReduction
from helion._compiler.cute.register_layout import AxisTrace
from helion._compiler.cute.register_layout import HeldRead
from helion._compiler.cute.register_layout import HeldValue
from helion._compiler.cute.register_layout import Spread
from helion._compiler.cute.register_layout import choose_axes
from helion._compiler.cute.register_layout import plan_axes
from helion._compiler.cute.register_layout import plan_cost
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import stage_sources
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_register_kernels import LANES
from helion._testing.cute_register_kernels import SUMS
from helion._testing.cute_register_kernels import THREADS
from helion._testing.cute_register_kernels import balanced_rows
from helion._testing.cute_register_kernels import best_experts
from helion._testing.cute_register_kernels import best_experts_inputs
from helion._testing.cute_register_kernels import best_paths
from helion._testing.cute_register_kernels import best_paths_inputs
from helion._testing.cute_register_kernels import delta_rule
from helion._testing.cute_register_kernels import delta_rule_inputs
from helion._testing.cute_register_kernels import draft_attention
from helion._testing.cute_register_kernels import draft_attention_inputs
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


def test_the_compiler_takes_the_plan_that_costs_the_least() -> None:
    trace = _solver_trace()
    costs = {}
    for sums in (False, True):
        for lanes in (1, 2, 4, 8, 16, 32):
            plan = plan_axes(trace, lanes, 4, reduce_over_warps=sums)
            costs[lanes, sums] = plan_cost(trace, plan, 4)
    chosen = choose_axes(trace, 4)
    assert plan_cost(trace, chosen, 4) == min(costs.values()) == costs[1, False]
    # Sixteen lanes of a row shuffle the sums of all its columns four times.
    assert costs[16, False] > 1.5 * costs[1, False]
    assert costs[16, True] > 5 * costs[1, True]


def test_the_cheapest_plan_may_give_the_warps_an_uneven_axis() -> None:
    """No number of lanes divides an axis of 65 or of 17: every plan leaves slots empty,
    and those that sum over the warps are compared with the others."""
    trace = AxisTrace()
    held, (row, column) = _held(trace, 65, 17)
    trace.reductions.append(AxisReduction(row, (column,), 1))
    trace.reads.append(HeldRead(held, (row, column), 1))
    costs = {}
    for sums, lanes in itertools.product((False, True), (1, 2, 4, 8, 16, 32)):
        with contextlib.suppress(exc.InvalidConfig):
            plan = plan_axes(trace, lanes, 4, reduce_over_warps=sums, uneven=True)
            costs[lanes, sums] = plan_cost(trace, plan, 4)
    assert min(costs, key=costs.__getitem__) == (1, True)
    assert plan_cost(trace, choose_axes(trace, 4), 4) == costs[1, True]


def test_a_plan_counts_the_bytes_of_the_copies() -> None:
    """A copy of a computed 64 x 128 matrix of fp64 is 512 registers of each lane."""
    trace = AxisTrace()
    row, column = trace.variables([64, 128])
    trace.walk((row, column))
    trace.reductions.append(AxisReduction(row, (column,), 1))
    trace.copies.append({(row, column): 1})
    plan = plan_axes(trace, 8, 1)
    fits = []
    for itemsize in (1, 8):
        trace.copy_bytes[:] = [itemsize]
        fits.append(plan_cost(trace, plan, 1) < math.inf)
    assert fits == [True, False]


def test_a_plan_holds_no_more_than_the_registers_of_a_lane() -> None:
    trace = AxisTrace()
    held, (row, column) = _held(trace, 256, 128)
    trace.reductions.append(AxisReduction(row, (column,), 1))
    trace.reads.append(HeldRead(held, (row, column), 1))
    # 256 elements for each of 128 threads, then 128.
    assert plan_cost(trace, plan_axes(trace, 8, 4), 4) == math.inf
    with pytest.raises(exc.InvalidConfig, match="spreads the root over 4 warps"):
        choose_axes(trace, 4)
    assert plan_cost(trace, choose_axes(trace, 8), 8) < math.inf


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
    # Two sums over 16 lanes in each step: four distances each, for the four columns that
    # a lane holds.
    trips = code.count("register_trip + ") // 2
    assert trips == 3
    offsets = re.findall(r"shuffle_sync_bfly\(.*?offset=(\d+)", code)
    assert offsets == ["8", "4", "2", "1"] * 2 * trips
    # The loads of all three come before the shuffles of the first, and the stores later.
    steps = code[code.index("register_trip") :]
    first = steps.index("shuffle_sync_bfly")
    for name in ("q", "k", "v"):
        assert steps.rindex(f"({name}.iterator + ") < first
    assert steps.index("out.iterator") > first
    staged = _render(bound, block_sizes=[8])
    assert SYNC in staged


@pytest.mark.parametrize(
    ("size", "width", "ahead"),
    # (The lanes do not divide the axes of the second one: more elements for each.)
    [(288, 64, 8), (100, 60, 4)],
)
def test_an_untuned_draft_attention_is_held_in_registers(
    size: int, width: int, ahead: int
) -> None:
    """Its products have at most four rows, and the loads of several splits start before
    the first of them is merged."""
    with gb300_target():
        bound = draft_attention._bind_isolated(draft_attention_inputs(size, width))
        code = bound.to_code(bound.config_spec.default_config())
    assert "register_tile" in code and "mma_sync" not in code
    merging = code[code.index("register_trip") :]
    first = merging.index("cute.math.exp(")
    for name in ("parts", "weights"):
        assert merging.rindex(f"({name}.iterator + ") < first
    assert merging.count("register_trip + ") == 2 * ahead


@pytest.mark.parametrize(("rows", "held"), [(16, True), (17, False)])
def test_a_wide_product_is_left_to_other_lowerings(rows: int, held: bool) -> None:
    x, y = torch.randn(4, rows, 64), torch.randn(4, 32, 64)
    spec = cpu_bind(_scored, (x, y)).config_spec
    assert bool(spec.cute_fragment_register_lanes_root_ids) == held
    # A config can give the tiles of these 16 rows 32, half of them behind the last one.
    spec = cpu_bind(_scored_by_tiles, (x, y)).config_spec
    assert not spec.cute_fragment_register_lanes_root_ids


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


def test_an_automatic_layout_leaves_a_root_to_its_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The kernel is generated again without the option and in the block of that form, which
    a plan can have: its root shares no other schedule with a fragment."""
    emit = computed_fragment.codegen_computed_fragment_root
    configs = []

    def claimed(cg: GenerateAST) -> bool:
        df = cg.device_function
        monkeypatch.setattr(df.cute_state.root_plans, "topk_plan", object())
        configs.append([df.config.config.get(key) for key in (LANES, THREADS)])
        if not emit(cg):
            raise exc.InvalidConfig("where the plan takes the root")
        return True

    monkeypatch.setattr(computed_fragment, "codegen_computed_fragment_root", claimed)
    bound = cpu_bind(delta_rule, delta_rule_inputs())
    with pytest.raises(exc.InvalidConfig, match="where the plan takes the root"):
        _render(bound, block_sizes=[8], **{LANES: -1, THREADS: 32})
    assert configs == [[-1, 32], [0, 128]]


def test_an_automatic_layout_stages_what_no_layout_holds() -> None:
    """Eight states leave most of 128 threads without one."""
    bound = cpu_bind(best_paths, best_paths_inputs(states=8))
    automatic, staged = (_render(bound, **{LANES: lanes}) for lanes in (-1, 0))
    assert "register_tile" not in automatic
    assert automatic == staged
    with pytest.raises(exc.InvalidConfig, match="do not divide"):
        _render(bound, **{LANES: 32})


def test_an_axis_that_ends_inside_a_lane_leaves_slots_empty() -> None:
    """A lane tests only for the addresses that such a slot would take out of bounds: of
    the loads and the stores, and not of the sums over the other axis."""
    for states, tested in ((100, True), (64, False)):
        bound = cpu_bind(best_paths, best_paths_inputs(states=states))
        code = _render(bound, **{LANES: -1})
        assert "register_tile" in code
        assert bool(re.search(rf"if register_at\w* < {states}:", code)) == tested
    for states in (100, 64):
        code = _render(
            cpu_bind(best_paths, best_paths_inputs(states=states)), **{LANES: 4}
        )
        step = code[code.index("register_take") : code.index("shuffle_sync_bfly")]
        assert f"< {states}" not in step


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
def _scored(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Rows of x [batch, rows, k] averaged by their scores against y [batch, 32, k],
    which its own rows weigh twice."""
    out = x.new_empty(x.size(0), y.size(1), x.size(2))
    for b in hl.grid(x.size(0)):
        keys = x[b, :, :]
        score = torch.softmax(hl.dot(y[b, :, :], keys.T), -1)
        score = score / (1e-3 + score.sum(0))[None, :]
        out[b, :, :] = hl.dot(score, keys)
    return out


@helion.kernel(static_shapes=True)
def _scored_by_tiles(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    half = hl.register_block_size(1, 16)
    out = x.new_empty(x.size(0), y.size(1))
    for b in hl.grid(x.size(0)):
        total = y[b, :, 0]
        for part in hl.tile(x.size(1), block_size=2 * half):
            score = hl.dot(y[b, :, :], x[b, part, :].T)
            total = total + score.sum(-1) * total.sum()
        out[b, :] = total
    return out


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


@helion.kernel(static_shapes=True)
def _halves(x: torch.Tensor, second: hl.constexpr, pure: hl.constexpr) -> torch.Tensor:
    out = torch.empty([x.size(0), x.size(1), 2], dtype=x.dtype, device=x.device)
    for i in hl.grid(x.size(0)):
        tile = hl.inline_asm_elementwise(
            "add.f32 $0, $1, $1;",
            "=f,f",
            [x[i, :, :]],
            dtype=torch.float32,
            is_pure=pure,
            pack=1,
        )
        for _ in range(3):
            tile = tile - tile.sum(1)[:, None]
        out[i, :, 0] = tile.sum(1)
        out[i, :, second] = tile.amax(1)
    return out


@pytest.mark.parametrize(
    ("second", "pure", "held"),
    [
        (1, True, True),
        # The same elements, or maybe the same ones.
        (0, True, False),
        (-1, True, False),
        # An instruction that may do more than compute its result.
        (1, False, False),
    ],
)
def test_stores_of_one_tensor_differ_in_a_constant(
    second: int, pure: bool, held: bool
) -> None:
    bound = cpu_bind(_halves, (torch.zeros(2, 32, 32), second, pure))
    assert bool(bound.config_spec.cute_fragment_register_lanes_root_ids) == held
    if held:
        assert "register_tile" in _render(bound, **{LANES: -1, THREADS: 64})


@pytest.mark.parametrize(("count", "held"), [(2, False), (3, True)])
def test_a_repeated_argmax_starts_in_registers(count: int, held: bool) -> None:
    """Three times: the lanes of the ordinary lowering keep a row for fewer."""
    with gb300_target(), forbid_cuda_work():
        bound = best_experts._bind_isolated((*best_experts_inputs(5, 128), count))
        config = bound.config_spec.default_config()
        code = bound.to_code(config)
    assert config.config.get(LANES, 0) == (-1 if held else 0)
    assert ("register_tile" in code) == held
    seeds = [
        (*cast("list[int]", seed.config["block_sizes"]), seed.config[THREADS])
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get(LANES) == -1
    ]
    # Two tokens of 128 experts have four elements for each of 64 threads.  (Five tokens
    # are fewer than the SMs; with a block for each of 4096, 64 threads come first.)
    assert seeds == ([(2, 128), (4, 128), (2, 64), (2, 256)] if held else [])
    # The search takes the block with the layout, and drops it without.
    generation = bound.config_spec.create_config_generation()
    if held:
        _, kept = generation.canonicalize_flat(
            generation.flatten(helion.Config.from_dict({LANES: 0, THREADS: 256}))
        )
        assert THREADS not in kept.config


@pytest.mark.parametrize(
    ("tokens", "experts", "tile", "threads"),
    [
        # One token of 512 experts leaves 16 for each lane of a warp.
        (4096, 512, 1, 32),
        # Wider while an SM has more than eight blocks and a lane at most 21 words.
        (4096, 128, 4, 32),
        (65536, 128, 4, 32),
        (65536, 32, 16, 32),
        # Less than four blocks for each SM, and rows that one warp does not hold.
        (512, 512, 1, 64),
        (4096, 1024, 1, 64),
    ],
)
def test_the_first_block_is_one_warp_that_holds_its_rows(
    tokens: int, experts: int, tile: int, threads: int
) -> None:
    with gb300_target(), forbid_cuda_work():
        bound = best_experts._bind_isolated((*best_experts_inputs(tokens, experts), 4))
        config = bound.config_spec.default_config().config
    assert config[LANES] == -1
    assert (config["block_sizes"], config[THREADS]) == ([tile], threads)


def test_pairs_of_elements_are_held_by_no_lane() -> None:
    """Each row of 16 is compared with itself: 256 pairs, which a sum takes as they come."""
    with gb300_target(), forbid_cuda_work():
        spec = _ranks._bind_isolated((torch.zeros(65536, 16),)).config_spec
        config = spec.default_config().config
        wide = spec.normalized_config({**config, "block_sizes": [64]}).config
    # (The sums of integers have 64 bits: a tile of 16 rows leaves 16 words a lane.)
    assert (config["block_sizes"], config[THREADS]) == ([16], 32)
    assert config[LANES] == wide[LANES] == -1


def test_an_automatic_layout_gives_way_to_a_named_mode() -> None:
    spec = cpu_bind(delta_rule, delta_rule_inputs()).config_spec

    def kept(**fields: object) -> dict[str, object]:
        config = {**spec.default_config().config, THREADS: 256, **fields}
        return spec.normalized_config(helion.Config.from_dict(config)).config

    assert kept(**{LANES: -1})[LANES] == -1
    # The cost model decides whether the sums run over the warps.
    assert SUMS not in kept(**{LANES: -1, SUMS: True})
    named = kept(**{LANES: -1, "cute_fragment_reduction": "warp"})
    assert named["cute_fragment_reduction"] == "warp"
    assert LANES not in named
    assert named[THREADS] == 256
    with pytest.raises(exc.InvalidConfig, match="replaces the phases"):
        kept(**{LANES: 4, "cute_fragment_reduction": "warp"})


@helion.kernel(static_shapes=True)
def _ranks(x: torch.Tensor) -> torch.Tensor:
    """The place of each element in the order of its row, five times over."""
    out = torch.empty(x.shape, dtype=torch.int32, device=x.device)
    for row in hl.tile(x.size(0)):
        key = x[row, :]
        for _ in hl.static_range(5):
            below = (key[:, None, :] < key[:, :, None]).to(torch.int32).sum(-1)
            key = key + below.to(torch.float32)
        out[row, :] = key.to(torch.int32)
    return out


def test_an_automatic_layout_stages_rows_that_no_lane_can_hold() -> None:
    """A config that is taken as it is: 8 matrices of 32 x 32 are 8,192 words, and 32
    lanes have 8,160."""
    bound = cpu_bind(balanced_rows, (torch.zeros(64, 32, 32),))
    fields = {"block_sizes": [8], THREADS: 32}
    automatic = _render(bound, **fields, **{LANES: -1})
    assert "register_tile" not in automatic
    assert automatic == _render(bound, block_sizes=[8], **{LANES: 0})
    with pytest.raises(exc.InvalidConfig, match="has no registers for its share"):
        _render(bound, **fields, **{LANES: 32})


def test_a_root_of_the_lanes_keeps_no_block_of_a_fragment() -> None:
    """Without the register layout it runs on the lanes, whose config has no such block:
    what the normalization leaves is a config that it takes again."""
    spec = cpu_bind(best_experts, (*best_experts_inputs(4096, 512), 4)).config_spec
    assert not spec.cute_fragment_thread_root_ids
    fields = {"block_sizes": [16], LANES: -1, THREADS: 32}
    config = helion.Config.from_dict({**spec.default_config().config, **fields})
    once = spec.normalized_config(config)
    assert not {LANES, THREADS} & once.config.keys()
    assert spec.normalized_config(once) == once


def test_a_long_loop_loads_a_few_trips_ahead() -> None:
    """The trips are no count of steps that the compiler takes itself."""
    compiler = object.__new__(RegisterFragmentCompiler)
    compiler.loading = []
    (loop,) = ast.parse("for trip in range(0, n, 1):\n    pass").body
    assert isinstance(loop, ast.For)
    for trips, words, elements, ahead in (
        (1 << 40, 3, 4, 32),
        (1 << 40, 1, 100, 2),
        (30, 4, 1, 15),
        (1 << 40, 200, 1, 1),
    ):
        compiler.loaded_words = words
        assert compiler.trips_loaded_ahead(loop, trips, elements) == ahead


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _parts_of_rows(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Tiles of a width that the user wrote, over lengths that the launch reads."""
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for i in hl.tile(x.size(0), block_size=1):
        total = hl.zeros([i], dtype=x.dtype)
        for k in hl.tile(lengths[i.begin], block_size=8):
            part = torch.nan_to_num(x[i, k], 0.0)
            for _ in range(5):
                part = part - part.sum(-1, keepdim=True) * 0.1
            total = total + part.sum(-1)
        out[i] = total
    return out


def test_a_tile_over_an_unknown_length_has_its_own_width() -> None:
    lengths = torch.zeros(256, dtype=torch.int32)
    with gb300_target(), forbid_cuda_work():
        bound = _parts_of_rows._bind_isolated((torch.zeros(256, 64), lengths))
        config = bound.config_spec.default_config()
        assert "register_tile" not in bound.to_code(config)
    values = bound.config_spec.cute_fragment_register_values
    assert max(size for size, blocks in values if not blocks) == 8 * 4


@helion.kernel(static_shapes=True)
def _batches_of_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), x.size(1)], dtype=x.dtype, device=x.device)
    for b in hl.grid(x.size(0)):
        for row in hl.tile(x.size(1)):
            tile = x[b, row, :]
            for _ in range(3):
                tile = tile - tile.sum(1)[:, None]
            out[b, row] = tile.amax(1)
    return out


@pytest.mark.parametrize(
    ("rows", "columns", "width"),
    # The rows of one tile where 128 threads hold 64 elements each, or as many as do.
    [(300, 16, 512), (4096, 16, 512), (4096, 128, 64)],
)
def test_a_loop_inside_the_launch_starts_with_wide_tiles(
    rows: int, columns: int, width: int
) -> None:
    with gb300_target(), forbid_cuda_work():
        bound = _batches_of_rows._bind_isolated((torch.zeros(2, rows, columns),))
        config = bound.config_spec.default_config()
        code = bound.to_code(config)
    assert config.config[LANES] == -1
    assert config.config["block_sizes"] == [width]
    assert "register_tile" in code


@helion.kernel(static_shapes=False)
def _centered(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for rows in hl.tile(x.size(0)):
        tile = x[rows, :]
        tile = tile - tile.sum(1)[:, None]
        tile = tile - tile.sum(1)[:, None]
        tile = tile - tile.sum(1)[:, None]
        out[rows] = tile.amax(1)
    return out


def test_a_binding_for_several_sizes_keeps_its_lanes() -> None:
    args = (torch.zeros(5, 128),)
    static = helion.kernel(_centered.fn, static_shapes=True)  # pyrefly: ignore[missing-attribute]
    for kernel, held in ((_centered, False), (static, True)):
        spec = cpu_bind(kernel, args).config_spec
        assert bool(spec.cute_fragment_register_lanes_root_ids) == held


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _best_in_order(
    x: torch.Tensor, lengths: torch.Tensor, count: hl.constexpr
) -> torch.Tensor:
    out = torch.empty([x.size(0), count], device=x.device)
    for row in hl.tile(x.size(0)):
        inside = hl.arange(x.size(1))[None, :] < lengths[row][:, None]
        key = torch.where(inside, x[row, :], float("-inf"))
        for slot in hl.static_range(count):
            best = key.amax(-1)
            out[row, slot] = best
            key = torch.where(key == best[:, None], float("-inf"), key)
    return out


def test_a_step_of_a_chain_repeats_no_earlier_one() -> None:
    """Every ``key`` is read twice, by its reduction and by the next one. Its operations
    are not those of all keys before it again, which took a program of 10,000 lines for
    15 steps, nor does a question about its domain ask for theirs twice each, which took
    hours."""
    sizes = []
    with gb300_target():
        for count in (5, 15):
            bound = _best_in_order._bind_isolated(
                (torch.empty(66, 64), torch.empty(66, dtype=torch.int32), count)
            )
            config = bound.config_spec.default_config()
            assert config.config[LANES] == -1
            sizes.append(len(bound.to_code(config).splitlines()))
    assert sizes[1] < 3 * sizes[0]
