from __future__ import annotations

import ast
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch

import pytest
import torch

from test.cute_population_contracts import checked_initial_population

import helion
from helion._compiler.cute.autotune.heuristics.cute import CuteSiblingRowHeuristic
from helion._compiler.cute.autotune.heuristics.cute_resident_sequence import (
    CuteResidentSequenceHeuristic,
)
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.softmax_bwd_kernels import softmax_bwd_rounded_tile_sums
from helion.autotuner.config_generation import ConfigGeneration
from helion.autotuner.effort_profile import get_effort_profile
from helion.autotuner.pattern_search import InitialPopulationStrategy
from helion.autotuner.pattern_search import PatternSearch
import helion.language as hl

softmax_bwd = import_example("softmax").softmax_bwd

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel


@pytest.fixture(scope="module", autouse=True)
def _forbid_cuda() -> Iterator[None]:
    with (
        mock_cuda_unavailable(),
        patch("torch.cuda._lazy_init", side_effect=AssertionError("GPU forbidden")),
        patch(
            "helion._compiler.cute.thread_budget.shared_memory_budget_bytes",
            return_value=232448,
        ),
    ):
        yield


def _bind(
    rows: int,
    columns: int,
    *,
    static: bool = True,
    flags: bool = True,
    fn: Callable[..., torch.Tensor] = softmax_bwd_rounded_tile_sums,
) -> tuple[BoundKernel, tuple[torch.Tensor, torch.Tensor]]:
    kernel = helion.kernel(
        fn,
        backend="cute",
        static_shapes=static,
        autotune_effort="none",
        cute_region_fission=flags,
        cute_materialize_transformed_operands=flags,
        cute_full_slice_matmul_tiling=flags,
        cute_segmented_matmul_tiling=flags,
        cute_flatten_nested_reductions=flags,
    )
    args = (
        torch.empty((rows, columns), dtype=torch.float16),
        torch.empty((rows, columns), dtype=torch.float16),
    )
    return cpu_bind(kernel, args), args


def _seeds(bound: BoundKernel) -> list[helion.Config]:
    assert bound.host_function is not None
    with bound.env:
        seeds = CuteResidentSequenceHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    assert seeds
    return seeds


def _initial_population(
    bound: BoundKernel,
    args: tuple[torch.Tensor, torch.Tensor],
    *,
    count: int | None = None,
    explicit: helion.Config | None = None,
) -> list[helion.Config]:
    profile = get_effort_profile("full").pattern_search
    assert profile is not None
    with (
        bound.env,
        patch.object(
            bound.settings, "autotune_seed_configs", [explicit] if explicit else []
        ),
    ):
        search = PatternSearch(
            bound,
            args,
            initial_population=profile.initial_population if count is None else count,
            initial_population_strategy=InitialPopulationStrategy.FROM_RANDOM,
        )
        # The budgeted rows; compiler coverage witnesses follow them.
        flats = checked_initial_population(search)[: search.initial_population]
        configs = [search.config_gen.unflatten(flat) for flat in flats]
        assert [search.config_gen.flatten(config) for config in configs] == flats
        assert configs[0] == search.config_gen.unflatten(
            search.config_gen.default_flat()
        )
    return configs


@pytest.fixture(scope="module", params=[(256, 1024), (4096, 4096), (4096, 32768)])
def study_case(
    request: pytest.FixtureRequest,
) -> tuple[BoundKernel, tuple[torch.Tensor, torch.Tensor]]:
    rows, columns = request.param
    return _bind(rows, columns)


def test_full_random_population_reaches_wide_reduction_threads(
    study_case: tuple[BoundKernel, tuple[torch.Tensor, torch.Tensor]],
) -> None:
    bound, args = study_case
    seeds = _seeds(bound)
    population = _initial_population(bound, args)
    assert len(population) == 100
    expected_threads = {512} if args[0].size(1) == 1024 else {512, 1024}
    added = [seed for seed in seeds if seed.num_threads[1] in expected_threads]
    assert {
        (seed.num_threads[1], seed["cute_reduction_sequence"]) for seed in added
    } == {
        (threads, schedule)
        for threads in expected_threads
        for schedule in ("resident", "reload")
    }
    with bound.env:
        generation = ConfigGeneration(bound.config_spec)
        for seed in added:
            flat, normalized = generation.canonicalize_flat(generation.flatten(seed))
            assert normalized in population
            assert generation.unflatten(flat) == normalized
            assert normalized.num_threads == seed.num_threads
            for key in (
                "block_sizes",
                "cute_vector_widths",
                "cute_lane_layouts",
                "cute_reduction_sequence",
                "cute_cluster_n",
            ):
                assert normalized[key] == seed[key]
            assert seed["pid_type"] == normalized.config.get("pid_type", "flat")


def test_wide_reload_seed_finishes_one_reduction_per_original_tile(
    study_case: tuple[BoundKernel, tuple[torch.Tensor, torch.Tensor]],
) -> None:
    bound, _args = study_case
    for seed in _seeds(bound):
        if seed.num_threads[1] < 512 or seed["cute_reduction_sequence"] != "reload":
            continue
        source = bound.to_code(seed)
        assert f"block=({seed.num_threads[1]}, 1, 1)" in source
        assert "sequence_acc" in source
        assert "sequence_values" not in source
        assert "sum_1 = cutlass.Float16(" in source
        assert "v_1 = cutlass.Float32(sum_1)" in source
        tree = ast.parse(source)
        reductions = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and ast.unparse(node.func) == "cute.arch.warp_reduction_sum"
        ]
        assert len(reductions) == 1
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.For)
                and isinstance(node.target, ast.Name)
                and node.target.id.startswith(("lane_", "vec_lane_"))
            ):
                assert not any(reduction in ast.walk(node) for reduction in reductions)


def test_example_keeps_its_wide_reload_seed() -> None:
    # The other tests bind a copy of the example's earlier form, whose rounded
    # tile sums they read. The example keeps its tile sums in FP32, and its
    # wide reload seed still finishes one reduction per original tile.
    bound, _args = _bind(4096, 4096, fn=softmax_bwd.fn)
    seeds = [
        seed
        for seed in _seeds(bound)
        if seed.num_threads[1] >= 512 and seed["cute_reduction_sequence"] == "reload"
    ]
    assert seeds
    source = bound.to_code(seeds[0])
    assert "sequence_acc" in source
    assert "sequence_values" not in source
    reductions = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "cute.arch.warp_reduction_sum"
    ]
    assert len(reductions) == 1


def test_existing_seed_prefix_and_primary_remain_stable(
    study_case: tuple[BoundKernel, tuple[torch.Tensor, torch.Tensor]],
) -> None:
    bound, _args = study_case
    seeds = _seeds(bound)
    legacy = [seed for seed in seeds if seed.num_threads[1] <= 256]
    assert seeds[: len(legacy)] == legacy
    assert bound.host_function is not None
    with bound.env:
        assert (
            CuteResidentSequenceHeuristic.get_seed_config(
                bound.env, bound.host_function.device_ir
            )
            == legacy[0]
        )
        assert not CuteResidentSequenceHeuristic.should_promote(bound.env)
        generation = ConfigGeneration(bound.config_spec)
        default = generation.unflatten(generation.default_flat())
    before = bound.to_code(default)
    additions = set(seeds) - set(legacy)
    with patch.object(
        bound.config_spec,
        "compiler_seed_configs",
        [
            seed
            for seed in bound.config_spec.compiler_seed_configs
            if seed not in additions
        ],
    ):
        with bound.env:
            old_generation = ConfigGeneration(bound.config_spec)
            assert old_generation.unflatten(old_generation.default_flat()) == default
        assert bound.to_code(default) == before


@pytest.mark.parametrize("count", [2, 7, 30, 100])
def test_new_seeds_keep_population_budget_and_user_priority(count: int) -> None:
    bound, args = _bind(32, 4096)
    explicit = _seeds(bound)[-1]
    population = _initial_population(bound, args, count=count, explicit=explicit)
    assert len(population) == count
    with bound.env:
        generation = ConfigGeneration(bound.config_spec)
        _flat, expected = generation.canonicalize_flat(generation.flatten(explicit))
    assert population[1] == expected


@pytest.mark.parametrize("static,flags", [(False, False), (False, True), (True, False)])
def test_wide_seeds_do_not_depend_on_static_shapes_or_optional_matmul_passes(
    static: bool, flags: bool
) -> None:
    bound, args = _bind(17, 8193, static=static, flags=flags)
    with bound.env:
        generation = ConfigGeneration(bound.config_spec)
    population = _initial_population(bound, args)
    for seed in _seeds(bound):
        if seed.num_threads[1] not in {512, 1024}:
            continue
        _flat, normalized = generation.canonicalize_flat(generation.flatten(seed))
        assert normalized in population
        source = bound.to_code(normalized)
        assert "sequence_acc" in source
        assert "sum_1 = cutlass.Float16(" in source


@pytest.mark.parametrize(
    "columns,expected_threads", [(512, set()), (1024, {512}), (2048, {512, 1024})]
)
def test_wide_seeds_keep_owned_lane_and_tile_constraints(
    columns: int, expected_threads: set[int]
) -> None:
    bound, _args = _bind(8, columns)
    seeds = _seeds(bound)
    added = [seed for seed in seeds if seed.num_threads[1] >= 512]
    assert {seed.num_threads[1] for seed in added} == expected_threads
    for seed in added:
        vector = cast("list[int]", seed["cute_vector_widths"])[1]
        assert seed.block_sizes[1] >= 2 * seed.num_threads[1] * vector
        assert seed.block_sizes[1] // seed.num_threads[1] <= 128
        assert seed.num_threads[0] * seed.num_threads[1] <= 1024
    block = bound.config_spec.block_sizes[1]
    original_max = block.max_size
    try:
        block.max_size = columns // 2
        assert bound.host_function is not None
        with bound.env:
            assert (
                CuteResidentSequenceHeuristic.get_seed_configs(
                    bound.env, bound.host_function.device_ir
                )
                is None
            )
    finally:
        block.max_size = original_max


@pytest.mark.parametrize("offset", [0, 1])
def test_reread_policies_follow_the_live_row_passes(offset: int) -> None:
    # At one row the first choice drops the extra load. The second choice
    # makes that candidate invalid and must still keep the four-row seeds.
    def centered(
        x: torch.Tensor, y: torch.Tensor, shift: hl.constexpr = offset
    ) -> torch.Tensor:
        out = torch.empty_like(x)
        m, n = x.size()
        for tm in hl.tile(m):
            acc = hl.zeros([tm], dtype=torch.float32)
            if 37 % (tm.block_size - shift) != 0:
                acc = acc + y[tm, 0].float()
            for tn in hl.tile(n):
                acc = acc + torch.sum(x[tm, tn].float(), -1)
            for tn in hl.tile(n):
                out[tm, tn] = (x[tm, tn].float() - acc[:, None]).to(x.dtype)
        return out

    bound, _ = _bind(256, 1024, fn=centered)
    assert bound.host_function is not None
    with bound.env:
        seeds = CuteSiblingRowHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    hinted = [s for s in seeds if s.get("load_eviction_policies")]
    assert {s.block_sizes[0] for s in hinted} == ({1, 4} if offset == 0 else {4})
    for seed in hinted:
        pair = ["l1_l2_last", "l1_l2_first"]
        assert seed.get("load_eviction_policies") == (
            [*pair, ""] if seed.block_sizes[0] == 1 else ["", *pair]
        )


def test_full_population_reaches_two_level_cache_reload_seed() -> None:
    bound, args = _bind(4096, 4096)
    expected = ["l1_l2_last", "l1_l2_last", "l1_l2_first", "l1_l2_first"]
    selected = [
        seed
        for seed in _seeds(bound)
        if seed.num_threads[1:] == [256, 256]
        and seed.config.get("load_eviction_policies") == expected
    ]
    assert len(selected) == 1
    population = _initial_population(bound, args)
    with bound.env:
        generation = ConfigGeneration(bound.config_spec)
        _, normalized = generation.canonicalize_flat(generation.flatten(selected[0]))
    assert normalized in population
    code = bound.to_code(normalized)
    assert "sequence_acc" in code
    assert "_cute_load_l1_l2_evict_last" in code
    assert "_cute_load_l1_l2_evict_first" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _centered_rows(x: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
    # A row sum, its statistic stored, the row re-read and centered: two
    # sibling loops over the row, as a looped BatchNorm's.
    out = torch.empty_like(x)
    m, n = x.size()
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            acc = acc + torch.sum(x[tile_m, tile_n].to(torch.float32), -1)
        stats[tile_m] = acc
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = (
                x[tile_m, tile_n].to(torch.float32) - acc[:, None]
            ).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _running_rows(x: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
    # The same with the statistic updated in place between the loops, as a
    # BatchNorm in training updates its running statistics.
    out = torch.empty_like(x)
    m, n = x.size()
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            acc = acc + torch.sum(x[tile_m, tile_n].to(torch.float32), -1)
        stats[tile_m] = stats[tile_m] * 0.9 + acc * 0.1
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = (
                x[tile_m, tile_n].to(torch.float32) - acc[:, None]
            ).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _rewritten_rows(x: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
    # The row itself centered in place.
    m, n = x.size()
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            acc = acc + torch.sum(x[tile_m, tile_n].to(torch.float32), -1)
        stats[tile_m] = acc
        for tile_n in hl.tile(n):
            x[tile_m, tile_n] = (x[tile_m, tile_n].to(torch.float32) - acc[:, None]).to(
                x.dtype
            )
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _counted_rows(x: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
    # A per-row count updated in place before the loops, apart from the
    # reduction.
    out = torch.empty_like(x)
    m, n = x.size()
    for tile_m in hl.tile(m):
        stats[tile_m] = stats[tile_m] + 1
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            acc = acc + torch.sum(x[tile_m, tile_n].to(torch.float32), -1)
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = (
                x[tile_m, tile_n].to(torch.float32) - acc[:, None]
            ).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _doubled_rows(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # A second tensor doubled in place, element by element, in a third
    # loop that no reduction feeds.
    out = torch.empty_like(x)
    m, n = x.size()
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            acc = acc + torch.sum(x[tile_m, tile_n].to(torch.float32), -1)
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = (
                x[tile_m, tile_n].to(torch.float32) - acc[:, None]
            ).to(x.dtype)
        for tile_n in hl.tile(n):
            y[tile_m, tile_n] = y[tile_m, tile_n] * 2
    return out


def _peaks_and_flags(x: torch.Tensor, out: torch.Tensor, bad: torch.Tensor) -> None:
    for i in hl.tile(x.size(0)):
        top = hl.full([i], float("-inf"), dtype=torch.float32)
        flag = hl.full([i], False, dtype=torch.bool)
        for j in hl.tile(x.size(1)):
            row = x[i, j]
            top = torch.maximum(top, torch.amax(row, -1))
            flag = flag | torch.any(~torch.isfinite(row), -1)
        out[i] = top
        bad[i] = flag


def _sums_and_counts(
    x: torch.Tensor, out: torch.Tensor, positive: torch.Tensor
) -> None:
    for i in hl.tile(x.size(0)):
        total = hl.zeros([i], dtype=torch.float32)
        count = hl.zeros([i], dtype=torch.int64)
        for j in hl.tile(x.size(1)):
            row = x[i, j]
            total = total + torch.sum(row, -1)
            count = count + torch.sum(row > 0, -1)
        out[i] = total
        positive[i] = count


@pytest.mark.parametrize(
    ("kernel", "dtype"),
    [(_peaks_and_flags, torch.bool), (_sums_and_counts, torch.int64)],
)
def test_flags_and_counts_compile_in_every_schedule(
    kernel: Callable[..., None], dtype: torch.dtype
) -> None:
    kernel = helion.kernel(
        kernel, backend="cute", static_shapes=True, autotune_effort="quick"
    )
    args = (torch.empty(8, 112), torch.empty(8), torch.empty(8, dtype=dtype))
    bound = cpu_bind(kernel, args)
    schedules = set()
    for _, seed in ConfigGeneration(bound.config_spec).seed_flat_config_pairs():
        bound.to_code(seed)
        schedules.add(seed["cute_reduction_sequence"])
    assert schedules == {"scalar", "resident", "reload", "bounded", "bounded_layout"}


def _rows_args() -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty(256, 4096, dtype=torch.bfloat16), torch.zeros(256)


def test_a_kernel_that_writes_a_tensor_it_reads_gets_no_resident_seeds() -> None:
    # The resident and reload schedules refuse every layout of a kernel
    # that stores into a tensor it also loads, wherever the two accesses
    # are (between the loops, before them apart from the reduction, a row
    # rewritten in place, a tensor doubled in a loop no reduction feeds):
    # with the filter off, a resident and a reload seed of each raise; with
    # it on, the family plants none. A kernel that only stores its
    # statistic keeps them, and they compile.
    plain = cpu_bind(_centered_rows, _rows_args())
    seeds = _seeds(plain)
    assert {seed["cute_reduction_sequence"] for seed in seeds} == {
        "resident",
        "reload",
    }
    plain.to_code(seeds[0])
    second = torch.empty(256, 4096, dtype=torch.bfloat16)
    for kernel, args in (
        (_running_rows, _rows_args()),
        (_rewritten_rows, _rows_args()),
        (_counted_rows, _rows_args()),
        (_doubled_rows, (_rows_args()[0], second)),
    ):
        bound = cpu_bind(kernel, args)
        assert bound.host_function is not None
        with bound.env:
            assert (
                CuteResidentSequenceHeuristic.get_seed_configs(
                    bound.env, bound.host_function.device_ir
                )
                is None
            )
            with patch.object(
                CuteResidentSequenceHeuristic,
                "_writes_what_it_reads",
                return_value=False,
            ):
                unfiltered = CuteResidentSequenceHeuristic.get_seed_configs(
                    bound.env, bound.host_function.device_ir
                )
        assert unfiltered
        for schedule in ("resident", "reload"):
            seed = next(
                s for s in unfiltered if s["cute_reduction_sequence"] == schedule
            )
            with pytest.raises(
                helion.exc.BackendUnsupported,
                match="race on a tensor|reduction sequence proof declined",
            ):
                bound.to_code(seed)
