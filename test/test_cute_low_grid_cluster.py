"""The seed of ``CuteLowGridClusterHeuristic``: the rows of a grid smaller
than the machine split across a thread-block cluster, appended behind the
kernel's other seeds as the compiler's pick where no other seed splits them,
no seed for a row outside the measured structure or whose split the backend
would decline, and a binding keyed on the SM count the seed depends on."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.autotuner_heuristics import compiler_seed_specialization_facts
from helion._compiler.cute.autotune.heuristics.cute import _seed_memory_op_facts
from helion._compiler.cute.autotune.heuristics.cute_low_grid_cluster import (
    CuteLowGridClusterHeuristic,
)
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, pytest.mark.usefixtures("seeds_by_structure")]

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

NAME = CuteLowGridClusterHeuristic.name


@pytest.fixture(autouse=True)
def cpu_only() -> Iterator[None]:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        yield


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gathered_row_sum(
    labels: torch.Tensor, table: torch.Tensor, shift: torch.Tensor
) -> torch.Tensor:
    """Per row of ``labels``, the sum of ``table``'s element at each label
    less ``shift``: a gather beside two loads of the row."""
    rows = labels.size(0)
    out = torch.empty([rows], dtype=torch.float32, device=table.device)
    for tile in hl.tile(rows):
        label = labels[tile, :]
        valid = label >= 0
        column = hl.arange(label.size(1))
        picked = table[column[None, :], torch.where(valid, label, 0)]
        value = picked.to(torch.float32) - shift[tile, :]
        out[tile] = torch.sum(torch.where(valid, value, 0.0), dim=-1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gathered_row_sum_and_count(
    labels: torch.Tensor, table: torch.Tensor, shift: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_gathered_row_sum`` beside the count of the valid labels, which
    accumulates in int64."""
    rows = labels.size(0)
    out = torch.empty([rows], dtype=torch.float32, device=table.device)
    count = torch.empty([rows], dtype=torch.float32, device=table.device)
    for tile in hl.tile(rows):
        label = labels[tile, :]
        valid = label >= 0
        column = hl.arange(label.size(1))
        picked = table[column[None, :], torch.where(valid, label, 0)]
        value = picked.to(torch.float32) - shift[tile, :]
        out[tile] = torch.sum(torch.where(valid, value, 0.0), dim=-1)
        count[tile] = torch.sum(valid.to(torch.int64), dim=-1).to(torch.float32)
    return out, count


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gathered_row_argmax(
    labels: torch.Tensor, table: torch.Tensor, shift: torch.Tensor
) -> torch.Tensor:
    rows = labels.size(0)
    out = torch.empty([rows], dtype=torch.int64, device=table.device)
    for tile in hl.tile(rows):
        label = labels[tile, :]
        column = hl.arange(label.size(1))
        picked = table[column[None, :], torch.where(label >= 0, label, 0)]
        out[tile] = torch.argmax(picked.to(torch.float32) - shift[tile, :], dim=-1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_sum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.sum(x[tile, :], dim=1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _float64_column_sum(x: torch.Tensor) -> torch.Tensor:
    """A column sum the strided-reduction families do not match (fp64)."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(1)):
        out[tile] = torch.sum(x[:, tile].to(torch.float32), dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _weighted_row_sum(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Per row, the sum of ``x`` times ``weight``, stored to an argument."""
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.sum(x[tile, :] * weight[tile, :], dim=-1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _accumulated_row_sum(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``_weighted_row_sum`` added to ``out``: outside the rolled loop, so
    every CTA of a cluster would load and store the row's one element."""
    for tile in hl.tile(x.size(0)):
        out[tile] = out[tile] + torch.sum(x[tile, :] * weight[tile, :], dim=-1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _centered_rows(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Each row of ``x`` times ``weight`` less its maximum, stored over
    ``x``, and the maximum to ``out``: a CTA loads and stores only its own
    slice of the row, and every CTA stores the row's one maximum."""
    for tile in hl.tile(x.size(0)):
        value = x[tile, :] * weight[tile, :]
        top = torch.amax(value, dim=-1)
        x[tile, :] = value - top[:, None]
        out[tile] = top
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _branching_row_sum(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``_weighted_row_sum`` stored under a branch on the row tile's size."""
    for tile in hl.tile(x.size(0)):
        total = torch.sum(x[tile, :] * weight[tile, :], dim=-1)
        if tile.block_size > 1:
            out[tile] = total
        else:
            out[tile] = total * 2.0
    return out


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _specialized_weighted_row_sum(
    x: torch.Tensor, weight: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """Rows of a specialized shape under dynamic shapes, weighted by a
    slice whose stop is the traced row length."""
    rows, width = x.shape
    rows = hl.specialize(rows)
    width = hl.specialize(width)
    out = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile in hl.tile(rows):
        out[tile] = torch.sum(x[tile, :] * weight[:width] * y[tile, :], dim=-1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stepped_row_sum(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``_weighted_row_sum`` of every second element of ``x``'s rows."""
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.sum(x[tile, ::2] * weight[tile, :], dim=-1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _batched_row_sum(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The weighted row sums of a batch of matrices: a grid of two tile
    axes, the batch at a fixed block size of one (no block size of the
    config) and the rows."""
    batch, rows, _ = x.shape
    out = torch.empty([batch, rows], dtype=torch.float32, device=x.device)
    for tile_b, tile_r in hl.tile([batch, rows], block_size=[1, None]):
        out[tile_b, tile_r] = torch.sum(
            x[tile_b, tile_r, :] * weight[tile_b, tile_r, :], dim=-1
        )
    return out


@functools.cache
def _weighted_bound(kernel: helion.Kernel, aliased: bool = False) -> BoundKernel:
    """``kernel`` bound on CPU, once per module, on two fp32 rows of 2048,
    their bf16 weights (the mixed dtypes keep the register-packet family
    from seeding the cluster) and the output: its own tensor, or with
    ``aliased`` the first column of the rows."""
    x = torch.empty(2, 2048)
    out = x[:, 0] if aliased else torch.empty(2)
    return cpu_bind(kernel, (x, torch.empty(2, 2048, dtype=torch.bfloat16), out))


@functools.cache
def _bound(
    kernel: helion.Kernel, rows: int, columns: int, num_sm: int = 148
) -> BoundKernel:
    """``kernel`` bound on CPU, once per module, for ``rows`` rows of
    ``columns`` elements on a device of ``num_sm`` SMs."""
    if kernel is _row_sum:
        args: tuple[torch.Tensor, ...] = (torch.empty(rows, columns),)
    elif kernel is _float64_column_sum:
        args = (torch.empty(columns, rows, dtype=torch.float64),)
    else:
        args = (
            torch.zeros(rows, columns, dtype=torch.int64),
            torch.empty(columns, 64, dtype=torch.bfloat16),
            torch.empty(rows, columns),
        )
    return cpu_bind(kernel, args, num_sm=num_sm)


def _seed(bound: BoundKernel) -> tuple[int, int] | None:
    """The heuristic's seed of ``bound`` as ``(cluster, chunk)``: the last
    of the kernel's seeds and its one lead seed, on one row per CTA."""
    spec = bound.config_spec
    if NAME not in spec.autotuner_heuristics:
        assert all(
            seed.config.get("cute_cluster_n", 1) == 1 or "num_threads" in seed.config
            for seed in spec.compiler_seed_configs
        )
        return None
    seed = spec.compiler_seed_configs[-1]
    assert spec.autotuner_lead_seeds == [seed]
    assert seed.config["block_sizes"] == [1]
    assert "num_threads" not in seed.config
    return seed.config["cute_cluster_n"], seed.config["reduction_loops"][0]


@pytest.mark.parametrize(
    ("rows", "columns", "num_sm", "expected"),
    [
        # One row: the widest cluster, a thread per element of its slice.
        (1, 8192, 148, (16, 512)),
        # 9 rows of 16 CTAs fit 148 SMs, 10 do not: a cluster of 8.
        (9, 2048, 148, (16, 128)),
        (10, 2048, 148, (8, 256)),
        # A slice longer than a CTA's threads is rolled in chunks of them.
        (64, 4096, 148, (2, 1024)),
        # The cluster follows the SM count.
        (1, 2048, 8, (8, 256)),
        # More rows than half the SMs: no cluster keeps the grid within them.
        (75, 2048, 148, None),
        # A row one CTA holds at an element per thread runs in one trip.
        (1, 1024, 148, None),
        # The cluster narrows until every slice is a whole number of chunks
        # (6144: slices of 384, 768 and 1536 are not, two of 3072 are).
        (1, 6144, 148, (2, 1024)),
    ],
)
def test_a_low_grid_row_gets_the_cluster_that_fills_the_sms(
    rows: int, columns: int, num_sm: int, expected: tuple[int, int] | None
) -> None:
    assert _seed(_bound(_gathered_row_sum, rows, columns, num_sm)) == expected


def test_the_seed_follows_every_other_seed_and_keeps_the_default() -> None:
    with patch.object(
        CuteLowGridClusterHeuristic, "get_seed_config", return_value=None
    ):
        control = cpu_bind(
            _gathered_row_sum,
            (
                torch.zeros(1, 2048, dtype=torch.int64),
                torch.empty(2048, 64, dtype=torch.bfloat16),
                torch.empty(1, 2048),
            ),
        ).config_spec
    spec = _bound(_gathered_row_sum, 1, 2048).config_spec
    assert NAME not in control.autotuner_heuristics
    assert control.compiler_seed_configs
    assert control.autotuner_lead_seeds == []
    assert spec.compiler_seed_configs[:-1] == control.compiler_seed_configs
    assert spec.compiler_default_config == control.compiler_default_config
    assert spec.default_config() == control.default_config()
    assert spec._flat_fields().keys() == control._flat_fields().keys()
    assert "device_num_sm" in compiler_seed_specialization_facts(
        "cute", spec.autotuner_heuristics
    )


@pytest.mark.parametrize(
    "kernel",
    [_gathered_row_sum_and_count, _gathered_row_argmax],
    ids=["count", "argmax"],
)
def test_a_row_of_other_partials_gets_no_seed(kernel: helion.Kernel) -> None:
    """The seed is for the rows it was measured on, whose reductions are
    sums, maxima or minima accumulating in fp32: a row that also counts in
    int64 keeps its seeds, and so does one that takes an argmax, which the
    backend keeps on one CTA."""
    bound = _bound(kernel, 1, 2048)
    with bound.env:
        assert not CuteLowGridClusterHeuristic.is_eligible(
            bound.env, bound.host_function.device_ir
        )
    assert _seed(bound) is None
    assert "device_num_sm" not in bound.env.compiler_fact_specialization_facts


def test_the_backend_splits_a_row_that_counts_in_int64() -> None:
    """What the seed would be on the row with a count: the backend takes the
    split and exchanges the count's int64 partials beside the sum's.  The
    row has no seed because none was measured there."""
    bound = _bound(_gathered_row_sum_and_count, 1, 2048)
    seed = CuteLowGridClusterHeuristic._seed(16, 128)
    code = bound.to_code(bound.config_spec.normalized_config(seed))
    assert "_helion_cute_cluster_shape = (1, 16, 1)" in code
    assert code.count("_cute_grouped_reduce_cluster(") == 2


@pytest.mark.parametrize(
    ("kernel", "aliased", "expected"),
    [
        (_weighted_row_sum, False, (16, 128)),
        # The caller passes a view of the rows as the output.
        (_weighted_row_sum, True, None),
        (_accumulated_row_sum, False, None),
        (_centered_rows, False, (16, 128)),
        # Which side of the branch a config compiles is not known at binding.
        (_branching_row_sum, False, None),
    ],
    ids=["output", "aliased-output", "accumulate", "in-place", "branch"],
)
def test_the_seed_needs_a_split_whose_ctas_do_not_race(
    kernel: helion.Kernel, aliased: bool, expected: tuple[int, int] | None
) -> None:
    """The backend splits a row across a cluster only where its CTAs cannot
    race on memory the kernel writes; the seed asks the same rule."""
    assert _seed(_weighted_bound(kernel, aliased)) == expected


def test_a_split_that_races_compiles_on_one_cta_per_row() -> None:
    """What the seed would be on the accumulating row: the backend declines
    the split and leaves one CTA of the seed's 128 threads on each row."""
    bound = _weighted_bound(_accumulated_row_sum)
    seed = CuteLowGridClusterHeuristic._seed(16, 128)
    code = bound.to_code(bound.config_spec.normalized_config(seed))
    assert "_helion_cute_cluster_shape" not in code
    assert "block=(128, 1, 1)" in code


def test_a_slice_with_a_traced_bound_gets_no_seed() -> None:
    """``weight[:width]`` under dynamic shapes has a traced stop and no
    extent to compare with the row's: the kernel binds and keeps its seeds."""
    bound = cpu_bind(
        _specialized_weighted_row_sum,
        (
            torch.empty(2, 2048),
            torch.empty(2304),
            torch.empty(2, 2048, dtype=torch.bfloat16),
        ),
    )
    with bound.env:
        assert not CuteLowGridClusterHeuristic.is_eligible(
            bound.env, bound.host_function.device_ir
        )
    assert _seed(bound) is None


def test_a_stepped_slice_of_the_row_gets_no_seed() -> None:
    """``x[tile, ::2]`` walks 2048 of a row's 4096 elements at a stride of
    two: not the contiguous row that was measured."""
    bound = cpu_bind(
        _stepped_row_sum,
        (
            torch.empty(2, 4096),
            torch.empty(2, 2048, dtype=torch.bfloat16),
            torch.empty(2),
        ),
    )
    with bound.env:
        assert not CuteLowGridClusterHeuristic.is_eligible(
            bound.env, bound.host_function.device_ir
        )
    assert _seed(bound) is None


def test_a_grid_of_a_second_tile_axis_gets_no_seed() -> None:
    """128 matrices of two rows are 256 CTAs at one row each, not the two
    that the row tile's block size counts: a cluster of 16 would launch
    4096 CTAs on 148 SMs."""
    bound = cpu_bind(
        _batched_row_sum,
        (torch.empty(128, 2, 2048), torch.empty(128, 2, 2048, dtype=torch.bfloat16)),
    )
    with bound.env:
        assert not CuteLowGridClusterHeuristic.is_eligible(
            bound.env, bound.host_function.device_ir
        )
    assert _seed(bound) is None
    assert "device_num_sm" not in bound.env.compiler_fact_specialization_facts


@pytest.mark.parametrize(
    "order", [(114, 132), (132, 114)], ids=["fewer-sms-first", "more-sms-first"]
)
def test_a_device_of_more_sms_binds_again_and_gets_the_seed(
    order: tuple[int, int],
) -> None:
    """60 rows of 4096 split in two on 132 SMs and not on 114.  A binding
    is keyed on the SM count with or without the seed, so in either order
    the second device binds for itself."""
    kernel = helion.kernel(
        _gathered_row_sum.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    args = (
        torch.zeros(60, 4096, dtype=torch.int64),
        torch.empty(4096, 64, dtype=torch.bfloat16),
        torch.empty(60, 4096),
    )
    bounds = {}
    for num_sm in order:
        # The CPU arguments stand for a device's: ``Kernel.bind`` keys them
        # on that device's SM count (a CPU tensor's key has none).
        with cpu_render_target(
            fake_device_sm_count=num_sm,
            num_sm=num_sm,
            reduction_smem_budget_bytes=232448,
        ):
            bounds[num_sm] = kernel.bind(args)
    assert _seed(bounds[114]) is None
    assert _seed(bounds[132]) == (2, 1024)
    for bound in bounds.values():
        assert "device_num_sm" in bound.env.compiler_fact_specialization_facts


def test_a_row_keys_on_the_count_by_its_structure() -> None:
    """The key is decided by the gates other than the SM count and the race
    rule: 75 rows, which get the seed on a device of 150 SMs, are keyed; a
    row one CTA holds and a column sum are not; a row whose split races is
    keyed although no SM count seeds it.  With the heuristics disabled
    nothing seeds, and nothing is keyed."""
    unseeded = helion.kernel(
        _gathered_row_sum.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        disable_autotuner_heuristics=True,
    )
    args = (
        torch.zeros(75, 2048, dtype=torch.int64),
        torch.empty(2048, 64, dtype=torch.bfloat16),
        torch.empty(75, 2048),
    )
    for bound, keyed in (
        (_bound(_gathered_row_sum, 75, 2048), True),
        (cpu_bind(unseeded, args), False),
        (_bound(_gathered_row_sum, 1, 1024), False),
        (_bound(_float64_column_sum, 8, 2048), False),
        (_weighted_bound(_accumulated_row_sum), True),
    ):
        assert _seed(bound) is None
        facts = bound.env.compiler_fact_specialization_facts
        assert ("device_num_sm" in facts) == keyed


def test_a_column_sum_gets_no_seed() -> None:
    """Eight columns of 2048 fp64 rows: the grid is the tiles of the columns
    and the reduction runs along a strided dim."""
    bound = _bound(_float64_column_sum, 8, 2048)
    with bound.env:
        assert not CuteLowGridClusterHeuristic.is_eligible(
            bound.env, bound.host_function.device_ir
        )
    assert _seed(bound) is None


def test_a_row_another_family_splits_keeps_its_seeds() -> None:
    """Four plain rows of 4096 fp32: the register-packet family seeds their
    clusters, and the split is seeded once."""
    spec = _bound(_row_sum, 4, 4096).config_spec
    assert "cute_rolled_cluster_packet" in spec.autotuner_heuristics
    assert NAME not in spec.autotuner_heuristics
    assert spec.autotuner_lead_seeds == []


def test_the_seed_renders_one_exchange_across_the_cluster() -> None:
    bound = _bound(_gathered_row_sum, 1, 2048)
    spec = bound.config_spec
    (lead,) = spec.autotuner_lead_seeds
    code = bound.to_code(spec.normalized_config(lead))
    # Sixteen CTAs of 128 threads, each on its own 128 elements of the row.
    assert "_helion_cute_cluster_shape = (1, 16, 1)" in code
    assert "block=(128, 1, 1)" in code
    assert code.count("_cute_grouped_reduce_cluster(") == 1
    assert "cluster_n=16" in code


@pytest.mark.parametrize("rows", [32, 1024])
def test_undefined_one_row_condition_does_not_break_binding(rows: int) -> None:
    # A grid smaller than the SM count also offers cluster packet seeds.
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def branch(
        x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor:
        for tile in hl.tile(x.size(0)):
            total = torch.sum(x[tile, :] * weight[tile, :], dim=-1)
            if 37 % (tile.block_size - 1) == 5:
                out[tile] = total
            else:
                out[tile] = total * 2.0
        return out

    x = torch.empty(rows, 4096)
    bound = cpu_bind(branch, (x, torch.empty_like(x), torch.empty(rows)))
    spec = bound.config_spec
    cfg = spec.normalized_config({"block_sizes": [2], "reduction_loops": [1024]})
    assert "2.0" in bound.to_code(cfg)
    assert bound.host_function is not None
    ir = bound.host_function.device_ir
    with bound.env:
        # The condition needs the row count. Neither an incomplete proposal
        # nor the undefined one-row case rules out the next candidate.
        for fields in ({}, {"block_sizes": []}, {"block_sizes": [1]}):
            seed = helion.Config.from_dict({"reduction_loops": [1024], **fields})
            assert _seed_memory_op_facts(ir, seed) is None
        facts = _seed_memory_op_facts(ir, cfg)
        assert facts is not None
        assert [op.tensor_name for op in facts if op.kind == "load"] == ["x", "weight"]
        # A compiler error outside condition evaluation must still surface.
        with (
            patch.object(
                ir, "build_codegen_graphs", side_effect=ValueError("broken pass")
            ),
            pytest.raises(ValueError, match="broken pass"),
        ):
            _seed_memory_op_facts(ir, cfg)
