"""Seeds of ``CuteStridedLaunchBoundHeuristic``: the first strided-reduction
seeds of a two-axis grid again under the launch bound that keeps the grid
resident, appended behind the kernel's other seeds as its lead seeds, and no
seed where the gate declines."""

from __future__ import annotations

import functools
import re
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

# Ahead of ``helion._testing.cute_offline``, which imports it.
pytest.importorskip("cutlass")

import helion
from helion._compiler.autotuner_heuristics import compiler_seed_specialization_facts
from helion._compiler.cute.autotune.heuristics.cute import CuteStridedReductionHeuristic
from helion._compiler.cute.autotune.heuristics.cute_strided_launch_bound import (
    CuteStridedLaunchBoundHeuristic,
)
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_offline import compile_offline
from helion._testing.cute_sass import skip_unless_nvdisasm_runs
import helion.language as hl
from helion.runtime.cute import sass_check

pytestmark = [pytest.mark.cpu_only, pytest.mark.usefixtures("seeds_by_structure")]

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from helion.autotuner.config_spec import ConfigSpec
    from helion.runtime.kernel import BoundKernel

NAME = CuteStridedLaunchBoundHeuristic.name
KEY = CuteStridedLaunchBoundHeuristic.KEY


@pytest.fixture
def render_target() -> Iterator[None]:
    """The CPU model of the device the kernels are bound and rendered for
    (it forbids the native compile, which the offline test runs outside)."""
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        yield


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_partial_sums(x: torch.Tensor) -> torch.Tensor:
    """The column sums of each ``[splits, rows, columns]`` split."""
    splits, _, columns = x.shape
    out = torch.empty([splits, columns], dtype=torch.float32, device=x.device)
    for tile_s, tile_c in hl.tile([splits, columns]):
        out[tile_s, tile_c] = torch.sum(x[tile_s, :, tile_c].to(torch.float32), dim=1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_partial_sums_into(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_s, tile_c in hl.tile([x.size(0), x.size(2)]):
        out[tile_s, tile_c] = torch.sum(x[tile_s, :, tile_c].to(out.dtype), dim=1)


_overridden_column_partial_sums = helion.kernel(
    _column_partial_sums.fn,
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    autotune_config_overrides={"block_sizes": [4, 128]},
)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _shifted_column_partial_sums(x: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """``_column_partial_sums`` of rows less a value per column: a load that
    the split axis does not address."""
    splits, _, columns = x.shape
    out = torch.empty([splits, columns], dtype=torch.float32, device=x.device)
    for tile_s, tile_c in hl.tile([splits, columns]):
        out[tile_s, tile_c] = torch.sum(
            x[tile_s, :, tile_c].to(torch.float32) - shift[tile_c], dim=1
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _offset_column_partial_sums(x: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """``_column_partial_sums`` of rows less a value per split and column:
    a load on both grid axes, unless ``offset`` is expanded along one."""
    splits, _, columns = x.shape
    out = torch.empty([splits, columns], dtype=torch.float32, device=x.device)
    for tile_s, tile_c in hl.tile([splits, columns]):
        out[tile_s, tile_c] = torch.sum(
            x[tile_s, :, tile_c].to(torch.float32) - offset[tile_s, tile_c][:, None, :],
            dim=1,
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _masked_column_partial_sums(x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """``_column_partial_sums`` of the elements whose ``keep`` is not zero:
    the slab loaded under a mask of an element each."""
    splits, _, columns = x.shape
    out = torch.empty([splits, columns], dtype=torch.float32, device=x.device)
    for tile_s, tile_c in hl.tile([splits, columns]):
        slab = hl.load(
            x,
            [tile_s, slice(None), tile_c],
            extra_mask=keep[tile_s, :, tile_c] != 0,
        )
        out[tile_s, tile_c] = torch.sum(slab.to(torch.float32), dim=1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _kept_column_partial_sums(x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """The loads of ``_masked_column_partial_sums`` with no mask on the
    slab: its elements whose ``keep`` is zero are left out after the load."""
    splits, _, columns = x.shape
    out = torch.empty([splits, columns], dtype=torch.float32, device=x.device)
    for tile_s, tile_c in hl.tile([splits, columns]):
        slab = x[tile_s, :, tile_c].to(torch.float32)
        kept = torch.where(keep[tile_s, :, tile_c] != 0, slab, 0.0)
        out[tile_s, tile_c] = torch.sum(kept, dim=1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _weighted_column_partial_sums(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The column sums of two slabs' products in each split."""
    splits, _, columns = x.shape
    out = torch.empty([splits, columns], dtype=torch.float32, device=x.device)
    for tile_s, tile_c in hl.tile([splits, columns]):
        out[tile_s, tile_c] = torch.sum(
            x[tile_s, :, tile_c].to(torch.float32)
            * w[tile_s, :, tile_c].to(torch.float32),
            dim=1,
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _trailing_column_partial_sums(x: torch.Tensor) -> torch.Tensor:
    """``_column_partial_sums`` of an input with a last dim of one element."""
    splits, _, columns, _ = x.shape
    out = torch.empty([splits, columns], dtype=torch.float32, device=x.device)
    for tile_s, tile_c in hl.tile([splits, columns]):
        out[tile_s, tile_c] = torch.sum(
            x[tile_s, :, tile_c, 0].to(torch.float32), dim=1
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_partial_sums_and_totals(
    x: torch.Tensor, totals: torch.Tensor
) -> torch.Tensor:
    """``_column_partial_sums`` that also adds each sum to ``totals`` with
    an atomic."""
    splits, _, columns = x.shape
    out = torch.empty([splits, columns], dtype=torch.float32, device=x.device)
    for tile_s, tile_c in hl.tile([splits, columns]):
        sums = torch.sum(x[tile_s, :, tile_c].to(torch.float32), dim=1)
        out[tile_s, tile_c] = sums
        hl.atomic_add(totals, [tile_s, tile_c], sums.to(totals.dtype))
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_partial_sums_and_scale(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_column_partial_sums`` and a second grid loop on its registered
    block sizes."""
    splits, _, columns = x.shape
    out = torch.empty([splits, columns], dtype=torch.float32, device=x.device)
    scaled = torch.empty([y.size(0), y.size(1)], dtype=torch.float32, device=x.device)
    block_s = hl.register_block_size(1, 64)
    block_c = hl.register_block_size(1, 1024)
    for tile_s, tile_c in hl.tile([splits, columns], block_size=[block_s, block_c]):
        out[tile_s, tile_c] = torch.sum(x[tile_s, :, tile_c].to(torch.float32), dim=1)
    for tile_a, tile_b in hl.tile(
        [y.size(0), y.size(1)], block_size=[block_s, block_c]
    ):
        scaled[tile_a, tile_b] = y[tile_a, tile_b] * 2.0
    return out, scaled


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _grouped_column_partial_sums(x: torch.Tensor) -> torch.Tensor:
    """``_column_partial_sums`` with four splits a CTA at least."""
    splits, _, columns = x.shape
    out = torch.empty([splits, columns], dtype=torch.float32, device=x.device)
    block_s = hl.register_block_size(4, 64)
    block_c = hl.register_block_size(1, 1024)
    for tile_s, tile_c in hl.tile([splits, columns], block_size=[block_s, block_c]):
        out[tile_s, tile_c] = torch.sum(x[tile_s, :, tile_c].to(torch.float32), dim=1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _double_column_partial_sums(x: torch.Tensor) -> torch.Tensor:
    """``_column_partial_sums`` summed and stored in fp64."""
    splits, _, columns = x.shape
    out = torch.empty([splits, columns], dtype=torch.float64, device=x.device)
    for tile_s, tile_c in hl.tile([splits, columns]):
        out[tile_s, tile_c] = torch.sum(x[tile_s, :, tile_c].to(torch.float64), dim=1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_partial_argmax(x: torch.Tensor) -> torch.Tensor:
    """The row of each column's maximum in each split, as 4-byte indices."""
    splits, _, columns = x.shape
    out = torch.empty([splits, columns], dtype=torch.int32, device=x.device)
    for tile_s, tile_c in hl.tile([splits, columns]):
        out[tile_s, tile_c] = torch.argmax(
            x[tile_s, :, tile_c].to(torch.float32), dim=1
        ).to(torch.int32)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_sum(x: torch.Tensor) -> torch.Tensor:
    """A column sum whose tile is its one grid axis."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        out[tile_c] = torch.sum(x[:, tile_c].to(torch.float32), dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _leading_column_partial_sums(x: torch.Tensor, count: int) -> torch.Tensor:
    """The column sums of the first ``count`` splits: static shapes, and a
    grid axis whose extent is known only at the call."""
    out = torch.zeros([x.size(0), x.size(2)], dtype=torch.float32, device=x.device)
    for tile_s, tile_c in hl.tile([count, x.size(2)]):
        out[tile_s, tile_c] = torch.sum(x[tile_s, :, tile_c].to(torch.float32), dim=1)
    return out


@functools.cache
def _bound(
    kernel: helion.Kernel,
    shape: tuple[int, ...],
    dtype: torch.dtype = torch.bfloat16,
    num_sm: int = 148,
) -> BoundKernel:
    """``kernel`` bound on CPU, once per module, to an input of ``shape``
    and then what the kernel takes besides (a value per column, a count of
    splits)."""
    args: list[object] = [torch.empty(shape, dtype=dtype)]
    if kernel is _shifted_column_partial_sums:
        args.append(torch.empty(shape[-1]))
    elif kernel is _leading_column_partial_sums:
        args.append(shape[0] // 2)
    return cpu_bind(kernel, tuple(args), num_sm=num_sm)


def _twins(bound: BoundKernel) -> list[tuple[int, int, int, int, int]]:
    """Each lead seed of ``bound`` as ``(columns per CTA, tile threads,
    reduction threads, lane unroll, launch bound)``, having checked that the
    lead seeds are the tail of the seed list and that each is a seed of the
    strided heuristic with the bound added."""
    spec = bound.config_spec
    leads = spec.autotuner_lead_seeds
    seeds = spec.compiler_seed_configs
    assert seeds[len(seeds) - len(leads) :] == leads
    with bound.env:
        strided = CuteStridedReductionHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    plain = [seed.config for seed in strided]
    shapes = []
    for lead in leads:
        values = dict(lead.config)
        launch_bound = values.pop(KEY)
        assert values in plain
        shapes.append(
            (
                values["block_sizes"][1],
                values["num_threads"][1],
                values["num_threads"][2],
                values["cute_lane_unroll"],
                launch_bound,
            )
        )
    assert (NAME in spec.autotuner_heuristics) is bool(leads)
    return shapes


def _check_no_twin(bound: BoundKernel, seeded: bool = True) -> None:
    """``bound`` has the strided heuristic's seeds (or, with ``seeded``
    false, none of them: the heuristic plants no packet seed there), none
    of them under a launch bound, and no lead seed."""
    spec = bound.config_spec
    assert ("cute_strided_reduction" in spec.autotuner_heuristics) == seeded
    assert _twins(bound) == []
    with bound.env:
        assert not CuteStridedLaunchBoundHeuristic.is_eligible(
            bound.env, bound.host_function.device_ir
        )
    assert all(not seed.config.get(KEY) for seed in spec.compiler_seed_configs)


@pytest.mark.parametrize(
    ("shape", "dtype", "num_sm", "expected"),
    [
        # 64 splits of 768 bf16 columns: 384 CTAs of 128 columns hold on 148
        # SMs at three a SM, 192 CTAs of 256 columns at two.
        (
            (64, 128, 768),
            torch.bfloat16,
            148,
            [(128, 16, 8, 8, 3), (256, 32, 8, 8, 2)],
        ),
        # 80 SMs take five and three CTAs each, both bounds the search
        # offers.
        (
            (64, 128, 768),
            torch.bfloat16,
            80,
            [(128, 16, 8, 8, 5), (256, 32, 8, 8, 3)],
        ),
        # 16 splits of 8192 columns: 1024 CTAs at 7 a SM, and 512 wider ones
        # at 4, which hold 1024 threads, the most a bound is seeded for.
        (
            (16, 256, 8192),
            torch.bfloat16,
            148,
            [(128, 16, 8, 8, 7), (256, 32, 8, 8, 4)],
        ),
        # A grid of fewer CTAs than SMs: one a SM.
        ((8, 128, 768), torch.float32, 148, [(64, 16, 8, 8, 1), (128, 32, 8, 8, 1)]),
    ],
    ids=["three_a_sm", "eighty_sms", "thread_limit", "under_a_wave"],
)
def test_strided_seeds_of_a_resident_grid_get_bounded_twins(
    render_target: None,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    num_sm: int,
    expected: list[tuple[int, int, int, int, int]],
) -> None:
    assert _twins(_bound(_column_partial_sums, shape, dtype, num_sm)) == expected


@pytest.mark.parametrize(
    ("splits", "dtype", "expected"),
    [
        (64, torch.int16, [(128, 16, 8, 8, 3), (256, 32, 8, 8, 2)]),
        (8, torch.int32, [(64, 16, 8, 8, 1), (128, 32, 8, 8, 1)]),
    ],
)
def test_strided_seeds_of_integers_get_the_twins_of_floats_of_their_size(
    render_target: None,
    splits: int,
    dtype: torch.dtype,
    expected: list[tuple[int, int, int, int, int]],
) -> None:
    args = (torch.empty(splits, 128, 768, dtype=dtype), torch.empty(splits, 768))
    bound = cpu_bind(_column_partial_sums_into, args, num_sm=148)
    assert _twins(bound) == expected


@pytest.mark.parametrize(
    ("kernel", "shape", "dtype"),
    [
        # 1536 CTAs of 64 fp32 columns take eleven a SM, past the counts a
        # bound is seeded at (``MAX_BOUND``; the search offers one more,
        # 32); the 768 of 128 columns take six, at 256 threads each more
        # than the 1024 threads a bound is seeded for.
        (_column_partial_sums, (128, 128, 768), torch.float32),
        # Narrow tiles, whose seeds are one warp a CTA (four tile threads
        # by eight reduction threads): 14 and 11 CTAs an SM, which the
        # count for a one-warp CTA (32) would hold within the 1024
        # threads.  No twin under it was timed, so none is seeded.
        (_column_partial_sums, (2048, 128, 32), torch.bfloat16),
        (_column_partial_sums, (1536, 256, 16), torch.float32),
        # A 16-row reduction: its threads walk two rows each.
        (_column_partial_sums, (64, 16, 768), torch.bfloat16),
        # Rows of 770 bf16 columns are 4-byte aligned: packets of two
        # elements, of which the one seed within the thread limit issues
        # eight rows ahead.
        (_column_partial_sums, (64, 128, 770), torch.bfloat16),
        # A load the split axis does not address.
        (_shifted_column_partial_sums, (64, 128, 768), torch.bfloat16),
        # Sums of 8 bytes.
        (_double_column_partial_sums, (64, 128, 768), torch.bfloat16),
        # An argmax, which is refused the sunk layout.
        (_column_partial_argmax, (64, 128, 768), torch.bfloat16),
        # The tile is the one grid axis.
        (_column_sum, (2048, 768), torch.bfloat16),
        # The split axis has no extent to count the grid from.
        (_leading_column_partial_sums, (64, 128, 768), torch.bfloat16),
    ],
    ids=[
        "waves",
        "one_warp_bf16",
        "one_warp_fp32",
        "short_rows",
        "narrow_packets",
        "column_operand",
        "double_sums",
        "argmax",
        "one_axis",
        "unknown_extent",
    ],
)
def test_other_strided_reductions_get_no_twin(
    render_target: None,
    kernel: helion.Kernel,
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> None:
    _check_no_twin(_bound(kernel, shape, dtype))


# The twins of ``_column_partial_sums`` at [64, 128, 768] bf16 on 148 SMs.
_TWINS = [(128, 16, 8, 8, 3), (256, 32, 8, 8, 2)]


def test_a_view_off_the_packet_boundary_gets_no_twin(render_target: None) -> None:
    """Rows of 776 bf16 columns step by a 16-byte packet.  A view from the
    second column starts two bytes into one, where codegen leaves the loads
    scalar: the strided heuristic plants no seed there, so there is none to
    bound.  A view from the ninth starts on a packet and has the twins."""
    rows = torch.empty(64, 128, 776, dtype=torch.bfloat16)
    _check_no_twin(cpu_bind(_column_partial_sums, (rows[..., 1:769],)), seeded=False)
    assert _twins(cpu_bind(_column_partial_sums, (rows[..., 8:776],))) == _TWINS


def test_a_unit_stride_dim_ahead_of_the_tile_gets_no_twin(
    render_target: None,
) -> None:
    """Codegen takes a tile's loads as packets along the input's first dim
    of unit stride.  Where the splits step by one element as the columns
    do, that dim is not the column tile's and the loads stay scalar: the
    strided heuristic plants no seed there, so there is none to bound.  A
    dim of one element behind the columns leaves them the first, and the
    twins."""
    x = torch.empty_strided((64, 128, 768), (1, 768, 1), dtype=torch.bfloat16)
    _check_no_twin(cpu_bind(_column_partial_sums, (x,)), seeded=False)
    trailing = torch.empty(64, 128, 768, 1, dtype=torch.bfloat16)
    assert _twins(cpu_bind(_trailing_column_partial_sums, (trailing,))) == _TWINS


def test_a_masked_load_gets_no_twin(render_target: None) -> None:
    """The sink pass widens a load only where every lane of a packet
    executes it: the slab under a mask of an element each stays scalar.
    The mask alone declines the kernel.  Its int16 ``keep`` is a load of
    16-byte packets on both grid axes, as the slab is, and with the same
    two loads and no mask the kernel has its twins."""
    x = torch.empty(64, 128, 768, dtype=torch.bfloat16)
    keep = torch.ones(64, 128, 768, dtype=torch.int16)
    _check_no_twin(cpu_bind(_masked_column_partial_sums, (x, keep)))
    assert _twins(cpu_bind(_kept_column_partial_sums, (x, keep))) == _TWINS


def test_a_bool_load_gets_no_twin(render_target: None) -> None:
    """The strided heuristic's check passes a bool load as one packed
    integer, which has no predicated load.  Where the seeds' chunk does not
    fill the rows (100 of them), codegen sinks the slab as predicated
    packets and leaves the bool's loads scalar; over whole chunks (128 rows)
    it loads the packed integers.  No twin of either was timed: a bool
    ``keep`` beside the slab declines the twins, and the kernel keeps its
    strided seeds."""
    for rows, packed in ((128, True), (100, False)):
        x = torch.empty(64, rows, 768, dtype=torch.bfloat16)
        keep = torch.ones(64, rows, 768, dtype=torch.bool)
        bound = cpu_bind(_kept_column_partial_sums, (x, keep))
        _check_no_twin(bound)
        with bound.env:
            seed = CuteStridedReductionHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )[0]
        code = bound.to_code(bound.config_spec.normalized_config(seed))
        assert (
            re.search(r"cute\.arch\.load\(_vsink_ptr[^\n]*cutlass\.Uint64\)", code)
            is not None
        ) == packed, code
        assert (
            re.search(r"= \(keep\.iterator \+ [^\n]*\.load\(\)", code) is None
        ) == packed, code


def test_every_load_of_the_tile_is_a_packet(render_target: None) -> None:
    """The packet proof goes for each load that the tile indexes, where
    the strided heuristic asks for one such load: beside a second slab
    whose loads stay scalar the kernel keeps the strided seeds, whose
    packets the first slab loads, and gets no twin.  Three such slabs: one
    from the second column of 776-column rows, one whose splits step by one
    element as its columns do, and one of a single column, which the tile
    indexes at 0 (its rows step by a packet, which leaves that column its
    first dim of unit stride).  Beside a slab from the ninth column the
    kernel gets its twins."""
    x = torch.empty(64, 128, 768, dtype=torch.bfloat16)
    rows = torch.empty(64, 128, 776, dtype=torch.bfloat16)
    for scalar in (
        rows[..., 1:769],
        torch.empty_strided((64, 128, 768), (1, 768, 1), dtype=torch.bfloat16),
        torch.empty(64, 1024, 1, dtype=torch.bfloat16)[:, ::8],
    ):
        _check_no_twin(cpu_bind(_weighted_column_partial_sums, (x, scalar)))
    bound = cpu_bind(_weighted_column_partial_sums, (x, rows[..., 8:776]))
    assert _twins(bound) == _TWINS


def test_overrides_get_no_twin(render_target: None) -> None:
    """A search layers ``autotune_config_overrides`` over every seed it
    transfers.  Under four splits a CTA the strided seeds launch 96 CTAs,
    not the 384 and 192 that their twins' bounds would be counted from:
    no twin."""
    bound = cpu_bind(
        _overridden_column_partial_sums,
        (torch.empty(64, 128, 768, dtype=torch.bfloat16),),
    )
    _check_no_twin(bound)
    spec = bound.config_spec
    generation = spec.create_config_generation(
        overrides=bound.settings.autotune_config_overrides
    )
    transferred = generation.transfer_seed(spec.compiler_seed_configs[0])
    assert transferred is not None
    assert transferred[1].config["block_sizes"] == [4, 128]


def test_an_operand_expanded_along_a_grid_axis_gets_no_twin(
    render_target: None,
) -> None:
    """A value per column expanded along the splits is addressed by both
    grid axes and is the per-column operand all the same: no twin.  With a
    value per split and column the kernel has its twins."""
    x = torch.empty(64, 128, 768, dtype=torch.bfloat16)
    expanded = torch.empty(768).expand(64, 768)
    _check_no_twin(cpu_bind(_offset_column_partial_sums, (x, expanded)))
    bound = cpu_bind(_offset_column_partial_sums, (x, torch.empty(64, 768)))
    assert _twins(bound) == _TWINS


def test_an_atomic_gets_no_twin(render_target: None) -> None:
    """The fp64 target of an atomic add is not among the loads and stores
    whose values the gate reads."""
    x = torch.empty(64, 128, 768, dtype=torch.bfloat16)
    totals = torch.zeros(64, 768, dtype=torch.float64)
    _check_no_twin(cpu_bind(_column_partial_sums_and_totals, (x, totals)))


@pytest.mark.parametrize("splits", [64, 32], ids=["same_extent", "other_extent"])
def test_a_second_grid_loop_on_the_block_sizes_gets_no_twin(
    render_target: None, splits: int
) -> None:
    """Two grid loops on the same registered block sizes are one tile-loop
    path.  Of one extent they launch twice the grid the bound would be
    counted from; of two the split block size has no extent at all, and the
    kernel binds as it does without the heuristic."""
    x = torch.empty(64, 128, 768, dtype=torch.bfloat16)
    bound = cpu_bind(_column_partial_sums_and_scale, (x, torch.empty(splits, 768)))
    assert len(bound.host_function.device_ir.root_ids) == 2
    assert len(bound.config_spec.cute_tile_loop_paths) == 1
    _check_no_twin(bound)


def test_the_bound_is_counted_from_the_normalized_seed(render_target: None) -> None:
    """A registered minimum of four splits a CTA: the seeds ask for one,
    normalization raises it, and the 96 and 48 CTAs that launch take one a
    SM where the 384 and 192 of the seeds as written would take three and
    two."""
    bound = _bound(_grouped_column_partial_sums, (64, 128, 768))
    spec = bound.config_spec
    assert _twins(bound) == [(128, 16, 8, 8, 1), (256, 32, 8, 8, 1)]
    for lead in spec.autotuner_lead_seeds:
        assert lead.config["block_sizes"][0] == 1
        assert spec.normalized_config(lead).config["block_sizes"][0] == 4


def _check_bound_without_a_twin(spec: ConfigSpec) -> None:
    assert NAME not in spec.autotuner_heuristics
    assert spec.autotuner_lead_seeds == []
    assert all(not seed.config.get(KEY) for seed in spec.compiler_seed_configs)


def test_an_empty_grid_binds_without_a_twin(render_target: None) -> None:
    """A grid of no splits binds with the strided heuristic's seeds and no
    twin of them: there is no CTA to bound."""
    x = torch.empty(0, 128, 768, dtype=torch.bfloat16)
    spec = cpu_bind(_column_partial_sums, (x,)).config_spec
    assert "cute_strided_reduction" in spec.autotuner_heuristics
    _check_bound_without_a_twin(spec)


def test_a_strided_builder_that_fails_does_not_fail_the_bind(
    render_target: None,
) -> None:
    """The ranked pass skips a heuristic whose builder raises.  The twin
    pass runs behind it, where nothing catches: it asks that builder for
    seeds only where the ranked pass planted them."""
    x = torch.empty(64, 128, 768, dtype=torch.bfloat16)
    with patch.object(
        CuteStridedReductionHeuristic, "get_seed_configs", side_effect=ZeroDivisionError
    ):
        spec = cpu_bind(_column_partial_sums, (x,)).config_spec
    assert "cute_strided_reduction" not in spec.autotuner_heuristics
    _check_bound_without_a_twin(spec)


def test_twins_follow_every_other_seed_and_keep_the_default(
    render_target: None,
) -> None:
    """The kernel's other seeds, in their order, and the config it runs with
    untuned are what they are without the heuristic; a kernel the twins
    fire on keys its binding on the SM count."""
    with patch.object(
        CuteStridedLaunchBoundHeuristic, "get_seed_configs", return_value=[]
    ):
        control = cpu_bind(
            _column_partial_sums, (torch.empty(64, 128, 768, dtype=torch.bfloat16),)
        ).config_spec
    spec = _bound(_column_partial_sums, (64, 128, 768)).config_spec
    assert NAME not in control.autotuner_heuristics
    assert control.compiler_seed_configs
    assert spec.compiler_seed_configs[:-2] == control.compiler_seed_configs
    assert spec.compiler_default_config == control.compiler_default_config
    assert spec.default_config() == control.default_config()
    assert not spec.default_config().config.get(KEY)
    assert spec._flat_fields().keys() == control._flat_fields().keys()
    assert "device_num_sm" in compiler_seed_specialization_facts("cute", [NAME])


_LOAD = re.compile(r"^LDG\S* R(\d+),")
_REGISTER = re.compile(r"\bR(\d+)\b")


def _loads_in_flight(sass: str) -> int:
    """The most global loads the kernel has issued, in program order, with
    none of their registers read yet."""
    pending: dict[int, int] = {}
    most = 0
    for position, text in enumerate(sass_check.instructions(sass)):
        load = _LOAD.match(text)
        operands = text.partition(" ")[2]
        # The first operand is written, but for a store, which reads all.
        read = operands if text.startswith("ST") else operands.partition(", ")[2]
        for register in _REGISTER.findall(read):
            issued = pending.pop(int(register), None)
            pending = {r: p for r, p in pending.items() if p != issued}
        if load is not None:
            first = int(load.group(1))
            width = (
                4 if ".128" in text.split()[0] else 2 if ".64" in text.split()[0] else 1
            )
            pending.update(dict.fromkeys(range(first, first + width), position))
            most = max(most, len(set(pending.values())))
    return most


# Two offline compiles: about four seconds each.
def test_the_bound_renders_and_keeps_the_loads_ahead(tmp_path: Path) -> None:
    """The twin is its seed's code with the launch bound declared.  Under
    it the assembler takes more registers than for the seed and issues the
    eight rows a thread loads per trip before it reads the first of them:
    what the seeds' lane unroll asks for, and what the twin is seeded for."""
    args = (torch.empty(64, 128, 768, dtype=torch.bfloat16),)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = _bound(_column_partial_sums, (64, 128, 768))
        spec = bound.config_spec
        seed, twin = spec.compiler_seed_configs[0], spec.autotuner_lead_seeds[0]
        assert twin.config == {**seed.config, KEY: 3}
        plain = bound.to_code(spec.normalized_config(seed))
        bounded = bound.to_code(spec.normalized_config(twin))
    declared = "_helion__column_partial_sums._helion_cute_min_blocks_per_mp = 3"
    assert "_helion_cute_min_blocks_per_mp" not in plain
    # Line for line the seed's code (the ``# src[`` comments left out),
    # with the declaration added.
    seed_lines, twin_lines = (
        [line for line in code.splitlines() if not line.startswith("# src[")]
        for code in (plain, bounded)
    )
    assert twin_lines.count(declared) == 1
    twin_lines.remove(declared)
    assert twin_lines == seed_lines
    loads = re.findall(r"_vsink_vec_u\d+ = _cute_load\w*\(", bounded)
    assert len(loads) == 8, bounded
    without = compile_offline(bound, args, plain, tmp_path / "seed")
    under = compile_offline(bound, args, bounded, tmp_path / "twin")
    assert without.threads == under.threads == 128
    # Three CTAs of 128 threads a SM leave 170 registers a thread.
    assert without.launch_registers < under.launch_registers <= 65536 // (128 * 3)
    skip_unless_nvdisasm_runs()
    assert without.sass is not None and under.sass is not None
    assert _loads_in_flight(without.sass) < _loads_in_flight(under.sass) == 8


# Two offline compiles: about four seconds each.
def test_a_one_warp_cta_has_a_count_that_caps_its_registers(tmp_path: Path) -> None:
    """A CTA of one warp reaches no register cap by the counts up to 10 (they
    leave it more than 200 registers a thread).  32, the most CTAs an SM
    holds, is a choice of the knob: under it the assembler keeps the kernel
    at the 64 registers that 32 one-warp CTAs fit with, where under 10 it
    takes more for the sixteen rows a thread loads per trip.  The count
    changes the launch alone."""
    shape = (8, 680, 48)
    args = (torch.empty(shape, dtype=torch.bfloat16),)
    layout = {
        "block_sizes": [1, 8],
        "num_threads": [0, 8, 4],
        "reduction_loops": [256],
        "cute_lane_unroll": 16,
    }
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = _bound(_column_partial_sums, shape)
        spec = bound.config_spec
        assert spec._flat_fields()[KEY].choices == (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 32)
        granted, capped = (
            bound.to_code(
                spec.normalized_config(helion.Config(**layout, **{KEY: count}))
            )
            for count in (10, 32)
        )
    declared = "_helion__column_partial_sums._helion_cute_min_blocks_per_mp = "
    assert granted.count(declared + "10\n") == capped.count(declared + "32\n") == 1
    assert granted.replace(declared + "10\n", declared + "32\n") == capped
    under_10 = compile_offline(bound, args, granted, tmp_path / "granted")
    under_32 = compile_offline(bound, args, capped, tmp_path / "capped")
    assert under_10.threads == under_32.threads == 32
    assert under_32.launch_registers <= 65536 // (32 * 32) < under_10.launch_registers


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _column_partial_sums_of_a_view(buffer: torch.Tensor) -> torch.Tensor:
    """``_column_partial_sums`` of splits that the wrapper views in
    ``buffer``, placed by ``buffer`` itself."""
    x = buffer.view(64, 128, 768)
    out = torch.empty([64, 768], dtype=torch.float32, device=buffer.device)
    for tile_s, tile_c in hl.tile([64, 768]):
        out[tile_s, tile_c] = torch.sum(x[tile_s, :, tile_c].to(torch.float32), dim=1)
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _column_partial_sums_of_an_absolute_view(buffer: torch.Tensor) -> torch.Tensor:
    """``_column_partial_sums`` of splits that the wrapper views in
    ``buffer`` at a storage offset of its own choosing."""
    x = buffer.as_strided((64, 128, 768), (98304, 768, 1), 1)
    out = torch.empty([64, 768], dtype=torch.float32, device=buffer.device)
    for tile_s, tile_c in hl.tile([64, 768]):
        out[tile_s, tile_c] = torch.sum(x[tile_s, :, tile_c].to(torch.float32), dim=1)
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _column_partial_sums_copied_to_a_view(
    x: torch.Tensor, buffer: torch.Tensor
) -> torch.Tensor:
    """``_column_partial_sums`` that also stores its slab to a view that the
    wrapper takes of ``buffer`` at a storage offset of its own choosing."""
    copy = buffer.as_strided((64, 128, 768), (98304, 768, 1), 1)
    out = torch.empty([64, 768], dtype=torch.float32, device=x.device)
    for tile_s, tile_c in hl.tile([64, 768]):
        slab = x[tile_s, :, tile_c]
        copy[tile_s, :, tile_c] = slab
        out[tile_s, tile_c] = torch.sum(slab.to(torch.float32), dim=1)
    return out


def test_packets_of_a_wrapper_view_get_no_twin(render_target: None) -> None:
    """No twin for a wrapper view. Only an aligned slab gets a packet seed."""
    elements = 64 * 128 * 768
    assert _twins(_bound(_column_partial_sums, (64, 128, 768)))
    # The view is two bytes into storage, irrespective of the input's
    # fourteen-byte offset.
    odd = torch.empty(elements + 8, dtype=torch.bfloat16)[7:]
    assert odd.as_strided((64, 128, 768), (98304, 768, 1), 1).data_ptr() % 16 == 2
    for kernel, args in (
        # A reshape preserves its argument's pointer.
        (
            _column_partial_sums_of_a_view,
            (torch.empty(elements, dtype=torch.bfloat16),),
        ),
        # The absolute slab starts two bytes into storage.
        (_column_partial_sums_of_an_absolute_view, (odd,)),
        # The slab is aligned and only the destination is unplaced.
        (
            _column_partial_sums_copied_to_a_view,
            (torch.empty(64, 128, 768, dtype=torch.bfloat16), odd),
        ),
    ):
        spec = cpu_bind(kernel, args).config_spec
        assert ("cute_strided_reduction" in spec.autotuner_heuristics) is (
            kernel is not _column_partial_sums_of_an_absolute_view
        )
        _check_bound_without_a_twin(spec)
