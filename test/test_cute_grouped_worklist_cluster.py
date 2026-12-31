"""Two CTA pairs per cluster on the grouped N,M worklist
(``tcgen05_cluster_n=2`` with ``tcgen05_fallback_cluster``).

The worklist computes ``C.T = B @ A.T``: its output column tiles lie along
the physical M axis and the packed rows are physical operand B.  The two
pairs of a cluster take adjacent column tiles of one source-row tile, sit
side by side along M (a ``(4, 1, 1)`` launch cluster) and share that tile's
packed rows by multicast; the SMs the 4-CTA clusters leave over run the
``(2, 1, 1)`` pair as the fallback, each pair loading its own rows.  Every
group has the same columns, so no pair is ever without a tile, and a group's
ragged last row tile is the same tail for both.  The source checks render on
the GB300 target; the CUDA checks compare against the product over the
covered rows, on 224- and 128-row source tiles, on a grid with more clusters
than co-resident 4-CTA clusters and with every cluster forced onto the
fallback body.
"""

from __future__ import annotations

from copy import deepcopy
import itertools
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast

import pytest
import torch
from torch._inductor.codecache import PyCodeCache

from test._cute_grouped_gemm_split_sizes import _selected_config

import helion
from helion._compiler.cute.cute_mma import _grouped_worklist_runs_column_lanes
from helion._compiler.cute.device_state import Tcgen05GroupedSchedulerMode
from helion._compiler.cute.device_state import Tcgen05Orientation
from helion._compiler.cute.tcgen05_config import repair
from helion._testing import DEVICE
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_structural_kernels import _offset_mm
from helion.autotuner.config_generation import ConfigGeneration
from helion.exc import BackendUnsupported
from helion.exc import InvalidConfig
from helion.runtime.cute.host_wrappers.tcgen05 import tcgen05_physical_cluster

if TYPE_CHECKING:
    from typing import Any

    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

grouped_gemm_jagged = import_example("grouped_gemm").grouped_gemm_jagged

_CLUSTER = {"tcgen05_cluster_n": 2, "tcgen05_fallback_cluster": True}


def _config(block_k: int = 128, **overrides: object) -> helion.Config:
    config = _selected_config(block_k)
    config.config.update(_CLUSTER | overrides)
    return config


def _args(
    columns: int = 512, rows: int = 640, k: int = 128, device: object = "cpu"
) -> tuple[torch.Tensor, ...]:
    return (
        torch.empty((rows, k), dtype=torch.bfloat16, device=device),
        torch.empty((k, columns), dtype=torch.bfloat16, device=device),
        torch.tensor([0, 0, 1, 129, rows], dtype=torch.int32, device=device),
    )


def _bind(columns: int = 512, *, effort: str = "none") -> BoundKernel[Any]:
    kernel = helion.kernel(
        grouped_gemm_jagged.fn,
        backend="cute",
        static_shapes=False,
        autotune_effort=effort,
        cute_segmented_matmul_tiling=True,
    )
    return kernel._bind_isolated(_args(columns))


def _code(config: helion.Config, columns: int = 512) -> str:
    with gb300_target(), forbid_cuda_work():
        return _bind(columns).to_code(config)


def test_the_pairs_sit_side_by_side_along_the_physical_m_axis() -> None:
    code = _code(_config())
    pair = _code(_selected_config(128))
    # One body per cluster shape; the preferred cluster is four CTAs along M.
    assert "    if cute.experimental.is_preferred_cluster((4, 1, 1)):\n" in code
    assert "_helion_cute_cluster_shape = (4, 1, 1)\n" in code
    assert "_helion_cute_fallback_cluster_shape = (2, 1, 1)\n" in code
    assert (
        "cute.make_layout((2, 1, 1) if tcgen05_fallback_cluster else (4, 1, 1))"
    ) in code
    assert "& cutlass.Int32(1 if tcgen05_fallback_cluster else 3)" in code
    # Both pairs' MMAs release a ring stage the multicast filled.
    assert (
        "CooperativeGroup(cutlass.pipeline.Agent.Thread, "
        "cutlass.Int32(1 if tcgen05_fallback_cluster else 2))"
    ) in code
    # The scheduler's unit is two column tiles (512 columns of the physical
    # M axis) of one 256-row source tile; the pair kernel's is one.
    assert "cute.arch.grid_dim(), (512, 256, 128), " in code
    assert "cute.arch.grid_dim(), (256, 256, 128), " in pair
    assert "is_preferred_cluster" not in pair


def test_the_raster_moves_whole_units_and_keeps_each_pairs_column_lane() -> None:
    code = _code(_config())
    column = "tcgen05_grouped_selected_cta_tile_idx_n"
    linear = "tcgen05_grouped_selected_source_m_fast_linear"
    row_tiles = "tcgen05_grouped_selected_source_m_tiles"
    # (rows fastest over the units of two column tiles; the pair keeps the
    # lane the scheduler gave it)
    assert f" + {column} // cutlass.Int32(2)\n" in code
    assert (
        f"{column} = {linear} // {row_tiles} * cutlass.Int32(2) + "
        f"{column} % cutlass.Int32(2)\n"
    ) in code


def test_the_wrapper_plans_name_the_cluster_axis() -> None:
    plans = wrapper_plans(_code(_config()))
    grouped, preferred, fallback = (
        plans[0],
        *(plan for plan in plans if plan["kind"] == "tcgen05_ab_tma"),
    )
    assert grouped["kind"] == "tcgen05_grouped_static_persistent"
    for plan in (grouped, preferred):
        assert (plan["cluster_m"], plan["cluster_n"]) == (2, 2)
        assert plan["cluster_axis"] == "m"
        assert tcgen05_physical_cluster(plan) == (4, 1, 1)
    # The fallback body's atoms: a pair's, without the multicast.
    assert (fallback["cluster_m"], fallback["cluster_n"]) == (2, 1)
    assert "cluster_axis" not in fallback
    assert tcgen05_physical_cluster(fallback) == (2, 1, 1)
    assert fallback["kernel_args"] == [f"{arg}_fb" for arg in preferred["kernel_args"]]
    # (a plain 2x2 plan multicasts along N)
    assert tcgen05_physical_cluster({"cluster_m": 2, "cluster_n": 2}) == (2, 2, 1)


def test_a_ragged_last_column_tile_keeps_the_cluster() -> None:
    # 352 columns: the second pair's tile holds 96 of them; the group's
    # output descriptor clips the rest, as it clips a ragged row tile.
    code = _code(_config(), columns=352)
    assert "is_preferred_cluster((4, 1, 1))" in code


def test_an_odd_count_of_column_tiles_refuses_the_cluster() -> None:
    # 768 columns are three 256-column tiles: the last unit's second pair
    # would have none.  The config layer refuses on the first binding's
    # width; the render refuses on the width it specializes.
    with gb300_target(), forbid_cuda_work():
        bound = _bind(768)
        assert not bound.config_spec.tcgen05.grouped_column_lanes_supported
        with pytest.raises(InvalidConfig, match="tcgen05_fallback_cluster=True needs"):
            bound.to_code(_config())
        with (
            pytest.raises(BackendUnsupported, match="even count of output column"),
            _lanes_supported(bound),
        ):
            bound.to_code(_config())


class _lanes_supported:
    """Admit the cluster at the config layer for a binding it refuses."""

    def __init__(self, bound: BoundKernel[Any]) -> None:
        self.state = bound.config_spec.tcgen05

    def __enter__(self) -> None:
        self.state.grouped_column_lanes_supported = True

    def __exit__(self, *exc: object) -> None:
        self.state.grouped_column_lanes_supported = False


@pytest.mark.parametrize(
    "overrides",
    [
        {"tcgen05_grouped_runtime_direct": True},
        {"num_sm_multiplier": 2},
        {"tcgen05_grouped_worklist_source_m_tile": 32, "tcgen05_cluster_m": 1},
    ],
    ids=["runtime_direct", "two_residents", "one_cta"],
)
def test_the_other_worklist_schedules_refuse_the_cluster(
    overrides: dict[str, object],
) -> None:
    with gb300_target(), forbid_cuda_work():
        bound = _bind()
        state = bound.config_spec.tcgen05
        assert repair.grouped_worklist_fallback_cluster_admitted(
            state, dict(_config().config)
        )
        assert not repair.grouped_worklist_fallback_cluster_admitted(
            state, dict(_config(**overrides).config)
        )


def test_a_static_bind_without_a_256_row_seed_tile_renders_the_cluster() -> None:
    # Static shapes below 1024 rows leave the sampler's M domain at 128, so
    # the carrier helpers name no tile; the state keeps the 256x128 carrier
    # an explicit config renders on, for the pair and for two pairs alike.
    kernel = helion.kernel(
        grouped_gemm_jagged.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        cute_segmented_matmul_tiling=True,
    )
    with gb300_target(), forbid_cuda_work():
        bound = kernel._bind_isolated(_args())
        spec = bound.config_spec
        fragment = spec.block_sizes[0]._fragment(spec)
        assert (fragment.low, fragment.high) == (128, 128)
        state = spec._cute_tcgen05_config
        assert (state.grouped_carrier_bm, state.grouped_carrier_bn) == (256, 128)
        assert state.grouped_column_lanes_supported
        assert "is_preferred_cluster" not in bound.to_code(_selected_config(128))
        code = bound.to_code(_config())
    assert "    if cute.experimental.is_preferred_cluster((4, 1, 1)):\n" in code


def test_the_worklists_that_keep_their_table_keep_one_pair_per_unit() -> None:
    # The cluster's lanes have run on the plain device worklist alone. The
    # forms that read the device table another way
    # (``cute_mma._grouped_table_holds_the_stored_rows``) are not given
    # them: offsets without their leading zero were (no kernel of this
    # suite binds that form with one weight matrix, so the plan's rule is
    # asked directly).
    def runs(
        *,
        grouped: dict[str, object] | None = None,
        plan: dict[str, object] | None = None,
    ) -> bool:
        worklist = SimpleNamespace(
            orientation=Tcgen05Orientation.NM,
            scheduler_mode=Tcgen05GroupedSchedulerMode.DEVICE_GROUP_SEARCH,
            device_split_sizes=True,
            static_problem_shapes=None,
            real_groups=None,
            direct_pointers=None,
            fixed_tensormaps=False,
            bounded_output_shift=False,
            worker_balance=None,
            full_coverage=None,
            d_tensormap=object(),
            mailbox_clc=False,
            a_producer_plan=None,
            source_starts=None,
            offsets_implicit_zero=False,
        )
        vars(worklist).update(grouped or {})
        pipeline = SimpleNamespace(
            row_profile=None,
            tcgen05_shared_rhs=True,
            bm=256,
            rhs_operand=SimpleNamespace(rhs_row_view=None),
            tcgen05_grouped_dual_b=False,
            tcgen05_subtile_count=1,
            rhs_rank3_worklist_store_info=None,
            n_size=512,
            tcgen05_mma_bm=256,
            tcgen05_cluster_n=2,
        )
        vars(pipeline).update(plan or {})
        return _grouped_worklist_runs_column_lanes(
            cast("Any", pipeline), cast("Any", worklist)
        )

    assert runs()
    for form in (
        {"offsets_implicit_zero": True},
        {"mailbox_clc": True},
        {"source_starts": "tcgen05_grouped_source_starts"},
        {"a_producer_plan": object()},
    ):
        assert not runs(grouped=form), form
    for form in (
        {"tcgen05_grouped_dual_b": True},
        {
            "rhs_rank3_worklist_store_info": SimpleNamespace(
                row_placement=object(), program=None, grouped_epilogue=None
            )
        },
        {"n_size": 768},
    ):
        assert not runs(plan=form), form


def test_two_pairs_without_the_fallback_are_not_rendered() -> None:
    with pytest.raises(BackendUnsupported, match="cluster_n_1"):
        _code(_config(tcgen05_fallback_cluster=False))


def test_every_pair_seed_has_its_cluster_twin() -> None:
    with gb300_target(), forbid_cuda_work():
        bound = _bind(effort="full")
        spec = bound.config_spec
        seeds = [dict(seed.config) for seed in spec.compiler_seed_configs]
        with bound.env:
            projected = [
                dict(config.config)
                for _, config in ConfigGeneration(spec).seed_flat_config_pairs()
            ]

    def clustered(config: dict[str, object]) -> bool:
        return config.get("tcgen05_fallback_cluster") is True

    def pair_of(config: dict[str, object]) -> dict[str, object]:
        pair = deepcopy(config)
        pair["tcgen05_cluster_n"] = 1
        pair.pop("tcgen05_fallback_cluster", None)
        return pair

    twins = [seed for seed in seeds if clustered(seed)]
    pairs = [
        seed
        for seed in seeds
        if not clustered(seed) and seed.get("tcgen05_cluster_m") == 2
    ]
    for seed in pairs:
        seed.pop("tcgen05_fallback_cluster", None)
    assert twins and all(seed["tcgen05_cluster_n"] == 2 for seed in twins)
    # The twins follow the seeds they copy, in their order.
    assert [pair_of(seed) for seed in twins] == [
        seed | {"tcgen05_cluster_n": 1} for seed in pairs
    ]
    assert seeds[-len(twins) :] == twins
    # The search's projection keeps each of them a 4-CTA cluster.
    kept = [config for config in projected if clustered(config)]
    assert len(kept) == len(twins)
    assert all(config["tcgen05_cluster_n"] == 2 for config in kept)


def test_a_sampled_cluster_without_the_fallback_is_a_pair() -> None:
    with gb300_target(), forbid_cuda_work():
        bound = _bind(effort="full")
        spec = bound.config_spec
        assert "tcgen05_fallback_cluster" in {
            str(item[0]) for item in spec.flat_key_layout()
        }
        with bound.env:
            sample = dict(_config().config)
            sample["tcgen05_fallback_cluster"] = False
            repair.fix_search_config(spec.tcgen05, sample)
    assert sample["tcgen05_cluster_n"] == 1
    assert sample["tcgen05_fallback_cluster"] is False


def _sm100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


def _expected(
    a: torch.Tensor, b: torch.Tensor, routing: list[int], fill: float = 0.0
) -> torch.Tensor:
    rows = a.shape[0]
    result = torch.full((rows, b.shape[1]), fill, device=a.device, dtype=a.dtype)
    product = (a.float() @ b.float()).to(a.dtype)
    for start, end in itertools.pairwise(routing):
        first, last = max(0, start), min(rows, end)
        if last > first:
            result[first:last] = product[first:last]
    return result


# Empty, overlapping and uncovered intervals; a negative prefix and an extent
# past the rows; no work at all; runs of adjacent groups that merge.
_ROUTINGS = (
    [0, 0, 1, 129, 313],
    [5, 171, 171, 9, 287],
    [-50, 363, 380, 380, 400],
    [7, 7, 7, 7, 7],
    [0, 100, 100, 201, 313],
    [0, 70, 140, 100, 313],
)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("columns", "source"), [(512, 224), (352, 224), (512, 128), (352, 128)]
)
@pytest.mark.parametrize("body", ["preferred", "fallback"])
def test_both_bodies_match_the_product_over_the_covered_rows(
    columns: int, source: int, body: str
) -> None:
    if not _sm100():
        pytest.skip("tcgen05 needs an SM100-family GPU")
    generator = torch.Generator(device=DEVICE).manual_seed(739)
    a = torch.randn(
        (313, 128), device=DEVICE, dtype=torch.bfloat16, generator=generator
    )
    b = torch.randn(
        (128, columns), device=DEVICE, dtype=torch.bfloat16, generator=generator
    )
    offsets = torch.tensor(_ROUTINGS[0], device=DEVICE, dtype=torch.int32)
    kernel = helion.kernel(
        _offset_mm,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        cute_segmented_matmul_tiling=True,
    )
    bound = kernel.bind((a, b, offsets))
    config = _config(
        64, tcgen05_ab_stages=6, tcgen05_grouped_worklist_source_m_tile=source
    )
    code = bound.to_code(config)
    # ``out = torch.zeros(...)``: the kernel zeroes the rows no group covers.
    assert "'zero_uncovered_rows': True" in code
    assert "is_preferred_cluster((4, 1, 1))" in code
    if body == "preferred":
        bound.set_config(config)
        fn = bound
    else:
        # Launched with the pair as its only cluster shape, every CTA runs
        # the fallback body.  A module of its own: PyCodeCache keys modules
        # by source text, and the rendered source's kernel keeps its launch.
        preferred = "_helion__offset_mm._helion_cute_cluster_shape = (4, 1, 1)\n"
        assert code.count(preferred) == 1
        module = PyCodeCache.load(
            code.replace(preferred, preferred.replace("(4, 1, 1)", "(2, 1, 1)"))
        )
        fn = module._offset_mm
    for routing in _ROUTINGS:
        a.normal_(generator=generator)
        b.normal_(generator=generator)
        offsets.copy_(offsets.new_tensor(routing))
        torch.testing.assert_close(
            fn(a, b, offsets), _expected(a, b, routing), rtol=3e-2, atol=3e-2
        )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_matches_the_product_with_more_units_than_4_cta_clusters() -> None:
    if not _sm100():
        pytest.skip("tcgen05 needs an SM100-family GPU")
    # 4104 rows in four ragged groups over 2048 columns: 17 row tiles of four
    # units, more than the co-resident 4-CTA clusters (36 on GB300), so the
    # pairs on the SMs left over run some of them.
    generator = torch.Generator(device=DEVICE).manual_seed(743)
    a = torch.randn(
        (4104, 256), device=DEVICE, dtype=torch.bfloat16, generator=generator
    )
    b = torch.randn(
        (256, 2048), device=DEVICE, dtype=torch.bfloat16, generator=generator
    )
    routing = [0, 1000, 1000, 2504, 4104]
    offsets = torch.tensor(routing, device=DEVICE, dtype=torch.int32)
    kernel = helion.kernel(
        grouped_gemm_jagged.fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        cute_segmented_matmul_tiling=True,
    )
    bound = kernel.bind((a, b, offsets))
    bound.set_config(_config())
    torch.testing.assert_close(
        bound(a, b, offsets), _expected(a, b, routing), rtol=3e-2, atol=3e-2
    )
    # An offset out of order splits the rows into two intervals that do not
    # merge, [0, 2000) and [1000, 4104), each with a ragged last row tile
    # (rows 1000 to 1999 are stored twice).
    routing = [0, 2000, 1000, 3000, 4104]
    offsets.copy_(offsets.new_tensor(routing))
    torch.testing.assert_close(
        bound(a, b, offsets), _expected(a, b, routing), rtol=3e-2, atol=3e-2
    )
