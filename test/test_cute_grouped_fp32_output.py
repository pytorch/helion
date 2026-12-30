from __future__ import annotations

import ast
from unittest.mock import patch

import pytest
import torch

from test.cute_population_contracts import _target

import helion
from helion._compiler.cute.autotune.heuristics import cute as heuristics
from helion._compiler.cute.tcgen05_config import surface
from helion._compiler.cute.tcgen05_constants import tcgen05_grouped_worklist_smem_bytes
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_codegen import with_index_type
from helion._testing.cute_grouped_gemm import _grouped_fp32_output
from helion.exc import BackendUnsupported
from helion.exc import InvalidConfig

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@skipUnlessBackends(["cute"])
def test_grouped_fp32_output_uses_worklist_and_charges_wider_ring(
    dtype: torch.dtype,
) -> None:
    args = (
        torch.empty((640, 128), dtype=dtype),
        torch.empty((4, 256, 128), dtype=dtype),
        torch.tensor([0, 0, 1, 129, 640], dtype=torch.int32),
    )
    with _target(), mock_cuda_unavailable():
        bound = cpu_bind(_grouped_fp32_output, args)
        facts = bound.config_spec._cute_tcgen05_config.grouped_worklist_smem_facts
        assert facts is not None and facts.output_dtype_bytes == 4
        config = helion.Config(
            block_sizes=[256, 128, 64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=5,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_num_epi_warps=4,
            tcgen05_grouped_mode="worklist_nm",
            tcgen05_grouped_worklist_source_m_tile=32,
        )
        source = bound.to_code(config)
    ast.parse(source)
    assert "tcgen05_grouped_static_persistent" in source
    assert "cutlass.Float32" in source
    assert "tcgen05_grouped_d_tensormap" in source


def test_fp32_grouped_output_ring_exceeds_the_old_bf16_capacity_boundary() -> None:
    arguments = {
        "group_count": 8,
        "device_split_sizes": True,
        "sched_stage_count": 1,
        "bm": 256,
        "bn": 224,
        "bk": 64,
        "dtype_bytes": 2,
        "ab_stages": 7,
        "acc_stages": 2,
        "c_stages": 2,
        "cluster_m": 2,
    }
    bf16 = tcgen05_grouped_worklist_smem_bytes(**arguments)
    fp32 = tcgen05_grouped_worklist_smem_bytes(**arguments, output_dtype_bytes=4)
    assert bf16 == 227 * 1024 - 252
    assert fp32 == bf16 + 16 * 1024


def _refused_at_normalization(
    spec: helion.autotuner.ConfigSpec, seed: helion.Config
) -> bool:
    try:
        spec.normalize(helion.Config.from_dict(dict(seed.config)))
    except InvalidConfig:
        return True
    return False


@pytest.mark.parametrize("rows", [128, 256])
def test_fp32_output_lists_no_seed_past_its_footprint(rows: int) -> None:
    """The worklist's seed families are ranked for the operands, and their
    deepest candidate, the CTA pair of source tile 224 at seven stages, fills
    the device's shared memory with a 16-bit output (the test above). An FP32
    output of the same operands takes 16 KiB more, and normalization refuses
    that ring by name. Eight groups of 512 columns over 512 of reduction had
    two such seeds among theirs, the seven-stage pair at their head: neither
    is listed, at 128 rows, where the worklist's tile is reopened, or at 256,
    and every seed that is listed normalizes. The pair that led the list is
    listed at six stages, as normalization repaired it for the default, and
    compiles as a worklist. A 256-row buffer has it promoted, so its default
    is the config it was; a 128-row buffer has it for a seed alone, and its
    default is the tile that it runs without the worklist."""
    pair = {
        "block_sizes": [256, 128, 64],
        "tcgen05_grouped_mode": "worklist_nm",
        "tcgen05_cluster_m": 2,
        "tcgen05_grouped_worklist_source_m_tile": 224,
    }
    args = (
        torch.empty((rows, 512), dtype=torch.bfloat16),
        torch.empty((8, 512, 512), dtype=torch.bfloat16),
        torch.arange(9, dtype=torch.int64) * (rows // 8),
    )
    with _target(), mock_cuda_unavailable():
        bound = cpu_bind(with_index_type(_grouped_fp32_output), args)
        spec = bound.config_spec
        seeds = spec.compiler_seed_configs
        assert seeds
        assert not any(_refused_at_normalization(spec, seed) for seed in seeds)
        with pytest.raises(InvalidConfig, match="per-CTA SMEM footprint"):
            spec.normalize(helion.Config.from_dict({**pair, "tcgen05_ab_stages": 7}))
        six = {**pair, "tcgen05_ab_stages": 6}
        default = spec.default_config()
        assert all(seeds[0].config.get(key) == value for key, value in six.items())
        promoted = rows == 256
        assert spec.tcgen05.grouped_offset_m_pair_reopened is not promoted
        assert (spec.compiler_default_config == seeds[0]) is promoted
        assert (default.get("tcgen05_grouped_mode") == "worklist_nm") is promoted
        leading = default if promoted else seeds[0]
        assert "tcgen05_grouped_static_persistent" in bound.to_code(leading)
        # The families as they were ranked, without the footprint.
        with patch.object(
            heuristics,
            "_grouped_worklist_families_within_footprint",
            lambda spec, families, preferred: (list(families), preferred),
        ):
            ranked = cpu_bind(with_index_type(_grouped_fp32_output), args).config_spec
        before = ranked.compiler_seed_configs
        refused = [seed for seed in before if _refused_at_normalization(ranked, seed)]
        assert len(refused) == 2 and refused[0] == before[0]
        assert all(
            before[0].config.get(key) == value
            for key, value in {**pair, "tcgen05_ab_stages": 7}.items()
        )
        assert not any(seed in seeds for seed in refused)
        assert ranked.default_config() == default
        assert len(before) == len(seeds)


def test_footprint_filter_lists_a_refused_leading_seed_as_it_is_repaired() -> None:
    """The seed that leads the ranking is the one a bind's default is
    promoted from, and normalization repairs a default: a leading seed whose
    ring the footprint refuses was the default at the deepest ring that
    fits. The filter lists it that way in its place, whatever follows it in
    its family, and drops every other refused candidate; a preferred seed
    that is refused is returned repaired."""
    args = (
        torch.empty((256, 512), dtype=torch.bfloat16),
        torch.empty((8, 512, 512), dtype=torch.bfloat16),
        torch.arange(9, dtype=torch.int64) * 32,
    )

    def pair(source: int, stages: int) -> helion.Config:
        return helion.Config.from_dict(
            {
                "block_sizes": [256, 128, 64],
                "pid_type": "persistent_interleaved",
                "tcgen05_grouped_mode": "worklist_nm",
                "tcgen05_cluster_m": 2,
                "tcgen05_cluster_n": 1,
                "tcgen05_grouped_worklist_source_m_tile": source,
                "tcgen05_ab_stages": stages,
                "tcgen05_acc_stages": 2,
                "tcgen05_c_stages": 2,
            }
        )

    within = heuristics._grouped_worklist_families_within_footprint
    with _target(), mock_cuda_unavailable():
        spec = cpu_bind(_grouped_fp32_output, args).config_spec
        assert _refused_at_normalization(spec, pair(224, 7))
        assert not _refused_at_normalization(spec, pair(224, 6))
        assert not _refused_at_normalization(spec, pair(128, 5))
        # No preferred seed: the first candidate of the first family leads.
        families = [[pair(224, 7), pair(128, 5), pair(224, 6)], [pair(256, 7)]]
        assert _refused_at_normalization(spec, pair(256, 7))
        assert within(spec, families, None) == (
            [[pair(224, 6), pair(128, 5)], []],
            None,
        )
        # A preferred seed leads from wherever it stands.
        families = [[pair(128, 5), pair(224, 7)], [pair(256, 7), pair(224, 5)]]
        assert within(spec, families, pair(224, 7)) == (
            [[pair(128, 5), pair(224, 6)], [pair(224, 5)]],
            pair(224, 6),
        )
        # A leading seed that fits stays, and so does the preferred seed.
        families = [[pair(128, 5), pair(224, 7)]]
        assert within(spec, families, pair(128, 5)) == ([[pair(128, 5)]], pair(128, 5))
        # With the tables of 8,000 groups beside it no ring of the leading
        # seed fits, the three stages that normalization gives it included:
        # it is dropped like any other candidate, and no seed is preferred.
        many = cpu_bind(_grouped_fp32_output, _one_row_groups(256, 8000)).config_spec
        assert not _refused_at_normalization(many, pair(224, 3))
        assert within(many, [[pair(224, 7), pair(128, 5)]], None) == ([[]], None)
        families = [[pair(128, 5), pair(224, 7)], [pair(224, 5)]]
        assert within(many, families, pair(224, 7)) == ([[], []], None)


def test_the_default_ring_fits_as_ptxas_lays_it_out() -> None:
    """With the six stages of 736 groups, the arrays of 737 groups end 4 bytes past the
    232,448 of a CTA. Placed in the order of their allocation, they would fit exactly:
    six stages were the default, which ptxas refused."""
    with _target(), mock_cuda_unavailable():
        stages = [
            cpu_bind(
                with_index_type(_grouped_fp32_output), _one_row_groups(256, groups)
            )
            .config_spec.default_config()
            .config["tcgen05_ab_stages"]
            for groups in (736, 737)
        ]
    assert stages == [6, 5]


def _one_row_groups(
    rows: int, groups: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``groups`` groups of a 128-column contraction over 64, one row each
    until the ``rows`` packed rows run out."""
    return (
        torch.empty((rows, 64), dtype=torch.bfloat16),
        torch.empty((groups, 128, 64), dtype=torch.bfloat16),
        torch.arange(groups + 1, dtype=torch.int64).clamp_max(rows),
    )


@pytest.mark.parametrize("rows", [128, 256])
@pytest.mark.parametrize("groups", [5344, 5345, 8000, 12288])
def test_groups_whose_tables_leave_no_ring_get_no_worklist_default(
    rows: int, groups: int
) -> None:
    """A device worklist keeps two tables of its groups in shared memory, 20
    bytes a group, beside its rings. The pair that leads the ranking of this
    bind asks for seven stages. With an FP32 output its ring of three
    stages, the one normalization gives a config it admits no ring of and
    does not judge, fits beside the tables of 5,344 groups and of no more:
    the code generator refused it, and it was the default of a 256-row bind
    of more groups. The families of such a bind rank no seed. Its default is
    the one it has without the worklist, which compiles, and at 128 rows its
    tile is not reopened: the bind is what it is without the offer. (Up to
    5,344 groups the pair leads the seeds at three stages and compiles: the
    promoted default of a 256-row bind, a seed alone at 128 rows.) With
    5,345 and with 8,000 groups the other seed builders still list worklists
    that fit, and a 256-row bind keeps them for its searches; with 12,288
    the two tables alone take 245,760 bytes of the 232,448 and no worklist
    seed is left."""
    three = {
        "block_sizes": [256, 128, 64],
        "pid_type": "persistent_interleaved",
        "tcgen05_grouped_mode": "worklist_nm",
        "tcgen05_cluster_m": 2,
        "tcgen05_cluster_n": 1,
        "tcgen05_grouped_worklist_source_m_tile": 224,
        "tcgen05_ab_stages": 3,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
    }
    args = _one_row_groups(rows, groups)
    ranked = groups <= 5344
    with _target(), mock_cuda_unavailable():
        bound = cpu_bind(with_index_type(_grouped_fp32_output), args)
        spec = bound.config_spec
        state = spec.tcgen05
        seeds = spec.compiler_seed_configs
        worklists = [
            seed for seed in seeds if seed.get("tcgen05_grouped_mode") == "worklist_nm"
        ]
        assert not any(_refused_at_normalization(spec, seed) for seed in worklists)
        default = spec.default_config()
        assert state.grouped_offset_m_pair_reopened == (ranked and rows == 128)
        if ranked:
            assert all(
                seeds[0].config.get(key) == value for key, value in three.items()
            )
            promoted = rows == 256
            assert (spec.compiler_default_config == seeds[0]) is promoted
            assert (default.get("tcgen05_grouped_mode") == "worklist_nm") is promoted
            leading = default if promoted else seeds[0]
            assert "tcgen05_grouped_static_persistent" in bound.to_code(leading)
            return
        assert default.get("tcgen05_grouped_mode") is None
        assert "tcgen05_grouped_static_persistent" not in bound.to_code(default)
        # The pair at three stages, given explicitly, is refused where its
        # code is generated.
        with pytest.raises(BackendUnsupported, match="exceeding the 232448-byte"):
            bound.to_code(spec.normalized_config(helion.Config.from_dict(three)))
        if rows == 128:
            assert worklists == []
            with patch.object(surface, "expose_grouped_offset_m_pair"):
                closed = cpu_bind(
                    with_index_type(_grouped_fp32_output), args
                ).config_spec
            assert closed.compiler_seed_configs == seeds
            assert closed.default_config() == default
            assert [
                (block.min_size, block.max_size) for block in closed.block_sizes
            ] == [(block.min_size, block.max_size) for block in spec.block_sizes]
            return
        assert not state.grouped_worklist_seed_ranked
        assert bool(worklists) == (groups < 12288)
        if worklists:
            code = bound.to_code(worklists[0])
            assert "tcgen05_grouped_static_persistent" in code


def test_seed_builder_that_raises_leaves_the_tile_closed() -> None:
    """The pair is offered to a 128-row bind where its families rank a seed,
    which runs the family builders while the bind's facts are registered.
    A builder that raises there is answered as the registry answers one that
    raises while the seeds are generated: the bind is made, it is left
    without the worklist's seeds, and its tile stays closed, so that the
    bind is what it is without the offer."""
    args = (
        torch.empty((128, 512), dtype=torch.bfloat16),
        torch.empty((8, 512, 512), dtype=torch.bfloat16),
        torch.arange(9, dtype=torch.int64) * 16,
    )
    with _target(), mock_cuda_unavailable():
        offered = cpu_bind(with_index_type(_grouped_fp32_output), args).config_spec
        assert offered.tcgen05.grouped_offset_m_pair_reopened
        leading = offered.compiler_seed_configs[0]
        assert leading["tcgen05_grouped_mode"] == "worklist_nm"
        with patch.object(
            heuristics,
            "_tcgen05_grouped_worklist_seed_family",
            side_effect=RuntimeError("a seed builder that raises"),
        ):
            spec = cpu_bind(with_index_type(_grouped_fp32_output), args).config_spec
        assert not spec.tcgen05.grouped_offset_m_pair_reopened
        with patch.object(surface, "expose_grouped_offset_m_pair"):
            closed = cpu_bind(with_index_type(_grouped_fp32_output), args).config_spec
        assert spec.compiler_seed_configs == closed.compiler_seed_configs
        assert spec.default_config() == closed.default_config()
        assert spec.default_config().get("tcgen05_grouped_mode") is None
        assert [(block.min_size, block.max_size) for block in spec.block_sizes] == [
            (block.min_size, block.max_size) for block in closed.block_sizes
        ]


def test_fp32_output_with_a_tensor_out_of_reach_keeps_its_list() -> None:
    """An explicit Int32 bind with rows outside its reach keeps the
    worklist plan it had (the generic lowering would address the tensor
    outside its storage): 256 rows that lie 2**24 elements apart are not
    compact, so the planner refuses the promoted default, and the bind's
    seeds are the ones the families ranked, the two that the footprint
    refuses among them."""
    meta = torch.device("meta")
    args = (
        torch.empty_strided(
            (256, 512), (1 << 24, 1), dtype=torch.bfloat16, device=meta
        ),
        torch.empty((8, 512, 512), dtype=torch.bfloat16, device=meta),
        torch.arange(9, dtype=torch.int64, device=meta) * 32,
    )
    kernel = with_index_type(_grouped_fp32_output)
    with _target(), mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        assert bound.env.index_dtype == torch.int32
        spec = bound.config_spec
        seeds = spec.compiler_seed_configs
        assert sum(_refused_at_normalization(spec, seed) for seed in seeds) == 2
        default = spec.default_config()
        assert default["tcgen05_grouped_mode"] == "worklist_nm"
        with pytest.raises(BackendUnsupported, match="contiguous_a_packed"):
            bound.to_code(default)
        with patch.object(
            heuristics,
            "_grouped_worklist_families_within_footprint",
            lambda spec, families, preferred: (list(families), preferred),
        ):
            ranked = cpu_bind(kernel, args).config_spec
        assert ranked.compiler_seed_configs == seeds
        assert ranked.default_config() == default


def test_fp32_output_whose_layout_no_schedule_reads_keeps_its_list() -> None:
    """A bind whose layout no worklist schedule reads keeps the seeds it had
    as well, ranked as they were (``cute_mma.worklist_schedule_reads_layout``:
    under unsigned row indices no schedule reads a layout, and each worklist
    config of the bind is refused where it is compiled). The 256-row
    control's seeds are the ones the families ranked, the two that the
    footprint refuses among them and the seven-stage pair at their head."""
    args = (
        torch.empty((256, 512), dtype=torch.bfloat16),
        torch.empty((8, 512, 512), dtype=torch.bfloat16),
        torch.arange(9, dtype=torch.int64) * 32,
    )
    kernel = with_index_type(_grouped_fp32_output, torch.uint32)
    with _target(), mock_cuda_unavailable():
        spec = cpu_bind(kernel, args).config_spec
        seeds = spec.compiler_seed_configs
        refused = [seed for seed in seeds if _refused_at_normalization(spec, seed)]
        assert len(refused) == 2 and refused[0] == seeds[0]
        assert seeds[0]["tcgen05_cluster_m"] == 2 and seeds[0]["tcgen05_ab_stages"] == 7
        with patch.object(
            heuristics,
            "_grouped_worklist_families_within_footprint",
            lambda spec, families, preferred: (list(families), preferred),
        ):
            ranked = cpu_bind(kernel, args).config_spec
        assert ranked.compiler_seed_configs == seeds
        assert ranked.default_config() == spec.default_config()
