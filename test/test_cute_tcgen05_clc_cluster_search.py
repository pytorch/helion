"""CPU checks of the CLC-persistent 4-CTA cluster on the search surface.

The plain CLC seed's 2x2 twin (``tcgen05_cluster_n=2`` on the
``role_local_with_scheduler`` pipeline, Quack's dynamic-persistent 2x2) must
reach the search as CLC: the search's CLC candidate gate used to take the
full-tile family's 2x1 aux-TMA gate, which projected every 4-CTA CLC config
onto the static schedule.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

from helion._compiler.cute import target_facts
from helion._compiler.cute.tcgen05_config import repair
from helion._compiler.cute.tcgen05_config import surface
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import bf16_mm_args
from helion._testing.cute_dense_tcgen05 import bias_mm_into
from helion._testing.cute_dense_tcgen05 import bind_bf16_mm
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import plain_mm_into
from helion._testing.cute_dense_tcgen05 import promoted_bias_mm_into
from helion.autotuner.config_generation import ConfigGeneration

if TYPE_CHECKING:
    import helion

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@pytest.mark.parametrize(
    "shape",
    [
        (8192, 8192, 8192),
        # (the transposed lowering of the 4096x50264x2048 RR product: an M
        # edge on 256-row pairs)
        (50264, 4096, 2048),
    ],
)
def test_the_clc_2x2_seed_reaches_the_search_as_clc(
    shape: tuple[int, int, int],
) -> None:
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated(bf16_mm_args(*shape, rhs_k_major=False))
        spec = bound.config_spec
        with bound.env:
            gen = ConfigGeneration(spec)
            projected = [
                dict(config.config) for _, config in gen.seed_flat_config_pairs()
            ]
        clc_2x2 = [
            config
            for config in projected
            if config.get("tcgen05_persistence_model") == "clc_persistent"
            and config.get("tcgen05_cluster_n") == 2
        ]
        assert clc_2x2
        # a sampled CLC 2x2 config keeps its schedule through the search repair
        sample = dict(clc_2x2[0])
        repair.fix_search_config(spec._cute_tcgen05_config, sample)
        assert sample["tcgen05_persistence_model"] == "clc_persistent"
        assert sample["tcgen05_cluster_n"] == 2


@pytest.mark.parametrize(
    "shape",
    [
        (8192, 8192, 8192),
        # a K tail (8152 = 127 x 64 + 24): the edge K-tail family
        (8192, 8192, 8152),
    ],
)
def test_the_m_paired_2x2_seed_keeps_static_projection_unless_fallback(
    shape: tuple[int, int, int],
) -> None:
    # Non-fallback M-paired 512-row 2x2 seeds (and every K-tail seed) keep
    # their static projection; over whole K, a fallback-cluster 2x2 M-paired
    # seed reaches the search as CLC so fallback pairs load-balance dynamically.
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated(bf16_mm_args(*shape, rhs_k_major=False))
        spec = bound.config_spec
        with bound.env:
            gen = ConfigGeneration(spec)
            projected = [
                dict(config.config) for _, config in gen.seed_flat_config_pairs()
            ]
        m_paired_2x2 = [
            config
            for config in projected
            if config["block_sizes"][0] == 512 and config.get("tcgen05_cluster_n") == 2
        ]
        assert m_paired_2x2
        if shape[2] % 64 != 0:
            assert all(
                config["tcgen05_persistence_model"] == "static_persistent"
                for config in m_paired_2x2
            )
        else:
            non_fb = [c for c in m_paired_2x2 if not c.get("tcgen05_fallback_cluster")]
            assert non_fb
            assert all(
                config["tcgen05_persistence_model"] == "static_persistent"
                for config in non_fb
            )
            assert any(
                config.get("tcgen05_fallback_cluster") is True
                and config["tcgen05_persistence_model"] == "clc_persistent"
                for config in m_paired_2x2
            )


@pytest.mark.parametrize(
    "kernel", [bias_mm_into, promoted_bias_mm_into], ids=["bias", "promoted_bias"]
)
def test_a_row_bias_gemm_searches_the_clc_schedule(kernel: helion.Kernel) -> None:
    # The epilogue loads a row bias itself, per subtile, so the kernel has no
    # producer warp to feed: it takes the plain family's CLC schedule (a
    # scheduler warp, no C-input warp), which its search used to leave out.
    # bf16 8192^3 + bias + relu on GB300, of Quack's dynamic-persistent GEMM,
    # interleaved: 0.985 on the best static pair schedule, 0.987 to 0.997 on
    # the CLC pairs two cold searches selected.
    with gb300_target(), forbid_cuda_work():
        a, b, out = bf16_mm_args(8192, 8192, 8192, rhs_k_major=False)
        bias = torch.empty(8192, dtype=torch.bfloat16)
        bound = kernel._bind_isolated((a, b, bias, out))
        spec = bound.config_spec
        state = spec._cute_tcgen05_config
        assert state.aux_kernel_detected
        assert not state.exact_shape_aux_kernel_detected
        assert surface._plain_clc_persistence_search_enabled(state)
        with bound.env:
            gen = ConfigGeneration(spec)
            projected = [
                dict(config.config) for _, config in gen.seed_flat_config_pairs()
            ]
        clc = [
            config
            for config in projected
            if config.get("tcgen05_persistence_model") == "clc_persistent"
        ]
        # the 2x1 pair, its deep-ring twin and the 2x2 cluster
        assert {config.get("tcgen05_cluster_n", 1) for config in clc} == {1, 2}
        assert {tuple(config["block_sizes"]) for config in clc} >= {
            (256, 256, 128),
            (256, 256, 64),
        }
        for config in clc:
            assert config["tcgen05_strategy"] == "role_local_with_scheduler"
            assert config["tcgen05_warp_spec_scheduler_warps"] == 1
            assert config["tcgen05_warp_spec_c_input_warps"] == 0
            assert config["indexing"] == ["tensor_descriptor"] * spec.indexing.length
            # a sampled CLC config keeps its schedule through the search repair
            sample = {
                key: [*value] if isinstance(value, list) else value
                for key, value in config.items()
            }
            repair.fix_search_config(state, sample)
            assert sample["tcgen05_persistence_model"] == "clc_persistent"
        # no repaired sample runs the CLC schedule beside a C-input warp
        sample = {**clc[0], "tcgen05_warp_spec_c_input_warps": 1}
        spec.normalize(sample, _fix_invalid=True)
        assert (
            sample["tcgen05_persistence_model"] == "static_persistent"
            or sample["tcgen05_warp_spec_c_input_warps"] == 0
        )


@pytest.mark.parametrize(
    "shape",
    [(5000, 4096, 1000), (4096, 4096, 1000)],
    ids=["m_edge_k_tail", "k_tail"],
)
def test_a_row_bias_gemm_of_the_edge_k_tail_family_keeps_its_edge_schedule(
    shape: tuple[int, int, int],
) -> None:
    # The search projects an aux epilogue of the output-edge + K-tail family
    # onto its edge schedule, CLC samples included, so such a kernel gets
    # neither the plain family's CLC surface nor its seeds (they would all
    # reach the search static).
    with gb300_target(), forbid_cuda_work():
        a, b, out = bf16_mm_args(*shape, rhs_k_major=False)
        bias = torch.empty(shape[1], dtype=torch.bfloat16)
        spec = bias_mm_into._bind_isolated((a, b, bias, out)).config_spec
        state = spec._cute_tcgen05_config
        constraints = state.cluster_m2_search_constraints
        assert constraints is not None and constraints.allow_edge_k_tail_family
        assert not surface._plain_clc_persistence_search_enabled(state)
        assert "tcgen05_persistence_model" not in {
            key for key, _count, _is_sequence in spec.flat_key_layout()
        }
        assert not any(
            seed.config.get("tcgen05_persistence_model") == "clc_persistent"
            for seed in spec.compiler_seed_configs
        )


@pytest.mark.parametrize(
    "shape", [(4096, 5000, 512), (5000, 4096, 512)], ids=["n_edge", "m_edge"]
)
def test_a_row_bias_gemm_over_ragged_pair_tiles_gets_no_256_row_clc_seed(
    shape: tuple[int, int, int],
) -> None:
    # Whole K steps and an output edge: unlike the edge + K-tail family the
    # kernel searches the CLC schedule, but the search projects a 256-row
    # CLC sample of an aux epilogue with an edge tile onto the static edge
    # schedule, so the plain CLC pair seed, its deep-ring twin, the 2x2 seed
    # and its fallback twin would all reach it static and are not planted.
    # A plain GEMM over the same tiles keeps them.
    def clc_256(kernel: helion.Kernel) -> list[tuple[int, ...]]:
        spec = bind_bf16_mm(kernel, shape).config_spec
        assert surface._plain_clc_persistence_search_enabled(spec._cute_tcgen05_config)
        return [
            tuple(seed.config["block_sizes"])
            for seed in spec.autotune_seed_configs()
            if seed.config.get("tcgen05_persistence_model") == "clc_persistent"
            and seed.config["block_sizes"][0] == 256
        ]

    with gb300_target(), forbid_cuda_work():
        assert clc_256(bias_mm_into) == []
        assert (256, 256, 128) in clc_256(plain_mm_into)


@pytest.mark.parametrize(
    ("n", "k", "l2_mib", "grouping"),
    [
        (8192, 8192, 129, 8),
        (8192, 1024, 129, 32),
        (8192, 8192, 516, 32),
        (4096, 8192, 129, 4),
    ],
    ids=["a_quarter_of_l2", "32_at_most", "larger_l2", "short_n"],
)
def test_a_group_of_m_tiles_takes_a_quarter_of_l2(
    n: int, k: int, l2_mib: int, grouping: int
) -> None:
    for kernel in (plain_mm_into, bias_mm_into):
        with (
            gb300_target(),
            forbid_cuda_work(),
            patch.object(target_facts, "l2_bytes", return_value=l2_mib << 20),
        ):
            a, b, out = bf16_mm_args(8192, n, k, rhs_k_major=False)
            args = (
                (a, b, out)
                if kernel is plain_mm_into
                else (a, b, torch.empty(n, dtype=torch.bfloat16), out)
            )
            spec = kernel._bind_isolated(args).config_spec
            default = spec.default_config().config
            clc = [
                seed.config
                for seed in spec.compiler_seed_configs
                if seed.config.get("tcgen05_persistence_model") == "clc_persistent"
                and seed.config.get("tcgen05_cluster_n", 1) == 1
                and seed.config["block_sizes"][0] == 256
                and not seed.config.get("tcgen05_fallback_cluster")
            ]
            assert {
                (seed["block_sizes"][2], seed["l2_groupings"][0]) for seed in clc
            } == {(bk, grouping) for bk in (128, 64)}
            assert default["block_sizes"][:2] == [256, 256]
            if n == 8192:
                assert default["l2_groupings"] == [grouping]
