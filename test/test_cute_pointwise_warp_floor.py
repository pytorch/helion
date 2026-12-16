"""Tests for the CuTe whole-warp search floor on single-axis pure pointwise kernels."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_fragment import NumThreadsFragment
from helion.autotuner.config_fragment import PowerOfTwoFragment
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _cast_1d(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile].to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _cast_1d_dynamic(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile].to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _cast_1d_user_capped(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    bs = hl.register_block_size(1, 16)
    for tile in hl.tile(x.size(0), block_size=bs):
        out[tile] = x[tile].to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _cast_2d(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    for tile_m, tile_n in hl.tile(x.size()):
        out[tile_m, tile_n] = x[tile_m, tile_n].to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_sum(x: torch.Tensor) -> torch.Tensor:
    m, _n = x.size()
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = torch.sum(x[tile_m, :], dim=-1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _cast_2d_fixed_inner(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    for tile_m, tile_n in hl.tile(x.size(), block_size=[None, 8]):
        out[tile_m, tile_n] = x[tile_m, tile_n].to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _cast_2d_symbolic_fixed_outer(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    rows = hl.register_tunable("rows", PowerOfTwoFragment(1, 8, 2))
    for tile_m, tile_n in hl.tile(
        x.size(), block_size=[helion.next_power_of_2(rows), None]
    ):
        out[tile_m, tile_n] = x[tile_m, tile_n].to(torch.bfloat16)
    return out


@pytest.mark.parametrize("n", [48, 216, 3328])
def test_1d_pointwise_floors_block_size_and_threads_to_warp(n: int) -> None:
    x = torch.empty(n, dtype=torch.float32)
    with cpu_target():
        bound = cpu_bind(_cast_1d, (x,))
        spec = bound.config_spec
        bs_frag = spec.block_sizes[0]._fragment(spec)
        nt_frag = spec.num_threads[0]._fragment(spec)
        assert bs_frag.low == 32
        assert spec.default_config().config["block_sizes"] == [32]
        assert isinstance(nt_frag, EnumFragment)
        search_vals = nt_frag.search_values()
        assert search_vals is not None
        assert search_vals[0] == 0
        assert min(v for v in search_vals if v != 0) == 32
        # Explicit sub-warp values stay in ``choices`` for user seeds/overrides.
        assert 4 in nt_frag.choices

        cg = ConfigGeneration(spec)
        for _ in range(32):
            cfg = cg.unflatten(cg.random_flat())
            bs = cfg.config["block_sizes"][0]
            nt = (cfg.config.get("num_threads") or [0])[0]
            assert bs >= 32
            assert nt == 0 or nt >= 32

        # Explicit user sub-warp config still compiles (min_size untouched).
        sub_code = bound.to_triton_code(helion.Config(block_sizes=[4], num_threads=[4]))
        assert "block=(4, 1, 1)" in sub_code


def test_1d_pointwise_subwarp_extents_are_untouched() -> None:
    with cpu_target():
        for n in (1, 8, 16, 28, 32):
            bound = cpu_bind(_cast_1d, (torch.empty(n, dtype=torch.float32),))
            spec = bound.config_spec
            assert spec.block_sizes[0]._fragment(spec).low == 1
            assert isinstance(spec.num_threads[0]._fragment(spec), NumThreadsFragment)


def test_1d_pointwise_overrides_and_user_seeds_still_work() -> None:
    x = torch.empty(216, dtype=torch.float32)
    with cpu_target():
        bound = cpu_bind(_cast_1d, (x,))
        spec = bound.config_spec
        # User seed with explicit sub-warp num_threads round-trips untouched.
        cg = ConfigGeneration(spec)
        user_seed = helion.Config(block_sizes=[128], num_threads=[8])
        pairs = cg.user_seed_flat_config_pairs([user_seed])
        assert len(pairs) == 1
        assert pairs[0][1].config["num_threads"] == [8]

        # Overrides below the warp floor (list, scalar, tuple, or nested)
        # remain valid and compile cleanly.
        for override_bs in ([16], 16, (16,), [[16]]):
            cg_ov = ConfigGeneration(spec, overrides={"block_sizes": override_bs})
            layered = cg_ov.layer_overrides(
                helion.Config(block_sizes=[128], num_threads=[32])
            )
            assert layered.config["block_sizes"] == [16]
            assert layered.config["num_threads"] == [16]
            assert "@cute.kernel" in bound.to_triton_code(layered)
            for _ in range(8):
                cfg = cg_ov.unflatten(cg_ov.random_flat())
                assert cfg.config["block_sizes"] == [16]
                nt = (cfg.config.get("num_threads") or [0])[0]
                assert nt <= 16
            assert "@cute.kernel" in bound.to_triton_code(cfg)

        # Explicit num_threads override is not silently rewritten.
        cg_both = ConfigGeneration(
            spec, overrides={"block_sizes": [16], "num_threads": [64]}
        )
        cfg_both = cg_both.unflatten(cg_both.random_flat())
        assert cfg_both.config["block_sizes"] == [16]
        assert cfg_both.config["num_threads"] == [64]


def test_1d_pointwise_dynamic_and_user_capped_bounds() -> None:
    with cpu_target():
        bound_dyn = cpu_bind(_cast_1d_dynamic, (torch.empty(216, dtype=torch.float32),))
        spec_dyn = bound_dyn.config_spec
        assert spec_dyn.block_sizes[0]._fragment(spec_dyn).low == 32
        assert isinstance(spec_dyn.num_threads[0]._fragment(spec_dyn), EnumFragment)

        bound_dyn_small = cpu_bind(
            _cast_1d_dynamic, (torch.empty(8, dtype=torch.float32),)
        )
        spec_dyn_small = bound_dyn_small.config_spec
        assert spec_dyn_small.block_sizes[0]._fragment(spec_dyn_small).low == 1
        assert isinstance(
            spec_dyn_small.num_threads[0]._fragment(spec_dyn_small), NumThreadsFragment
        )

        bound_cap = cpu_bind(
            _cast_1d_user_capped, (torch.empty(216, dtype=torch.float32),)
        )
        spec_cap = bound_cap.config_spec
        assert spec_cap.block_sizes[0]._fragment(spec_cap).low == 1
        assert spec_cap.block_sizes[0]._fragment(spec_cap).high == 16
        assert isinstance(
            spec_cap.num_threads[0]._fragment(spec_cap), NumThreadsFragment
        )


def test_non_1d_or_non_pointwise_kernels_are_not_floored() -> None:
    with cpu_target():
        bound_2d = cpu_bind(_cast_2d, (torch.empty(64, 64, dtype=torch.float32),))
        spec_2d = bound_2d.config_spec
        assert all(
            isinstance(nt._fragment(spec_2d), NumThreadsFragment)
            for nt in spec_2d.num_threads
        )

        bound_red = cpu_bind(_row_sum, (torch.empty(64, 64, dtype=torch.float32),))
        spec_red = bound_red.config_spec
        assert all(
            isinstance(nt._fragment(spec_red), NumThreadsFragment)
            for nt in spec_red.num_threads
        )

        bound_fixed = cpu_bind(
            _cast_2d_fixed_inner, (torch.empty(256, 8, dtype=torch.float32),)
        )
        spec_fixed = bound_fixed.config_spec
        assert spec_fixed.block_sizes[0]._fragment(spec_fixed).low < 32
        assert isinstance(
            spec_fixed.num_threads[0]._fragment(spec_fixed), NumThreadsFragment
        )

        bound_sym = cpu_bind(
            _cast_2d_symbolic_fixed_outer,
            (torch.empty(8, 256, dtype=torch.float32),),
        )
        spec_sym = bound_sym.config_spec
        assert spec_sym.pointwise_facts
        assert spec_sym.cute_tile_symbolic_fixed_blocks
        assert spec_sym.block_sizes[0]._fragment(spec_sym).low < 32
        assert isinstance(
            spec_sym.num_threads[0]._fragment(spec_sym), NumThreadsFragment
        )
