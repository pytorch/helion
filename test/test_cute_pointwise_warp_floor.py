"""Tests for the CuTe whole-warp search floor on single-axis pure pointwise kernels."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_dense_tcgen05 import gb300_target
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
def _add_row(x: torch.Tensor, row: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    for tile_m, tile_n in hl.tile(x.size()):
        out[tile_m, tile_n] = (x[tile_m, tile_n] + row[tile_n]).to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _cast_into(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_m, tile_n in hl.tile(x.size()):
        out[tile_m, tile_n] = x[tile_m, tile_n].to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scale_in_a_loop(x: torch.Tensor, out: torch.Tensor) -> None:
    m, n, k = x.size()
    for tile_m, tile_n in hl.tile([m, n]):
        for tile_k in hl.tile(k, block_size=4):
            out[tile_m, tile_n, tile_k] = x[tile_m, tile_n, tile_k] * 2


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _repeat_columns(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_m in hl.tile(x.size(0)):
        out[tile_m, :] = torch.repeat_interleave(x[tile_m, :], 2, dim=1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _split_columns(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_b, tile_m in hl.tile([x.size(0), x.size(1)]):
        out[tile_b, tile_m, :, :] = x[tile_b, tile_m, :].reshape(tile_b, tile_m, 8, 2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scale_rows_by_index(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_m, tile_n in hl.tile(x.size()):
        out[tile_m, tile_n] = x[tile_m, tile_n] * tile_m.index.reshape(tile_m, 1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_in_place(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_m, tile_n in hl.tile(x.size()):
        value = x[tile_m, tile_n].to(torch.float32) + out[tile_m, tile_n]
        out[tile_m, tile_n] = value.to(out.dtype)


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
        assert spec.autotune_reference_config().config["block_sizes"] == [32]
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


@pytest.mark.parametrize(
    ("shape", "blocks", "threads"),
    [
        # The first seed, whose CTAs outnumber the SMs.
        ((7962624,), [2048], [256]),
        # It would reach 24 SMs here, and 288 CTAs of 512 elements fill all.
        ((147456,), [512], [128]),
        # Tiles of one row have too few threads.
        ((100000, 3), [512, 4], [64, 4]),
        ((4096, 768), [1, 1024], [0, 256]),
        # Too short for 128 threads.
        ((64,), [32], None),
    ],
)
def test_untuned_pointwise_default_fills_the_device(
    shape: tuple[int, ...], blocks: list[int], threads: list[int] | None
) -> None:
    kernel = _cast_1d if len(shape) == 1 else _add_row
    args = [torch.empty(shape)]
    if len(shape) == 2:
        args.append(torch.empty(shape[1]))
    with gb300_target():
        spec = cpu_bind(kernel, tuple(args)).config_spec
        config = spec.default_config().config
        assert config["block_sizes"] == blocks
        assert config.get("num_threads") == threads
        # A search starts from the same seeds and keeps its reference.
        tuned = helion.kernel(
            kernel.fn, backend="cute", static_shapes=True, autotune_effort="quick"
        )
        assert cpu_bind(tuned, tuple(args)).config_spec.compiler_default_config is None


def test_untuned_pointwise_default_stores_whole_sectors() -> None:
    # Packets along x, whose threads would each store into another 32-byte
    # sector of an output that is contiguous along the other axis:
    #
    #     block_sizes=[1, 1024], num_threads=[0, 256]
    x = torch.empty(4096, 1024)
    rows = torch.empty_like(x, dtype=torch.bfloat16)
    columns = torch.empty(1024, 4096, dtype=torch.bfloat16).T
    with gb300_target():
        for args, blocks, threads in (
            ((x, rows), [1, 1024], [0, 256]),
            ((x, columns), [64, 64], [32, 8]),
            # No seed stores whole sectors: the threads are all on the columns.
            ((x[:197, :768], columns[:197, :768]), [32, 32], None),
        ):
            bound = cpu_bind(_cast_into, args)
            config = bound.config_spec.default_config()
            assert config.config["block_sizes"] == blocks
            assert config.config.get("num_threads") == threads
            assert "@cute.kernel" in bound.to_code(config)


def test_untuned_pointwise_default_of_a_tile_around_a_loop() -> None:
    # The packets of a seed have an entry for the loop inside the tile too.
    x = torch.empty(4096, 512, 8)
    with gb300_target():
        bound = cpu_bind(_scale_in_a_loop, (x, torch.empty_like(x)))
        spec = bound.config_spec
        assert len(spec.cute_vector_widths) > len(spec.block_sizes)
        assert "@cute.kernel" in bound.to_code(spec.default_config())


def test_untuned_reshape_of_a_tile_keeps_its_default() -> None:
    # A seed puts threads along the axes that the reshape merges or splits:
    #
    #     a store of a reshape that moves elements between threads
    #     computed fragments require rectangular flattened grid tiles
    with gb300_target():
        for kernel, x, out in (
            (_repeat_columns, torch.empty(64, 16), torch.empty(64, 32)),
            (_repeat_columns, torch.empty(7965, 16), torch.empty(7965, 32)),
            (_split_columns, torch.empty(44, 563, 16), torch.empty(44, 563, 8, 2)),
        ):
            spec = (bound := cpu_bind(kernel, (x, out))).config_spec
            assert spec.compiler_default_config is None
            assert "@cute.kernel" in bound.to_code(spec.default_config())
        # An axis of one element more keeps every element on its thread.
        args = (torch.empty(4096, 768), torch.empty(4096, 768))
        spec = (bound := cpu_bind(_scale_rows_by_index, args)).config_spec
        assert spec.compiler_default_config is not None
        assert "@cute.kernel" in bound.to_code(spec.default_config())


def test_untuned_in_place_update_keeps_its_default() -> None:
    # A seed of 32 rows on 8 threads does not compile: a thread would read
    # and write the rows of its lanes in turn.
    with gb300_target():
        x = torch.empty(10141, 42, dtype=torch.bfloat16)
        for args in ((x, torch.empty_like(x)), (x.T, torch.empty(42, 10141))):
            bound = cpu_bind(_add_in_place, args)
            assert bound.config_spec.compiler_default_config is None
            assert "@cute.kernel" in bound.to_code(bound.config_spec.default_config())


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
