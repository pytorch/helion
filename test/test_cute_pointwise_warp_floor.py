"""Tests for the CuTe whole-warp search floor on single-axis pure pointwise kernels."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

import helion
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_fragment import NumThreadsFragment
from helion.autotuner.config_fragment import PowerOfTwoFragment
from helion.autotuner.config_generation import ConfigGeneration
from helion.exc import InvalidConfig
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


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _lookup(ids: torch.Tensor, table: torch.Tensor, out: torch.Tensor) -> None:
    for t in hl.tile(ids.size(0)):
        out[t] = table[ids[t]]


def _lookup_args(n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty(n, dtype=torch.int32), torch.empty(256), torch.empty(n)


def test_gather_picks_an_execution_default_without_changing_the_search() -> None:
    with cpu_target():
        bound = cpu_bind(_lookup, _lookup_args(2**20))
        spec = bound.config_spec
        key = spec.cache_fingerprint_hash()
        seeds = [seed.to_json() for seed in spec.compiler_seed_configs]
        config = bound._unsearched_default_config()
        assert config.num_threads == [128]
        assert config.block_sizes == [512]
        assert config.config["cute_vector_widths"] == [4]
        code = bound.to_code()
        assert "block=(128, 1, 1)" in code and "range_constexpr(4)" in code
        assert spec.compiler_default_config is None
        assert spec.default_config() == spec.autotune_reference_config()
        assert spec.default_config().block_sizes == [32]
        assert [seed.to_json() for seed in spec.compiler_seed_configs] == seeds
        assert spec.cache_fingerprint_hash() == key


def test_flat_gather_takes_packets_beyond_a_wave() -> None:
    wide = torch.int64
    with cpu_target():
        # 2,048 threads for each of 148 SMs. No packet divides an odd extent.
        for n, dtype, width in (
            (100, torch.int32, 1),
            (303104, torch.int32, 1),
            (303108, torch.int32, 2),
            (606208, torch.int32, 2),
            (606212, torch.int32, 4),
            (606214, torch.int32, 2),
            (2**20 + 1, torch.int32, 1),
            (2**22, torch.int16, 4),
            (2**22, wide, 2),
        ):
            args = torch.empty(n, dtype=dtype), torch.empty(256), torch.empty(n)
            config = cpu_bind(_lookup, args)._unsearched_default_config()
            assert config.num_threads == [128]
            assert config.block_sizes == [128 * width]
            assert config.config["cute_vector_widths"] == [width]
            assert config.config["cute_min_blocks_per_mp"] == 0
            assert config.config["cute_scalar_load_hints"] is True
            assert set(config.config["load_eviction_policies"]) == {"l2_last"}


def test_nested_gather_gives_a_warp_to_the_innermost_axis() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def gather(ids: torch.Tensor, table: torch.Tensor, out: torch.Tensor) -> None:
        for tiles in hl.tile(ids.size()):
            out[tiles] = table[ids[tiles]]

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def three_steps(x: torch.Tensor, edges: torch.Tensor, out: torch.Tensor) -> None:
        for tiles in hl.tile(x.size()):
            lo = torch.where(x[tiles] <= edges[3], 0, 4)
            lo = torch.where(x[tiles] <= edges[lo + 1], lo, lo + 2)
            out[tiles] = torch.where(x[tiles] <= edges[lo], lo, lo + 1)

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def reads_its_tile(x: torch.Tensor, edges: torch.Tensor, out: torch.Tensor) -> None:
        for tiles in hl.tile(x.size()):
            lo = torch.where(x[tiles] <= edges[3], 0, 4)
            lo = torch.where(x[tiles] <= edges[lo + 1], lo, lo + 2)
            lo = torch.where(x[tiles] <= edges[lo], lo, lo + 1)
            out[tiles] = lo + tiles[0].block_size

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def turns_a_tile(x: torch.Tensor, edges: torch.Tensor, out: torch.Tensor) -> None:
        for m, n in hl.tile(x.size()):
            lo = torch.where(x[m, n] <= edges[3], 0, 4)
            lo = torch.where(x[m, n] <= edges[lo + 1], lo, lo + 2)
            lo = torch.where(x[m, n] <= edges[lo], lo, lo + 1)
            out[m, n] = lo + (x[n, m] > 0).to(torch.int64)

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def adds_a_column(x: torch.Tensor, edges: torch.Tensor, out: torch.Tensor) -> None:
        for m, n in hl.tile(x.size()):
            lo = torch.where(x[m, n] <= edges[3], 0, 4)
            lo = torch.where(x[m, n] <= edges[lo + 1], lo, lo + 2)
            lo = torch.where(x[m, n] <= edges[lo], lo, lo + 1)
            out[m, n] = lo + x[m, 0].to(torch.int64)

    def default(kernel, *shape, dtype=torch.float32):
        # Rows 8 elements further apart than they are long do not merge.
        out = torch.empty(*shape[:-1], shape[-1] + 8, dtype=torch.int64)
        x = torch.empty(*shape[:-1], shape[-1] + 8, dtype=dtype)
        bound = cpu_bind(
            kernel, (x[..., : shape[-1]], torch.empty(8), out[..., : shape[-1]])
        )
        config = bound._unsearched_default_config()
        code = bound.to_code(config)
        reference = bound.config_spec.default_config()
        return config.block_sizes, reference.block_sizes, code

    with cpu_target():
        for shape, blocks, launch in (
            ((300, 1000), [4, 32], "block=(4, 32, 1)"),
            ((2, 1000), [2, 64], "block=(2, 64, 1)"),
            ((50, 60, 5), [1, 16, 8], "block=(16, 8, 1)"),
            # More than a wave of int64 positions: two for each thread.
            ((400, 1000), [4, 64], "block=(4, 32, 1)"),
        ):
            for kernel in (three_steps, gather):
                chosen, reference, code = default(kernel, *shape, dtype=torch.int64)
                assert chosen == blocks != reference
                assert launch in code
        # Another tile would store lo + 4 instead of lo + 32, and a tile of
        # [4, 32] adds to no tile of [32, 4].
        for kernel, shape in (
            (reads_its_tile, (300, 1000)),
            (turns_a_tile, (300, 300)),
        ):
            chosen, reference, _code = default(kernel, *shape)
            assert chosen == reference
        # Helion keeps no shape guards under the profiler. Then a tile of [4, 32]
        # plus one of [4] is a ShapeMismatch, and [32, 32] plus [32] is not.
        with torch.autograd.profiler.profile():
            chosen, reference, _code = default(adds_a_column, 300, 1000)
        assert chosen == reference


def test_an_untuned_gather_binds_again_on_another_number_of_sms() -> None:
    # How many values a thread takes follows from the threads of all SMs.
    def gather(ids: torch.Tensor, table: torch.Tensor, out: torch.Tensor) -> None:
        for tiles in hl.tile(ids.size()):
            out[tiles] = table[ids[tiles]]

    def scale(ids: torch.Tensor, table: torch.Tensor, out: torch.Tensor) -> None:
        for tiles in hl.tile(ids.size()):
            out[tiles] = ids[tiles] * 2.0

    def copy_rows(ids: torch.Tensor, table: torch.Tensor, out: torch.Tensor) -> None:
        for t in hl.tile(ids.size(0)):
            out[t, :] = table[ids[t], :]

    ids = torch.empty(400, 1008, dtype=torch.int32)[:, :1000]
    grid = ids, torch.empty(256), torch.empty(400, 1008)[:, :1000]
    rows = ids[:, 0].contiguous(), torch.empty(99, 64), torch.empty(400, 64)
    with cpu_target():
        for fn, args, effort, keyed in (
            (gather, grid, "none", True),
            (gather, grid, "quick", False),
            # (A pointwise loop over two axes: ``unsearched_pointwise_default``.)
            (scale, grid, "none", True),
            (scale, grid, "quick", False),
            # The threads of a block share its rows.
            (copy_rows, rows, "none", False),
        ):
            kernel = helion.kernel(
                fn, backend="cute", static_shapes=True, autotune_effort=effort
            )
            bound = cpu_bind(kernel, args)
            facts = bound._compiler_seed_specialization_extractors
            assert ("config_num_sm" in {fact.fact for fact in facts}) == keyed


def test_a_gather_holds_its_old_tile_where_threads_can_meet() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def in_place(dst: torch.Tensor, src: torch.Tensor, table: torch.Tensor) -> None:
        for m, n in hl.tile(dst.size()):
            table[dst[m, n]] = table[src[m, n]]

    ids, _table, out = _lookup_args(2**20)
    # Rows 40 apart, so that the two axes stay two.
    dst = torch.arange(1280).view(32, 40)[:, :32]
    with cpu_target():
        for kernel, args, tile in (
            # ``out[t] = out[ids[t]]``: four old blocks in one, without packets, of
            # which a lane would store before the next one loads.
            (_lookup, (ids, out, out), [128]),
            # One block loads all 32 rows before it stores one. Of eight blocks one
            # stores what another has yet to load.
            (in_place, (dst, dst.roll(16, 0), torch.empty(1280)), [32, 32]),
        ):
            config = cpu_bind(kernel, args)._unsearched_default_config()
            assert config.block_sizes == tile
            assert config.config.get("num_threads") in (None, [128])


def test_a_gather_over_two_axes_binds_with_its_tile() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def gather(ids: torch.Tensor, table: torch.Tensor, out: torch.Tensor) -> None:
        for m, n in hl.tile(ids.size()):
            out[m, n] = table[ids[m, n]]

    # As on a GPU, the key of the binding asks for a config before it is complete: which
    # descriptors the two dims need follows from that. It must not fix the choice.
    descriptors = patch("helion._compat._supports_tensor_descriptor", lambda: True)
    with cpu_target(), descriptors:
        for rows, columns, width in (
            (900, 100, 1),
            (4000, 100, 2),
            (4000, 101, 1),
            (40000, 256, 4),
            # In packets of four 16 of the 32 threads would have no element.
            (40000, 64, 2),
        ):
            ids = torch.empty(rows, columns + 8, dtype=torch.int32)[:, :columns]
            args = ids, torch.empty(99), torch.empty(rows, columns)
            config = gather.bind(args)._unsearched_default_config()
            assert config.block_sizes == [4, 32 * width]
            assert config.num_threads == [4, 32]
            assert config.config["cute_vector_widths"] == [1, width]
            # A call whose table lies in the output binds again, with the old tile.
            aliased = ids, args[2].view(-1)[:99], args[2]
            config = gather.bind(aliased)._unsearched_default_config()
            assert config.block_sizes == [32, 32]
            # So does one whose table lies ahead of the output in one buffer.  An AOT
            # cache can take that binding, whose exports ask no call for overlaps.
            buffer = torch.empty(128 + rows * columns)
            views = ids, buffer[:99], buffer[128:].view(rows, columns)
            config = gather.bind(views)._unsearched_default_config()
            assert config.block_sizes == [32, 32]


def test_two_dependent_loads_take_the_layout_of_one() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def pair(
        ids: torch.Tensor,
        left: torch.Tensor,
        right: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
    ) -> None:
        for t in hl.tile(ids.size(0)):
            a[t] = left[ids[t]]
            b[t] = right[ids[t]]

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def search(
        x: torch.Tensor, left: torch.Tensor, a: torch.Tensor, b: torch.Tensor
    ) -> None:
        for t in hl.tile(x.size(0)):
            lo = torch.where(x[t] <= left[3], 0, 4)
            lo = torch.where(x[t] <= left[lo + 1], lo, lo + 2)
            a[t] = torch.where(x[t] <= left[lo], lo, lo + 1)
            b[t] = lo

    with cpu_target():
        for n, blocks in ((4096, [128]), (2**17, [128]), (2**20, [512])):
            ids, table, out = _lookup_args(n)
            others = table.clone(), out, out.clone()
            bound = cpu_bind(pair, (ids, table, *others))
            assert bound._unsearched_default_config().block_sizes == blocks
            places = torch.empty(n, dtype=torch.int32)
            bound = cpu_bind(search, (out, table, places, places.clone()))
            assert bound._unsearched_default_config().block_sizes == blocks


def test_flat_gather_keeps_a_tile_that_the_kernel_can_see() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def adds_its_size(
        ids: torch.Tensor, table: torch.Tensor, out: torch.Tensor
    ) -> None:
        for t in hl.tile(ids.size(0)):
            out[t] = table[ids[t]] + t.block_size

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def counts_from_its_start(
        ids: torch.Tensor, table: torch.Tensor, out: torch.Tensor
    ) -> None:
        for t in hl.tile(ids.size(0)):
            out[t] = torch.gather(ids[t], 0, table[ids[t]].to(torch.int64))

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def sums_up_to_each(
        ids: torch.Tensor, table: torch.Tensor, out: torch.Tensor
    ) -> None:
        for t in hl.tile(ids.size(0)):
            out[t] = torch.cumsum(table[ids[t]], 0)

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def has_a_range(ids: torch.Tensor, table: torch.Tensor, out: torch.Tensor) -> None:
        for t in hl.tile(ids.size(0), block_size=hl.register_block_size(16, 64)):
            out[t] = table[ids[t]]

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def copies_rows(ids: torch.Tensor, table: torch.Tensor, out: torch.Tensor) -> None:
        for t in hl.tile(ids.size(0)):
            out[t, :] = table[ids[t], :]

    rows = torch.empty(4096, dtype=torch.int64), torch.empty(99, 1024)
    with cpu_target():
        for kernel, args in (
            (adds_its_size, _lookup_args(2**20)),
            (counts_from_its_start, _lookup_args(2**20)),
            (sums_up_to_each, _lookup_args(2**20)),
            (has_a_range, _lookup_args(2**20)),
            # A block of one row, with a thread for each of its elements.
            (copies_rows, (*rows, torch.empty(4096, 1024))),
        ):
            bound = cpu_bind(kernel, args)
            default = bound.config_spec.default_config()
            assert bound._unsearched_default_config() == default


def test_flat_gather_does_not_pack_wrapper_views() -> None:
    @helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    def read(x: torch.Tensor, table: torch.Tensor, out: torch.Tensor) -> None:
        v = x.as_strided((2**20,), (1,), 5)
        for t in hl.tile(v.size(0)):
            out[t] = table[v[t].to(torch.int64)]

    @helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    def write(x: torch.Tensor, table: torch.Tensor, out: torch.Tensor) -> None:
        v = out.as_strided((2**20,), (1,), 5)
        for t in hl.tile(v.size(0)):
            v[t] = table[x[t].to(torch.int64)]

    @helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    def move(x: torch.Tensor, table: torch.Tensor, out: torch.Tensor) -> None:
        x.as_strided_(x.shape, x.stride(), x.storage_offset() // 4)
        for t in hl.tile(x.size(0)):
            out[t] = table[x[t].to(torch.int64)]

    with cpu_target():
        offset = torch.empty(2**20 + 8)[3:]
        plain = torch.empty(2**20)
        table = torch.empty(256)
        for bound in (
            cpu_bind(read, (offset, table, plain)),
            cpu_bind(write, (plain, table, offset)),
            cpu_bind(move, (torch.empty(2**20 + 4)[4:], table, plain)),
        ):
            default = bound.config_spec.default_config()
            assert bound._unsearched_default_config() == default
            assert "ir.VectorType.get([4]" not in bound.to_code()


def test_flat_gather_checks_the_render_once_before_offering_a_config() -> None:
    with cpu_target():
        bound = cpu_bind(_lookup, _lookup_args(2**20))
        default = bound.config_spec.default_config()
        with patch.object(
            bound, "to_code", side_effect=helion.exc.BackendUnsupported("cute", "test")
        ) as render:
            assert bound._fixed_config() == default
            assert bound._user_provided_config() == default
            assert bound._unsearched_default_config() == default
        render.assert_called_once()
        assert render.call_args.args[0].block_sizes == [512]
        assert "block=(32, 1, 1)" in bound.to_code()


def test_flat_gather_refusal_and_explicit_configs() -> None:
    config = helion.Config(block_sizes=[256])
    explicit = helion.kernel(
        _lookup.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        config=config,
    )
    with cpu_target():
        bound = cpu_bind(_lookup, _lookup_args(2**20))
        packet = bound._fixed_config()
        assert packet is not None
        with patch.object(
            bound, "_install_config", side_effect=[InvalidConfig("refused"), None]
        ) as setter:
            bound._set_implicit_config(packet)
            assert setter.call_count == 2
            setter.assert_called_with(bound.config_spec.default_config())
        fixed = cpu_bind(explicit, _lookup_args(2**20))
        assert fixed._fixed_config() == config
        with (
            patch.object(
                fixed, "_install_config", side_effect=InvalidConfig("refused")
            ) as setter,
            pytest.raises(InvalidConfig),
        ):
            fixed._set_implicit_config(config)
        setter.assert_called_once_with(config)
