"""CPU checks of the split-K search surface of tcgen05 GEMMs.

A knob the search can sample but codegen rejects wastes autotune compiles,
and a seed the search normalization rewrites never reaches the population.
Both are checked here on a fake SM100 target with 148 SMs: every sampled
``tcgen05_split_k > 1`` sits on an envelope a pipeline splits (the flat
one-CTA grid's powers of two, the 4-CTA cluster's halves, or a persistent
pid type's units), the split-K seeds survive the strict seed transfer, and a
grid that fills the machine has no split surface. The splits the seeds take
per tile are checked on the GB300 stand-in (152 SMs).
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.mma_support import CuteMmaSupport
from helion._compiler.cute.tcgen05_config import repair
from helion._compiler.cute.tcgen05_config import seeds
from helion._compiler.cute.tcgen05_config import surface
from helion._compiler.cute.tcgen05_constants import tcgen05_cluster_split_k
from helion._testing import patch_cute_mma_support
from helion._testing import patch_target_facts
from helion._testing import skipUnlessBackends
from helion._testing.cute_dense_tcgen05 import bind_split_k_gemm as _bind
from helion._testing.cute_dense_tcgen05 import cpu_codegen_target
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import sample_search_configs as _samples
from helion._testing.cute_dense_tcgen05 import sm100_target as _sm100_target
from helion._testing.cute_dense_tcgen05 import split_k_gemm as _gemm
from helion._testing.cute_dense_tcgen05 import without_product_tile_default
from helion.autotuner.config_generation import ConfigGeneration
from helion.exc import InvalidConfig
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@helion.kernel(backend="cute", static_shapes=True)
def _gemm_with_counter(
    a: torch.Tensor, b: torch.Tensor, counter: torch.Tensor
) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
        hl.atomic_add(counter, [0], 1)
    return out


# torch's reduced-precision flags at (False, False), through helion.inductor.
_gemm_split_k_none = helion.kernel(
    _gemm.fn, backend="cute", static_shapes=True, split_k_reduction="none"
)


def _is_flat_one_cta(config: dict[str, object]) -> bool:
    """The flat one-CTA tcgen05 envelope the pipeline splits: a 64- or
    128-row tile on one CTA with a flat pid and a power-of-two split."""
    block_sizes = config["block_sizes"]
    assert isinstance(block_sizes, list)
    split = config.get("tcgen05_split_k", 1)
    assert isinstance(split, int)
    return (
        config.get("pid_type", "flat") == "flat"
        and config.get("tcgen05_cluster_m", 1) == 1
        and config.get("tcgen05_cluster_n", 1) == 1
        and block_sizes[0] in (64, 128)
        and not split & (split - 1)
    )


def _is_persistent_split(config: dict[str, object]) -> bool:
    """The persistent split's envelope (``tcgen05_split_k`` on a persistent
    pid type): the static scheduler, ``tcgen05_cluster_n=1`` and no
    scheduler, C-input or store warp."""
    return (
        config.get("pid_type") in ("persistent_blocked", "persistent_interleaved")
        and config.get("tcgen05_persistence_model", "static_persistent")
        == "static_persistent"
        and config.get("tcgen05_cluster_n", 1) == 1
        and all(
            config.get(key, 0) == 0
            for key in (
                "tcgen05_warp_spec_scheduler_warps",
                "tcgen05_warp_spec_c_input_warps",
                "tcgen05_warp_spec_store_warps",
            )
        )
    )


@pytest.mark.parametrize(
    "shape,dtype",
    (
        ((512, 512, 65536), torch.bfloat16),
        # fp8 configs leave the search fixer through its one-CTA early
        # return; the split-K repair must still run for them.
        ((512, 512, 16384), torch.float8_e4m3fn),
    ),
    ids=("bf16-512x512x65536", "fp8-512x512x16384"),
)
def test_sampled_splits_stay_on_the_split_envelopes(shape, dtype) -> None:
    with _sm100_target():
        bound = _bind(*shape, dtype=dtype)
        spec = bound.config_spec
        tcgen05 = spec._cute_tcgen05_config
        assert surface.split_k_search_choices(tcgen05) == (2, 3, 4, 6, 8, 16)
        gen = ConfigGeneration(spec)
        split = [
            config
            for config in _samples(gen, 300)
            if config.get("tcgen05_split_k", 1) > 1
        ]
        # (or the CtaGroup.TWO pair's 4-CTA cluster splitting K,
        # ``tcgen05_cluster_split_k``, or a persistent pid type's units)
        off_envelope = [
            config
            for config in split
            if not _is_flat_one_cta(config)
            and tcgen05_cluster_split_k(config) == 1
            and not _is_persistent_split(config)
        ]
        assert off_envelope == []
        seeds = [
            seed
            for seed in spec.compiler_seed_configs
            if seed.get("tcgen05_split_k", 1) > 1
        ]
        assert seeds
        for seed in seeds:
            _flat, normalized = gen.strict_config_pair(seed)
            assert (
                normalized.config["tcgen05_split_k"] == seed.config["tcgen05_split_k"]
            )
            assert (
                _is_flat_one_cta(dict(normalized.config))
                or tcgen05_cluster_split_k(dict(normalized.config)) > 1
                or _is_persistent_split(dict(normalized.config))
            )


def test_a_cluster_split_without_room_for_one_stage_drops_the_cluster() -> None:
    # A sampled fp8 128x256x256 tile split over a cluster of 8 CTAs: its
    # 112 KB receive buffer beside one 96 KB AB stage and four C stages
    # leaves no stage in the CTA's shared memory. The fix pass drops the
    # cluster and keeps the ring that fits without the buffer; the
    # search's draw used to fail on InvalidConfig there.
    with _sm100_target():
        spec = _bind(512, 512, 16384, dtype=torch.float8_e4m3fn).config_spec
        sampled = dict(spec.default_config().config) | {
            "block_sizes": [128, 256, 256],
            "pid_type": "persistent_blocked",
            "tcgen05_cta_group": "auto",
            "tcgen05_strategy": "role_local_monolithic",
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 3,
            "tcgen05_c_stages": 4,
            "tcgen05_split_k": 8,
            "tcgen05_split_k_cluster": True,
        }
        with pytest.raises(InvalidConfig, match="maximum AB stages: 0"):
            spec.normalize(dict(sampled))
        # The fix pass, whose result is a fixed point of the strict pass, and
        # the search's repair of a draw, which judges the one-CTA
        # pipeline's ring first. One 96 KB AB stage fits beside the four C
        # stages.
        config = dict(sampled)
        spec.normalize(config, _fix_invalid=True)
        strict = dict(config)
        spec.normalize(strict)
        assert strict == config
        drawn = dict(sampled)
        repair.fix_search_config(spec._cute_tcgen05_config, drawn)
        spec.normalize(dict(drawn))
        for repaired in (config, drawn):
            assert tcgen05_cluster_split_k(repaired) == 1
            assert repaired["tcgen05_ab_stages"] == 1
            assert repaired["tcgen05_c_stages"] == 4


def test_split_k_seeds_take_the_deepest_one_wave_split() -> None:
    # helion.inductor's bf16 [64, 25088] @ [25088, 4096] (b column-major) on
    # GB300's 152 SMs: beside the two smallest splits that reach a wave, a
    # tile takes the deepest split whose grid still fits in one, 2 for the
    # 64 [64, 64, *] tiles (128 CTAs) and 4 for the 32 [64, 128, *] tiles;
    # the 128 [64, 32, *] tiles fit no split in one wave. Those come after
    # every other seed, so they take no initial-population place from one.
    with gb300_target(), patch_target_facts(num_sm=152):
        a = torch.empty(64, 25088, dtype=torch.bfloat16)
        b = torch.empty(4096, 25088, dtype=torch.bfloat16).T
        spec = _gemm.bind((a, b)).config_spec
        assert spec._cute_tcgen05_config.device_sm_count == 152
        gen = ConfigGeneration(spec)
        splits: dict[tuple[int, int], set[int]] = {}
        for seed in spec.compiler_seed_configs:
            if seed.get("pid_type") != "flat" or seed.get("tcgen05_split_k", 1) == 1:
                continue
            _flat, normalized = gen.strict_config_pair(seed)
            assert normalized.config == {**normalized.config, **seed.config}
            bm, bn, _bk = seed.config["block_sizes"]
            splits.setdefault((bm, bn), set()).add(seed.config["tcgen05_split_k"])
        assert splits == {(64, 128): {4, 8, 16}, (64, 64): {2, 4, 8}, (64, 32): {2, 4}}
        tail = [
            (*seed.config["block_sizes"][:2], seed.config.get("tcgen05_split_k"))
            for seed in spec.compiler_seed_configs[-4:]
        ]
        assert tail == [(64, 128, 4), (64, 128, 4), (64, 64, 2), (64, 64, 2)]


def test_a_full_grid_has_no_split_surface() -> None:
    with _sm100_target():
        bound = _bind(8192, 8192, 8192)
        spec = bound.config_spec
        assert surface.split_k_search_choices(spec._cute_tcgen05_config) == ()
        gen = ConfigGeneration(spec)
        assert all("tcgen05_split_k" not in config for config in _samples(gen, 50))
        assert not any(
            seed.get("tcgen05_split_k", 1) > 1 for seed in spec.compiler_seed_configs
        )


def test_a_tile_body_with_another_side_effect_cannot_split() -> None:
    # Only the tcgen05 tile store runs under the last-arriver check: a body
    # that also counts its tiles would count once per split, so the knob is
    # neither searched nor accepted.
    with _sm100_target():
        a = torch.empty(512, 65536, dtype=torch.bfloat16)
        b = torch.empty(65536, 512, dtype=torch.bfloat16)
        counter = torch.zeros(1, dtype=torch.int32)
        bound = _gemm_with_counter.bind((a, b, counter))
        spec = bound.config_spec
        assert not spec.tcgen05.split_k_plain_body
        assert surface.split_k_search_choices(spec._cute_tcgen05_config) == ()
        assert not any(
            seed.get("tcgen05_split_k", 1) > 1 for seed in spec.compiler_seed_configs
        )
        plain = _bind(512, 512, 65536)
        assert plain.config_spec.tcgen05.split_k_plain_body


@helion.kernel(backend="cute", static_shapes=True)
def _centered_rows(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    m, k = x.size()
    n, _ = w.size()
    for rows in hl.tile(m):
        acc = hl.zeros([rows, n], dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, x[rows, inner], w[:, inner].T)
        out[rows, :] = (acc - acc.mean(-1)[:, None]).to(out.dtype)


def _bind_centered_rows(m: int, k: int, n: int) -> BoundKernel[None]:
    x = torch.empty(m, k, dtype=torch.bfloat16)
    w = torch.empty(n, k, dtype=x.dtype)
    bound = _centered_rows._bind_isolated((x, w, torch.empty(m, n, dtype=x.dtype)))
    assert bound.config_spec.tcgen05.staged_epilogue
    return bound


def test_a_staged_epilogue_cannot_split() -> None:
    # Each CTA would take the mean of its own part of the K sum, and store it.
    with gb300_target():
        bound = _bind_centered_rows(1024, 1024, 128)
        spec = bound.config_spec
        assert surface.split_k_search_choices(spec._cute_tcgen05_config) == ()
        assert not any(
            seed.get("tcgen05_split_k", 1) > 1 for seed in spec.compiler_seed_configs
        )
        for pid_type, cluster, reason in (
            ("flat", False, "over a plain rank-2 GEMM"),
            ("persistent_blocked", False, "only effect is the tile store"),
            ("persistent_interleaved", True, "only effect is the tile store"),
        ):
            config = helion.Config(
                block_sizes=[128, 64],
                pid_type=pid_type,
                tcgen05_split_k=2,
                tcgen05_split_k_cluster=cluster,
            )
            with pytest.raises(InvalidConfig, match=reason):
                bound.to_code(config)
            bound.to_code(helion.Config(block_sizes=[128, 64], pid_type=pid_type))


def test_a_staged_epilogue_has_no_odd_row_seeds() -> None:
    # Rows of 127 bf16 columns take 254 bytes. The seeds for such rows gather a tile of
    # the product and store it by threads. A staged epilogue has a store of its own.
    with gb300_target():
        spec = _bind_centered_rows(20480, 1024, 127).config_spec
        assert not seeds.odd_row_tall_seed_configs(spec._cute_tcgen05_config)


@helion.kernel(backend="cute", static_shapes=True)
def _gemm_into_k16(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    m, k = a.size()
    _, n = b.size()
    block_k = hl.register_block_size(16, 16)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)


def test_k16_transposed_gemv_default_renders() -> None:
    """A 16-row transposed GEMV whose K block is pinned at 16: the 8-wide
    small-grid tile would read 32-byte K-major rows of B, which codegen
    refuses (an 8-row TMA box needs 64-byte rows), so no 8-wide seed or
    default appears, and the default renders."""
    with cpu_codegen_target():
        weight = torch.empty(4096, 1024, dtype=torch.bfloat16)
        x = torch.empty(16, 1024, dtype=torch.bfloat16)
        out = torch.empty(16, 4096, dtype=torch.bfloat16)
        bound = _gemm_into_k16._bind_isolated((weight, x.T, out.T))
        config = bound.config_spec.default_config()
        seeded_widths = {
            seed.config["block_sizes"][2]
            for seed in seeds._small_grid_seed_configs(
                bound.config_spec._cute_tcgen05_config
            )
        }
        bound.to_code(config)
    # the registered K block comes first: K, M, N
    assert config.block_sizes[2] != 8, config
    assert 8 not in seeded_widths, seeded_widths


# A tile narrower than the tcgen05 MMA's N (8 columns for 16-bit operands, 32
# for TF32) runs the scalar fallback the search admits for a small-N GEMM,
# which codegen does not split: a sampled split is dropped, and the split-K
# default keeps such a tile unsplit. The transposed GEMVs (``out.T = w @ x.T``)
# pin 16-deep k-blocks: the 16-bit one's 64-block K loop is long enough for
# that default to split.
@pytest.mark.parametrize(
    ("n", "dtype"),
    ((4, torch.bfloat16), (16, torch.float32)),
    ids=("bf16-n4", "tf32-n16"),
)
def test_a_tile_narrower_than_the_mma_cannot_split(n: int, dtype: torch.dtype) -> None:
    support = CuteMmaSupport(
        universal=True,
        warp_f16bf16=True,
        tcgen05_f16bf16=True,
        tcgen05_f8=True,
        tcgen05_tf32=True,
    )
    with cpu_codegen_target(), patch_cute_mma_support(support):
        weight = torch.empty(4096, 1024, dtype=dtype)
        x = torch.empty(n, 1024, dtype=dtype)
        out = torch.empty(n, 4096, dtype=dtype)
        bound = _gemm_into_k16._bind_isolated((weight, x.T, out.T))
        spec = bound.config_spec
        assert surface.split_k_search_choices(spec._cute_tcgen05_config)
        config = spec.default_config()
        # the registered K block comes first: K, M, N
        if dtype == torch.float32:
            # Its default has 32 columns (``cute_product_tile``).
            assert config.block_sizes == [16, 64, 32]
            config.config["block_sizes"] = [16, 64, n]
            config.config["pid_type"] = "flat"
            config.config["tcgen05_persistence_model"] = "non_persistent"
        assert config.block_sizes == [16, 64, n]
        assert config.config["tcgen05_split_k"] == 1
        assert "cute.gemm(" not in bound.to_code(config)
        seeds = [seed for _, seed in ConfigGeneration(spec).seed_flat_config_pairs()]
        narrowest = 32 if dtype == torch.float32 else 8
        assert all(
            seed.config.get("tcgen05_split_k", 1) == 1
            for seed in seeds
            if seed.block_sizes[2] < narrowest
        )
        sample = {**config.config, "tcgen05_split_k": 4}
        spec.normalize(sample, _fix_invalid=True)
    assert sample["tcgen05_split_k"] == 1


def test_sampled_splits_render() -> None:
    # The envelope predicate above mirrors the fixer; rendering closes the
    # loop with codegen's own envelope check.
    with cpu_codegen_target():
        bound = _bind(512, 512, 65536)
        gen = ConfigGeneration(bound.config_spec)
        # Random samples land on the split envelope a few percent of the time;
        # render the first four such samples (the renders are the slow part).
        # The sampler draws from ``random``: a fixed seed makes the rendered
        # configs the same from run to run, restored so the process-wide RNG
        # is left as found.
        state = random.getstate()
        try:
            random.seed(0)
            samples = _samples(gen, 400)
        finally:
            random.setstate(state)
        rendered = 0
        for config in samples:
            if config.get("tcgen05_split_k", 1) > 1:
                code = bound.to_code(helion.Config(**config))
                assert "tcgen05_sk_slab" in code
                rendered += 1
                if rendered == 4:
                    break
        assert rendered == 4


@without_product_tile_default()
def test_split_k_reduction_none_offers_no_split() -> None:
    # The grid above searches and seeds tcgen05_split_k, its default splits K
    # four ways and the split-K workspace takes its plain store; under
    # split_k_reduction="none" it gets none of them and its default runs the
    # same 64x64x64 tile over the whole K loop.
    with _sm100_target():
        a = torch.empty(512, 65536, dtype=torch.bfloat16)
        b = torch.empty(65536, 512, dtype=torch.bfloat16)
        split_bound = _gemm._bind_isolated((a, b))
        bound = _gemm_split_k_none._bind_isolated((a, b))
        split, spec = split_bound.config_spec, bound.config_spec
        tcgen05 = spec._cute_tcgen05_config
        assert tcgen05.split_k_reduction == "none"
        assert surface.split_k_search_choices(tcgen05) == ()
        assert surface.split_k_admissible_choices(tcgen05) == (2, 3, 4, 6, 8, 16)
        gen = ConfigGeneration(spec)
        assert all("tcgen05_split_k" not in config for config in _samples(gen, 50))
        for splits in (
            lambda seed: seed.get("tcgen05_split_k", 1) > 1,
            lambda seed: seed.get("cute_split_k_workspace", False),
        ):
            assert any(map(splits, split.compiler_seed_configs))
            assert not any(map(splits, spec.compiler_seed_configs))
        assert split.default_config().config["tcgen05_split_k"] == 4
        default = spec.default_config().config
        assert "tcgen05_split_k" not in default
        assert default["block_sizes"] == split.default_config().config["block_sizes"]
        assert split.cute_split_k_workspace_available
        assert not spec.cute_split_k_workspace_available
        # An explicit split is refused; the search's repair drops it.
        flat_split = {**split.default_config().config}
        with pytest.raises(InvalidConfig, match="split_k_reduction='none'"):
            spec.normalize(dict(flat_split))
        repaired = dict(flat_split)
        spec.normalize(repaired, _fix_invalid=True)
        assert "tcgen05_split_k" not in repaired
        with pytest.raises(InvalidConfig, match="split-K workspace"):
            spec.normalize({**default, "cute_split_k_workspace": True})
        # A printed config replays under the setting it was chosen under.
        config = helion.Config(**default)
        printed = bound.format_kernel_decorator(config, bound.settings)
        assert "split_k_reduction='none'" in printed
        printed = split_bound.format_kernel_decorator(config, split_bound.settings)
        assert "split_k_reduction" not in printed
