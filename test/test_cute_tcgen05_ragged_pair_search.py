"""CTA pairs in the search of a 16-bit product whose extents no tile divides."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import bf16_mm_args
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import plain_mm_into
from helion._testing.cute_mixed_stores import mm_add_in_a_loop
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

if TYPE_CHECKING:
    from helion.autotuner.config_spec import ConfigSpec

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def sum_of_two_products(
    x: torch.Tensor,
    w: torch.Tensor,
    y: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
) -> None:
    for i, j in hl.tile(out.size()):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = torch.addmm(acc, x[i, k], w[k, j])
        for k in hl.tile(y.size(1)):
            acc = torch.addmm(acc, y[i, k], v[k, j])
        out[i, j] = acc.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def counted_mm(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, tiles: torch.Tensor
) -> None:
    for i, j in hl.tile(out.size()):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = torch.addmm(acc, x[i, k], w[k, j])
        out[i, j] = acc.to(out.dtype)
        hl.atomic_add(tiles, [0], 1)


def _sampled_pairs(spec: ConfigSpec, samples: int) -> list[helion.Config]:
    """The configs with CTA pairs among random ones."""
    random.seed(0)
    torch.manual_seed(0)
    generation = ConfigGeneration(spec)
    configs = [generation.random_config() for _ in range(samples)]
    return [config for config in configs if config.config.get("tcgen05_cluster_m") == 2]


@pytest.mark.parametrize(
    ("extents", "products"),
    [((3000, 64, 1560), 1), ((3000, 64, 1560), 2), ((1000, 312, 512), 1)],
)
def test_a_search_samples_pairs_over_ragged_edges(
    extents: tuple[int, int, int], products: int
) -> None:
    # A search sampled no pair of them.
    with gb300_target(), forbid_cuda_work():
        a, b, out = bf16_mm_args(*extents)
        w = torch.empty_like(b, memory_format=torch.contiguous_format)
        bound = (
            plain_mm_into._bind_isolated((a, b, out))
            if products == 1
            else sum_of_two_products._bind_isolated((a, w, a, w, out))
        )
        pairs = _sampled_pairs(bound.config_spec, 60)
        assert 5 <= len(pairs) <= 40
        assert any(pair.block_sizes[0] == 128 for pair in pairs)
        for pair in pairs:
            bm, bn, bk = pair.block_sizes[:3]
            assert bm in (128, 256) and bn in (64, 128, 256)
            if pair.config.get("tcgen05_cta_group") != "two":
                # (A pair of ``clips``, which has any K tile.)
                assert products == 1 and bm == 256
                continue
            assert bk == 64
            assert extents[0] > bm // 2 and extents[1] > bn // 2
        for pair in pairs[:4]:
            assert "CtaGroup.TWO" in bound.to_code(pair)


def test_a_search_samples_no_ragged_pair_beside_an_atomic() -> None:
    # Both CTAs of a pair would count its tile. Code generation refuses that.
    with gb300_target(), forbid_cuda_work():
        a, b, out = bf16_mm_args(3000, 64, 1560)
        tiles = torch.empty(1, dtype=torch.int32)
        bound = counted_mm._bind_isolated((a, b, out, tiles))
        assert not _sampled_pairs(bound.config_spec, 60)


def test_a_search_samples_no_ragged_pair_in_a_loop_of_the_tile_loop() -> None:
    # Pairs launch persistent, and code generation refuses such a product then.
    with gb300_target(), forbid_cuda_work():
        a, b, out = bf16_mm_args(3000, 64, 1560)
        spec = mm_add_in_a_loop._bind_isolated((a, b, out)).config_spec
        assert spec.tcgen05.search_enabled
        assert not _sampled_pairs(spec, 60)


def test_a_search_takes_the_epilogue_subtile_from_a_ragged_pair() -> None:
    # A search samples it, and no store of a pair can be split.
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated(bf16_mm_args(1000, 264, 2048))
        spec = bound.config_spec
        pair = {
            "block_sizes": [128, 64, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_cta_group": "two",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 3,
        }
        sample = spec.default_config().config | pair
        sample["epilogue_subtile"] = 2
        spec.normalize(sample, _fix_invalid=True)
        assert sample["block_sizes"] == [128, 64, 64]
        assert sample["tcgen05_cluster_m"] == 2
        assert not sample.get("epilogue_subtile")
        bound.to_code(helion.Config(**sample))


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="requires an SM10x GPU",
)
@pytest.mark.parametrize("products", [1, 2])
def test_the_pairs_of_a_search_match_torch(products: int) -> None:
    m, n, k = 1000, 72, 1560
    a = torch.randint(-3, 4, (m, k), device=DEVICE).bfloat16()
    b = torch.randint(-3, 4, (k, n), device=DEVICE).bfloat16()
    out = torch.empty((m, n), device=DEVICE, dtype=a.dtype)
    want = (products * (a.float() @ b.float())).to(out.dtype)
    args = (a, b, out) if products == 1 else (a, b, a, b, out)
    bound = (plain_mm_into if products == 1 else sum_of_two_products).bind(args)
    pairs = _sampled_pairs(bound.config_spec, 60)[:6]
    assert len(pairs) == 6
    for pair in pairs:
        # A tile that the store leaves out stays NaN.
        out.fill_(float("nan"))
        bound.compile_config(pair)(*args)
        assert torch.equal(out, want), pair
