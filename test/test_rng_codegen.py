"""Triton code for the RNG ops draws Philox with ``tl.randint4x``: the int64
emulation in ``random_ops._philox_uint32x4``, whose 16-bit limb products cost
several times the instructions, is for the other backends and for combine
functions."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compat import requires_torch_version
from helion._testing import cpu_render_target
from helion._testing import import_example
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
from helion._testing import skipIfTileIR
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = pytest.mark.cpu_only

# The low half-word mask of the emulation's limb products.
_LIMB_MASK = "65535"


@onlyBackends(["triton"])
@skipIfTileIR("TileIR keeps the portable Philox words (lowers_philox_words)")
@skipIfRefEager("ref eager mode generates no code")
def test_low_mem_dropout_draws_native_philox() -> None:
    low_mem_dropout = import_example("low_mem_dropout").low_mem_dropout
    with cpu_render_target():
        bound = cpu_bind(low_mem_dropout, (0.25, torch.randn(4096), 123))
        code = bound.to_code(helion.Config(block_sizes=[256], num_warps=4))
    assert code.count("tl.randint4x(") == 1
    assert _LIMB_MASK not in code


@onlyBackends(["triton"])
@skipIfTileIR("TileIR keeps the portable Philox words (lowers_philox_words)")
@skipIfRefEager("ref eager mode generates no code")
def test_rng_ops_draw_only_the_words_they_use() -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def rng_ops(x: torch.Tensor, seed: int) -> torch.Tensor:
        (n,) = x.shape
        out = torch.empty((5, n), device=x.device, dtype=x.dtype)
        for tile in hl.tile(n):
            out[0, tile] = hl.rand([tile], seed=seed)
            out[1, tile] = hl.randint([tile], low=-3, high=5, seed=seed).to(x.dtype)
            r0, r1, r2, r3 = hl.rand4x(seed, hl.tile_index(tile).to(torch.int64))
            out[2, tile] = r0 + r1 + r2 + r3
            out[3, tile] = torch.rand_like(x[tile])
            out[4, tile] = torch.randn_like(x[tile])
        return out

    with cpu_render_target():
        bound = cpu_bind(rng_ops, (torch.randn(4096), 7))
        code = bound.to_code(helion.Config(block_sizes=[256], num_warps=4))
    # One word each for rand, randint and rand_like, four for rand4x and two
    # for randn_like's Box-Muller pair.
    assert code.count("tl.randint4x(") == 9
    assert _LIMB_MASK not in code


def _pick_by_rank(
    a: torch.Tensor, b: torch.Tensor, rank_a: torch.Tensor, rank_b: torch.Tensor
) -> torch.Tensor:
    # The higher rank, ties to the smaller value: associative and commutative.
    return torch.where((rank_a > rank_b) | ((rank_a == rank_b) & (a <= b)), a, b)


def _pick_by_rand_rank(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _pick_by_rank(
        a, b, hl.rand([], seed=42, offsets=a), hl.rand([], seed=42, offsets=b)
    )


@onlyBackends(["triton"])
@skipIfRefEager("ref eager mode generates no code")
def test_padded_range_lanes_of_a_draw_are_masked_before_a_reduction() -> None:
    # ``hl.arange(200)`` runs over 256 lanes; the 56 past it load offset 0,
    # whose draw is nonzero, so the sum masks them (``_padded_iota_dims``
    # follows the offsets through ``_philox_word``).
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def rand_row_sum(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
        for i in hl.grid(x.size(0)):
            offsets = hl.load(x, [i, hl.arange(200)])
            out[i] = hl.rand([], seed=42, offsets=offsets).sum()
        return out

    with cpu_render_target():
        bound = cpu_bind(rand_row_sum, (torch.zeros(2, 200, dtype=torch.int64),))
        code = bound.to_code(bound.config_spec.default_config())
    masked = [line for line in code.splitlines() if "padded_range_masked_" in line]
    assert masked and "< 200" in masked[0], code


@onlyBackends(["triton"])
@skipIfRefEager("ref eager mode generates no code")
def test_rng_in_a_combine_function_keeps_the_portable_words() -> None:
    # A combine function is generated as a helper function, which has no
    # codegen for ``_philox_word``.
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def scan_and_reduce(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m, _ = x.shape
        scanned = torch.empty_like(x)
        reduced = torch.empty([m], dtype=x.dtype, device=x.device)
        for tile in hl.tile(m):
            scanned[tile, :] = hl.associative_scan(
                _pick_by_rand_rank, x[tile, :], dim=1
            )
            reduced[tile] = hl.reduce(_pick_by_rand_rank, x[tile, :], dim=1)
        return scanned, reduced

    with cpu_render_target():
        bound = cpu_bind(scan_and_reduce, (torch.zeros(16, 64, dtype=torch.int64),))
        code = bound.to_code(bound.config_spec.default_config())
    assert "tl.associative_scan(" in code and "tl.reduce(" in code, code
    assert "tl.randint4x(" not in code, code


def _randint64(seed: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    # Imported on use: helion.inductor needs torch 2.16.
    from helion.inductor.codegen.rng import randint64

    return randint64(seed, offset, 0, 44100)


def _pick_by_randint64_rank(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    seed = torch.full([], 42, dtype=torch.int64, device=a.device)
    return _pick_by_rank(a, b, _randint64(seed, a), _randint64(seed, b))


@pytest.mark.skipif(
    not requires_torch_version("2.16"), reason="helion.inductor needs torch 2.16"
)
@onlyBackends(["triton"])
@skipIfRefEager("ref eager mode generates no code")
def test_randint64_in_a_combine_function_keeps_the_portable_words() -> None:
    # The Inductor helper draws its words through ``_philox_words`` itself,
    # while the combine function is traced.
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def reduce_by_randint64_rank(x: torch.Tensor) -> torch.Tensor:
        m, _ = x.shape
        reduced = torch.empty([m], dtype=x.dtype, device=x.device)
        for tile in hl.tile(m):
            reduced[tile] = hl.reduce(_pick_by_randint64_rank, x[tile, :], dim=1)
        return reduced

    with cpu_render_target():
        bound = cpu_bind(
            reduce_by_randint64_rank, (torch.zeros(16, 64, dtype=torch.int64),)
        )
        code = bound.to_code(bound.config_spec.default_config())
    assert "tl.reduce(" in code, code
    assert "tl.randint4x(" not in code, code
