"""The autotuner's seeds for attention's chained matmuls on MPP
(``metal/mpp_chain_heuristic.py``), from CPU binds."""

from __future__ import annotations

from typing import TYPE_CHECKING
import unittest
from unittest import mock

import pytest
import torch

import helion
from helion._compiler.metal import mpp_chain_heuristic
from helion._compiler.metal.mpp_chain_heuristic import MetalMppChainHeuristic
from helion._testing import skipUnlessBackends
from helion._testing.metal import attention_q_before_loop
from helion._testing.metal import heuristic_seeds
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

# Metal codegen only: other backends' CPU lanes skip the module.
pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

F32 = torch.float32


@helion.kernel(backend="metal", static_shapes=True)
def split_keys(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, chunks: int
) -> torch.Tensor:
    """Each chunk of keys' unnormalized partial attention (flash decoding):
    a key loop whose range the runtime ``chunks`` sets."""
    g, r, d = q.size()
    n = k.size(1)
    hl.specialize(d)
    span = (n + chunks - 1) // chunks
    o = torch.empty([chunks, g, r, d], dtype=F32, device=q.device)
    for tile_c, tile_g, tile_r in hl.tile([chunks, g, r], block_size=[1, None, None]):
        begin = tile_c.begin * span
        end = min(begin + span, n)
        m_i = hl.full([tile_g, tile_r], float("-inf"), dtype=F32)
        acc = hl.zeros([tile_g, tile_r, d], dtype=F32)
        qt = q[tile_g, tile_r, :]
        for tile_n in hl.tile(begin, end):
            qk = torch.bmm(qt, k[tile_g, tile_n, :].transpose(1, 2), out_dtype=F32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp2(qk - m_ij[:, :, None])
            acc = acc * torch.exp2(m_i - m_ij)[:, :, None]
            acc = torch.baddbmm(acc, p.to(v.dtype), v[tile_g, tile_n, :])
            m_i = m_ij
        o[tile_c.begin, tile_g, tile_r, :] = acc
    return o


@helion.kernel(backend="metal", static_shapes=True)
def scores_and_weighted(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention's blocks without its chain: the scores are stored, and the
    values' row-side operand is read from ``w``, not computed in the loop."""
    b, m, d = q.size()
    n = k.size(1)
    hl.specialize(d)
    scores = torch.empty([b, m, n], dtype=F32, device=q.device)
    out = torch.empty([b, m, d], dtype=F32, device=q.device)
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        acc = hl.zeros([tile_b, tile_m, d], dtype=F32)
        qt = q[tile_b, tile_m, :]
        for tile_n in hl.tile(n):
            scores[tile_b, tile_m, tile_n] = torch.bmm(
                qt, k[tile_b, tile_n, :].transpose(1, 2), out_dtype=F32
            )
            acc = torch.baddbmm(acc, w[tile_b, tile_m, tile_n], v[tile_b, tile_n, :])
        out[tile_b, tile_m, :] = acc
    return scores, out


@helion.kernel(backend="metal", static_shapes=True)
def wide_key_floor(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Attention whose key block's search floor (512) is past one MPP op."""
    b, m, d = q.size()
    n = k.size(1)
    hl.specialize(d)
    block_n = hl.register_block_size(512, 1024)
    out = torch.empty_like(q)
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=F32)
        l_i = hl.zeros([tile_b, tile_m], dtype=F32)
        acc = hl.zeros([tile_b, tile_m, d], dtype=F32)
        qt = q[tile_b, tile_m, :]
        for tile_n in hl.tile(n, block_size=block_n):
            qk = torch.bmm(qt, k[tile_b, tile_n, :].transpose(1, 2), out_dtype=F32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp2(qk - m_ij[:, :, None])
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = acc * alpha[:, :, None]
            acc = torch.baddbmm(acc, p.to(v.dtype), v[tile_b, tile_n, :])
            m_i = m_ij
        out[tile_b, tile_m, :] = (acc / l_i[:, :, None]).to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def two_mm(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Two K-loop matmuls of one output tile: no chain through a loop."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
            acc = torch.addmm(acc, x[tile_m, tile_k], z[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


def _seeds(bound: BoundKernel) -> list[tuple[object, object, object]]:
    """The heuristic's seeds' ``(block_sizes, num_warps, loop_orders)``."""
    seeds = heuristic_seeds(MetalMppChainHeuristic, bound)
    for seed in seeds:
        assert seed.config["metal_matmul"] == "mpp"
    return [
        (c.config["block_sizes"], c.config["num_warps"], c.config["loop_orders"])
        for c in seeds
    ]


def _attention_args(b: int, s: int, d: int = 128) -> tuple[torch.Tensor, ...]:
    return tuple(torch.randn(b, s, d, dtype=torch.float16) for _ in range(3))


def _split_args(rows: int, keys: int, chunks: int) -> tuple[object, ...]:
    return (
        torch.randn(8, rows, 128, dtype=torch.float16),
        torch.randn(8, keys, 128, dtype=torch.float16),
        torch.randn(8, keys, 128, dtype=torch.float16),
        chunks,
    )


class TestMppChainSeeds(unittest.TestCase):
    def test_attention(self) -> None:
        """Every tile, the rows' loop dim first (several row tiles), planted
        at bind through the registry ahead of the search surface's seeds."""
        bound = attention_q_before_loop.bind(_attention_args(4, 512))
        rows_first = [[1, 0]]
        expected = [
            ([32, 128], 4, rows_first),
            ([64, 64], 8, rows_first),
            ([16, 64], 2, rows_first),
        ]
        self.assertEqual(_seeds(bound), expected)
        spec = bound.config_spec
        self.assertIn(MetalMppChainHeuristic.name, spec.autotuner_heuristics)
        planted = [
            (c.config["block_sizes"], c.config["num_warps"], c.config["loop_orders"])
            for c in spec.compiler_seed_configs[: len(expected)]
        ]
        self.assertEqual(planted, expected)

    def test_short_keys_cap_the_key_block(self) -> None:
        """64 keys: no key block past them."""
        self.assertEqual(
            [
                s[0]
                for s in _seeds(attention_q_before_loop.bind(_attention_args(4, 64)))
            ],
            [[32, 64], [64, 64], [16, 64]],
        )

    def test_wide_head_takes_four_simd_groups(self) -> None:
        """A 256-wide head makes the values' op tile wide, which needs four
        SIMD groups (``mpp_matmul.WIDE_MIN_SIMDGROUPS``)."""
        self.assertEqual(
            [
                s[1]
                for s in _seeds(
                    attention_q_before_loop.bind(_attention_args(4, 512, 256))
                )
            ],
            [4, 8, 4],
        )

    def test_head_past_one_op_gets_none(self) -> None:
        """A 512-wide head, the scores' K and the values' N whole in each
        op, which no MPP op covers."""
        self.assertEqual(
            _seeds(attention_q_before_loop.bind(_attention_args(4, 512, 512))), []
        )

    def test_block_floor_past_one_op_gets_none(self) -> None:
        """A 512-key floor on the key block: every tile's scores N and
        values K past one op, so no seed."""
        q = torch.randn(4, 64, 128, dtype=torch.float16)
        k = torch.randn(4, 1024, 128, dtype=torch.float16)
        bound = wide_key_floor.bind((q, k, k.clone()))
        self.assertIsNotNone(mpp_chain_heuristic.find_chain(bound.config_spec))
        self.assertEqual(_seeds(bound), [])

    def test_rows_in_one_tile_keep_the_loop_order(self) -> None:
        """64 rows: the 64-row tile takes them all and keeps the default
        order; the narrower ones run the rows' dim first.  The chunks' key
        loop has runtime bounds, so no key block is capped."""
        default = [[0, 1, 2]]
        rows_first = [[2, 0, 1]]
        self.assertEqual(
            _seeds(split_keys.bind(_split_args(64, 32768, 64))),
            [
                ([1, 32, 128], 4, rows_first),
                ([1, 64, 64], 8, default),
                ([1, 16, 64], 2, rows_first),
            ],
        )

    def test_few_rows_take_8_row_tiles(self) -> None:
        """4 rows: the few-row tiles, 8 rows each, one tile covering the
        rows, so the loop order stays.  64-key chunks keep the 128- and
        256-key tiles: their length is a runtime value."""
        self.assertEqual(
            _seeds(split_keys.bind(_split_args(4, 1024, 16))),
            [
                ([1, 8, 256], 16, [[0, 1, 2]]),
                ([1, 8, 128], 4, [[0, 1, 2]]),
                ([1, 8, 64], 2, [[0, 1, 2]]),
            ],
        )

    def test_16_rows_keep_the_16_row_tiles(self) -> None:
        """16 rows: every tile capped to them, each SIMD group keeping its
        share of a tile's rows; the repeats drop."""
        self.assertEqual(
            _seeds(split_keys.bind(_split_args(16, 1024, 16))),
            [
                ([1, 16, 128], 2, [[0, 1, 2]]),
                ([1, 16, 64], 2, [[0, 1, 2]]),
            ],
        )

    def test_values_operand_read_from_memory_gets_none(self) -> None:
        """Two matmuls over attention's blocks whose values' row-side
        operand is read from memory, not computed in the loop: no chain."""
        q, k, v = _attention_args(4, 512)
        w = torch.randn(4, 512, 512, dtype=torch.float16)
        self.assertEqual(_seeds(scores_and_weighted.bind((q, k, v, w))), [])

    def test_unchained_matmuls_get_none(self) -> None:
        x = torch.randn(512, 512, dtype=torch.float16)
        self.assertEqual(_seeds(two_mm.bind((x, x.clone(), x.clone()))), [])

    def test_no_seeds_where_mpp_is_unavailable(self) -> None:
        bound = attention_q_before_loop.bind(_attention_args(4, 512))
        with mock.patch.object(
            mpp_chain_heuristic, "mpp_available", return_value=False
        ):
            self.assertEqual(_seeds(bound), [])


if __name__ == "__main__":
    unittest.main()
