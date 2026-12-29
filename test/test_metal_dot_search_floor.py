"""The Metal search's floor of 8 for a matmul's M and N blocks
(``MetalBackend.min_dot_search_size``): defaults keep ``min_dot_size``'s
16, and a searched MPP config with M and N both at 8 is raised
(``search_surface._fit_mpp_tiles``), from CPU binds."""

from __future__ import annotations

from typing import TYPE_CHECKING
import unittest

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.metal import addmm_k_loop
from helion._testing.metal import attention_q_before_loop
from helion._testing.metal import render_msl
from helion._testing.metal_fragment import affine_args
from helion._testing.metal_fragment import affine_mm
from helion._testing.metal_fragment import fragment_atom
from helion._testing.metal_fragment import fragment_config
from helion._testing.metal_registers import register_config
import helion.language as hl

if TYPE_CHECKING:
    from helion.autotuner.config_spec import ConfigSpec

# Metal codegen only: other backends' CPU lanes skip the module.
pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

F16 = torch.float16


@helion.kernel(backend="metal", static_shapes=True)
def whole_n(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A K loop over row tiles whose N is the whole, static width of y."""
    m, k = x.size()
    n = hl.specialize(y.size(1))
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tm in hl.tile(m):
        acc = hl.zeros([tm, n], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], y[tk, :])
        out[tm, :] = acc
    return out


def _spec(m: int, n: int, k: int) -> ConfigSpec:
    x = torch.randn(m, k, dtype=F16)
    y = torch.randn(k, n, dtype=F16)
    return addmm_k_loop.bind((x, y)).config_spec


def _ranges(spec: ConfigSpec) -> list[tuple[int, int, int]]:
    """Each block's search range and default: ``(low, high, default)``."""
    return [
        (f.low, f.high, f.default())
        for item in spec.block_sizes
        for f in [item._fragment(spec)]
    ]


@helion.kernel(backend="metal", static_shapes=True)
def fixed_columns(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A K loop over tiles of 8 columns, the kernel's own fixed block."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tm, tn in hl.tile([m, n], block_size=[None, 8]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], y[tk, tn])
        out[tm, tn] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def bounded_rows(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A matmul over row tiles bounded by an outer tile of the rows."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for outer in hl.tile(m):
        for tm in hl.tile(outer.begin, outer.end):
            for tn in hl.tile(n):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], y[tk, tn])
                out[tm, tn] = acc
    return out


class TestMetalDotSearchFloor(unittest.TestCase):
    def test_m_and_n_search_from_8_k_from_16(self) -> None:
        """M and N search from 8, K from 16; the default is unchanged."""
        spec = _spec(256, 256, 256)
        self.assertEqual(_ranges(spec), [(8, 256, 16), (8, 256, 16), (16, 256, 16)])
        self.assertEqual(spec.default_config().config["block_sizes"], [16, 16, 16])

    def test_few_rows_keep_their_default(self) -> None:
        """4 rows: the default's row block stays 16, and the search's ceiling
        with it, as under a floor of 16; the search reaches 8."""
        spec = _spec(4, 256, 256)
        self.assertEqual(_ranges(spec)[0], (8, 16, 16))
        self.assertEqual(spec.default_config().config["block_sizes"], [16, 16, 16])

    def test_attention_rows_from_8_keys_from_16(self) -> None:
        """Attention's key block is the scores' N and the values' K: it keeps
        16, and its query rows search from 8."""
        q, k, v = (torch.randn(4, 512, 128, dtype=F16) for _ in range(3))
        spec = attention_q_before_loop.bind((q, k, v)).config_spec
        self.assertEqual([low for low, _, _ in _ranges(spec)], [8, 16])
        self.assertEqual(spec.default_config().config["block_sizes"], [32, 32])

    def test_a_provided_8_stays(self) -> None:
        """A provided config's 8-row block runs as given; under a floor of 16
        it was raised to 16."""
        spec = _spec(64, 64, 64)
        config = helion.Config(block_sizes=[8, 16, 16], metal_matmul="scalar")
        spec.normalize(config)
        self.assertEqual(config["block_sizes"], [8, 16, 16])

    def test_mpp_with_m_and_n_at_8_takes_16_columns(self) -> None:
        """An MPP config with M and N at 8, which ``matmul2d`` refuses,
        takes 16 columns, searched or provided (a provided one compiled
        under the floor of 16, which raised both); a fragment one keeps its
        tile."""
        spec = _spec(64, 64, 64)
        mpp = helion.Config(block_sizes=[8, 8, 16], metal_matmul="mpp")
        spec.normalize(mpp, _fix_invalid=True)
        self.assertEqual(mpp["block_sizes"], [8, 16, 16])
        provided = helion.Config(block_sizes=[8, 8, 16], metal_matmul="mpp")
        spec.normalize(provided)
        self.assertEqual(provided["block_sizes"], [8, 16, 16])
        fragment = helion.Config(block_sizes=[8, 8, 16], metal_matmul="fragment")
        spec.normalize(fragment, _fix_invalid=True)
        self.assertEqual(fragment["block_sizes"], [8, 8, 16])

    def test_mpp_draw_takes_16_rows_where_columns_cannot(self) -> None:
        """N the whole, static width of 8 columns: the rows take 16."""
        x = torch.randn(64, 64, dtype=F16)
        y = torch.randn(64, 8, dtype=F16)
        spec = whole_n.bind((x, y)).config_spec
        mpp = helion.Config(block_sizes=[8, 16], metal_matmul="mpp")
        spec.normalize(mpp, _fix_invalid=True)
        self.assertEqual(mpp["block_sizes"], [16, 16])

    def test_mpp_with_a_fixed_8_column_tile_takes_16_rows(self) -> None:
        """N a fixed tile of 8 columns, which the config doesn't hold: the
        rows take 16."""
        x = torch.randn(64, 64, dtype=F16)
        y = torch.randn(64, 64, dtype=F16)
        spec = fixed_columns.bind((x, y)).config_spec
        mpp = helion.Config(block_sizes=[8, 16], metal_matmul="mpp")
        spec.normalize(mpp)
        self.assertEqual(mpp["block_sizes"], [16, 16])

    def test_refused_8_row_configs_compile_at_16(self) -> None:
        """A provided config whose 8-row block codegen refuses, a fragment
        row split of 8 rows over 2 SIMD groups or MPP on 16 explicit
        threads, is generated again with the floor's 16 rows
        (``MetalRetry``): the MSL of its config at 16, as the floor of 16
        normalized it.  A searched row split gives the split up instead."""
        x = torch.randn(64, 64, dtype=F16)
        y = torch.randn(64, 64, dtype=F16)
        for knobs in (
            {"metal_matmul": "fragment", "num_warps": 1, "metal_fragment_row_split": 2},
            {"metal_matmul": "mpp", "num_warps": 1, "num_threads": [16, 2, 1]},
        ):
            with self.subTest(knobs=knobs):
                eight = render_msl(
                    addmm_k_loop,
                    (x, y),
                    helion.Config(block_sizes=[8, 16, 16], **knobs),
                )
                sixteen = render_msl(
                    addmm_k_loop,
                    (x, y),
                    helion.Config(block_sizes=[16, 16, 16], **knobs),
                )
                self.assertEqual(eight, sixteen)
        spec = _spec(64, 64, 64)
        searched = helion.Config(
            block_sizes=[8, 16, 16],
            metal_matmul="fragment",
            num_warps=1,
            metal_fragment_row_split=2,
        )
        spec.normalize(searched, _fix_invalid=True)
        self.assertEqual(searched["block_sizes"], [8, 16, 16])
        self.assertNotIn("metal_fragment_row_split", searched.config)

    def test_refused_8_rows_keep_their_other_values(self) -> None:
        """The retry raises only the blocks: an MPP config on 16 explicit
        threads with no num_warps, which normalization leaves at 4 for the
        8-row tile's 16 threads, half a SIMD group, compiles at 16 rows with
        those 4 (the floor of 16 normalized it to one SIMD group)."""
        args = affine_args(4, 32, 16, 64, 4096)
        eight = render_msl(
            affine_mm,
            args,
            register_config([8, 16, 64], [16, 2, 1], metal_matmul="mpp"),
        )
        sixteen = render_msl(
            affine_mm,
            args,
            register_config([16, 16, 64], [16, 2, 1], metal_matmul="mpp", num_warps=4),
        )
        self.assertEqual(eight, sixteen)

    def test_backoff_skips_a_block_normalization_restores(self) -> None:
        """Halving an MPP config's 16 columns to 8, which normalization
        raises back (8 rows and 8 columns), halves the outer rows instead."""
        x = torch.randn(8, 64, dtype=F16)
        y = torch.randn(64, 64, dtype=F16)
        spec = bounded_rows.bind((x, y)).config_spec
        shrunk = spec.shrink_block_sizes_once(
            helion.Config(block_sizes=[8, 8, 16, 16], metal_matmul="mpp")
        )
        assert shrunk is not None
        self.assertEqual(shrunk["block_sizes"], [4, 8, 16, 16])

    def test_bounded_rows_keep_their_default(self) -> None:
        """Row tiles bounded by an outer tile of 8 rows: the default keeps
        the matmul's 16 rows; a searched block of 8 stays."""
        x = torch.randn(8, 64, dtype=F16)
        y = torch.randn(64, 64, dtype=F16)
        spec = bounded_rows.bind((x, y)).config_spec
        default = spec.default_config().config["block_sizes"]
        inner = spec.block_sizes.block_id_to_index(
            next(
                s.block_id
                for s in spec.block_sizes
                if s.bounded_by_block_id is not None
            )
        )
        self.assertEqual(default[inner], 16)
        searched = helion.Config(
            block_sizes=[8 if i == inner else b for i, b in enumerate(default)]
        )
        spec.normalize(searched, _fix_invalid=True)
        self.assertEqual(searched["block_sizes"][inner], 8)

    @pytest.mark.m5
    def test_8_row_fragments_keep_off_the_16x16_atom(self) -> None:
        """Where the 16x16 atom is available (the M5's), an 8-row fragment
        tile lowers on the 8x8 atom (``fragment_mma.nax_refusal``), a 16-row
        one on the 16x16 atom."""
        x = torch.randn(64, 64, dtype=torch.bfloat16)
        y = torch.randn(64, 64, dtype=torch.bfloat16)
        with fragment_atom(True):
            eight = render_msl(addmm_k_loop, (x, y), fragment_config([8, 8, 32]))
            sixteen = render_msl(addmm_k_loop, (x, y), fragment_config([16, 16, 32]))
        self.assertIn("simdgroup_multiply_accumulate", eight)
        self.assertNotIn("matmul2d_descriptor(16, 16, 32", eight)
        self.assertIn("matmul2d_descriptor(16, 16, 32", sixteen)


if __name__ == "__main__":
    unittest.main()
