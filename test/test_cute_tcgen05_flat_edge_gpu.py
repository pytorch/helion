"""GPU tests of tcgen05 kernels over ragged tiles, and of the autotune-off
default tiles.

The flat one-CTA pipeline, the persistent one-CTA N-edge tiles, the staged
rows' one-tile lookahead and the ragged two-CTA search; autotune-off default
tiles where the B200 defaults promote (``TestCuteTcgen05DefaultTilesGpu``).

Partial M / N output tiles and a K tail used to take the one-warp scalar
SMEM producer and store 16-bit scalars; the flat pipeline now loads every
box through TMA (zero-filled past the extents) and stores interior tiles as
vectors and fringe tiles chunk-predicated. These tests pin flat tcgen05
configs over odd extents for the plain, transposed, bias, fp16 and batched
GEMMs and check the results against torch.
"""

from __future__ import annotations

import itertools
import unittest
from unittest.mock import patch

import pytest
import torch

from test._cute_kernels import _gemm

import helion
from helion._compiler.cute.autotune.heuristics.cute_tcgen05_default import (
    CuteTcgen05DefaultTileHeuristic,
)
from helion._compiler.cute.dense_aligned_n import carrier_n
from helion._compiler.cute.dense_aligned_n import dense_aligned_n_defaults
from helion._compiler.cute.tcgen05_config import seeds
from helion._hardware import get_hardware_info
from helion._testing import DEVICE
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing import skipIfLowVRAM
from helion._testing import skipIfNotCUDA
from helion._testing.cute_aux import rank_two_aux
from helion._testing.cute_aux import two_residual_aux
from helion._testing.cute_dense_tcgen05 import aligned_n_bf16_config
from helion._testing.cute_dense_tcgen05 import bias_mm_into
from helion._testing.cute_dense_tcgen05 import bias_residual_mm_into
from helion._testing.cute_dense_tcgen05 import clustered_edge_config
from helion._testing.cute_dense_tcgen05 import column_scale_mm_into
from helion._testing.cute_dense_tcgen05 import mask_mm_into
from helion._testing.cute_dense_tcgen05 import one_plus_scale_mm_into
from helion._testing.cute_dense_tcgen05 import paired_m_hybrid_store_config
from helion._testing.cute_dense_tcgen05 import plain_bmm_into
from helion._testing.cute_dense_tcgen05 import plain_mm_into
from helion._testing.cute_dense_tcgen05 import promoted_bias_mm_into
from helion._testing.cute_dense_tcgen05 import relu_mm
from helion._testing.cute_dense_tcgen05 import residual_mm_into
from helion._testing.cute_dense_tcgen05 import scale_bias_mm_into
from helion._testing.cute_dense_tcgen05 import scaled_bmm_args
from helion._testing.cute_dense_tcgen05 import scaled_bmm_into
from helion._testing.cute_dense_tcgen05 import without_product_tile_default
from helion._testing.cute_operand_prologue_kernels import k_gather_rows_a
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="tcgen05 requires an SM100 or SM103 GPU",
)


def _has_sms_for_128_row_pairs(m: int, n: int) -> bool:
    """Whether the device seeds the 128-row pair family on an ``m x n``
    grid: where its 256-row pairs take fewer than half the SMs
    (``repair.plain_pair128_widths``). 2000 x 2000 has 64 of them, so its
    128-row seeds exist from 130 SMs up; 1000 x 1000 has 16."""
    sms = torch.cuda.get_device_properties(torch.device(DEVICE)).multi_processor_count
    return -(-m // 256) * -(-n // 256) < sms // 2


def _promotes_b200_defaults() -> bool:
    """The default-tile heuristic promotes on its targets only
    (``CuteTcgen05DefaultTileHeuristic.PROMOTE_TARGETS``), and the default
    tests pin wave quantization over a B200's 148 SMs."""
    if not torch.cuda.is_available():
        return False
    device = torch.device(DEVICE)
    hardware = get_hardware_info(device)
    return (
        hardware.device_kind,
        hardware.compute_capability,
    ) in CuteTcgen05DefaultTileHeuristic.PROMOTE_TARGETS and (
        torch.cuda.get_device_properties(device).multi_processor_count >= 148
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_column(
    a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor, out: torch.Tensor
) -> None:
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = (acc + bias[rows].to(torch.float32)[:, None]).to(out.dtype)


@helion.kernel(static_shapes=True)
def _bias_gemm(a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = (acc + bias[tile_n]).to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def _bmm_into(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    batch, m, k = a.size()
    _, _, n = b.size()
    for tile_b, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_b, tile_m, tile_k], b[tile_b, tile_k, tile_n]
            )
        out[tile_b, tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def _bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    batch, m, k = a.size()
    _, _, n = b.size()
    out = torch.empty([batch, m, n], dtype=a.dtype, device=a.device)
    for tile_b, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_b, tile_m, tile_k], b[tile_b, tile_k, tile_n]
            )
        out[tile_b, tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def _gemm_into(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


# The direct (register-to-global) store of
# ``test_batched_256_row_pairs_run_aligned_widths``.
_DIRECT: dict[str, object] = {"tcgen05_c_store_mode": "direct"}


def _check_bias_mm(m: int, n: int, k: int, config: helion.Config) -> None:
    def sample(*size: int) -> torch.Tensor:
        return torch.randint(-2, 3, size, device=DEVICE, dtype=torch.bfloat16)

    a, b, bias = sample(m, k), sample(n, k).T, sample(n)
    out = torch.full((m, n), torch.nan, dtype=a.dtype, device=DEVICE)
    bound = bias_mm_into.bind((a, b, bias, out))
    bound.set_config(config)
    bound(a, b, bias, out)
    expected = (a.float() @ b.float() + bias.float()).to(out.dtype)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


def _flat_config(block_sizes: list[int], stages: int = 4) -> helion.Config:
    return helion.Config(
        block_sizes=block_sizes,
        indexing=["tensor_descriptor"] * 3,
        pid_type="flat",
        tcgen05_cluster_m=1,
        tcgen05_ab_stages=stages,
        l2_groupings=[1],
    )


@onlyBackends(["cute"])
@skipIfNotCUDA()
class TestCuteTcgen05FlatEdgeGpu(RefEagerTestDisabled, TestCase):
    def _check(
        self,
        kernel: helion.Kernel,
        args: tuple[torch.Tensor, ...],
        expected: torch.Tensor,
        block_sizes: list[int],
        *,
        stages: int = 4,
        rtol: float = 1e-2,
        atol: float = 1e-1,
    ) -> None:
        bound = kernel.bind(args)
        config = _flat_config(block_sizes, stages)
        code = bound.to_code(config)
        # TMA producers for A and B, no scalar SMEM producer fallback.
        self.assertIn("tma_tensor_a", code)
        self.assertIn("tma_tensor_b", code)
        self.assertNotIn("tcgen05_scalar_smem_mbar", code)
        bound.set_config(config)
        torch.testing.assert_close(bound(*args), expected, rtol=rtol, atol=atol)

    def test_double_edge_and_k_tail(self) -> None:
        a = torch.randn(1000, 1000, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(1000, 1000, device=DEVICE, dtype=torch.bfloat16)
        self._check(_gemm, (a, b), a @ b, [128, 256, 64])
        self._check(_gemm, (a, b), a @ b, [128, 128, 64])
        # 256-byte K packets (bk=128) over the same ragged tiles (three
        # stages: the SMEM budget of the validated non-TVM-FFI path).
        self._check(_gemm, (a, b), a @ b, [128, 128, 128], stages=3)

    def test_k_tail_only(self) -> None:
        a = torch.randn(1024, 1000, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(1000, 1024, device=DEVICE, dtype=torch.bfloat16)
        self._check(_gemm, (a, b), a @ b, [128, 256, 64])

    def test_m_edge_only_and_n_edge_only(self) -> None:
        a = torch.randn(1000, 1024, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(1024, 1024, device=DEVICE, dtype=torch.bfloat16)
        self._check(_gemm, (a, b), a @ b, [128, 256, 64])
        a = torch.randn(1024, 1024, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(1024, 1000, device=DEVICE, dtype=torch.bfloat16)
        self._check(_gemm, (a, b), a @ b, [128, 256, 64])

    def test_n_not_a_vector_multiple(self) -> None:
        # 999 columns of a contiguous output: the store's vector width divides
        # the row stride (999 itself), so whole predicated chunks cover the
        # N edge and the element tail stays dead.
        a = torch.randn(777, 555, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(555, 999, device=DEVICE, dtype=torch.bfloat16)
        self._check(_gemm, (a, b), a @ b, [128, 128, 64])

    def test_n_edge_straddles_a_vector_of_a_padded_output(self) -> None:
        # Rows 1024 elements apart take 16-byte vectors, and the seven columns
        # past the last whole one take pieces of 4, 2 and 1 elements. An output
        # that starts 1, 2 or 4 columns into its rows takes narrower vectors.
        for n, start in ((999, 0), (994, 0), (999, 1), (999, 2), (999, 4)):
            a, b = (
                torch.randint(-2, 3, shape, device=DEVICE, dtype=torch.bfloat16)
                for shape in ((777, 555), (555, n))
            )
            rows = torch.full((777, 1024), torch.nan, device=DEVICE, dtype=a.dtype)
            out = rows[:, start : start + n]
            bound = _gemm_into._bind_isolated((a, b, out))
            config = _flat_config([128, 128, 64])
            code = bound.to_code(config)
            # The chunk-predicated fringe store and its tail.
            self.assertIn("tcgen05_edge_pred", code)
            self.assertIn("tcgen05_edge_tail_pred", code)
            bound.set_config(config)
            bound(a, b, out)
            expected = torch.full_like(rows, torch.nan)
            expected[:, start : start + n] = a.float() @ b.float()
            torch.testing.assert_close(rows, expected, rtol=0, atol=0, equal_nan=True)

    @skipIfLowVRAM(required_bytes=8 * 1024**3)
    def test_an_output_of_more_than_two_billion_elements(self) -> None:
        # The threads store rows of 32641 elements, which TMA does not take. The
        # last tile starts at element 2,155,872,768, or -2,139,094,528 in int32.
        m, n, k = 66304, 32641, 64
        a, b = (
            torch.randint(-2, 3, shape, device=DEVICE, dtype=torch.int8).bfloat16()
            for shape in ((m, k), (k, n))
        )

        def check(kernel: helion.Kernel, l2_grouping: int, *args: torch.Tensor) -> None:
            config = helion.Config(
                block_sizes=[256, 256, 64],
                l2_groupings=[l2_grouping],
                pid_type="persistent_interleaved",
                tcgen05_cluster_m=2,
            )
            out = kernel._bind_isolated(args).compile_config(config)(*args)
            for rows in (slice(0, 512), slice(m - 1024, m)):
                expected = (a[rows].float() @ b.float()).bfloat16()
                self.assertTrue(torch.equal(out[rows], expected))

        for l2_grouping in (1, 32):
            with self.subTest(l2_grouping=l2_grouping):
                out = torch.zeros((m, n), device=DEVICE, dtype=torch.bfloat16)
                check(_gemm_into, l2_grouping, a, b, out)
                del out
        # (no argument of _gemm shows the size of its output)
        check(_gemm, 1, a, b)

    def test_int64_indices_beside_what_is_int32(self) -> None:
        """The number of an axis with one tile folds to cutlass.Int64(0), which CuTe DSL
        4.9.0 takes for no coordinate of TMA. The last line that a warp prefetches is
        clamped, and a row past the end of an index loads row 0."""

        def randn(*size: int) -> torch.Tensor:
            return torch.randn(size, device=DEVICE, dtype=torch.bfloat16)

        index = torch.randint(0, 600, (300,), device=DEVICE, dtype=torch.int32)
        x, w, z = randn(600, 256), randn(256, 256), randn(128, 768)
        v = randn(2, 256, 256)
        for tiles, pair, kernel, args, expected in (
            ([256, 128, 64], "auto", _gemm, (x[:1], w), x[:1] @ w),
            ([1, 256, 128, 64], "two", _bmm, (y := randn(2, 1, 256), v), y @ v),
            ([512, 256, 64], "auto", _gemm, (y := randn(512, 256), w), y @ w),
            # (one tile along K, whose lines the pair prefetches)
            ([128, 128, 64], "two", _gemm, (y := randn(128, 1000).T, z), y @ z),
            ([256, 256, 64], "auto", k_gather_rows_a, (x, index, w), x[index] @ w),
        ):
            with self.subTest(tiles=tiles):
                wide = helion.kernel(
                    kernel.fn,
                    backend="cute",
                    static_shapes=True,
                    autotune_effort="none",
                    index_dtype=torch.int64,
                )
                config = helion.Config(
                    block_sizes=tiles,
                    pid_type="persistent_interleaved",
                    tcgen05_cluster_m=2,
                    tcgen05_cta_group=pair,
                )
                bound = wide._bind_isolated(args)
                self.assertIn("cutlass.Int64(tcgen05_", bound.to_code(config))
                out = bound.compile_config(config)(*args)
                torch.testing.assert_close(out, expected, rtol=1e-2, atol=1)

    def test_transposed_operands_and_fp16(self) -> None:
        a = torch.randn(1000, 1000, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(1000, 1000, device=DEVICE, dtype=torch.bfloat16)
        self._check(_gemm, (a.T, b), a.T @ b, [128, 256, 64])
        self._check(_gemm, (a, b.T), a @ b.T, [128, 256, 64])
        a16 = torch.randn(1000, 1000, device=DEVICE, dtype=torch.float16)
        b16 = torch.randn(1000, 1000, device=DEVICE, dtype=torch.float16)
        self._check(_gemm, (a16, b16), a16 @ b16, [128, 256, 64])

    def test_flat_epilogue_operands(self) -> None:
        # The epilogue reads what it adds to the product while the K loop
        # runs, a thread's whole share of the tile at once
        # (test_cute_tcgen05_flat_aux_reads.py has the renders).  Small
        # integers make the FP32 accumulation exact, and an operand ends in
        # NaN, which a read past its last row or column would bring in.
        def integers(*shape: int) -> torch.Tensor:
            return torch.randint(-2, 3, shape, device=DEVICE, dtype=torch.bfloat16)

        def ended(*shape: int) -> torch.Tensor:
            padded = integers(*(size + 64 for size in shape))
            inside = tuple(slice(size) for size in shape)
            values = padded[inside].clone()
            padded.fill_(float("nan"))
            padded[inside] = values
            return padded[inside]

        k = 320
        # Whole tiles store through TMA, partial ones through registers. Each
        # operand runs on both.
        for m, n, tile, names in (
            (64, 256, [64, 64, 64], ("row", "residual", "mask")),
            (256, 1024, [128, 128, 64], ("column", "residual", "scale")),
            (43, 1000, [64, 64, 64], ("row", "column", "mask")),
            (100, 483, [64, 128, 64], ("wide", "scale")),
        ):
            x, w = integers(m, k), integers(n, k)
            product = x.float() @ w.float().T
            row, column, residual = ended(n), ended(m), ended(m, n)
            wide, mask = residual.float(), integers(m, n) > 0
            operands = {
                "row": (bias_mm_into, row, product + row),
                "column": (_add_column, column, product + column[:, None]),
                "residual": (residual_mm_into, residual, product + residual),
                "wide": (residual_mm_into, wide, product + wide),
                "scale": (one_plus_scale_mm_into, row, product * (1 + row)),
                "mask": (mask_mm_into, mask, product * mask),
            }
            for name in names:
                kernel, operand, expected = operands[name]
                with self.subTest(m=m, n=n, operand=name):
                    out = torch.full((m, n), float("nan"), device=DEVICE, dtype=x.dtype)
                    args = (x, w.T, operand, out)
                    bound = kernel._bind_isolated(args)
                    config = helion.Config(block_sizes=tile, pid_type="flat")
                    self.assertIn("tcgen05_acc_pipeline", bound.to_code(config))
                    bound.compile_config(config, allow_print=False)(*args)
                    torch.testing.assert_close(
                        out, expected.to(out.dtype), atol=0, rtol=0
                    )

    def test_bias_epilogue(self) -> None:
        a = torch.randn(1000, 1000, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(1000, 1000, device=DEVICE, dtype=torch.bfloat16)
        bias = torch.randn(1000, device=DEVICE, dtype=torch.bfloat16)
        self._check(_bias_gemm, (a, b, bias), a @ b + bias, [128, 256, 64])

    def test_rows_below_the_tile(self) -> None:
        # Decode-shaped GEMMs: M below the 64-row tile is one zero-filled tile,
        # a single row included (its block overshoots the extent of one).
        for rows in (16, 2, 1):
            a = torch.randn(rows, 4096, device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn(4096, 2048, device=DEVICE, dtype=torch.bfloat16)
            self._check(_gemm, (a, b), a @ b, [64, 64, 64])
        # ... and a batch of single rows (a decode bmm as written).
        a = torch.randn(4, 1, 1024, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(4, 1024, 256, device=DEVICE, dtype=torch.bfloat16)
        self._check(_bmm, (a, b), torch.bmm(a, b), [1, 64, 128, 64])

    def test_ragged_batched(self) -> None:
        a = torch.randn(4, 256, 1000, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(4, 1000, 257, device=DEVICE, dtype=torch.bfloat16)
        self._check(_bmm, (a, b), torch.bmm(a, b), [1, 128, 128, 64])
        a = torch.randn(2, 1000, 1000, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(2, 1000, 1000, device=DEVICE, dtype=torch.bfloat16)
        self._check(_bmm, (a, b), torch.bmm(a, b), [1, 128, 256, 64])

    def test_batched_tf32_loads_through_tma(self) -> None:
        # fp32 batches computed as tf32 run the tcgen05 MMA over their rank-3
        # TMA tensors (``cute_mma._batched_tf32_tma_operands``): the tf32
        # products, against an fp64 reference, on the search's one-CTA tiles
        # (persistent 64x128 over 64-deep fp32 k-blocks, 128x128 over 32-deep
        # ones beside four C stages, flat 64x128 over partial M and N tiles),
        # b N-major and K-major, and at the default config. A persistent tile
        # over partial tiles keeps the SIMT lowering (no TMA). The output
        # starts NaN, so a tile left unwritten fails.
        cases = (
            (64, 128, 128, 128, False, [1, 64, 128, 64], 4, 2, "persistent"),
            (16, 128, 128, 256, True, [1, 128, 128, 32], 6, 4, "persistent"),
            (8, 96, 72, 48, False, [1, 64, 128, 32], 4, 2, "flat"),
            (8, 96, 72, 48, False, [1, 64, 128, 32], 4, 2, "persistent"),
        )
        for batch, m, n, k, b_k_major, block_sizes, ab_stages, c_stages, pid in cases:
            a = torch.randn(batch, m, k, device=DEVICE, dtype=torch.float32)
            if b_k_major:
                b = torch.randn(batch, n, k, device=DEVICE).transpose(1, 2)
            else:
                b = torch.randn(batch, k, n, device=DEVICE, dtype=torch.float32)
            expected = torch.bmm(a.double(), b.double()).float()
            out = torch.full(
                (batch, m, n), float("nan"), device=DEVICE, dtype=torch.float32
            )
            bound = _bmm_into.bind((a, b, out))
            self.assertTrue(bound.config_spec.tcgen05.search_enabled)
            config = bound.config_spec.autotune_reference_config()
            config.config.update(
                block_sizes=block_sizes,
                pid_type="persistent_interleaved" if pid == "persistent" else "flat",
                tcgen05_persistence_model=(
                    "static_persistent" if pid == "persistent" else "non_persistent"
                ),
                tcgen05_ab_stages=ab_stages,
                tcgen05_c_stages=c_stages,
            )
            tma = pid == "flat" or m % block_sizes[1] == n % block_sizes[2] == 0
            for candidate, on_tma in (
                (config, tma),
                (bound.config_spec.default_config(), True),
            ):
                code = bound.to_code(candidate)
                self.assertEqual(
                    "'input_dtype': 'cutlass.TFloat32'" in code, on_tma, candidate
                )
                self.assertEqual("tma_tensor_a" in code, on_tma, candidate)
                out.fill_(float("nan"))
                bound.set_config(candidate)
                bound(a, b, out)
                torch.testing.assert_close(out, expected, rtol=2e-2, atol=0.25)
        # Whole-tile configs whose fp32 tcgen05 lowering is refused (a split
        # epilogue store) run the exact scalar fallback over the K loop's
        # lanes, on the generic thread layout and schedule: the reference
        # config, flat 64x32 tiles and persistent 64x128 ones of 4 x 512^3,
        # where a K loop without lanes summed one k per K tile (relative
        # error 0.97).
        a = torch.randn(4, 512, 512, device=DEVICE, dtype=torch.float32)
        b = torch.randn(4, 512, 512, device=DEVICE, dtype=torch.float32)
        expected = torch.bmm(a.double(), b.double()).float()
        out = torch.full_like(expected, float("nan"))
        bound = _bmm_into.bind((a, b, out))
        self.assertTrue(bound.config_spec.tcgen05.search_enabled)
        for update in (
            {},
            {
                "block_sizes": [1, 64, 32, 16],
                "pid_type": "flat",
                "tcgen05_persistence_model": "non_persistent",
            },
            {
                "block_sizes": [1, 64, 128, 64],
                "pid_type": "persistent_interleaved",
                "tcgen05_persistence_model": "static_persistent",
            },
        ):
            config = bound.config_spec.autotune_reference_config()
            config.config.update(update, epilogue_subtile=2)
            code = bound.to_code(config)
            self.assertNotIn("cutlass.TFloat32", code, config)
            out.fill_(float("nan"))
            bound.set_config(config)
            bound(a, b, out)
            torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-3)

    def test_ragged_batched_matrices_run_one_pair_each(self) -> None:
        # One persistent 256x256 CTA pair per ragged matrix (the planner's
        # batched_pair_matrix): TMA zero-fills past each matrix and the 3-D
        # TMA store clips at its edges, the batch being its own TensorMap
        # dim. The ragged N keeps CuTe's four (128, 64) rounds rather than
        # eight (128, 32) ones (``tcgen05_plain_narrow_subtile_covers_n``):
        # the rule counts one matrix's tiles (one here, not a wave's worth),
        # and one K block per tile leaves the epilogue the critical path.
        # 300 matrices give the pairs several tiles each; 192 x 176 has whole
        # 64-row heights in M and a ragged N.
        for batch, m, n in ((300, 200, 200), (6, 192, 176)):
            a = torch.randn(batch, m, 64, device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn(batch, 64, n, device=DEVICE, dtype=torch.bfloat16)
            out = torch.full(
                (batch, m, n), float("nan"), device=DEVICE, dtype=torch.bfloat16
            )
            bound = _bmm_into.bind((a, b, out))
            config = bound.config_spec.default_config()
            config.config.update(
                block_sizes=[1, 256, 256, 64],
                pid_type="persistent_interleaved",
                tcgen05_persistence_model="static_persistent",
                tcgen05_cluster_m=2,
                tcgen05_ab_stages=4,
            )
            code = bound.to_code(config)
            self.assertIn("tcgen05_gC3d", code)
            self.assertIn("compute_epilogue_tile_shape((256, 256)", code)
            self.assertNotIn("_helion_tcgen05_persistent_total_tiles", code)
            bound.set_config(config)
            bound(a, b, out)
            torch.testing.assert_close(out, torch.bmm(a, b), rtol=1e-2, atol=1e-1)

    def test_ragged_batched_matrices_run_on_several_pairs(self) -> None:
        # Ragged matrices larger than one pair (the planner's
        # batched_pair_matrix past one pair tile): the persistent 256x256
        # pairs walk every matrix's 4 x 4 (1000 x 1000, B column-major) or
        # 3 x 3 (600 x 520, B row-major) tiles; the last row and column of
        # tiles in each matrix load zeros past its edges and the 3-D TMA store
        # clips them, so no tile writes into the next matrix.
        for batch, m, n, b_col_major in ((8, 1000, 1000, True), (4, 600, 520, False)):
            a = torch.randn(batch, m, 64, device=DEVICE, dtype=torch.bfloat16)
            if b_col_major:
                b = torch.randn(batch, n, 64, device=DEVICE, dtype=torch.bfloat16)
                b = b.transpose(1, 2)
            else:
                b = torch.randn(batch, 64, n, device=DEVICE, dtype=torch.bfloat16)
            out = torch.full(
                (batch, m, n), float("nan"), device=DEVICE, dtype=torch.bfloat16
            )
            bound = _bmm_into.bind((a, b, out))
            config = bound.config_spec.default_config()
            config.config.update(
                block_sizes=[1, 256, 256, 64],
                pid_type="persistent_interleaved",
                tcgen05_persistence_model="static_persistent",
                tcgen05_cluster_m=2,
                tcgen05_ab_stages=6,
                tcgen05_batch_raster="batch_slowest",
            )
            code = bound.to_code(config)
            self.assertIn("CtaGroup.TWO", code)
            self.assertIn("tcgen05_gC3d", code)
            self.assertNotIn("_helion_tcgen05_persistent_total_tiles", code)
            bound.set_config(config)
            bound(a, b, out)
            torch.testing.assert_close(out, torch.bmm(a, b), rtol=1e-2, atol=1e-1)

    def test_ragged_batched_pair_seeds_run_a_k_tail(self) -> None:
        # The search's own pair seeds over a batch of ragged matrices whose K
        # ends in a partial k-block (the planner's ``batched_pair_k_tail``):
        # 4 x 4 pair tiles a matrix over fifteen 64-deep k-blocks and a tail
        # of 40 (16 x 1000^3), M ragged alone over a 128-deep k-block and a
        # tail of 72, and a K of 96 (one 64-deep k-block and half of one).
        # TMA zero-fills the last k-block and the rows and columns past each
        # matrix, and the 3-D TMA store clips it. Outputs start as NaN.
        # Every shape checks that it has such seeds and runs one of them,
        # the shapes taking the seeds in turn (a compile each).
        for index, (batch, m, n, k) in enumerate(
            (
                (16, 1000, 1000, 1000),
                (16, 1000, 512, 200),
                (16, 1000, 1000, 96),
            )
        ):
            a = torch.randn(batch, m, k, device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn(batch, k, n, device=DEVICE, dtype=torch.bfloat16)
            out = torch.full(
                (batch, m, n), float("nan"), device=DEVICE, dtype=torch.bfloat16
            )
            bound = _bmm_into.bind((a, b, out))
            state = bound.config_spec._cute_tcgen05_config
            self.assertTrue(state.cluster_m2_search_constraints.k_tail)
            seeds = [
                seed
                for seed in bound.config_spec.compiler_seed_configs
                if seed.get("tcgen05_cluster_m") == 2
            ]
            self.assertTrue(seeds, (batch, m, n, k))
            seed = seeds[index % len(seeds)]
            code = bound.to_code(seed)
            self.assertIn("CtaGroup.TWO", code)
            self.assertIn("tcgen05_gC3d", code)
            self.assertNotIn("_helion_tcgen05_persistent_total_tiles", code)
            bound.set_config(seed)
            bound(a, b, out)
            torch.testing.assert_close(
                out,
                torch.bmm(a.float(), b.float()).to(out.dtype),
                rtol=1e-2,
                atol=1e-1,
            )

    def test_ragged_batched_pairs_run_k_tails_and_b_multicast(self) -> None:
        # The persistent pairs over a batch's K tail (on whole tiles, beside
        # an M edge, on a double edge) and under a tcgen05_cluster_n=2 B
        # multicast (a K tail on whole tiles, an M edge): TMA zero-fills K
        # past each matrix's last k-block and the rows and columns past its
        # edges, and the 3-D TMA store clips each matrix
        # (``_ragged_batched_pair_config``). The fp16 operands' rows (K = 128
        # or 136, N = 256, 304 or 512) are TensorMap-aligned. Outputs start as
        # NaN.
        for (batch, m, n, k), cluster_n in (
            ((2, 256, 512, 136), 2),
            ((2, 300, 512, 128), 2),
            ((2, 300, 256, 136), 1),
            ((2, 300, 304, 136), 1),
        ):
            a = torch.randn(batch, m, k, device=DEVICE, dtype=torch.float16)
            b = torch.randn(batch, k, n, device=DEVICE, dtype=torch.float16)
            out = torch.full(
                (batch, m, n), float("nan"), device=DEVICE, dtype=torch.float32
            )
            bound = _bmm_into.bind((a, b, out))
            config = helion.Config(
                block_sizes=[1, 256, 256, 64],
                l2_groupings=[1],
                pid_type="persistent_interleaved",
                tcgen05_persistence_model="static_persistent",
                tcgen05_cluster_m=2,
                tcgen05_cluster_n=cluster_n,
                tcgen05_ab_stages=2,
            )
            code = bound.to_code(config)
            self.assertIn("CtaGroup.TWO", code)
            self.assertIn("tcgen05_gC3d", code)
            self.assertNotIn("_helion_tcgen05_persistent_total_tiles", code)
            bound.set_config(config)
            bound(a, b, out)
            torch.testing.assert_close(
                out, torch.bmm(a.float(), b.float()), rtol=1e-2, atol=1e-1
            )

    def test_multicast_pair_straddling_an_n_edge(self) -> None:
        # More clusters than resident slots. Publishing the last pair of
        # columns in different phases can multicast A from a different row.
        _check_bias_mm(3904, 3928, 488, clustered_edge_config(2))

    def test_ragged_batched_pairs_split_full_and_fringe_tiles(self) -> None:
        # Attention scores over 300-row matrices on the pairs, with the
        # scheduler warp and auxiliary loads ahead of the accumulator wait:
        # the scheduler publishes each matrix's interior tiles to the TMA
        # store and its fringe tiles to the predicated SIMT store, by the
        # tile the consumers decode (the batch decoded out of the virtual
        # pid), plain or L2-grouped. The [300, 512] mask is read unguarded on
        # interior tiles only. Outputs start as NaN.
        for l2_grouping in (1, 2):
            (a, b, mask, out), _ = scaled_bmm_args(
                2, 300, 512, 128, row=512, device=DEVICE
            )
            out.fill_(float("nan"))
            bound = scaled_bmm_into.bind((a, b, mask, out))
            config = helion.Config(
                block_sizes=[1, 256, 256, 64],
                l2_groupings=[l2_grouping],
                pid_type="persistent_interleaved",
                tcgen05_persistence_model="static_persistent",
                tcgen05_cluster_m=2,
                tcgen05_ab_stages=2,
                tcgen05_strategy="role_local_with_scheduler",
                tcgen05_warp_spec_scheduler_warps=1,
                tcgen05_aux_load_placement="pre_acc_wait",
            )
            code = bound.to_code(config)
            self.assertIn("CtaGroup.TWO", code)
            self.assertIn("tcgen05_scheduler_warp_full_tile", code)
            bound.set_config(config)
            bound(a, b, mask, out)
            expected = torch.bmm(a.float(), b.float()) * 0.125 + mask.float()
            torch.testing.assert_close(
                out, expected.to(out.dtype), rtol=1e-2, atol=1e-1
            )

    def test_batched_128_row_pairs_over_an_n_edge_or_k_tail(self) -> None:
        # The persistent 128-row CTA pairs (each CTA 64 rows) over a batch of
        # 128-row matrices (the planner's batched_pair128_matrix): N = 80 on
        # one 128-wide tile a matrix (its MMA columns past N computing zeros
        # that the 3-D TMA store clips) or on a whole tile and a 16-column
        # one, and K = 80 over a full and a partial 64-deep k-block, which TMA
        # zero-fills past each matrix's K. A is K-major and M-major, B K-major
        # and N-major; the NaN-filled outputs show that every tile is written.
        for batch, m, n, k, a_m_major, b_k_major, block_n in (
            (40, 128, 80, 128, False, True, 128),
            (40, 128, 80, 128, False, True, 64),
            (40, 128, 80, 128, False, False, 128),
            (40, 128, 80, 128, True, False, 128),
            (40, 128, 128, 80, False, True, 128),
            (40, 128, 128, 80, False, False, 64),
            (6, 256, 112, 144, False, True, 128),
        ):
            if a_m_major:
                a = torch.randn(batch, k, m, device=DEVICE, dtype=torch.bfloat16)
                a = a.transpose(1, 2)
            else:
                a = torch.randn(batch, m, k, device=DEVICE, dtype=torch.bfloat16)
            if b_k_major:
                b = torch.randn(batch, n, k, device=DEVICE, dtype=torch.bfloat16)
                b = b.transpose(1, 2)
            else:
                b = torch.randn(batch, k, n, device=DEVICE, dtype=torch.bfloat16)
            out = torch.full(
                (batch, m, n), float("nan"), device=DEVICE, dtype=torch.bfloat16
            )
            bound = _bmm_into.bind((a, b, out))
            config = bound.config_spec.default_config()
            config.config.update(
                block_sizes=[1, 128, block_n, 64],
                pid_type="persistent_blocked",
                tcgen05_persistence_model="static_persistent",
                tcgen05_cluster_m=2,
                tcgen05_cta_group="two",
                tcgen05_ab_stages=4,
                tcgen05_batch_raster="batch_slowest",
            )
            code = bound.to_code(config)
            self.assertIn("CtaGroup.TWO", code)
            self.assertIn("tcgen05_gC3d", code)
            # every tile on the TMA store, none on the element-wise SIMT one
            self.assertNotIn("tcgen05_edge_pred", code)
            bound.set_config(config)
            bound(a, b, out)
            torch.testing.assert_close(out, torch.bmm(a, b), rtol=1e-2, atol=1e-1)

    def _run_batched_aligned_pairs(
        self,
        cases: tuple[tuple[int, int, int, int, bool, int, int, int, str, dict], ...],
        *,
        b_k_major: bool = False,
    ) -> None:
        """Run ``_bmm_into`` on the aligned-N CTA pairs over a batch
        (``DenseGemmFacts.batch``) for each case (batch, m, n, k, transposed,
        pair M, physical width, AB stages, batch raster, other knobs): a
        physical width behind its power-of-two carrier block size, each
        matrix's last N tile zero-filled by the loads and clipped at its own
        edge by the 3-D TMA store (the batch is its own tensor-map dim), the
        persistent walk crossing matrices (more tiles than CTA pairs). The
        NaN-filled outputs show that every tile is written, none past its
        matrix."""
        for batch, m, n, k, transposed, block_m, width, stages, raster, extra in cases:
            a = torch.randn(batch, m, k, device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn(batch, k, n, device=DEVICE, dtype=torch.bfloat16)
            if b_k_major:
                b = b.mT.contiguous().mT
            out = torch.full(
                (batch, m, n), float("nan"), device=DEVICE, dtype=torch.bfloat16
            )
            args = (b.mT, a.mT, out.mT) if transposed else (a, b, out)
            bound = _bmm_into.bind(args)
            config = bound.config_spec.default_config()
            config.config.update(
                block_sizes=[1, block_m, carrier_n(width), 64],
                tcgen05_tile_n=width,
                pid_type="persistent_interleaved",
                tcgen05_persistence_model="static_persistent",
                tcgen05_cluster_m=2,
                tcgen05_cta_group="two",
                tcgen05_ab_stages=stages,
                tcgen05_batch_raster=raster,
                **extra,
            )
            code = bound.to_code(config)
            self.assertIn(f"CtaGroup.TWO, ({block_m}, {width})", code)
            if extra.get("tcgen05_cluster_n") == 2:
                self.assertIn("_helion_cute_cluster_shape = (2, 2, 1)", code)
            if extra is not _DIRECT:
                self.assertIn(
                    f"tcgen05_tma_store_tensor, ({block_m}, {width}, 1)", code
                )
                # every tile on the TMA store, none on the element-wise SIMT one
                self.assertNotIn("tcgen05_edge_pred", code)
            bound.set_config(config)
            bound(*args)
            torch.testing.assert_close(out, torch.bmm(a, b), rtol=1e-2, atol=1e-1)

    def test_batched_128_row_pairs_run_transposed_aligned_widths(self) -> None:
        # The transposed product (out[i].T = b[i].T @ a[i].T, a column-major
        # output) on the 128-row pair at 160 columns (1000 = 6 x 160 + 40),
        # under both batch rasters, and at 112 columns (1000 = 8 x 112 + 104;
        # a CTA's last tile staged in its drained A ring).
        self._run_batched_aligned_pairs(
            (
                (12, 1000, 128, 256, True, 128, 160, 6, "batch_slowest", {}),
                (12, 1000, 128, 256, True, 128, 160, 6, "batch_fastest", {}),
                (12, 1000, 128, 256, True, 128, 112, 8, "batch_slowest", {}),
            )
        )

    def test_batched_multicast_across_aligned_columns(self) -> None:
        # An odd number of M tiles exercises the batch and row coordinates
        # of the two N tiles that share the A load.
        multicast = {
            "tcgen05_cluster_n": 2,
            "l2_groupings": [1],
            "tcgen05_l2_swizzle_size": 1,
        }
        stream = multicast | {"load_eviction_policies": ["streaming", "streaming"]}
        slow = (17, 768, 384, 256, False, 256, 192, 4, "batch_slowest", multicast)
        fast = (17, 768, 384, 256, False, 256, 192, 4, "batch_fastest", multicast)
        hinted = (17, 768, 384, 256, False, 256, 192, 4, "batch_slowest", stream)
        self._run_batched_aligned_pairs((slow, fast, hinted))
        self._run_batched_aligned_pairs((slow, hinted), b_k_major=True)

    def test_batched_256_row_pairs_run_aligned_widths(self) -> None:
        # As written, the 256-row pair at 160 (480 = 3 x 160) and 224 columns
        # (1000 = 4 x 224 + 104), on the D ring's TMA store and on the direct
        # store (whole tiles; predicated past each matrix's N).
        self._run_batched_aligned_pairs(
            (
                (16, 512, 480, 128, False, 256, 160, 6, "batch_slowest", {}),
                (20, 256, 1000, 128, False, 256, 224, 5, "batch_fastest", {}),
                (16, 512, 480, 128, False, 256, 160, 6, "batch_slowest", _DIRECT),
                (20, 256, 1000, 128, False, 256, 224, 5, "batch_slowest", _DIRECT),
            )
        )

    def test_batched_128_row_pairs_over_an_m_edge(self) -> None:
        # The persistent 128-row CTA pairs over matrices 80 or 96 rows tall
        # (tcgen05_batched_pair128_m_edge): the second CTA's A rows past M are
        # zero-filled (the batch is its own tensor-map dim) and its TMA store
        # clipped there, alone (a M-major, b N-major: attention's
        # attn.transpose(1, 2) @ v) or beside an N edge and a K tail (a
        # K-major, b K-major); the NaN-filled outputs show that every tile is
        # written.
        for batch, m, n, k, a_m_major, b_k_major in (
            (40, 80, 128, 128, True, False),
            (40, 96, 80, 80, False, True),
        ):
            if a_m_major:
                a = torch.randn(batch, k, m, device=DEVICE, dtype=torch.bfloat16)
                a = a.transpose(1, 2)
            else:
                a = torch.randn(batch, m, k, device=DEVICE, dtype=torch.bfloat16)
            if b_k_major:
                b = torch.randn(batch, n, k, device=DEVICE, dtype=torch.bfloat16)
                b = b.transpose(1, 2)
            else:
                b = torch.randn(batch, k, n, device=DEVICE, dtype=torch.bfloat16)
            out = torch.full(
                (batch, m, n), float("nan"), device=DEVICE, dtype=torch.bfloat16
            )
            bound = _bmm_into.bind((a, b, out))
            config = bound.config_spec.default_config()
            config.config.update(
                block_sizes=[1, 128, 128, 64],
                pid_type="persistent_blocked",
                tcgen05_persistence_model="static_persistent",
                tcgen05_cluster_m=2,
                tcgen05_cta_group="two",
                tcgen05_ab_stages=4,
            )
            code = bound.to_code(config)
            self.assertIn("CtaGroup.TWO", code)
            self.assertIn("tcgen05_gC3d", code)
            self.assertNotIn("tcgen05_edge_pred", code)
            bound.set_config(config)
            bound(a, b, out)
            torch.testing.assert_close(out, torch.bmm(a, b), rtol=1e-2, atol=1e-1)

    def test_batched_128_row_pairs_over_tall_ragged_matrices(self) -> None:
        # The persistent 128-row CTA pairs over matrices taller than one pair
        # tile whose M neither 64- nor 128-row tiles divide (the planner's
        # batched_pair128_matrix): every matrix ends in a partial pair tile,
        # whose A rows past M are zero-filled per matrix (the batch is its
        # own tensor-map dim) and whose 3-D TMA store clips at M, so no tile
        # writes into the next matrix. M = 1000 leaves 104 rows in the last
        # tile (40 on its second CTA) over a K tail (K = 15 x 64 + 40, b
        # N-major); M = 136 leaves none on the second CTA, whose box is
        # zero-filled and its store clipped whole; M = 200 sits beside an N
        # edge (N = 80 on a 128-wide tile) and a K tail (K = 2 x 64 + 8) over
        # an M-major a. The NaN-filled outputs show that every tile is
        # written.
        for batch, m, n, k, a_m_major, b_k_major, block_n, pid_type in (
            (8, 1000, 64, 1000, False, False, 64, "persistent_interleaved"),
            (6, 136, 128, 128, False, True, 128, "persistent_blocked"),
            (6, 200, 80, 136, True, False, 128, "persistent_blocked"),
        ):
            if a_m_major:
                a = torch.randn(batch, k, m, device=DEVICE, dtype=torch.bfloat16)
                a = a.transpose(1, 2)
            else:
                a = torch.randn(batch, m, k, device=DEVICE, dtype=torch.bfloat16)
            if b_k_major:
                b = torch.randn(batch, n, k, device=DEVICE, dtype=torch.bfloat16)
                b = b.transpose(1, 2)
            else:
                b = torch.randn(batch, k, n, device=DEVICE, dtype=torch.bfloat16)
            out = torch.full(
                (batch, m, n), float("nan"), device=DEVICE, dtype=torch.bfloat16
            )
            bound = _bmm_into.bind((a, b, out))
            config = bound.config_spec.default_config()
            config.config.update(
                block_sizes=[1, 128, block_n, 64],
                pid_type=pid_type,
                tcgen05_persistence_model="static_persistent",
                tcgen05_cluster_m=2,
                tcgen05_cta_group="two",
                tcgen05_ab_stages=8,
                tcgen05_batch_raster="batch_slowest",
            )
            code = bound.to_code(config)
            self.assertIn("CtaGroup.TWO", code)
            self.assertIn("tcgen05_gC3d", code)
            self.assertNotIn("tcgen05_edge_pred", code)
            self.assertNotIn("_helion_tcgen05_persistent_total_tiles", code)
            bound.set_config(config)
            bound(a, b, out)
            torch.testing.assert_close(out, torch.bmm(a, b), rtol=1e-2, atol=1e-1)

    def test_ragged_batched_unaligned_rows_take_the_scalar_producer(self) -> None:
        # Rows of 481 bf16 in a 484-element stride (968 bytes, not a 16-byte
        # multiple) fail the TMA proof and sit below the staging floor: the
        # flat pipeline keeps its one-warp scalar SMEM producer, through
        # eight K tiles with in-loop stages, and still matches torch.
        a = torch.randn(2, 70, 484, device=DEVICE, dtype=torch.bfloat16)[:, :, :481]
        b = torch.randn(2, 481, 48, device=DEVICE, dtype=torch.bfloat16)
        bound = _bmm.bind((a, b))
        config = _flat_config([1, 64, 32, 64])
        code = bound.to_code(config)
        self.assertNotIn("tma_tensor_a", code)
        self.assertIn("tcgen05_scalar_smem_mbar", code)
        bound.set_config(config)
        torch.testing.assert_close(bound(a, b), torch.bmm(a, b), rtol=1e-2, atol=1e-1)

    def test_ragged_batched_column_major_operands_load_through_tma(self) -> None:
        # An M-major A ([B, K, M] transposed) and a K-major B ([B, N, K]
        # transposed) load through their (M, K, L) and (N, K, L) TensorMap
        # views, at full and ragged shapes alike, and match torch.
        for m in (1024, 1000):
            a = torch.randn(2, 1000, m, device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn(2, 1000, 1000, device=DEVICE, dtype=torch.bfloat16)
            for lhs, rhs in ((a.transpose(1, 2), b), (a.transpose(1, 2), b.mT)):
                bound = _bmm.bind((lhs, rhs))
                self.assertTrue(bound.config_spec.tcgen05.search_enabled)
                config = _flat_config([1, 128, 256, 64])
                code = bound.to_code(config)
                self.assertIn("'a_k_major': False", code)
                self.assertEqual("'b_k_major': True" in code, rhs.stride(1) == 1)
                self.assertIn("tma_tensor_a", code)
                bound.set_config(config)
                torch.testing.assert_close(
                    bound(lhs, rhs), torch.bmm(lhs, rhs), rtol=1e-2, atol=1e-1
                )

    def test_ragged_batched_output_wider_than_n_keeps_its_columns(self) -> None:
        # Matrices 96 columns wide written over N = 80 (the flat edge store)
        # and over N = 64 (whole tiles, the TMA store): both stores stop at
        # the GEMM's N, so the columns past it keep their NaN, as eager
        # leaves them.
        a = torch.randn(4, 128, 128, device=DEVICE, dtype=torch.bfloat16)
        config = _flat_config([1, 128, 64, 64])
        for n in (80, 64):
            with self.subTest(n=n):
                b = torch.randn(4, 128, n, device=DEVICE, dtype=torch.bfloat16)
                out = torch.full(
                    (4, 128, 96), float("nan"), device=DEVICE, dtype=torch.bfloat16
                )
                bound = _bmm_into.bind((a, b, out))
                self.assertEqual(
                    "cute.copy(tcgen05_tma_store_atom" in bound.to_code(config),
                    n == 64,
                )
                bound.set_config(config)
                bound(a, b, out)
                torch.testing.assert_close(
                    out[..., :n],
                    torch.bmm(a.float(), b.float()).to(out.dtype),
                    rtol=1e-2,
                    atol=1e-1,
                )
                self.assertTrue(bool(out[..., n:].isnan().all()))


@onlyBackends(["cute"])
@skipIfNotCUDA()
class TestCuteTcgen05OneCtaNEdgeTmaStore(RefEagerTestDisabled, TestCase):
    def test_persistent_n_edge_tiles_store_through_tma(self) -> None:
        # One CTA, 128x256 tiles: N=576 ends 64 columns into its third tile and
        # 8192 rows give 192 tiles, so CTAs run more than one tile and some of
        # the partial ones. Every tile takes the TMA store (the D descriptor
        # drops the columns past N): a plain store, a bias row staged through
        # the predicated copy, and an exact-shape residual read behind the
        # full-tile guard.
        m, n, k = 8192, 576, 192
        a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16)
        bias = torch.randn(n, device=DEVICE, dtype=torch.bfloat16)
        res = torch.randn(m, n, device=DEVICE, dtype=torch.bfloat16)
        out = torch.empty(m, n, device=DEVICE, dtype=torch.bfloat16)
        acc = a.float() @ b.float()
        cases = (
            (plain_mm_into, (a, b, out), acc),
            (bias_mm_into, (a, b, bias, out), acc + bias.float()),
            (rank_two_aux, (a, b, res), acc + res.float()),
        )
        # the 128x128 tile is the decode default's (one row of M tiles)
        for (kernel, args, expected), bn in itertools.product(cases, (256, 128)):
            bound = kernel.bind(args)
            config = bound.config_spec.default_config()
            config.config.update(
                block_sizes=[128, bn, 64],
                pid_type="persistent_interleaved",
                tcgen05_cluster_m=1,
                tcgen05_ab_stages=3,
                tcgen05_aux_load_placement="post_acc_wait",
            )
            bound.config_spec.normalize(config, _fix_invalid=True)
            self.assertEqual(config.config["pid_type"], "persistent_interleaved")
            code = bound.to_code(config)
            self.assertIn("tcgen05_tma_store_atom", code)
            self.assertNotIn("cute.nvgpu.CopyR2GOp()", code)
            bound.set_config(config)
            out.zero_()
            result = bound(*args)
            torch.testing.assert_close(
                out if result is None else result,
                expected.to(out.dtype),
                rtol=1e-2,
                atol=1e-1,
            )

    def test_plain_column_major_output_defaults_to_the_n_edge_tiles(self) -> None:
        # A plain column-major output (no auxiliary operand) takes the
        # persistent one-CTA N-edge tiles by default and stores every tile
        # through TMA.
        m, n, k = 25216, 576, 192
        a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16)
        out = torch.empty(n, m, device=DEVICE, dtype=torch.bfloat16).T
        bound = plain_mm_into.bind((a, b, out))
        config = bound.config_spec.default_config()
        self.assertEqual(config.config["pid_type"], "persistent_interleaved")
        self.assertEqual(config.block_sizes, [128, 256, 64])
        self.assertIn("tcgen05_tma_store_atom", bound.to_code(config))
        bound.set_config(config)
        bound(a, b, out)
        torch.testing.assert_close(
            out, (a.float() @ b.float()).to(out.dtype), rtol=1e-2, atol=1e-1
        )

    def test_output_wider_than_n_keeps_its_columns_on_the_simt_store(self) -> None:
        # The flat tile's SIMT edge store bounds the GEMM's (M, N) too: a
        # 1001-wide output over N=1000 (2002-byte rows), and a 1008-wide one
        # over N=1001 with a K-major B, whose vector edge copy writes the
        # column past the last whole vector (1000) and nothing beyond.
        config = helion.Config(block_sizes=[128, 128, 64], l2_groupings=[1])
        for n, width, rhs_k_major in ((1000, 1001, False), (1001, 1008, True)):
            with self.subTest(n=n, width=width):
                a = torch.randn(1000, 512, device=DEVICE, dtype=torch.bfloat16)
                b = (
                    torch.randn(n, 512, device=DEVICE, dtype=torch.bfloat16).T
                    if rhs_k_major
                    else torch.randn(512, n, device=DEVICE, dtype=torch.bfloat16)
                )
                out = torch.full(
                    (1000, width), 7.0, device=DEVICE, dtype=torch.bfloat16
                )
                bound = plain_mm_into.bind((a, b, out))
                bound.set_config(config)
                bound(a, b, out)
                torch.testing.assert_close(
                    out[:, :n],
                    (a.float() @ b.float()).to(out.dtype),
                    rtol=1e-2,
                    atol=1e-1,
                )
                self.assertTrue(bool((out[:, n:] == 7).all()))

    def test_output_wider_than_n_keeps_its_columns(self) -> None:
        # The GEMM covers 576 of the output's 640 columns, row- or
        # column-major: the edge stores stop at N (the TMA store's TensorMap
        # views the GEMM's extents), so the columns past N keep their
        # sentinel on the default (25216 rows: ragged for the pairs), the
        # pair's partial-output store (25600 rows) and the persistent
        # one-CTA N-edge tiles.
        n, k = 576, 192
        pair = helion.Config(
            block_sizes=[256, 256, 64],
            l2_groupings=[1],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            tcgen05_ab_stages=4,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
        )
        one_cta = helion.Config(
            block_sizes=[128, 256, 64],
            l2_groupings=[1],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=1,
            tcgen05_ab_stages=3,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
        )
        cases = [
            (column_major, m, config)
            for column_major in (False, True)
            for m, config in ((25216, None), (25600, pair), (25600, one_cta))
        ]
        for column_major, m, config in cases:
            with self.subTest(column_major=column_major, m=m, config=config):
                a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
                b = torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16)
                out = (
                    torch.full((640, m), 7.0, device=DEVICE, dtype=torch.bfloat16).T
                    if column_major
                    else torch.full((m, 640), 7.0, device=DEVICE, dtype=torch.bfloat16)
                )
                bound = plain_mm_into.bind((a, b, out))
                self.assertFalse(
                    bound.config_spec.tcgen05.matmul_output_matches_extents
                )
                bound.set_config(
                    config if config is not None else bound.config_spec.default_config()
                )
                bound(a, b, out)
                torch.testing.assert_close(
                    out[:, :n],
                    (a.float() @ b.float()).to(out.dtype),
                    rtol=1e-2,
                    atol=1e-1,
                )
                self.assertTrue(bool((out[:, n:] == 7).all()))

    def test_output_view_ending_inside_a_packet(self) -> None:
        # A TMA store writes whole 16-byte packets. A run of 1004 BF16 values
        # ends in the middle of one, so the store of the last tile also zeroed
        # the four values after it.
        for width in (1004, 259):
            for column_major in (False, True):
                with self.subTest(width=width, column_major=column_major):
                    m, n = (width, 4096) if column_major else (4096, width)
                    a = torch.randn(m, 512, device=DEVICE, dtype=torch.bfloat16)
                    b = torch.randn(n, 512, device=DEVICE, dtype=torch.bfloat16).T
                    buffer = torch.full((4096, 1024), 7.0, device=DEVICE, dtype=a.dtype)
                    out = buffer[:, :width]
                    args = (a, b, out.T if column_major else out)
                    bound = plain_mm_into._bind_isolated(args)
                    # 259 clips to a single 256-element packet-aligned tile.
                    # The second tile must keep its coordinate on both axes.
                    configs = [
                        helion.Config(
                            block_sizes=[256, 256, 64],
                            tcgen05_cluster_m=2,
                            pid_type="persistent_blocked",
                            tcgen05_ab_stages=3,
                        )
                        if width == 259
                        else bound.config_spec.default_config()
                    ]
                    if width == 1004 and not column_major:
                        # Rounds can own the tail in slot 1. The last tile
                        # staged in the A ring also needs its own tail.
                        configs.extend(
                            [
                                helion.Config(
                                    block_sizes=[256, 256, 64],
                                    tcgen05_cluster_m=2,
                                    pid_type="persistent_interleaved",
                                    tcgen05_epi_round_subtiles=2,
                                ),
                                helion.Config(
                                    block_sizes=[256, 256, 64],
                                    tcgen05_cluster_m=2,
                                    pid_type="persistent_blocked",
                                    tcgen05_tile_n=224,
                                    tcgen05_swap_ab=True,
                                    tcgen05_ab_stages=4,
                                ),
                                aligned_n_bf16_config(
                                    tcgen05_tile_n=176,
                                    block_sizes=[256, 256, 64],
                                    tcgen05_ab_stages=4,
                                    pid_type="persistent_interleaved",
                                ),
                            ]
                        )
                    acc = a.float() @ b.float()
                    for config in configs:
                        buffer.fill_(7)
                        out.fill_(float("nan"))
                        bound.compile_config(config)(*args)
                        torch.testing.assert_close(
                            out,
                            (acc.T if column_major else acc).to(out.dtype),
                            rtol=1e-2,
                            atol=1e-1,
                        )
                        self.assertTrue(bool((buffer[:, width:] == 7).all()))

    def test_store_to_a_differently_sized_view(self) -> None:
        # The product and the destination each bound one dimension. An
        # 8-element vector fits in 264 columns, but only its first three
        # elements belong to the last tile of the product.
        a = torch.randn(4096, 256, device=DEVICE, dtype=torch.bfloat16)
        # A smaller destination can omit whole tiles. The second
        # 256-column tile must not wrap around to column zero.
        for n, width, pitch in (
            (256, 259, 288),  # Clip one row, end on a full packet.
            (256, 248, 256),  # Clip one row and one packet.
            (256, 253, 256),  # Same grid, partial packet.
            (259, 264, 264),
            (259, 264, 265),
            (512, 256, 256),  # Full packet, missing tile.
            (512, 253, 256),
            (512, 253, 255),
        ):
            with self.subTest(n=n, width=width, pitch=pitch):
                b = torch.randn(n, 256, device=DEVICE, dtype=a.dtype).T
                end = min(n, width)
                expected = (a[:-1].float() @ b[:, :end].float()).to(a.dtype)
                buf = torch.full((4096, pitch), 7.0, device=DEVICE, dtype=a.dtype)
                out = buf[:-1, :width]
                config = helion.Config(
                    block_sizes=[256, 256, 64],
                    pid_type="persistent_interleaved",
                    tcgen05_cluster_m=2,
                    tcgen05_ab_stages=3,
                )
                bound = plain_mm_into._bind_isolated((a, b, out))
                fn = bound.compile_config(config)
                fn(a, b, out)
                torch.testing.assert_close(out[:, :end], expected, rtol=1e-2, atol=1e-1)
                self.assertTrue(bool((buf[:, end:] == 7).all()))
                self.assertTrue(bool((buf[-1] == 7).all()))
                with self.assertRaisesRegex(
                    helion.exc.BackendUnsupported,
                    "kernel was compiled for cutlass.BFloat16",
                ):
                    fn(a, b, torch.empty_like(buf, dtype=torch.float16)[:-1, :width])

    def test_column_major_output_bias_stays_off_the_n_edge_tiles(self) -> None:
        # A column-major output with a bias row: the partial-output body's
        # auxiliary reads do not take the accumulator's layout there, so the
        # default runs whole tiles (12.3 us on a GB300) instead of the
        # persistent one-CTA N-edge tiles, and matches torch.
        m, n, k = 25216, 576, 192
        a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16)
        bias = torch.randn(n, device=DEVICE, dtype=torch.bfloat16)
        out = torch.empty(n, m, device=DEVICE, dtype=torch.bfloat16).T
        bound = bias_mm_into.bind((a, b, bias, out))
        config = bound.config_spec.default_config()
        block_m, block_n, _ = config.block_sizes
        self.assertEqual((m % block_m, n % block_n), (0, 0))
        self.assertFalse(config.config.get("tcgen05_tile_n"))
        bound.set_config(config)
        bound(a, b, bias, out)
        torch.testing.assert_close(
            out,
            (a.float() @ b.float() + bias.float()).to(out.dtype),
            rtol=1e-2,
            atol=1e-1,
        )


@onlyBackends(["cute"])
@skipIfNotCUDA()
class TestCuteTcgen05RowLookahead(RefEagerTestDisabled, TestCase):
    def test_staged_rows_load_one_tile_ahead(self) -> None:
        # N=3000 on 256x256 pairs: 12 N tiles, the last ending 184 columns in;
        # 2048 rows give 96 tiles over 74 pairs (one or two tiles each), 4096
        # rows 192. Every tile takes the partial-output TMA store, whose
        # staged rows the epilogue role copies one tile ahead: one bias row,
        # two rows (one cp.async group per tile), and one row on the swizzled
        # walk (swizzle 8 pads the 12 N tiles to 16; at 4096 rows a pair
        # meets a padding slot before its next tile, which the lookahead
        # skips in step with the role).
        n, k = 3000, 128
        cases = (
            (bias_mm_into, 2048, 1),
            (scale_bias_mm_into, 2048, 1),
            (bias_mm_into, 4096, 8),
        )
        for kernel, m, swizzle in cases:
            a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16)
            scale = torch.randn(n, device=DEVICE, dtype=torch.bfloat16)
            bias = torch.randn(n, device=DEVICE, dtype=torch.bfloat16)
            out = torch.empty(m, n, device=DEVICE, dtype=torch.bfloat16)
            acc = a.float() @ b.float()
            if kernel is scale_bias_mm_into:
                args = (a, b, scale, bias, out)
                expected = acc * scale.float() + bias.float()
            else:
                args = (a, b, bias, out)
                expected = acc + bias.float()
            bound = kernel.bind(args)
            config = bound.config_spec.default_config()
            config.config["tcgen05_l2_swizzle_size"] = swizzle
            bound.config_spec.normalize(config, _fix_invalid=True)
            self.assertEqual(config.config["pid_type"], "persistent_interleaved")
            self.assertEqual(config.config["tcgen05_l2_swizzle_size"], swizzle)
            code = bound.to_code(config)
            self.assertIn("row_lookahead_sched", code)
            self.assertIn("cute.arch.cp_async_wait_group(1)", code)
            bound.set_config(config)
            bound(*args)
            torch.testing.assert_close(
                out, expected.to(out.dtype), rtol=1e-2, atol=1e-1
            )

    def test_rows_off_their_vector_alignment_keep_the_synchronous_copy(self) -> None:
        # A bias view 2 or 8 bytes past a 16-byte boundary: the lookahead's
        # 128-bit cp.async copy needs the vector alignment the synchronous
        # copy does not, so the row keeps the per-tile copy.
        m, n, k = 2048, 3000, 128
        a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16)
        buf = torch.randn(n + 8, device=DEVICE, dtype=torch.bfloat16)
        for shift in (1, 4):
            bias = buf[shift : shift + n]
            out = torch.empty(m, n, device=DEVICE, dtype=torch.bfloat16)
            bound = bias_mm_into.bind((a, b, bias, out))
            config = bound.config_spec.default_config()
            code = bound.to_code(config)
            self.assertNotIn("cute.arch.cp_async_wait_group(1)", code)
            bound.set_config(config)
            bound(a, b, bias, out)
            torch.testing.assert_close(
                out,
                (a.float() @ b.float() + bias.float()).to(out.dtype),
                rtol=1e-2,
                atol=1e-1,
            )


@onlyBackends(["cute"])
@skipIfNotCUDA()
class TestCuteTcgen05RaggedTwoCtaSearch(RefEagerTestDisabled, TestCase):
    def test_ragged_gemm_admits_the_two_cta_edge_search(self) -> None:
        # Ragged GEMMs below the old 1024 floor keep the two-CTA edge family
        # in the search once its 128x128 tiles fill a quarter of the SMs;
        # the planner counts those tiles for 16-bit operands, not 256x256
        # pairs (16 of those at 1000^3). 1000x1000x3000 runs the deepest
        # ring the pair's allocation proof admits, which the search
        # projection takes (13 stages; 46 whole K tiles and a 56-deep tail).
        for (m, n, k), ab_stages in (
            ((1000, 1000, 1000), 5),
            ((777, 999, 555), 5),
            ((1000, 1000, 3000), 13),
        ):
            a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16)
            bound = _gemm.bind((a, b))
            spec = bound.config_spec
            self.assertTrue(spec.tcgen05.search_enabled)
            self.assertIn(2, spec._cute_tcgen05_config.cluster_m_search_choices)
            self.assertIn("persistent_interleaved", spec.allowed_pid_types)
            config = helion.Config(
                block_sizes=[128, 128, 64],
                indexing=["tensor_descriptor"] * 3,
                pid_type="persistent_interleaved",
                tcgen05_cta_group="two",
                tcgen05_cluster_m=2,
                tcgen05_cluster_n=1,
                tcgen05_ab_stages=ab_stages,
                tcgen05_acc_stages=2,
                tcgen05_c_stages=2,
                l2_groupings=[4],
            )
            code = bound.to_code(config)
            self.assertIn("CtaGroup.TWO", code)
            self.assertIn(f"num_stages={ab_stages}", code)
            bound.set_config(config)
            torch.testing.assert_close(
                bound(a, b), (a.float() @ b.float()).to(a.dtype), rtol=1e-2, atol=1e-1
            )

    def test_edge_family_128_row_pairs_run_2x2_clusters(self) -> None:
        # The edge family's 128x128 pair in 2x2 clusters (A multicast across
        # the two pairs of an M tile) over a partial last N tile and a K
        # tail: 1000^3 (64 pair tiles, one round), 2000 x 2000 with b
        # K-major (256 pair tiles on 76 pairs: several rounds on the even
        # grid) and 1500 x 2200 (a 24-column last N tile). The output starts
        # as NaN, so a tile left unstored fails the check. A shape runs where
        # the device seeds the family on its grid.
        shapes = [
            shape
            for shape in (
                ((1000, 1000, 1000), False, 128, 6),
                ((2000, 2000, 1000), True, 64, 5),
                ((1500, 2200, 520), False, 64, 5),
            )
            if _has_sms_for_128_row_pairs(*shape[0][:2])
        ]
        if not shapes:
            self.skipTest(
                "the device seeds the 128-row pair family on none of the grids"
            )
        for (m, n, k), b_k_major, block_k, ab_stages in shapes:
            a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
            b = (
                torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16).T
                if b_k_major
                else torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16)
            )
            out = torch.full((m, n), float("nan"), device=DEVICE, dtype=torch.bfloat16)
            bound = plain_mm_into.bind((a, b, out))
            twins = [
                seed
                for seed in seeds.autotune_seed_configs(
                    bound.config_spec._cute_tcgen05_config
                )
                if seed.get("tcgen05_cta_group") == "two"
                and seed.get("tcgen05_cluster_n") == 2
                and seed.config["block_sizes"] == [128, 128, block_k]
            ]
            self.assertEqual(len(twins), 1, (m, n, k))
            (config,) = twins
            self.assertEqual(config.config["tcgen05_ab_stages"], ab_stages)
            code = bound.to_code(config)
            self.assertIn("CtaGroup.TWO, (128, 128)", code)
            self.assertIn("_launcher(_helion_plain_mm_into, (2, 2, ", code)
            bound.set_config(config)
            bound(a, b, out)
            torch.testing.assert_close(
                out, (a.float() @ b.float()).to(out.dtype), rtol=1e-2, atol=1e-1
            )

    def test_tall_narrow_edges_run_one_128_row_pair_across_n(self) -> None:
        # The 128-row pair across a whole narrow N
        # (``seeds._narrow_n_stream_pair128_seed_configs``): 39200 rows (306
        # pair tiles + 32 rows, the last pair's second CTA empty) over N =
        # 176 on one 256-wide tile, K = 3 x 64; the same pair over a K tail
        # (K = 200); and over an M edge alone with a wide N (1000x5120x2880,
        # 20 N tiles). Each matches torch.
        pair = helion.Config(
            block_sizes=[128, 256, 64],
            indexing=["tensor_descriptor"] * 3,
            l2_groupings=[1],
            pid_type="persistent_interleaved",
            tcgen05_ab_stages=4,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_cta_group="two",
            tcgen05_num_epi_warps=4,
        )
        for m, n, k in ((39200, 176, 192), (39200, 176, 200), (1000, 5120, 2880)):
            a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16).T
            out = torch.empty(m, n, device=DEVICE, dtype=torch.bfloat16)
            bound = plain_mm_into.bind((a, b, out))
            if k == 192:
                # the seed itself
                (seed,) = seeds._narrow_n_stream_pair128_seed_configs(
                    bound.config_spec._cute_tcgen05_config
                )
                self.assertEqual(seed.config, pair.config)
            self.assertIn("CtaGroup.TWO", bound.to_code(pair))
            bound.set_config(pair)
            bound(a, b, out)
            torch.testing.assert_close(
                out, (a.float() @ b.float()).to(out.dtype), rtol=1e-2, atol=1e-1
            )

    def test_double_edge_pair_defaults_match_torch(self) -> None:
        # The autotune-off defaults of the double edges whose K is whole in
        # 64-deep tiles under the edge + K-tail family's floor: the 256-row
        # pair at the aligned width 192 over 39200 rows (306 x 128 + 32),
        # the small grid's 128x64 pair over 2000 rows.
        for m in (39200, 2000):
            a = torch.randn(m, 192, device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn(192, 192, device=DEVICE, dtype=torch.bfloat16).T
            out = torch.empty(m, 192, device=DEVICE, dtype=torch.bfloat16)
            bound = plain_mm_into.bind((a, b, out))
            config = bound.config_spec.default_config()
            self.assertEqual(config.config["tcgen05_cta_group"], "two")
            bound.set_config(config)
            bound(a, b, out)
            torch.testing.assert_close(
                out, (a.float() @ b.float()).to(out.dtype), rtol=1e-2, atol=1e-1
            )

    def test_an_odd_number_of_64_deep_k_tiles_runs_on_pairs(self) -> None:
        # K = 9 * 64 on both edges: 64-deep tiles have no tail, and 128-deep ones do.
        a = torch.randint(-3, 4, (1000, 576), device=DEVICE).bfloat16()
        b = torch.randint(-3, 4, (3000, 576), device=DEVICE).bfloat16().T
        out = torch.empty(1000, 3000, device=DEVICE, dtype=torch.bfloat16)
        bound = plain_mm_into.bind((a, b, out))
        seeded = ConfigGeneration(bound.config_spec).seed_flat_config_pairs()
        tiles = {}
        for _, config in seeded:
            if config.config.get("tcgen05_cluster_m") == 2:
                tiles.setdefault(tuple(config.config["block_sizes"]), config)
        for tile in ((256, 256, 64), (128, 128, 64)):
            out.fill_(float("nan"))
            bound.compile_config(tiles[tile])(a, b, out)
            self.assertTrue(torch.equal(out, (a.float() @ b.float()).bfloat16()))

    def test_partial_tiles_take_the_wide_subtile_rounds(self) -> None:
        # A plain pair GEMM whose output rows straddle L2 lines (20488
        # columns: 40976-byte rows) seeds 64-column epilogue subtiles, two to
        # a round, which its partial-output TMA store clips at N (the last N
        # tile holds 8 columns) and, over a ragged M, at M.
        for m, n in ((4096, 20488), (4000, 20488)):
            a = torch.randn(m, 768, device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn(n, 768, device=DEVICE, dtype=torch.bfloat16).T
            out = torch.empty(m, n, device=DEVICE, dtype=torch.bfloat16)
            bound = plain_mm_into.bind((a, b, out))
            config = helion.Config(
                block_sizes=[256, 256, 64],
                pid_type="persistent_interleaved",
                tcgen05_cluster_m=2,
                tcgen05_ab_stages=6,
                l2_groupings=[32],
                tcgen05_epi_subtile_n=64,
                tcgen05_epi_round_subtiles=2,
            )
            code = bound.to_code(config)
            self.assertIn("cute.make_layout(64)", code)
            self.assertIn("PipelineTmaStore.create(num_stages=1,", code)
            self.assertIn("CtaGroup.TWO", code)
            bound.set_config(config)
            out.fill_(float("nan"))
            bound(a, b, out)
            torch.testing.assert_close(
                out, (a.float() @ b.float()).to(out.dtype), rtol=1e-2, atol=1e-1
            )

    def test_one_wave_grid_runs_the_128_row_pair(self) -> None:
        # A one-wave shape (1000 rows clipped, whole N and K tiles) runs the
        # 128-row pair at the 13-stage ring its seed takes.
        a = torch.randn(1000, 1024, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(1024, 1024, device=DEVICE, dtype=torch.bfloat16).T
        out = torch.empty(1000, 1024, device=DEVICE, dtype=torch.bfloat16)
        bound = plain_mm_into.bind((a, b, out))
        config = helion.Config(
            block_sizes=[128, 128, 64],
            pid_type="persistent_interleaved",
            tcgen05_cta_group="two",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=13,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            l2_groupings=[1],
        )
        code = bound.to_code(config)
        self.assertIn("CtaGroup.TWO", code)
        self.assertIn("num_stages=13", code)
        bound.set_config(config)
        out.zero_()
        bound(a, b, out)
        torch.testing.assert_close(
            out, (a.float() @ b.float()).to(out.dtype), rtol=1e-2, atol=1e-1
        )

    @unittest.skipUnless(_promotes_b200_defaults(), "pins B200 default tiles")
    def test_one_wave_default_runs_the_64_wide_128_row_pair(self) -> None:
        # bf16 1500x384x384: 36 pairs of 128x128 would leave half the SMs
        # idle; the autotune-off default runs 72 pairs of 128x64 (144 CTAs,
        # one wave from 148 SMs up), the last M tile (1500 = 11 x 128 + 92
        # rows) clipped by the TMA store.
        a = torch.randn(1500, 384, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(384, 384, device=DEVICE, dtype=torch.bfloat16).T
        out = torch.empty(1500, 384, device=DEVICE, dtype=torch.bfloat16)
        bound = plain_mm_into.bind((a, b, out))
        config = bound.config_spec.default_config()
        self.assertEqual(config.config["block_sizes"][:3], [128, 64, 64])
        self.assertEqual(config.config["tcgen05_cta_group"], "two")
        self.assertIn("CtaGroup.TWO, (128, 64)", bound.to_code(config))
        bound.set_config(config)
        out.zero_()
        bound(a, b, out)
        torch.testing.assert_close(
            out, (a.float() @ b.float()).to(out.dtype), rtol=1e-2, atol=1e-1
        )

    @unittest.skipUnless(_promotes_b200_defaults(), "pins B200 default tiles")
    def test_single_edge_k_tail_defaults_run_the_256_row_pair(self) -> None:
        # One ragged output edge with a K tail (240 = 3 x 64 + 48, 1000 =
        # 15 x 64 + 40): the pair's producer issues the partial last K tile
        # as a whole box (zero-filled past K) and the TMA store clips the
        # edge, over a ragged N (8192x240), a ragged M (240x8192) and a
        # longer K loop (1280x1600x1000). The default is the pair of
        # ``cute_product_tile`` with 256 rows, or with 256 columns where N is
        # below 256 (GB300, us: 3.59, 3.76 and 7.09): 8192x240 on one wave of
        # 64 aligned 128x240 pairs. The pair of 128 rows and columns, which
        # was the default of the other two, still runs (240x8192: 4.28,
        # 1280x1600x1000: 9.13).
        for m, n, k, tile in (
            (8192, 240, 240, [128, 256]),
            (240, 8192, 240, [256, 128]),
            (1280, 1600, 1000, [256, 128]),
        ):
            a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16).T
            out = torch.empty(m, n, device=DEVICE, dtype=torch.bfloat16)
            bound = plain_mm_into.bind((a, b, out))
            config = bound.config_spec.default_config()
            self.assertEqual(config.config["block_sizes"][:2], tile)
            self.assertEqual(config.config["tcgen05_cluster_m"], 2)
            small = {
                **config.config,
                "block_sizes": [128, 128, 64],
                "tcgen05_cta_group": "two",
                "tcgen05_ab_stages": 4,
            }
            small.pop("tcgen05_tile_n", None)
            for candidate in (config, helion.Config(**small)):
                bound.set_config(candidate)
                out.zero_()
                bound(a, b, out)
                torch.testing.assert_close(
                    out, (a.float() @ b.float()).to(out.dtype), rtol=1e-2, atol=1e-1
                )

    def test_single_edge_k_tail_runs_the_256_row_pair(self) -> None:
        # The same single ragged edge with a K tail on the 256-row pair the
        # edge family projects a sampled two-CTA tile to (each CTA 128 rows,
        # the edge clipped by the TMA store, the partial last K tile
        # zero-filled), plain and with a bias row (whose kernels the
        # 128-row pair does not run).
        pair = {
            "pid_type": "persistent_interleaved",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            "l2_groupings": [1],
        }
        for m, n, k in ((8192, 240, 240), (240, 8192, 240)):
            a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16).T
            bias = torch.randn(n, device=DEVICE, dtype=torch.bfloat16)
            expected = a.float() @ b.float()
            for kernel, args, reference, tile, stages in (
                (plain_mm_into, (a, b), expected, [256, 256, 64], 4),
                (
                    bias_mm_into,
                    (a, b, bias),
                    expected + bias.float(),
                    [256, 256, 128],
                    2,
                ),
            ):
                out = torch.zeros(m, n, device=DEVICE, dtype=torch.bfloat16)
                bound = kernel.bind((*args, out))
                config = helion.Config(
                    block_sizes=tile, tcgen05_ab_stages=stages, **pair
                )
                code = bound.to_code(config)
                self.assertNotIn("_helion_tcgen05_persistent_total_tiles", code)
                self.assertIn(f"< cutlass.Int32({k}))", code)
                bound.set_config(config)
                bound(*args, out)
                torch.testing.assert_close(
                    out, reference.to(out.dtype), rtol=1e-2, atol=1e-1
                )

    def test_aligned_width_runs_the_128_row_pair(self) -> None:
        # 16-bit aligned widths on 128-row CTA pairs (64 rows per CTA) over a
        # row-major output whose N one tile spans: N = 192 in one tile
        # (carrier 256) over whole 128-row M tiles and over a partial last one
        # (3104 = 24 x 128 + 32, clipped by the TMA store), and every other
        # width the family reaches there: 96 (N = 192 in two tiles), 160,
        # 176 and 208 (neither 32 nor 48 divides them: the per-round store,
        # no last-tile staging on the 128-row pair), 224 and 240 (whose CTA
        # stages 120 B rows per K step).
        for (m, n, k), width, stages in (
            ((3200, 192, 768), 192, 10),
            ((3104, 192, 768), 192, 10),
            ((1152, 192, 512), 96, 8),
            ((1152, 160, 512), 160, 8),
            ((1152, 176, 512), 176, 8),
            ((1152, 208, 512), 208, 8),
            ((1152, 224, 512), 224, 8),
            ((1152, 240, 512), 240, 8),
        ):
            a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16).T
            out = torch.empty(m, n, device=DEVICE, dtype=torch.bfloat16)
            bound = plain_mm_into.bind((a, b, out))
            config = helion.Config(
                **dense_aligned_n_defaults(),
                tcgen05_tile_n=width,
                block_sizes=[128, 256 if width > 128 else 128, 64],
                pid_type="persistent_interleaved",
                tcgen05_ab_stages=stages,
                tcgen05_c_stages=2,
            )
            self.assertIn(f"CtaGroup.TWO, (128, {width})", bound.to_code(config))
            bound.set_config(config)
            out.zero_()
            bound(a, b, out)
            torch.testing.assert_close(
                out, (a.float() @ b.float()).to(out.dtype), rtol=1e-2, atol=1e-1
            )

    def _check_output_edge_pairs(
        self, cases: tuple[tuple[tuple[int, int, int], list[int], int, str, int], ...]
    ) -> None:
        # The 16-bit pairs over a partial last M tile (1000 rows: four 256-row
        # pair tiles, the last clipped by the TMA store): the one-wave 256x128
        # pair, a 256x112 pair (56 B rows per CTA, an odd count of 8-row
        # swizzle atoms: the stage-0 B box is the SMEM layout's ``select``),
        # the 256x160 pair over whole N tiles (2880 = 18 x 160) and, ragged
        # in N as well, the 256x144 pair (2560 = 17.8 x 144); the 256x144 and
        # (over whole M tiles, 2000 = 8.3 x 240) 256x240 pairs store (128, 48)
        # subtiles. The widths 32 does not divide otherwise (112, 176, 208)
        # stage their CTA's last tile in the A ring its MMAs drained, the
        # earlier ones in the C ring: 76 256x112 tiles give most CTAs one
        # (staged) tile, 150 256x176 tiles most CTAs one of each, and 80
        # 256x208 tiles (partial in N) a few CTAs two. The 256x256 pair over
        # whole K tiles stores its clipped tiles through (128, 32) subtiles,
        # as whole tiles do, over a partial last N tile too where its CTAs run
        # more than one tile over a K loop past the tile's fixed cost (8192 x
        # 1000 = 32 x 3.9 tiles over eight K blocks), and so does the 256x192
        # pair (1000 x 4000 = 4 x 20.8) at the seven AB stages that ring
        # leaves room for: rounds wholly past N store nothing. The output
        # starts as NaN, so a tile left unstored fails the check.
        for (m, n, k), block_sizes, width, cta_group, ab_stages in cases:
            a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16).T
            out = torch.full((m, n), float("nan"), device=DEVICE, dtype=torch.bfloat16)
            bound = plain_mm_into.bind((a, b, out))
            config = helion.Config(
                block_sizes=block_sizes,
                pid_type="persistent_interleaved",
                tcgen05_cta_group=cta_group,
                tcgen05_cluster_m=2,
                tcgen05_cluster_n=1,
                tcgen05_ab_stages=ab_stages,
                tcgen05_acc_stages=2,
                tcgen05_c_stages=2,
                tcgen05_l2_swizzle_size=1,
                l2_groupings=[1],
                **({"tcgen05_tile_n": width} if width else {}),
            )
            code = bound.to_code(config)
            physical = width or block_sizes[1]
            self.assertIn(f"CtaGroup.TWO, (256, {physical})", code)
            if physical // 2 % 16:
                self.assertIn("sB_tma_layout = cute.select(sB_layout", code)
            if physical in (144, 192, 240, 256):
                self.assertIn(
                    "tcgen05_store_epi_tile = (cute.make_layout(128), "
                    f"cute.make_layout({48 if physical % 32 else 32}))",
                    code,
                )
            self.assertEqual(
                "if not tcgen05_epi_next_work.is_valid_tile:" in code,
                physical in (112, 176, 208),
            )
            bound.set_config(config)
            bound(a, b, out)
            torch.testing.assert_close(
                out, (a.float() @ b.float()).to(out.dtype), rtol=1e-2, atol=1e-1
            )

    def test_output_edge_pairs_clip_the_partial_tiles(self) -> None:
        # the widths 32 divides
        self._check_output_edge_pairs(
            (
                ((1000, 2304, 256), [256, 128, 64], 0, "auto", 4),
                ((1000, 2048, 256), [256, 256, 64], 0, "two", 4),
                ((8192, 1000, 512), [256, 256, 64], 0, "two", 4),
                ((1000, 4000, 512), [256, 256, 64], 192, "two", 7),
                ((1000, 2880, 256), [256, 256, 64], 160, "two", 4),
            )
        )

    def test_output_edge_pairs_of_other_widths_clip_the_partial_tiles(self) -> None:
        # the widths 32 does not divide
        self._check_output_edge_pairs(
            (
                ((1000, 2048, 256), [256, 128, 64], 112, "two", 4),
                ((1000, 2560, 256), [256, 256, 64], 144, "two", 4),
                ((2048, 2000, 256), [256, 256, 64], 240, "two", 4),
                ((6272, 1024, 512), [256, 256, 64], 176, "two", 8),
                ((2048, 2000, 256), [256, 256, 64], 208, "two", 4),
            )
        )

    def test_column_major_outputs_clip_the_partial_tiles(self) -> None:
        # The same pairs storing a column-major output: the transposed product
        # out.T = b.T @ a.T of a tall GEMM, whose pairs run 256 rows of its N
        # and a width of its M. 224 over 2000 columns (8.9 tiles) clips the
        # last tile, as 1000 rows of N clip the last 256-row tile; 176 and
        # 192 divide 2112 and 3072. A per-column FP32 scale (one per row of
        # ``out``) over the clipped 224-wide tiles takes the split store (TMA
        # for whole tiles, SIMT for the last), and an FP32 output its own
        # with-source C tile. The 224-wide pair also runs seven AB stages
        # (231 596 of the 232 448-byte opt-in, ``pipeline_smem_bytes``'
        # ``plain_layout``).
        cases = (
            ((2000, 1024, 256), 224, "plain"),
            ((2000, 1024, 512), 224, "seven"),
            ((1792, 1000, 256), 224, "plain"),
            ((2112, 1024, 256), 176, "plain"),
            ((3072, 512, 256), 192, "plain"),
            ((2000, 1024, 256), 224, "scale"),
            ((2112, 1024, 256), 176, "fp32"),
        )
        for (m, n, k), width, kind in cases:
            a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16).T
            out_dtype = torch.float32 if kind == "fp32" else torch.bfloat16
            out = torch.empty(m, n, device=DEVICE, dtype=out_dtype)
            expected = a.float() @ b.float()
            if kind == "scale":
                scale = torch.randn(m, device=DEVICE, dtype=torch.float32)
                expected = expected * scale[:, None]
                args = (b.T, a.T, scale, out.T)
                bound = column_scale_mm_into.bind(args)
            else:
                args = (b.T, a.T, out.T)
                bound = plain_mm_into.bind(args)
            config = helion.Config(
                block_sizes=[256, 256, 64],
                pid_type="persistent_interleaved",
                tcgen05_cta_group="two",
                tcgen05_cluster_m=2,
                tcgen05_cluster_n=1,
                tcgen05_ab_stages=7 if kind == "seven" else 4,
                tcgen05_acc_stages=2,
                tcgen05_c_stages=2,
                tcgen05_l2_swizzle_size=1,
                l2_groupings=[1],
                tcgen05_tile_n=width,
            )
            code = bound.to_code(config)
            self.assertIn(f"CtaGroup.TWO, (256, {width})", code)
            self.assertIn("LayoutEnum.COL_MAJOR", code)
            if kind == "seven":
                self.assertIn("num_stages=7", code)
            bound.set_config(config)
            out.zero_()
            bound(*args)
            torch.testing.assert_close(
                out, expected.to(out.dtype), rtol=2e-2, atol=1e-1
            )

    def test_clipped_pairs_run_a_k_tail(self) -> None:
        # The 16-bit pair's clipped last N tile over a K tail (600 = 9 x 64 +
        # 24): the producer issues the clipped N tile and the partial last K
        # tile, TMA zero-filling both past the edge, and the MMA warp runs
        # all ten K blocks. As written (2048 x 2000 on 256x176 pairs) and
        # transposed (out.T = b.T @ a.T: 1024 x 2000 on 256x224 pairs, into a
        # column-major output) over a K-major b, and transposed over b stored
        # [K, N], whose transpose is the pair's M-major A. The output starts
        # as NaN, so a tile left unstored fails the check.
        cases = (
            ((2048, 2000, 600), 176, False, False),
            ((2000, 1024, 600), 224, True, False),
            ((2000, 1024, 600), 224, True, True),
        )
        for (m, n, k), width, transposed, b_n_major in cases:
            a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
            b = (
                torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16)
                if b_n_major
                else torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16).T
            )
            out = torch.full((m, n), float("nan"), device=DEVICE, dtype=torch.bfloat16)
            args = (b.T, a.T, out.T) if transposed else (a, b, out)
            bound = plain_mm_into.bind(args)
            config = helion.Config(
                block_sizes=[256, 256, 64],
                pid_type="persistent_interleaved",
                tcgen05_cta_group="two",
                tcgen05_cluster_m=2,
                tcgen05_cluster_n=1,
                tcgen05_ab_stages=4,
                tcgen05_acc_stages=2,
                tcgen05_c_stages=2,
                tcgen05_l2_swizzle_size=1,
                l2_groupings=[1],
                tcgen05_tile_n=width,
            )
            code = bound.to_code(config)
            self.assertIn(f"CtaGroup.TWO, (256, {width})", code)
            self.assertIn(
                "for tile_offset_2 in range(cutlass.Int32(0), "
                f"cutlass.Int32({k}), cutlass.Int32(_BLOCK_SIZE_2)):",
                code,
            )
            bound.set_config(config)
            bound(*args)
            torch.testing.assert_close(
                out, (a.float() @ b.float()).to(out.dtype), rtol=1e-2, atol=1e-1
            )

    def _run_64_wide_pair_seeds(
        self, m: int, n: int, k: int, *, transposed: bool
    ) -> dict[int, str]:
        """Run the first 128x64x64 CTA-pair seed on 2x1 and on 2x2 clusters
        of a bf16 ``m x n x k`` product with b stored [K, N], as written or
        transposed (out.T = b.T @ a.T, into the column-major output), check
        each output against torch and return each seed's source by
        ``tcgen05_cluster_n``. The output starts as NaN, so a tile left
        unstored fails the check."""
        a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16)
        out = torch.empty(m, n, device=DEVICE, dtype=torch.bfloat16)
        args = (b.T, a.T, out.T) if transposed else (a, b, out)
        bound = plain_mm_into.bind(args)
        pairs = [
            seed
            for seed in bound.config_spec.compiler_seed_configs
            if seed.config.get("tcgen05_cta_group") == "two"
            and seed.config["block_sizes"][:3] == [128, 64, 64]
        ]
        codes = {}
        for cluster_n in (1, 2):
            config = next(
                seed
                for seed in pairs
                if seed.config.get("tcgen05_cluster_n", 1) == cluster_n
            )
            code = bound.to_code(config)
            self.assertIn("CtaGroup.TWO, (128, 64)", code)
            self.assertIn(f"cute.make_layout((2, {cluster_n}, 1))", code)
            self.assertIn(
                "for tile_offset_2 in range(cutlass.Int32(0), "
                f"cutlass.Int32({k}), cutlass.Int32(_BLOCK_SIZE_2)):",
                code,
            )
            bound.set_config(config)
            out.fill_(float("nan"))
            bound(*args)
            torch.testing.assert_close(
                out, (a.float() @ b.float()).to(out.dtype), rtol=1e-2, atol=1e-1
            )
            codes[cluster_n] = code
        return codes

    @unittest.skipUnless(_promotes_b200_defaults(), "seeds a B200-sized grid")
    def test_edge_family_runs_64_wide_pairs_over_a_k_tail(self) -> None:
        # bf16 128x4096x1000 with b stored [K, N] (K = 15 x 64 + 40): the edge
        # K-tail family's 64 pairs of 128x64 over a K-major A and an N-major B
        # (``seeds._plain_edge_pair128_seed_configs``), on 2x1 clusters and on
        # 2x2 clusters (A multicast across the two pairs of a cluster), whose
        # CTAs prefetch their share of the operand footprint into L2 ahead of
        # the dependent-launch wait.
        codes = self._run_64_wide_pair_seeds(128, 4096, 1000, transposed=False)
        self.assertIn("tcgen05_l2_pf_rank_n = ", codes[2])

    @unittest.skipUnless(_promotes_b200_defaults(), "seeds a B200-sized grid")
    def test_transposed_64_wide_pairs_run_a_k_tail(self) -> None:
        # helion.inductor's transposed bf16 128x2304x1000 with b stored [K, N]
        # (out.T = b.T @ a.T: 36 pairs of 128x64 over an M-major A, into the
        # column-major output): the one-wave seeds' 2x1 pair over the K tail
        # (``seeds._one_wave_seed_configs``) and the edge family's 2x2
        # cluster, which ``seeds._paired_pipeline_parameters`` admits over a
        # column-major output. Each CTA prefetches its share of the pair's
        # operand footprint, a 2x2 CTA half of its pair's A rows.
        codes = self._run_64_wide_pair_seeds(128, 2304, 1000, transposed=True)
        self.assertIn("tcgen05_l2_pf_rank = ", codes[1])
        self.assertIn("tcgen05_l2_pf_rank_n = ", codes[2])

    @unittest.skipUnless(_promotes_b200_defaults(), "pins B200 default tiles")
    def test_double_edge_defaults_run_the_pairs(self) -> None:
        # Ragged in both M and N with whole K tiles and an M no one-CTA tile
        # height divides: the autotune-off default is a 256-row pair whose
        # TMA store clips both edges; plain, with a bias row, and into a
        # column-major output.
        m, n, k = 3000, 3000, 3072
        a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16).T
        bias = torch.randn(n, device=DEVICE, dtype=torch.bfloat16)
        acc = a.float() @ b.float()
        row_major = torch.empty(m, n, device=DEVICE, dtype=torch.bfloat16)
        column_major = torch.empty(n, m, device=DEVICE, dtype=torch.bfloat16).T
        cases = (
            (plain_mm_into, (a, b, row_major), acc),
            (bias_mm_into, (a, b, bias, row_major), acc + bias.float()),
            (plain_mm_into, (a, b, column_major), acc),
        )
        for kernel, args, expected in cases:
            bound = kernel.bind(args)
            config = bound.config_spec.default_config()
            self.assertEqual(config.config["tcgen05_cluster_m"], 2)
            self.assertIn("CtaGroup.TWO", bound.to_code(config))
            bound.set_config(config)
            args[-1].zero_()
            bound(*args)
            torch.testing.assert_close(
                args[-1], expected.to(torch.bfloat16), rtol=1e-2, atol=1e-1
            )

    @unittest.skipUnless(_promotes_b200_defaults(), "pins B200 default tiles")
    def test_narrow_n_m_edge_default_runs_the_256xn_pair(self) -> None:
        # One 128-wide N tile over an M edge (19000 = 74 pairs + 56 rows),
        # M-major A, FP32 residual: the default 256x128 pair matches torch.
        # The default is the 148-SM one (149 128x128 tiles fill the grid of
        # a device with more SMs, which takes the small-grid pair).
        m, n, k = 19000, 128, 256
        a = torch.randn(k, m, device=DEVICE, dtype=torch.bfloat16).T
        b = torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16)
        residual = torch.randn(m, n, device=DEVICE, dtype=torch.float32)
        with patch(
            "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
            return_value=148,
        ):
            bound = rank_two_aux.bind((a, b, residual))
            config = bound.config_spec.default_config()
        self.assertEqual(config.block_sizes, [256, 128, 64])
        self.assertEqual(config.config["tcgen05_cluster_m"], 2)
        self.assertIn("CtaGroup.TWO", bound.to_code(config))
        bound.set_config(config)
        torch.testing.assert_close(
            bound(a, b, residual),
            a.float() @ b.float() + residual,
            rtol=1e-3,
            atol=1e-2,
        )

    def test_two_ab_load_warps_match_torch(self) -> None:
        # ``tcgen05_warp_spec_ab_load_warps=2``: warps 5 and 6 walk one rolled
        # K loop and issue alternate k-blocks into the shared AB ring, on the
        # autotune-off default pairs: one tile per CTA over a partial last M
        # tile with an odd K-block count (1000x512x2880, 128x64 pair, 45
        # k-blocks: the warps' shares differ), the 13-stage 128x128 pair
        # (1000x1024x2048), a K tail the last box zero-fills (8192x240x240,
        # 128x128 pair) and several tiles per CTA (4096x4096x448, 256 tiles
        # of 256x256 on 76 SM pairs: the ring state walks on into the next
        # tile's 7 k-blocks); and one tile per CTA over whole tiles
        # (1024x1024x2048: the TMA-load role hoisted ahead of the init
        # rendezvous, which both A/B-load warps join).
        for m, n, k in (
            (1000, 512, 2880),
            (1000, 1024, 2048),
            (8192, 240, 240),
            (4096, 4096, 448),
            (1024, 1024, 2048),
        ):
            a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16).T
            out = torch.zeros(m, n, device=DEVICE, dtype=torch.bfloat16)
            bound = plain_mm_into.bind((a, b, out))
            values = dict(bound.config_spec.default_config().config)
            self.assertEqual(values["tcgen05_cluster_m"], 2)
            values["tcgen05_warp_spec_ab_load_warps"] = 2
            # (the flat 8-warp role layout keeps one A/B-load warp)
            values["tcgen05_flat_role_coordinates"] = False
            config = helion.Config(**values)
            code = bound.to_code(config)
            self.assertIn("block=(32, 7, 1)", code)
            self.assertIn("% cutlass.Int32(2) == tcgen05_ab_load_rank:", code)
            bound.set_config(config)
            bound(a, b, out)
            torch.testing.assert_close(
                out, (a.float() @ b.float()).to(out.dtype), rtol=1e-2, atol=1e-1
            )
        # The aligned width 112 (1000x2048x2304, 256x112 pair: an odd count
        # of 8-row swizzle atoms per CTA, the stage-0 ``select`` B box).
        a = torch.randn(1000, 2304, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(2048, 2304, device=DEVICE, dtype=torch.bfloat16).T
        out = torch.zeros(1000, 2048, device=DEVICE, dtype=torch.bfloat16)
        bound = plain_mm_into.bind((a, b, out))
        config = helion.Config(
            **{
                **dense_aligned_n_defaults(),
                "tcgen05_tile_n": 112,
                "block_sizes": [256, 128, 64],
                "pid_type": "persistent_interleaved",
                "tcgen05_ab_stages": 9,
                "tcgen05_c_stages": 2,
                "tcgen05_warp_spec_ab_load_warps": 2,
            }
        )
        self.assertIn(
            "% cutlass.Int32(2) == tcgen05_ab_load_rank:", bound.to_code(config)
        )
        bound.set_config(config)
        bound(a, b, out)
        torch.testing.assert_close(
            out, (a.float() @ b.float()).to(out.dtype), rtol=1e-2, atol=1e-1
        )

    @unittest.skipUnless(_promotes_b200_defaults(), "pins B200 default tiles")
    def test_seventeen_stage_pair_ring_matches_torch(self) -> None:
        # The 128x64 bf16 pair's ring fills shared memory at 17 stages
        # (``TCGEN05_PAIRED_MAX_AB_STAGES``): the autotune-off default of
        # 1000x512x2880 (45 k-blocks, a partial last M tile), with one and two
        # A/B-load warps (an odd ring: a warp's slots change every lap), and
        # an M-major A / N-major B product (768x768x2048, x.T @ y).
        a = torch.randn(1000, 2880, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(512, 2880, device=DEVICE, dtype=torch.bfloat16).T
        out = torch.zeros(1000, 512, device=DEVICE, dtype=torch.bfloat16)
        bound = plain_mm_into.bind((a, b, out))
        values = dict(bound.config_spec.default_config().config)
        self.assertEqual(values["block_sizes"][:3], [128, 64, 64])
        self.assertEqual(values["tcgen05_ab_stages"], 17)
        for warps in (1, 2):
            config = helion.Config(
                **{**values, "tcgen05_warp_spec_ab_load_warps": warps}
            )
            self.assertIn("num_stages=17", bound.to_code(config))
            out.zero_()
            bound.set_config(config)
            bound(a, b, out)
            torch.testing.assert_close(
                out, (a.float() @ b.float()).to(out.dtype), rtol=1e-2, atol=1e-1
            )
        x = torch.randn(2048, 768, device=DEVICE, dtype=torch.bfloat16).T
        y = torch.randn(2048, 768, device=DEVICE, dtype=torch.bfloat16)
        out = torch.zeros(768, 768, device=DEVICE, dtype=torch.bfloat16)
        bound = plain_mm_into.bind((x, y, out))
        config = helion.Config(
            **{
                **dict(bound.config_spec.default_config().config),
                "block_sizes": [128, 64, 64],
                "tcgen05_cluster_m": 2,
                "tcgen05_cta_group": "two",
                "pid_type": "persistent_interleaved",
                "tcgen05_ab_stages": 17,
                "tcgen05_c_stages": 2,
            }
        )
        self.assertIn("num_stages=17", bound.to_code(config))
        bound.set_config(config)
        bound(x, y, out)
        torch.testing.assert_close(
            out, (x.float() @ y.float()).to(out.dtype), rtol=1e-2, atol=1e-1
        )

    @unittest.skipUnless(_promotes_b200_defaults(), "pins B200 default tiles")
    def test_l2_warm_up_from_idle_sms_matches_torch(self) -> None:
        # The grid's first eight CTAs warm the first k-blocks of every A and
        # B row into L2 from the SMs the grid leaves idle
        # (``_build_pdl_l2_warmup``): the autotune-off defaults of bf16
        # 1000x1024x1280 (64 pairs of 128x128) and of 1000x512x1024 reading
        # the first one's output (64 pairs of 128x64; at 512 its footprint
        # would take the one-tile prefetch instead), each leaving 20 or more
        # of the at least 148 SMs idle. One CUDA graph replays three such
        # pairs over their own inputs and buffers: each dependent launch
        # starts its first CTAs while the previous kernel still runs, so each
        # second kernel prefetches its ``mid`` while the first one is still
        # writing it (NaN-filled before the replay), and the loads after its
        # dependent-launch wait must read the written values.
        pairs = 3
        a = [
            torch.randn(1000, 1280, device=DEVICE, dtype=torch.bfloat16)
            for _ in range(pairs)
        ]
        b = torch.randn(1024, 1280, device=DEVICE, dtype=torch.bfloat16).T
        c = torch.randn(512, 1024, device=DEVICE, dtype=torch.bfloat16).T
        mid = [
            torch.empty(1000, 1024, device=DEVICE, dtype=torch.bfloat16)
            for _ in range(pairs)
        ]
        out = [
            torch.empty(1000, 512, device=DEVICE, dtype=torch.bfloat16)
            for _ in range(pairs)
        ]
        first = plain_mm_into.bind((a[0], b, mid[0]))
        second = plain_mm_into.bind((mid[0], c, out[0]))
        for bound in (first, second):
            config = bound.config_spec.default_config()
            self.assertIn(
                "tcgen05_l2_warm_cta < cutlass.Int32(8)", bound.to_code(config)
            )
            bound.set_config(config)
        # compile and load both outside the capture
        first(a[0], b, mid[0])
        second(mid[0], c, out[0])
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for i in range(pairs):
                first(a[i], b, mid[i])
                second(mid[i], c, out[i])
        for i in range(pairs):
            mid[i].fill_(float("nan"))
            out[i].fill_(float("nan"))
        torch.cuda.synchronize()
        graph.replay()
        torch.cuda.synchronize()
        for i in range(pairs):
            expected_mid = (a[i].float() @ b.float()).to(torch.bfloat16)
            torch.testing.assert_close(mid[i], expected_mid, rtol=1e-2, atol=1e-1)
            # against the ``mid`` the first kernel wrote (a stale or NaN read
            # of it would show as whole wrong tiles), not torch's rounding of
            # it, which the second product would amplify past the tolerance
            torch.testing.assert_close(
                out[i],
                (mid[i].float() @ c.float()).to(torch.bfloat16),
                rtol=1e-2,
                atol=1e-1,
            )

    @unittest.skipUnless(_promotes_b200_defaults(), "pins B200 default tiles")
    def test_an_epilogue_warps_operand_prefetch_matches_torch(self) -> None:
        # A one-shot grid of CTA pairs leaves its one-tile operand prefetch
        # to its last epilogue warp, which issues it behind the
        # tensor-memory allocation barrier while the launch's dependency is
        # pending (``tcgen05_side_l2_prefetch_warp``): the autotune-off
        # default of bf16 2048x256x512 (64 full pairs of 128x64), reading
        # the output of a 2048x512x256 product. One CUDA graph replays three
        # such pairs over their own inputs and buffers: each dependent
        # launch has its CTAs resident while the previous kernel still runs,
        # so each second kernel prefetches its ``mid`` while the first one
        # is still writing it (NaN-filled before the replay), and the loads
        # after its dependent-launch wait must read the written values. A
        # launch of the second kernel alone (nothing pending: the warp's
        # test of the release barrier fails) is checked too.
        c = torch.randn(256, 512, device=DEVICE, dtype=torch.bfloat16).T
        self._check_an_epilogue_warps_operand_prefetch(2048, c, {})

    @unittest.skipUnless(_promotes_b200_defaults(), "pins B200 default tiles")
    def test_a_2x2_clusters_epilogue_warp_prefetch_matches_torch(self) -> None:
        # The same on 2x2 clusters, whose block binds its pair's rank in the
        # cluster as well: bf16 1024x512x512 over an N-major B on 256x64
        # tiles (eight clusters of one tile per CTA).
        c = torch.randn(512, 512, device=DEVICE, dtype=torch.bfloat16)
        cluster = {
            "block_sizes": [256, 64, 64],
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 2,
            "pid_type": "persistent_interleaved",
            "tcgen05_ab_stages": 2,
            "tcgen05_flat_role_coordinates": False,
        }
        code = self._check_an_epilogue_warps_operand_prefetch(1024, c, cluster)
        self.assertIn("_helion_cute_cluster_shape = (2, 2, 1)", code)
        self.assertIn("tcgen05_l2_pf_rank_n = ", code)

    def _check_an_epilogue_warps_operand_prefetch(
        self, m: int, c: torch.Tensor, overrides: dict[str, object]
    ) -> str:
        """Three dependent pairs of ``mid = a @ b; out = mid @ c`` in one
        CUDA graph, the second kernel (``m`` x 512 by ``c``, its default
        config under ``overrides``) prefetching ``mid`` from an epilogue
        warp; its source."""
        pairs = 3
        n = c.shape[1]
        a = [
            torch.randn(m, 256, device=DEVICE, dtype=torch.bfloat16)
            for _ in range(pairs)
        ]
        b = torch.randn(512, 256, device=DEVICE, dtype=torch.bfloat16).T
        mid = [
            torch.empty(m, 512, device=DEVICE, dtype=torch.bfloat16)
            for _ in range(pairs)
        ]
        out = [
            torch.empty(m, n, device=DEVICE, dtype=torch.bfloat16) for _ in range(pairs)
        ]
        first = plain_mm_into.bind((a[0], b, mid[0]))
        second = plain_mm_into.bind((mid[0], c, out[0]))
        first.set_config(first.config_spec.default_config())
        config = helion.Config(
            **{**second.config_spec.default_config().config, **overrides}
        )
        second.set_config(config)
        code = second.to_code(config)
        self.assertIn("_l2_pf_tile_sched_params = ", code)
        self.assertIn(
            "if not cute.arch.mbarrier_test_wait(tcgen05_l2_warm_release, "
            "cutlass.Int32(0)):",
            code,
        )
        # compile and load both outside the capture
        first(a[0], b, mid[0])
        second(mid[0], c, out[0])
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out[0],
            (mid[0].float() @ c.float()).to(torch.bfloat16),
            rtol=1e-2,
            atol=1e-1,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for i in range(pairs):
                first(a[i], b, mid[i])
                second(mid[i], c, out[i])
        for i in range(pairs):
            mid[i].fill_(float("nan"))
            out[i].fill_(float("nan"))
        torch.cuda.synchronize()
        graph.replay()
        torch.cuda.synchronize()
        for i in range(pairs):
            expected_mid = (a[i].float() @ b.float()).to(torch.bfloat16)
            torch.testing.assert_close(mid[i], expected_mid, rtol=1e-2, atol=1e-1)
            # against the ``mid`` the first kernel wrote (a stale or NaN read
            # of it would show as whole wrong tiles), not torch's rounding of
            # it, which the second product would amplify past the tolerance
            torch.testing.assert_close(
                out[i],
                (mid[i].float() @ c.float()).to(torch.bfloat16),
                rtol=1e-2,
                atol=1e-1,
            )
        return code

    def _multi_wave_pair_graph_code(self, m: int, n: int, k: int) -> str:
        # bf16 m x n x k on the 256x256 pair with 6 stages, more tiles than
        # CTA pairs (each CTA's prologue work stays at its first tile), two
        # calls back to back in one CUDA graph over NaN-filled outputs,
        # checked against torch; returns the generated code.
        a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16).T
        outs = [
            torch.empty(m, n, device=DEVICE, dtype=torch.bfloat16) for _ in range(2)
        ]
        bound = plain_mm_into.bind((a, b, outs[0]))
        config = helion.Config(
            **{
                **dict(bound.config_spec.default_config().config),
                "block_sizes": [256, 256, 64],
                "tcgen05_tile_n": 0,
                "tcgen05_cluster_m": 2,
                "tcgen05_cta_group": "two",
                "pid_type": "persistent_interleaved",
                "tcgen05_ab_stages": 6,
            }
        )
        code = bound.to_code(config)
        self.assertIn("_BLOCK_SIZE_1 = 256", code)
        self.assertIn("advance_to_next_work()", code)
        bound.set_config(config)
        bound(a, b, outs[0])
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for out in outs:
                bound(a, b, out)
        for out in outs:
            out.fill_(float("nan"))
        torch.cuda.synchronize()
        graph.replay()
        torch.cuda.synchronize()
        expected = (a.float() @ b.float()).to(torch.bfloat16)
        for out in outs:
            torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-1)
        return code

    @unittest.skipUnless(_promotes_b200_defaults(), "pins B200 default tiles")
    def test_multi_wave_l2_warm_up_matches_torch(self) -> None:
        # A persistent grid with more tiles than CTA pairs warms from the SMs
        # its previous call's last wave leaves idle
        # (``_tcgen05_last_wave_idle_sms``): 2000x3072x768, 96 tiles over
        # 74-76 pairs (an M edge: a grid of whole tiles TMA-prefetches its
        # own first tile instead, below).
        code = self._multi_wave_pair_graph_code(2000, 3072, 768)
        self.assertIn("tcgen05_l2_warm_cta < cutlass.Int32(8)", code)

    @unittest.skipUnless(_promotes_b200_defaults(), "pins B200 default tiles")
    def test_multi_wave_tma_l2_prefetch_matches_torch(self) -> None:
        # Whole tiles, 2048x3072x768 (96 tiles as well): each CTA
        # bulk-prefetches its first tile's leading k-blocks ahead of its
        # dependent-launch wait (``tcgen05_tma_l2_prefetch_kblocks``), and no
        # CTA warms every row.
        code = self._multi_wave_pair_graph_code(2048, 3072, 768)
        self.assertIn("cute.prefetch(tma_atom_a, tma_gA[None, ", code)
        self.assertNotIn("tcgen05_l2_warm_", code)

    @unittest.skipUnless(_promotes_b200_defaults(), "pins B200 default tiles")
    def test_non_k_major_tma_l2_prefetch_matches_torch(self) -> None:
        # Non-K-major operands take bulk TMA L2 prefetch on both one-CTA
        # grids (column-major A 64x6144x4096 on 64x32x128 ab=8) and
        # two-CTA pair grids (column-major A 2048x3072x768 on 256x256x64 ab=6)
        # and match torch.matmul under CUDA graph replay.
        cases = (
            (
                (64, 6144, 4096),
                {
                    "block_sizes": [64, 32, 128],
                    "tcgen05_tile_n": 0,
                    "tcgen05_ab_stages": 8,
                    "tcgen05_acc_stages": 1,
                    "tcgen05_c_stages": 4,
                    "tcgen05_c_store_mode": "direct",
                    "tcgen05_cluster_m": 1,
                    "tcgen05_cluster_n": 1,
                    "tcgen05_cta_group": "auto",
                    "tcgen05_persistence_model": "static_persistent",
                    "pid_type": "persistent_blocked",
                    "cute_pdl": True,
                },
            ),
            (
                (2048, 3072, 768),
                {
                    "block_sizes": [256, 256, 64],
                    "tcgen05_tile_n": 0,
                    "tcgen05_cluster_m": 2,
                    "tcgen05_cluster_n": 1,
                    "tcgen05_cta_group": "two",
                    "tcgen05_persistence_model": "static_persistent",
                    "pid_type": "persistent_interleaved",
                    "tcgen05_ab_stages": 6,
                    "cute_pdl": True,
                },
            ),
        )
        for (m, n, k), overrides in cases:
            a = torch.randn(k, m, device=DEVICE, dtype=torch.bfloat16).T
            b = torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16).T
            outs = [
                torch.empty(m, n, device=DEVICE, dtype=torch.bfloat16) for _ in range(2)
            ]
            bound = plain_mm_into.bind((a, b, outs[0]))
            config = helion.Config(
                **{**dict(bound.config_spec.default_config().config), **overrides}
            )
            code = bound.to_code(config)
            self.assertIn("cute.prefetch(tma_atom_a, tma_gA[None, ", code)
            self.assertIn("cute.prefetch(tma_atom_b, tma_gB[None, ", code)
            self.assertNotIn("cute.arch.prefetch(", code)
            bound.set_config(config)
            bound(a, b, outs[0])
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for out in outs:
                    bound(a, b, out)
            for out in outs:
                out.fill_(float("nan"))
            torch.cuda.synchronize()
            graph.replay()
            torch.cuda.synchronize()
            expected = (a.float() @ b.float()).to(torch.bfloat16)
            for out in outs:
                torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-1)

    @unittest.skipUnless(_promotes_b200_defaults(), "pins B200 default tiles")
    def test_n_edge_and_m_paired_tma_l2_prefetch_matches_torch(self) -> None:
        # Pure-TMA N-edge kernels bake static layouts (``tma_clipped_edges``)
        # so 32-bit TMA coordinates feed bulk ``cute.prefetch`` on both single-
        # subtile 2-wave pairs (2048x3000x768 on 256x256x64 ab=6) and M-paired
        # 512x144 grids (5120x1000x512 on 512x144x64 ab=5), matching torch
        # under CUDA graph replay.
        cases = (
            (
                (2048, 3000, 768),
                False,
                {
                    "block_sizes": [256, 256, 64],
                    "tcgen05_tile_n": 0,
                    "tcgen05_cluster_m": 2,
                    "tcgen05_cluster_n": 1,
                    "tcgen05_cta_group": "two",
                    "tcgen05_persistence_model": "static_persistent",
                    "pid_type": "persistent_interleaved",
                    "tcgen05_ab_stages": 6,
                    "cute_pdl": True,
                },
            ),
            (
                (5120, 1000, 512),
                True,
                {
                    "block_sizes": [512, 256, 64],
                    "tcgen05_tile_n": 144,
                    "tcgen05_cluster_m": 2,
                    "tcgen05_cluster_n": 1,
                    "tcgen05_cta_group": "two",
                    "tcgen05_persistence_model": "static_persistent",
                    "pid_type": "persistent_interleaved",
                    "tcgen05_ab_stages": 5,
                    "tcgen05_acc_stages": 2,
                    "tcgen05_c_stages": 2,
                    "l2_groupings": [1],
                    "cute_pdl": True,
                },
            ),
        )
        for (m, n, k), m_paired, overrides in cases:
            a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16) * 0.05
            b = torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16).T * 0.05
            outs = [
                torch.empty(m, n, device=DEVICE, dtype=torch.bfloat16) for _ in range(2)
            ]
            bound = plain_mm_into.bind((a, b, outs[0]))
            config = helion.Config(
                **{**dict(bound.config_spec.default_config().config), **overrides}
            )
            code = bound.to_code(config)
            self.assertIn("'tma_clipped_edges': True", code)
            self.assertIn("cute.prefetch(tma_atom_a, tma_gA[None, ", code)
            if m_paired:
                self.assertIn(
                    "cute.prefetch(tma_atom_a, tcgen05_msub_tma_gA[None, ", code
                )
            self.assertIn("cute.prefetch(tma_atom_b, tma_gB[None, ", code)
            self.assertNotIn("tcgen05_l2_warm_", code)
            bound.set_config(config)
            bound(a, b, outs[0])
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for out in outs:
                    bound(a, b, out)
            for out in outs:
                out.fill_(float("nan"))
            torch.cuda.synchronize()
            graph.replay()
            torch.cuda.synchronize()
            expected = (a.float() @ b.float()).to(torch.bfloat16)
            for out in outs:
                torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-1)

    def test_clipped_edge_size_one_extents_match_torch(self) -> None:
        """Size-1 M (unpadded & padded output) and N=1 on CtaGroup.TWO pure-TMA
        tiles keep size-1 extents dynamic and write exact values on SM100."""
        cfg_m1 = helion.Config(
            block_sizes=[128, 128, 64],
            pid_type="persistent_interleaved",
            tcgen05_cta_group="two",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=4,
            tcgen05_c_stages=2,
            tcgen05_acc_stages=2,
        )
        # 1. Unpadded M=1
        a = torch.randn(1, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
        b = torch.randn(256, 256, device=DEVICE, dtype=torch.bfloat16).T * 0.05
        out = torch.full((1, 256), float("nan"), device=DEVICE, dtype=torch.bfloat16)
        bound = plain_mm_into._bind_isolated((a, b, out))
        code = bound.to_code(cfg_m1)
        self.assertIn("CtaGroup.TWO", code)
        self.assertIn("'kind': 'tcgen05_d_tma'", code)
        self.assertIn("'m_size': 1", code)
        self.assertNotIn("tma_clipped_edges", code)
        bound.set_config(cfg_m1)
        bound(a, b, out)
        torch.cuda.synchronize()
        expected = (a.float() @ b.float()).to(torch.bfloat16)
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)

        # 2. Padded (128, 256) NaN-sentinel output (d_extents=[1, 256]):
        #    row 0 must hold the product and rows 1..127 must remain NaN.
        out_pad = torch.full(
            (128, 256), float("nan"), device=DEVICE, dtype=torch.bfloat16
        )
        bound_pad = plain_mm_into._bind_isolated((a, b, out_pad))
        code_pad = bound_pad.to_code(cfg_m1)
        self.assertIn("'d_extents': [1, 256]", code_pad)
        self.assertNotIn("tma_clipped_edges", code_pad)
        bound_pad.set_config(cfg_m1)
        bound_pad(a, b, out_pad)
        torch.cuda.synchronize()
        torch.testing.assert_close(out_pad[:1], expected, rtol=1e-2, atol=1e-2)
        self.assertTrue(torch.isnan(out_pad[1:]).all())

        # 3. Unpadded N=1 col-major output
        a_n1 = torch.randn(512, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
        b_n1 = torch.randn(1, 256, device=DEVICE, dtype=torch.bfloat16).T * 0.05
        o_n1 = torch.full((1, 512), float("nan"), device=DEVICE, dtype=torch.bfloat16).T
        cfg_n1 = helion.Config(
            block_sizes=[256, 128, 64],
            pid_type="persistent_interleaved",
            tcgen05_cta_group="auto",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=4,
            tcgen05_c_stages=2,
            tcgen05_acc_stages=2,
        )
        bound_n1 = plain_mm_into._bind_isolated((a_n1, b_n1, o_n1))
        code_n1 = bound_n1.to_code(cfg_n1)
        self.assertIn("CtaGroup.TWO", code_n1)
        self.assertIn("'kind': 'tcgen05_d_tma'", code_n1)
        self.assertIn("'n_size': 1", code_n1)
        self.assertNotIn("tma_clipped_edges", code_n1)
        bound_n1.set_config(cfg_n1)
        bound_n1(a_n1, b_n1, o_n1)
        torch.cuda.synchronize()
        expected_n1 = (a_n1.float() @ b_n1.float()).to(torch.bfloat16)
        torch.testing.assert_close(o_n1, expected_n1, rtol=1e-2, atol=1e-2)

    @unittest.skipUnless(_promotes_b200_defaults(), "pins B200 default tiles")
    def test_batched_tma_l2_prefetch_matches_torch(self) -> None:
        # Rank-3 batched one-CTA persistent grids take bulk TMA L2 prefetch
        # through their batch-sliced TMA views (both as-written 8x64x4096x512
        # and transposed 8x4096x64x512) and match torch.bmm under CUDA graph
        # replay.
        torch.manual_seed(0)
        b_dim, m, n, k = 8, 64, 4096, 512
        a = torch.randn(b_dim, m, k, device=DEVICE, dtype=torch.bfloat16) / 16.0
        b = (
            torch.randn(b_dim, n, k, device=DEVICE, dtype=torch.bfloat16).transpose(
                1, 2
            )
            / 16.0
        )
        cases = (
            (
                (a, b),
                lambda: torch.empty(b_dim, m, n, device=DEVICE, dtype=torch.bfloat16),
                torch.bmm(a.float(), b.float()).to(torch.bfloat16),
                {
                    "block_sizes": [1, 64, 256, 64],
                    "pid_type": "persistent_blocked",
                    "tcgen05_persistence_model": "static_persistent",
                    "tcgen05_cluster_m": 1,
                    "tcgen05_cluster_n": 1,
                    "tcgen05_cta_group": "auto",
                    "tcgen05_ab_stages": 4,
                    "tcgen05_acc_stages": 2,
                    "tcgen05_c_stages": 2,
                    "cute_pdl": True,
                },
            ),
            (
                (b.transpose(1, 2), a.transpose(1, 2)),
                lambda: torch.empty(
                    b_dim, m, n, device=DEVICE, dtype=torch.bfloat16
                ).transpose(1, 2),
                torch.bmm(a.float(), b.float()).transpose(1, 2).to(torch.bfloat16),
                {
                    "block_sizes": [1, 128, 64, 64],
                    "pid_type": "persistent_interleaved",
                    "tcgen05_persistence_model": "static_persistent",
                    "tcgen05_cluster_m": 1,
                    "tcgen05_cluster_n": 1,
                    "tcgen05_cta_group": "auto",
                    "tcgen05_ab_stages": 7,
                    "tcgen05_acc_stages": 2,
                    "tcgen05_c_stages": 4,
                    "cute_pdl": True,
                },
            ),
        )
        for (lhs, rhs), make_out, expected, overrides in cases:
            outs = [make_out() for _ in range(2)]
            bound = plain_bmm_into._bind_isolated((lhs, rhs, outs[0]))
            config = helion.Config(
                **{**dict(bound.config_spec.default_config().config), **overrides}
            )
            code = bound.to_code(config)
            self.assertIn("cute.prefetch(tma_atom_a, tma_gA[None, ", code)
            self.assertIn("cute.prefetch(tma_atom_b, tma_gB[None, ", code)
            self.assertNotIn("cute.arch.prefetch(", code)
            fn = bound.compile_config(config, allow_print=False)
            fn(lhs, rhs, outs[0])
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for out in outs:
                    fn(lhs, rhs, out)
            for out in outs:
                out.fill_(float("nan"))
            torch.cuda.synchronize()
            graph.replay()
            torch.cuda.synchronize()
            for out in outs:
                torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-1)

    def test_one_tile_operand_l2_prefetch_matches_torch(self) -> None:
        # A one-tile CTA whose A and B rows hold at most 768 lines prefetches
        # them into L2 ahead of its dependent-launch wait: 1500x384x384 (a
        # partial last M tile) and 768x768x384 (whole tiles, the TMA-load role
        # hoisted), with one and two A/B-load warps, and over padded rows.
        for (m, n, k), warps, pad in (
            *itertools.product(((1500, 384, 384), (768, 768, 384)), (1, 2), (0,)),
            # padded K-major rows: the prefetch reads each operand's stride
            ((1500, 384, 384), 2, 128),
        ):
            a = torch.randn(m, k + pad, device=DEVICE, dtype=torch.bfloat16)[:, :k]
            b = torch.randn(n, k + pad, device=DEVICE, dtype=torch.bfloat16)[:, :k].T
            out = torch.zeros(m, n, device=DEVICE, dtype=torch.bfloat16)
            bound = plain_mm_into.bind((a, b, out))
            values = dict(bound.config_spec.default_config().config)
            values["tcgen05_warp_spec_ab_load_warps"] = warps
            config = helion.Config(**values)
            # (the one-tile prefetch itself, not the L2 warm-up)
            self.assertIn("tcgen05_l2_pf_", bound.to_code(config))
            bound.set_config(config)
            bound(a, b, out)
            torch.testing.assert_close(
                out, (a.float() @ b.float()).to(out.dtype), rtol=1e-2, atol=1e-1
            )

    def test_mn_major_one_tile_operand_l2_prefetch_matches_torch(self) -> None:
        # The same prefetch along K for an M-major A and an N-major B (a
        # weight gradient): 1000x768x128 (a partial last M tile; 2000-byte A
        # columns, two lines each, the last one clamped to row 999) with one
        # and two A/B-load warps, and 1024x768x128 (line-aligned columns) on
        # the 128x128 pair.
        for m, warps in ((1000, 1), (1000, 2), (1024, 1)):
            a = torch.randn(128, m, device=DEVICE, dtype=torch.bfloat16).T
            b = torch.randn(128, 768, device=DEVICE, dtype=torch.bfloat16)
            out = torch.zeros(m, 768, device=DEVICE, dtype=torch.bfloat16)
            bound = plain_mm_into.bind((a, b, out))
            values = dict(bound.config_spec.default_config().config)
            values.update(
                block_sizes=[128, 128, 64],
                tcgen05_cluster_m=2,
                tcgen05_cta_group="two",
                pid_type="persistent_interleaved",
                tcgen05_ab_stages=2,
                tcgen05_warp_spec_ab_load_warps=warps,
            )
            config = helion.Config(**values)
            # (the one-tile prefetch itself, not the L2 warm-up)
            self.assertIn("tcgen05_l2_pf_", bound.to_code(config))
            bound.set_config(config)
            bound(a, b, out)
            torch.testing.assert_close(
                out, (a.float() @ b.float()).to(out.dtype), rtol=1e-2, atol=1e-1
            )

    def test_transposed_product_stages_the_swapped_pairs_last_tile(self) -> None:
        # helion.inductor's transposed product of a bf16 RC mm, out.T (n x m,
        # column-major) = b.T @ a.T, on the aligned-N 128x112 pair (each CTA
        # stages its 64-row C tile in the drained A ring): its autotune-off
        # default over 1000x1024x2048 (72 pairs, one tile each) with one and
        # two A/B-load warps, and 2000x1024x2048 (144 tiles on 76 SM pairs:
        # the ring stores every tile but each CTA's last); and the 256x112
        # pair over 1000x2048x2304 (72 pairs, a 128-row C tile per CTA).
        pair = {
            **dense_aligned_n_defaults(),
            "tcgen05_tile_n": 112,
            "pid_type": "persistent_interleaved",
            "tcgen05_c_stages": 2,
        }
        pair128 = {**pair, "block_sizes": [128, 128, 64], "tcgen05_ab_stages": 14}
        pair256 = {**pair, "block_sizes": [256, 128, 64], "tcgen05_ab_stages": 9}
        for (m, n, k), warps, explicit in (
            ((1000, 1024, 2048), 1, None),
            ((1000, 1024, 2048), 2, None),
            ((2000, 1024, 2048), 2, pair128),
            ((1000, 2048, 2304), 1, pair256),
        ):
            a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16).T
            out = torch.zeros(m, n, device=DEVICE, dtype=torch.bfloat16)
            args = (b.T, a.T, out.T)
            bound = plain_mm_into.bind(args)
            if explicit is not None:
                values = dict(explicit)
            else:
                values = dict(bound.config_spec.default_config().config)
                self.assertEqual(values["tcgen05_tile_n"], 112)
                self.assertEqual(values["block_sizes"][0], 128)
            values["tcgen05_warp_spec_ab_load_warps"] = warps
            config = helion.Config(**values)
            self.assertIn(
                "if not tcgen05_epi_next_work.is_valid_tile:", bound.to_code(config)
            )
            bound.set_config(config)
            bound(*args)
            torch.testing.assert_close(
                out, (a.float() @ b.float()).to(out.dtype), rtol=1e-2, atol=1e-1
            )

    def test_a_single_n_edge_default_runs_the_aligned_128_row_pair(self) -> None:
        # A row-major product with one N edge over whole 256-row M tiles takes
        # the one-wave search and its aligned 128-row pair as the autotune-off
        # default (4608x224x1024: 72 pairs of 128x112, N 224 = 2 x 112, whose
        # 144 CTAs fit one wave on a B200's 148 SMs as on GB300's 152; the 152
        # CTAs of 4864 rows take the 224-wide pair on a B200).
        a = torch.randn(4608, 1024, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(224, 1024, device=DEVICE, dtype=torch.bfloat16).T
        out = torch.zeros(4608, 224, device=DEVICE, dtype=torch.bfloat16)
        bound = plain_mm_into.bind((a, b, out))
        config = bound.config_spec.default_config()
        self.assertEqual(config.config["tcgen05_tile_n"], 112)
        self.assertEqual(config.config["block_sizes"][0], 128)
        bound.set_config(config)
        bound(a, b, out)
        torch.testing.assert_close(
            out, (a.float() @ b.float()).to(out.dtype), rtol=1e-2, atol=1e-1
        )

    def test_the_wide_k_pair_seed_runs_a_k_tail(self) -> None:
        # The [128, 128, 128] ab6 twin of the plain edge seed on a shape whose
        # K (555) is not a multiple of the K tile, on 2x1 clusters and (eight
        # N tiles: they pair) on 2x2. (The device seeds the family where the
        # grid's sixteen 256-row pairs take fewer than half its SMs.)
        if not _has_sms_for_128_row_pairs(777, 999):
            self.skipTest("the device seeds no 128-row pair on this grid")
        a = torch.randn(777, 555, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(555, 999, device=DEVICE, dtype=torch.bfloat16)
        bound = _gemm.bind((a, b))
        seeds = [
            seed
            for seed in bound.config_spec.compiler_seed_configs
            if seed.get("tcgen05_cta_group") == "two"
            and seed.get("block_sizes") == [128, 128, 128]
        ]
        self.assertEqual([seed.get("tcgen05_cluster_n", 1) for seed in seeds], [1, 2])
        for seed in seeds:
            code = bound.to_code(seed)
            self.assertIn("CtaGroup.TWO", code)
            bound.set_config(seed)
            torch.testing.assert_close(
                bound(a, b),
                (a.float() @ b.float()).to(a.dtype),
                rtol=1e-2,
                atol=1e-1,
            )

    def test_bias_epilogue_runs_the_edge_familys_pairs(self) -> None:
        # Auxiliary epilogues are detected after planning, so a bf16 bias GEMM
        # at 1000^3 is admitted to the edge family on the 128x128 tile count.
        # A row-vector epilogue runs the family's 128-row pairs (2x1 and 2x2
        # clusters, the row loaded behind the accumulator wait: every tile on
        # the clipped TMA store) beside its 256x256 pairs: one seed of each
        # of the three compiles and matches torch, here and with b K-major on
        # a grid of several rounds (2000 x 2000: 256 pair tiles). The 256-row
        # seed runs on every device; the 128-row ones where the device seeds
        # that family on the grid.
        for m, n, k, b_k_major in ((1000, 1000, 1000, False), (2000, 2000, 1000, True)):
            pair128 = _has_sms_for_128_row_pairs(m, n)
            a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
            b = (
                torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16).T
                if b_k_major
                else torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16)
            )
            bias = torch.randn(n, device=DEVICE, dtype=torch.bfloat16)
            bound = _bias_gemm.bind((a, b, bias))
            spec = bound.config_spec
            self.assertTrue(spec.tcgen05.aux_kernel_detected)
            self.assertIn(2, spec._cute_tcgen05_config.cluster_m_search_choices)
            seeds = [
                seed
                for seed in spec.compiler_seed_configs
                if seed.get("tcgen05_cluster_m") == 2
            ]
            self.assertEqual(
                {
                    (*seed.config["block_sizes"][:2], seed.get("tcgen05_cluster_n", 1))
                    for seed in seeds
                    if seed.get("tcgen05_cta_group") == "two"
                },
                {(128, 128, 1), (128, 128, 2)} if pair128 else set(),
            )
            self.assertTrue(
                any(seed.config["block_sizes"][:2] == [256, 256] for seed in seeds)
            )
            expected = (a.float() @ b.float() + bias.float()).to(a.dtype)
            # the first seed of each family: its rows and its N clusters
            families: dict[tuple[int, int], helion.Config] = {}
            for seed in seeds:
                families.setdefault(
                    (seed.config["block_sizes"][0], seed.get("tcgen05_cluster_n", 1)),
                    seed,
                )
            self.assertEqual(
                set(families),
                {(256, 1), (128, 1), (128, 2)} if pair128 else {(256, 1)},
            )
            for seed in families.values():
                if seed.get("tcgen05_cta_group") == "two":
                    code = bound.to_code(seed)
                    self.assertIn("tcgen05_tma_store_atom", code)
                    self.assertNotIn("cute.nvgpu.CopyR2GOp()", code)
                bound.set_config(seed)
                torch.testing.assert_close(
                    bound(a, b, bias), expected, rtol=1e-2, atol=1e-1
                )

    def test_k_tail_defaults_above_the_sm_gate_match_torch(self) -> None:
        # The edge + K-tail default on grids that fill the machine: the 64-deep
        # deep-ring pair, with a tail in K (8008) and without (2880, 3008).
        @helion.kernel(static_shapes=True)
        def fp8_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            m, k = a.size()
            _, n = b.size()
            out = torch.empty([m, n], dtype=torch.bfloat16, device=a.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = hl.dot(a[tile_m, tile_k], b[tile_k, tile_n], acc=acc)
                out[tile_m, tile_n] = acc.to(torch.bfloat16)
            return out

        cases = (
            (_gemm, (3000, 3000, 2880), torch.bfloat16),
            (_gemm, (2048, 2560, 8008), torch.bfloat16),
            (fp8_gemm, (3000, 3000, 3008), torch.float8_e4m3fn),
        )
        for kernel, (m, n, k), dtype in cases:
            with self.subTest(shape=(m, n, k), dtype=dtype):
                a = (torch.randn(m, k, device=DEVICE) * 0.5).to(dtype)
                b = (torch.randn(n, k, device=DEVICE) * 0.5).to(dtype).T
                bound = kernel.bind((a, b))
                config = bound.config_spec.default_config()
                self.assertEqual(config.block_sizes, [256, 256, 64])
                self.assertEqual(config.config["tcgen05_cluster_m"], 2)
                bound.set_config(config)
                torch.testing.assert_close(
                    bound(a, b).float(), a.float() @ b.float(), rtol=3e-2, atol=1.0
                )

    def test_k_tail_on_whole_tiles_runs_the_edge_family(self) -> None:
        # A 16-bit K tail on whole M and N tiles runs the edge + K-tail
        # family's pairs (TMA zero-fills past K; nothing is clipped): its
        # plain 256x256x64 pair seed and its 128-row pair seed compile and
        # match torch.
        a = torch.randn(1024, 1000, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(1000, 1024, device=DEVICE, dtype=torch.bfloat16)
        bound = _gemm.bind((a, b))
        state = bound.config_spec._cute_tcgen05_config
        self.assertIn(2, state.cluster_m_search_choices)
        seeds = [
            seed
            for seed in bound.config_spec.compiler_seed_configs
            if seed.get("tcgen05_cluster_m") == 2
        ]
        chosen = [
            next(
                seed for seed in seeds if seed.get("block_sizes")[:3] == [256, 256, 64]
            ),
            next(seed for seed in seeds if seed.get("block_sizes")[0] == 128),
        ]
        expected = (a.float() @ b.float()).to(a.dtype)
        for seed in chosen:
            bound.set_config(seed)
            torch.testing.assert_close(bound(a, b), expected, rtol=1e-2, atol=1e-1)

    def test_output_edge_bias_stores_every_tile_through_tma(self) -> None:
        # Register auxiliary loads: the ragged N=3000 tiles take the TMA store
        # like the full tiles (the D descriptor drops the columns past N)
        # and the bias row stages through a predicated copy.
        a = torch.randn(2048, 768, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(768, 3000, device=DEVICE, dtype=torch.bfloat16)
        bias = torch.randn(3000, device=DEVICE, dtype=torch.bfloat16)
        out = torch.empty(2048, 3000, device=DEVICE, dtype=torch.bfloat16)
        expected = (a.float() @ b.float() + bias.float()).to(a.dtype)
        bound = bias_mm_into.bind((a, b, bias, out))
        config = bound.config_spec.default_config()
        config.config.update(
            tcgen05_aux_load_placement="post_acc_wait", tcgen05_ab_stages=5
        )
        code = bound.to_code(config)
        self.assertIn("tcgen05_tma_store_atom", code)
        self.assertNotIn("cute.nvgpu.CopyR2GOp()", code)
        bound.set_config(config)
        out.zero_()
        bound(a, b, bias, out)
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-1)

    def test_column_major_output_edge_bias_keeps_the_simt_edge_store(self) -> None:
        # A column-major output: the partial-output body's register auxiliary
        # reads do not match its accumulator layout there (CuTe: "profile of
        # input tuples doesn't match"), so the ragged N=3000 tiles keep the
        # SIMT edge store beside the full tiles' TMA store.
        a = torch.randn(2048, 768, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(768, 3000, device=DEVICE, dtype=torch.bfloat16)
        bias = torch.randn(3000, device=DEVICE, dtype=torch.bfloat16)
        out = torch.empty(3000, 2048, device=DEVICE, dtype=torch.bfloat16).T
        expected = (a.float() @ b.float() + bias.float()).to(a.dtype)
        bound = bias_mm_into.bind((a, b, bias, out))
        config = bound.config_spec.default_config()
        config.config.update(
            block_sizes=[256, 256, 64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            tcgen05_aux_load_placement="post_acc_wait",
            tcgen05_ab_stages=5,
        )
        code = bound.to_code(config)
        self.assertIn("cute.nvgpu.CopyR2GOp()", code)
        self.assertIn("tcgen05_tma_store_atom", code)
        bound.set_config(config)
        out.zero_()
        bound(a, b, bias, out)
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-1)

    def test_staged_row_on_the_hybrid_store_edge(self) -> None:
        # A ``pre_acc_wait`` row stage lives in the full-tile branch of the
        # hybrid TMA/SIMT store; the SIMT edge tiles (N=3000 is ragged) read
        # the row from global memory. Inductor's ``bias.to(float32) + acc``
        # stages promoted like the bare ``acc + bias``.
        a = torch.randn(2048, 128, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(128, 3000, device=DEVICE, dtype=torch.bfloat16)
        bias = torch.randn(3000, device=DEVICE, dtype=torch.bfloat16)
        out = torch.empty(2048, 3000, device=DEVICE, dtype=torch.bfloat16)
        expected = (a.float() @ b.float() + bias.float()).to(a.dtype)
        for kernel in (promoted_bias_mm_into, bias_mm_into):
            bound = kernel.bind((a, b, bias, out))
            config = bound.config_spec.default_config()
            # ab5 leaves SMEM for the C ring and the row stage: the hybrid store
            config.config.update(
                tcgen05_aux_load_placement="pre_acc_wait", tcgen05_ab_stages=5
            )
            code = bound.to_code(config)
            self.assertIn("tcgen05_tma_store_atom", code)
            self.assertIn("tcgen05_aux_rowvec_smem_0", code)
            bound.set_config(config)
            out.zero_()
            bound(a, b, bias, out)
            torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-1)

    def test_unbatched_pair128_m_edge_matches_torch(self) -> None:
        # Unbatched 128-row CTA pairs over a partial last M tile with N = 64:
        # row-major (4000x64x512, 4000 % 128 == 32) and column-major
        # (8200x64x512, 8200 % 128 == 8, 16-byte aligned). TMA clips the M
        # tail without writing past M.
        torch.manual_seed(0)
        for m, col_major in ((4000, False), (8200, True)):
            k, n = 512, 64
            a = torch.randn((m, k), device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn((n, k), device=DEVICE, dtype=torch.bfloat16).T
            if col_major:
                backing = torch.full(
                    (n, m), float("nan"), device=DEVICE, dtype=torch.bfloat16
                )
                out = backing.t()
            else:
                out = torch.full(
                    (m, n), float("nan"), device=DEVICE, dtype=torch.bfloat16
                )
            bound = plain_mm_into.bind((a, b, out))
            config = helion.Config(
                block_sizes=[128, 64, 64],
                pid_type="persistent_blocked",
                tcgen05_cta_group="two",
                tcgen05_cluster_m=2,
                tcgen05_cluster_n=1,
                tcgen05_ab_stages=17,
                tcgen05_c_stages=2,
                tcgen05_acc_stages=2,
                tcgen05_persistence_model="static_persistent",
                tcgen05_strategy="role_local_monolithic",
                tcgen05_layout_strategy="default",
            )
            code = bound.to_code(config)
            self.assertIn("CtaGroup.TWO, (128, 64)", code)
            self.assertIn("tcgen05_tma_store_atom", code)
            bound.set_config(config)
            bound(a, b, out)
            expected = (a.float() @ b.float()).to(out.dtype)
            torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-1)

    def test_odd16_single_tile_n_rounded_up_pair128_c4_matches_torch(self) -> None:
        # bf16 10000x176x192: rounding single-tile N = 176 up to width 192 on
        # the 128-row pair with four C stages widens the TMA subtiles from
        # eleven (64, 16) boxes to three (64, 64) ones; TMA clips both edges.
        torch.manual_seed(0)
        m, k, n = 10000, 192, 176
        a = torch.randn((m, k), device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn((n, k), device=DEVICE, dtype=torch.bfloat16).T
        out = torch.full((m, n), float("nan"), device=DEVICE, dtype=torch.bfloat16)
        bound = plain_mm_into.bind((a, b, out))
        config = helion.Config(
            **dense_aligned_n_defaults(),
            tcgen05_tile_n=192,
            block_sizes=[128, 256, 64],
            pid_type="persistent_interleaved",
            tcgen05_ab_stages=9,
            tcgen05_c_stages=4,
        )
        code = bound.to_code(config)
        self.assertIn("CtaGroup.TWO, (128, 192)", code)
        self.assertIn("tcgen05_tma_store_atom", code)
        self.assertNotIn("tcgen05_simt_atom", code)
        bound.set_config(config)
        bound(a, b, out)
        expected = (a.float() @ b.float()).to(out.dtype)
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fp8_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    batch, m, k = a.shape
    n = b.shape[2]
    out = torch.empty((batch, m, n), dtype=torch.bfloat16, device=a.device)
    for tile_b, tile_m, tile_n in hl.tile((batch, m, n)):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_b, tile_m, tile_k], b[tile_b, tile_k, tile_n]
            )
        out[tile_b, tile_m, tile_n] = acc.to(torch.bfloat16)
    return out


@onlyBackends(["cute"])
@skipIfNotCUDA()
class TestCuteTcgen05SkinnyTransposedGpu(RefEagerTestDisabled, TestCase):
    """helion.inductor's transposed skinny products: out.T = b.T @ a.T, an
    N-contiguous output, the operands as views of a and b."""

    @without_product_tile_default()
    def test_small_n_runs_one_zero_filled_tile(self) -> None:
        # A transposed GEMV (N = 4): the default's 8-column tcgen05 tile,
        # whose edge TMA zero-fills a.T's rows 4-7, over a flat and a
        # split-K grid.
        m, n, k = 4, 4096, 1024
        a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16).T
        # the result row-major, so that out.T is Inductor's (1, n) buffer
        out = torch.empty(m, n, device=DEVICE, dtype=torch.bfloat16)
        bound = plain_mm_into._bind_isolated((b.T, a.T, out.T))
        default = bound.config_spec.default_config()
        self.assertEqual(default.config["block_sizes"][1], 8)
        for split_k in (1, 4):
            config = helion.Config(**{**default.config, "tcgen05_split_k": split_k})
            bound.set_config(config)
            out.fill_(float("nan"))
            bound(b.T, a.T, out.T)
            torch.testing.assert_close(
                out, (a.float() @ b.float()).to(out.dtype), rtol=1e-2, atol=1e-1
            )

    def test_short_k_pads_a_narrow_tile(self) -> None:
        # An 8-column tile of a K-contiguous B holds one row of B per
        # column. TMA cannot load the 32-byte rows of a 16-deep bf16 tile,
        # so K=16 and K=24 run on a 32-deep tile.
        for n, k in ((8, 16), (13, 24)):
            a = torch.randn(128, k, device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16).T
            out = torch.full((128, n), float("nan"), device=DEVICE, dtype=a.dtype)
            bound = plain_mm_into.bind((a, b, out))
            config = bound.config_spec.default_config()
            self.assertEqual(config.config["block_sizes"], [64, 8, 32])
            bound.set_config(config)
            bound(a, b, out)
            torch.testing.assert_close(
                out, (a.float() @ b.float()).to(out.dtype), rtol=1e-2, atol=1e-1
            )

    def test_single_column_runs_one_zero_filled_tile(self) -> None:
        # A transposed decode GEMV (N = 1): the 8-column tcgen05 tile,
        # zero-filled past the single column, as written for N = 4 above.
        m, n, k = 1, 4096, 1024
        a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16).T
        out = torch.empty(m, n, device=DEVICE, dtype=torch.bfloat16)
        bound = plain_mm_into.bind((b.T, a.T, out.T))
        default = bound.config_spec.default_config()
        self.assertEqual(default.config["block_sizes"][1], 8)
        bound.set_config(default)
        out.fill_(float("nan"))
        bound(b.T, a.T, out.T)
        torch.testing.assert_close(
            out, (a.float() @ b.float()).to(out.dtype), rtol=1e-2, atol=1e-1
        )

    def test_batched_single_column_default_matches_torch(self) -> None:
        # A decode bmm computed transposed (out[i].T = b[i].T @ a[i].T, one row
        # a[i], the product's buffer N-contiguous): its single column is one
        # zero-filled 32-column tile, for a K-major and an N-major b.
        for b_k_major in (True, False):
            a = torch.randn(6, 1, 512, device=DEVICE, dtype=torch.bfloat16)
            if b_k_major:
                b = torch.randn(6, 384, 512, device=DEVICE, dtype=torch.bfloat16).mT
            else:
                b = torch.randn(6, 512, 384, device=DEVICE, dtype=torch.bfloat16)
            out = torch.empty(6, 1, 384, device=DEVICE, dtype=torch.bfloat16)
            args = (b.mT, a.mT, out.mT)
            bound = _bmm_into.bind(args)
            default = bound.config_spec.default_config()
            self.assertEqual(default.config["block_sizes"][2], 32)
            bound.set_config(default)
            out.fill_(float("nan"))
            bound(*args)
            torch.testing.assert_close(
                out,
                torch.bmm(a.float(), b.float()).to(out.dtype),
                rtol=1e-2,
                atol=1e-1,
            )

    def test_persistent_one_cta_k_tail(self) -> None:
        # A K tail over whole output tiles (K = 1000) on persistent one-CTA
        # tiles: the role-local producer issues the partial last K tile,
        # which TMA zero-fills past K; an N-major b (b.T MN-major) and a
        # K-major one, a 128- and a 256-deep K tile, SIMT and TMA stores, a
        # plain store and Inductor's addmm epilogue (a bias over the
        # kernel's N, the result's rows here).
        m, n, k = 128, 768, 1000
        a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
        bias = torch.randn(m, device=DEVICE, dtype=torch.bfloat16)
        for b in (
            torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16),
            torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16).T,
        ):
            # the result row-major, so that out.T is Inductor's (1, n) buffer
            out = torch.empty(m, n, device=DEVICE, dtype=torch.bfloat16)
            acc = a.float() @ b.float()
            for kernel, args, expected in (
                (plain_mm_into, (b.T, a.T), acc),
                (bias_mm_into, (b.T, a.T, bias), acc + bias.float()[:, None]),
            ):
                bound = kernel.bind((*args, out.T))
                for bk, stages, store in ((128, 8, "direct"), (256, 4, "normal")):
                    config = helion.Config(
                        **{
                            **bound.config_spec.default_config().config,
                            "block_sizes": [64, 16, bk],
                            "pid_type": "persistent_interleaved",
                            "tcgen05_persistence_model": "static_persistent",
                            "tcgen05_ab_stages": stages,
                            "tcgen05_c_store_mode": store,
                        }
                    )
                    code = bound.to_code(config)
                    self.assertNotIn("_helion_tcgen05_persistent_total_tiles", code)
                    bound.set_config(config)
                    out.fill_(float("nan"))
                    bound(*args, out.T)
                    torch.testing.assert_close(
                        out, expected.to(out.dtype), rtol=1e-2, atol=1e-1
                    )

    @without_product_tile_default()
    def test_flat_one_cta_tiles_prefetch_their_footprint(self) -> None:
        # bf16 128x192x1000 with b stored [K, N], transposed onto flat
        # [64, 8, 128] one-CTA tiles (48 CTAs): the epilogue warps prefetch
        # each CTA's b.T lines and its 8 rows of a (2000 bytes apart, so a
        # row starts 0, 80, 32, ... bytes into a line and may reach a 17th
        # line) into L2 ahead of the dependent-launch wait. With 132 rows of a, the last tile's rows
        # past them prefetch nothing.
        for m in (128, 132):
            n, k = 192, 1000
            a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16)
            out = torch.empty(m, n, device=DEVICE, dtype=torch.bfloat16)
            bound = plain_mm_into._bind_isolated((b.T, a.T, out.T))
            config = helion.Config(
                **{
                    **bound.config_spec.default_config().config,
                    "block_sizes": [64, 8, 128],
                    "pid_type": "flat",
                    "tcgen05_persistence_model": "non_persistent",
                    "tcgen05_ab_stages": 8,
                    "cute_pdl": True,
                }
            )
            code = bound.to_code(config)
            self.assertIn("cache_level='L2'", code)
            bound.set_config(config)
            out.fill_(float("nan"))
            bound(b.T, a.T, out.T)
            torch.testing.assert_close(
                out, (a.float() @ b.float()).to(out.dtype), rtol=1e-2, atol=1e-1
            )


@onlyBackends(["cute"])
@skipIfNotCUDA()
@unittest.skipUnless(_promotes_b200_defaults(), "pins B200 default tiles")
class TestCuteTcgen05DefaultTilesGpu(RefEagerTestDisabled, TestCase):
    def setUp(self) -> None:
        super().setUp()
        # the defaults' wave model counts B200's 148 SMs; a device with
        # more would pick other tiles
        patcher = patch(
            "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
            return_value=148,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_direct_entry_bias_default_stages_the_row_and_matches_torch(
        self,
    ) -> None:
        # Whole 256x256 tiles of a 16-bit bias GEMM: the direct-entry pair's
        # default stages the promoted bias row per tile (``pre_acc_wait``).
        m, n, k = 8192, 2304, 768
        a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16)
        bias = torch.randn(n, device=DEVICE, dtype=torch.bfloat16)
        expected = (a.float() @ b.float() + bias.float()).to(torch.bfloat16)
        for kernel in (bias_mm_into, promoted_bias_mm_into):
            with self.subTest(kernel=kernel.name):
                out = torch.empty(m, n, device=DEVICE, dtype=torch.bfloat16)
                bound = kernel.bind((a, b, bias, out))
                config = bound.config_spec.default_config()
                self.assertTrue(config.config["tcgen05_tvm_ffi_launch"])
                self.assertEqual(
                    config.config["tcgen05_aux_load_placement"], "pre_acc_wait"
                )
                bound.set_config(config)
                bound(a, b, bias, out)
                torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-1)

    def test_fp8_bmm_defaults_match_torch(self) -> None:
        # FP8 bmms with a K-major B take tcgen05 at their defaults, a K tail
        # (K = 48 on 32-deep k-blocks) included.
        for k in (48, 64):
            with self.subTest(k=k):
                a = torch.randn(64, 512, k, device=DEVICE).to(torch.float8_e4m3fn)
                b = (
                    torch.randn(64, 64, k, device=DEVICE)
                    .to(torch.float8_e4m3fn)
                    .transpose(1, 2)
                )
                bound = _fp8_bmm.bind((a, b))
                bound.set_config(bound.config_spec.default_config())
                torch.testing.assert_close(
                    bound(a, b),
                    torch.bmm(a.float(), b.float()).to(torch.bfloat16),
                    rtol=1e-2,
                    atol=1e-1,
                )

    def test_batched_m_major_a_defaults_match_torch(self) -> None:
        # A batched M-major A stages through TMA, so its defaults are the
        # pipeline's tiles, not the flat base tile.
        for batch, m, n, k in ((8, 512, 64, 512), (2, 1024, 1024, 512)):
            a = torch.randn(batch, k, m, device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn(batch, k, n, device=DEVICE, dtype=torch.bfloat16)
            a = a.transpose(1, 2)
            bound = _bmm.bind((a, b))
            config = bound.config_spec.default_config()
            self.assertNotEqual(config.config["pid_type"], "flat")
            bound.set_config(config)
            torch.testing.assert_close(
                bound(a, b),
                torch.bmm(a.float(), b.float()).to(torch.bfloat16),
                rtol=1e-2,
                atol=1e-1,
            )

    def test_small_grid_default_runs_the_128_row_pair(self) -> None:
        # 36 128x128 tiles: the default is the 128-row pair with the most
        # CTAs in one wave (on 148 SMs, 72 128x64 pairs: 144 CTAs).
        m, n, k = 128, 4608, 1024
        a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16)
        bias = torch.randn(n, device=DEVICE, dtype=torch.bfloat16)
        out = torch.empty(m, n, device=DEVICE, dtype=torch.bfloat16)
        bound = bias_mm_into.bind((a, b, bias, out))
        config = bound.config_spec.default_config()
        self.assertEqual(config.block_sizes[0], 128)
        self.assertEqual(config.config["tcgen05_cluster_m"], 2)
        sms = torch.cuda.get_device_properties(DEVICE).multi_processor_count
        self.assertLessEqual(2 * -(-n // config.block_sizes[1]), sms)
        bound.set_config(config)
        bound(a, b, bias, out)
        torch.testing.assert_close(
            out,
            (a.float() @ b.float() + bias.float()).to(out.dtype),
            rtol=1e-2,
            atol=1e-1,
        )

    def test_small_grid_column_major_output_loads_its_row_after_the_wait(
        self,
    ) -> None:
        # A column-major output reads its bias row per subtile: the small
        # grid's pair loads it after the accumulator wait (the whole-row load
        # before it did not compile beside the column-major store).
        for m, n, k in ((128, 128, 128), (256, 2048, 512), (128, 4096, 1024)):
            a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16)
            bias = torch.randn(n, device=DEVICE, dtype=torch.bfloat16)
            out = torch.empty(n, m, device=DEVICE, dtype=torch.bfloat16).T
            bound = bias_mm_into.bind((a, b, bias, out))
            config = bound.config_spec.default_config()
            self.assertEqual(config.config["tcgen05_cluster_m"], 2)
            self.assertEqual(
                config.config["tcgen05_aux_load_placement"], "post_acc_wait"
            )
            bound.set_config(config)
            bound(a, b, bias, out)
            torch.testing.assert_close(
                out,
                (a.float() @ b.float() + bias.float()).to(out.dtype),
                rtol=1e-2,
                atol=1e-1,
            )

    @without_product_tile_default()
    def test_small_grid_without_a_pair_splits_k(self) -> None:
        # A 32-row M and a K tail over long K loops: the flat 64x64x64 tile
        # (zero-filled past the 32 rows) splits K (four slices, eight) and
        # the last arriving CTA adds the bias once; a K-major B into
        # 65-column rows (no TensorMap) runs the tile unsplit over its eight
        # k-blocks. A 64-row M takes the persistent one-CTA tile instead
        # (``_small_grid_one_cta_default``): 128 [64, 32, 128] tiles, K
        # unsplit, the bias added by each tile's epilogue.
        for m, n, k, split in (
            (32, 4096, 4096, 4),
            (32, 1280, 4000, 8),
            (96, 65, 512, 1),
            (64, 4096, 4096, 1),
        ):
            a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
            b = (
                torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16).T
                if n % 8
                else torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16)
            )
            bias = torch.randn(n, device=DEVICE, dtype=torch.bfloat16)
            out = torch.empty(m, n, device=DEVICE, dtype=torch.bfloat16)
            bound = bias_mm_into.bind((a, b, bias, out))
            config = bound.config_spec.default_config()
            self.assertEqual(config.config["tcgen05_split_k"], split)
            bound.set_config(config)
            bound(a, b, bias, out)
            torch.testing.assert_close(
                out,
                (a.float() @ b.float() + bias.float()).to(out.dtype),
                rtol=1e-2,
                atol=1e-1,
            )

    def test_unaligned_rows_store_through_the_staged_tile(self) -> None:
        # Attention scores into 201-element rows: the staged SMEM tile stores
        # every tile, the 200-row / 200-column edges masked, over one k-block
        # (one AB stage) and two, matching torch.
        for k in (64, 128):
            (a, b, mask, out), padded = scaled_bmm_args(
                32, 200, 200, k, row=201, device=DEVICE
            )
            bound = scaled_bmm_into.bind((a, b, mask, out))
            config = bound.config_spec.default_config()
            self.assertIn("tcgen05_staged_tile", bound.to_code(config))
            padded.fill_(7.0)
            bound.set_config(config)
            bound(a, b, mask, out)
            expected = torch.bmm(a.float(), b.float()) * 0.125 + mask.float()
            torch.testing.assert_close(
                out, expected.to(out.dtype), rtol=1e-2, atol=1e-1
            )
            # the padding column past N stays untouched
            self.assertTrue(bool((padded[..., 200:] == 7.0).all()))

    def test_batched_defaults_walk_batches_slowest(self) -> None:
        # The batched pair defaults and the narrow persistent one-CTA tile
        # walk their batches slowest and match torch: the 256x256 direct
        # entry, a promoted 256x128 pair seed, and the narrow tile over eight
        # k-blocks, 64x256 (one M tile per batch) and 128x64 (four).
        for batch, m, n, k in (
            (64, 512, 1024, 64),
            (75, 256, 256, 64),
            (192, 64, 512, 512),
            (64, 512, 64, 512),
        ):
            a = torch.randn(batch, m, k, device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn(batch, k, n, device=DEVICE, dtype=torch.bfloat16)
            bound = _bmm.bind((a, b))
            config = bound.config_spec.default_config()
            self.assertEqual(config.config["tcgen05_batch_raster"], "batch_slowest")
            bound.set_config(config)
            torch.testing.assert_close(
                bound(a, b),
                torch.bmm(a.float(), b.float()).to(torch.bfloat16),
                rtol=1e-2,
                atol=1e-1,
            )

    def test_tall_ragged_batched_defaults_match_torch(self) -> None:
        # Small grids of matrices taller than one 128-row tile whose M no
        # one-CTA tile height divides (the planner's batched_pair128_matrix)
        # default to the persistent 128-row pairs: 128x64 over 1000 rows (104
        # in each matrix's last tile) and a K tail, 128x128 over 136 rows (8,
        # none on the last tile's second CTA), and 128x64 over 200 rows beside
        # an N edge (80 columns) and a K tail (136). Before, each took a flat
        # 64x16 tile of the scalar fallback (GB300, CUDA graphs over cold
        # inputs, of cuBLASLt: 0.006, 0.010 and 0.059; the pairs 0.98, 0.75
        # and 0.82). NaN-filled outputs show that every tile is written.
        for (batch, m, n, k), block_sizes in (
            ((8, 1000, 64, 1000), [1, 128, 64, 64]),
            ((40, 136, 128, 128), [1, 128, 128, 64]),
            ((6, 200, 80, 136), [1, 128, 64, 64]),
        ):
            a = torch.randn(batch, m, k, device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn(batch, k, n, device=DEVICE, dtype=torch.bfloat16)
            out = torch.full(
                (batch, m, n), float("nan"), device=DEVICE, dtype=torch.bfloat16
            )
            bound = _bmm_into.bind((a, b, out))
            config = bound.config_spec.default_config()
            self.assertEqual(config.config["block_sizes"], block_sizes)
            self.assertEqual(config.config["pid_type"], "persistent_blocked")
            self.assertEqual(config.config["tcgen05_cluster_m"], 2)
            self.assertEqual(config.config["tcgen05_cta_group"], "two")
            bound.set_config(config)
            bound(a, b, out)
            torch.testing.assert_close(
                out, torch.bmm(a.float(), b.float()).to(out.dtype), rtol=1e-2, atol=1e-1
            )

    def test_many_small_batched_matrices_match_torch(self) -> None:
        # Window attention's batches of matrices inside one tile: one
        # zero-filled one-CTA tile each, whatever TMA can address (98-byte
        # rows of 49 columns, a K-major B, an M-major A, a K tail). Of 200
        # rows, a pair of CTAs computes 256 of them at once.
        for batch, m, n, k, a_m_major, b_k_major, ctas in (
            (256, 56, 56, 32, False, False, 1),
            (256, 49, 49, 32, False, True, 1),
            (256, 32, 49, 49, True, False, 1),
            (256, 200, 64, 200, False, False, 2),
        ):
            a = (
                torch.randn(batch, k, m, device=DEVICE, dtype=torch.bfloat16).transpose(
                    1, 2
                )
                if a_m_major
                else torch.randn(batch, m, k, device=DEVICE, dtype=torch.bfloat16)
            )
            b = (
                torch.randn(batch, n, k, device=DEVICE, dtype=torch.bfloat16).transpose(
                    1, 2
                )
                if b_k_major
                else torch.randn(batch, k, n, device=DEVICE, dtype=torch.bfloat16)
            )
            bound = _bmm.bind((a, b))
            config = bound.config_spec.default_config()
            self.assertEqual(config.config["tcgen05_cluster_m"], ctas)
            bound.set_config(config)
            torch.testing.assert_close(
                bound(a, b),
                torch.bmm(a.float(), b.float()).to(torch.bfloat16),
                rtol=1e-2,
                atol=1e-1,
            )

    def test_unaligned_batched_output_matches_torch(self) -> None:
        # Scores stored into 1001-element rows: the one-CTA 64x128 tile's
        # SIMT stores clip each matrix's last row and column tiles.
        a = torch.randn(8, 1000, 64, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(8, 64, 1000, device=DEVICE, dtype=torch.bfloat16)
        out = torch.zeros(8, 1000, 1001, device=DEVICE, dtype=torch.bfloat16)
        view = out[:, :, :1000]
        bound = _bmm_into.bind((a, b, view))
        config = bound.config_spec.default_config()
        self.assertEqual(config.block_sizes, [1, 64, 128, 64])
        bound.set_config(config)
        bound(a, b, view)
        torch.testing.assert_close(
            view,
            torch.bmm(a.float(), b.float()).to(torch.bfloat16),
            rtol=1e-2,
            atol=1e-1,
        )
        self.assertEqual(out[:, :, 1000].abs().max().item(), 0)

    def test_residual_pair_defaults_stage_the_residual(self) -> None:
        # Whole tiles: the epilogue-issued TMA ring, four stages deep where
        # the AB ring holds the tile's four k-blocks beside it. An M edge
        # one-CTA 128-row tiles do not cover (1000 rows): the residual's TMA
        # producer warp on the persistent 256x256 pair.
        for m, n, k, mode, aux_stages in (
            (4096, 1024, 1024, "epi_tma", None),
            (4096, 1024, 256, "epi_tma", 4),
            (1000, 4096, 1024, "tma", None),
        ):
            a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16)
            residual = torch.randn(m, n, device=DEVICE, dtype=torch.bfloat16)
            bound = rank_two_aux.bind((a, b, residual))
            config = bound.config_spec.default_config()
            self.assertEqual(config.config["tcgen05_cluster_m"], 2)
            self.assertEqual(config.config["tcgen05_aux_load_mode"], mode)
            self.assertEqual(config.config.get("tcgen05_aux_stages"), aux_stages)
            bound.set_config(config)
            torch.testing.assert_close(
                bound(a, b, residual),
                (a.float() @ b.float() + residual.float()).to(residual.dtype),
                rtol=1e-2,
                atol=1e-1,
            )

    def test_m_edge_default_fits_two_residual_rings(self) -> None:
        # Over an M edge the producer pair's default prices both residuals'
        # rings: eight 32-deep AB stages beside them and two C stages compile
        # (with four C stages eight overflowed: 262 KB of 232) and match torch.
        m, n, k = 1000, 4096, 1088
        a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16)
        r0 = torch.randn(m, n, device=DEVICE, dtype=torch.bfloat16)
        r1 = torch.randn(m, n, device=DEVICE, dtype=torch.bfloat16)
        bound = two_residual_aux.bind((a, b, r0, r1))
        config = bound.config_spec.default_config()
        self.assertEqual(config.config["tcgen05_aux_load_mode"], "tma")
        self.assertEqual(config.config["tcgen05_ab_stages"], 8)
        self.assertEqual(config.config["tcgen05_c_stages"], 2)
        bound.set_config(config)
        torch.testing.assert_close(
            bound(a, b, r0, r1),
            (a.float() @ b.float() + r0.float() + r1.float()).to(r0.dtype),
            rtol=1e-2,
            atol=1e-1,
        )

    def test_aux_producer_shallow_rings_match_torch(self) -> None:
        # The residual's TMA producer warp beside five 64-deep AB stages and
        # two C stages over an M edge (the 32-deep default's ten stages run
        # in ``test_residual_pair_defaults_stage_the_residual``).
        m, n, k = 1000, 4096, 1024
        a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16)
        residual = torch.randn(m, n, device=DEVICE, dtype=torch.bfloat16)
        bound = rank_two_aux.bind((a, b, residual))
        config = bound.config_spec.default_config()
        config.config.update(block_sizes=[256, 256, 64], tcgen05_ab_stages=4)
        bound.config_spec.normalize(config, _fix_invalid=True)
        self.assertEqual(config.config["tcgen05_ab_stages"], 5)
        self.assertEqual(config.config["tcgen05_aux_load_mode"], "tma")
        bound.set_config(config)
        torch.testing.assert_close(
            bound(a, b, residual),
            (a.float() @ b.float() + residual.float()).to(residual.dtype),
            rtol=1e-2,
            atol=1e-1,
        )


@skipIfNotCUDA()
class TestCuteTcgen05AlignedExtendedEpilogue(RefEagerTestDisabled, TestCase):
    def test_paired_m_hybrid_store_preserves_both_rows_of_tiles(self) -> None:
        # Four stages and an odd number of epilogue subtiles expose premature
        # reuse of the first half's SMEM while its TMA stores are in flight.
        _check_bias_mm(3072, 3328, 968, paired_m_hybrid_store_config())

    def test_elementwise_epilogues_run_aligned_width_pairs(self) -> None:
        # A ReLU of the accumulator on the 256x224 pair, over N = 4096: 18
        # whole tiles and a clipped one (64 wide).
        torch.manual_seed(0)
        m, k, n = 1024, 512, 4096
        a = torch.randn((m, k), device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn((n, k), device=DEVICE, dtype=torch.bfloat16).T
        bound = relu_mm.bind((a, b))
        config = helion.Config(
            **dense_aligned_n_defaults(),
            tcgen05_tile_n=224,
            block_sizes=[256, 256, 64],
            pid_type="persistent_interleaved",
            tcgen05_ab_stages=6,
            tcgen05_c_stages=2,
        )
        self.assertIn("CtaGroup.TWO, (256, 224)", bound.to_code(config))
        bound.set_config(config)
        out = bound(a, b)
        expected = torch.relu(a.float() @ b.float()).to(out.dtype)
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-1)

    def test_additive_epilogues_run_aligned_width_pairs(self) -> None:
        # A residual and (Inductor's addmm order) a bias row on the
        # 256x224 pair. N = 4096 ends in a clipped tile (18 x 224 + 64),
        # which the register reads and the epilogue-issued ring both run
        # (the ring's loads zero-fill past N, the TMA store clips; at
        # M = 2048 a pair runs two tiles, and on the pairs whose second
        # tile is a clipped one the ring's state carries over from a whole
        # tile into it); N = 4032 is 18 whole tiles, where the ring runs
        # beside six AB stages.
        torch.manual_seed(0)
        base = {
            **dense_aligned_n_defaults(),
            "tcgen05_tile_n": 224,
            "block_sizes": [256, 256, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_ab_stages": 6,
            "tcgen05_c_stages": 2,
        }
        m, k = 1024, 512
        # (the ring's deepest: four aux stages beside five AB stages)
        cases = (
            (4096, {"tcgen05_aux_load_mode": "simt"}),
            (4096, {"tcgen05_aux_load_mode": "epi_tma", "m": 2048}),
            (4032, {"tcgen05_aux_load_mode": "simt"}),
            (4032, {"tcgen05_aux_load_mode": "epi_tma"}),
            (
                4032,
                {
                    "tcgen05_aux_load_mode": "epi_tma",
                    "tcgen05_aux_stages": 4,
                    "tcgen05_ab_stages": 5,
                },
            ),
        )
        for n, changes in cases:
            changes = dict(changes)
            rows = changes.pop("m", m)
            aux_mode = changes["tcgen05_aux_load_mode"]
            a = torch.randn((rows, k), device=DEVICE, dtype=torch.bfloat16)
            b = torch.randn((n, k), device=DEVICE, dtype=torch.bfloat16).T
            residual = torch.randn((rows, n), device=DEVICE, dtype=torch.bfloat16)
            bound = rank_two_aux.bind((a, b, residual))
            config = helion.Config(**{**base, **changes})
            code = bound.to_code(config)
            self.assertIn("CtaGroup.TWO, (256, 224)", code)
            self.assertEqual(
                "tcgen05_aux_smem_layout_0 = " in code, aux_mode == "epi_tma"
            )
            bound.set_config(config)
            out = bound(a, b, residual)
            expected = (a.float() @ b.float() + residual.float()).to(out.dtype)
            torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-1)
        n = 4096
        a = torch.randn((m, k), device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn((n, k), device=DEVICE, dtype=torch.bfloat16).T
        bias = torch.randn((n,), device=DEVICE, dtype=torch.bfloat16)
        out = torch.empty((m, n), device=DEVICE, dtype=torch.bfloat16)
        bound = bias_mm_into.bind((a, b, bias, out))
        config = helion.Config(**base)
        self.assertIn("CtaGroup.TWO, (256, 224)", bound.to_code(config))
        bound.set_config(config)
        bound(a, b, bias, out)
        expected = (a.float() @ b.float() + bias.float()).to(out.dtype)
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-1)
        # The residual on the ring beside the bias row: every tile, clipped
        # ones included, runs the ring's body and stages its bias row
        # through the partial-output row copy (priced by the aligned plan).
        residual = torch.randn((m, n), device=DEVICE, dtype=torch.bfloat16)
        bound = bias_residual_mm_into.bind((a, b, bias, residual, out))
        config = helion.Config(**{**base, "tcgen05_aux_load_mode": "epi_tma"})
        code = bound.to_code(config)
        self.assertIn("tcgen05_aux_smem_layout_0 = ", code)
        self.assertIn("tcgen05_aux_rowvec_smem_0 = ", code)
        self.assertNotIn("tcgen05_full_tile = ", code)
        bound.set_config(config)
        bound(a, b, bias, residual, out)
        expected = (a.float() @ b.float() + bias.float() + residual.float()).to(
            out.dtype
        )
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-1)

    def test_a_bias_row_on_an_aligned_pair_over_an_m_edge(self) -> None:
        # A bias row on the 256x160 pair over an M edge (1000 rows) stores
        # every tile through TMA, which clips at M, with the row staged one
        # tile ahead; the edge tiles used to store through predicated SIMT
        # copies.
        torch.manual_seed(0)
        m, k, n = 1000, 512, 5120
        a = torch.randn((m, k), device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn((n, k), device=DEVICE, dtype=torch.bfloat16).T
        bias = torch.randn((n,), device=DEVICE, dtype=torch.bfloat16)
        out = torch.empty((m, n), device=DEVICE, dtype=torch.bfloat16)
        bound = bias_mm_into.bind((a, b, bias, out))
        config = helion.Config(
            **dense_aligned_n_defaults(),
            tcgen05_tile_n=160,
            block_sizes=[256, 256, 64],
            pid_type="persistent_blocked",
            tcgen05_ab_stages=5,
            tcgen05_c_stages=2,
        )
        code = bound.to_code(config)
        self.assertIn("CtaGroup.TWO, (256, 160)", code)
        self.assertIn("row_lookahead", code)
        self.assertNotIn("cute.nvgpu.CopyR2GOp()", code)
        bound.set_config(config)
        bound(a, b, bias, out)
        expected = (a.float() @ b.float() + bias.float()).to(out.dtype)
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-1)


@helion.kernel(static_shapes=True, autotune_effort="none")
def _rank3_scores_mask_gpu(
    q: torch.Tensor, kt: torch.Tensor, mask: torch.Tensor, scale: float
) -> torch.Tensor:
    batch, m, k = q.size()
    n = kt.size(2)
    out = torch.empty([batch, m, n], dtype=q.dtype, device=q.device)
    for tile_l, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_l, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, q[tile_l, tile_m, tile_k], kt[tile_l, tile_k, tile_n]
            )
        s = acc.to(q.dtype).to(torch.float32) * scale
        s = (
            s.to(q.dtype).to(torch.float32)
            + mask[tile_m, tile_n].to(torch.float32)[None, :, :]
        )
        out[tile_l, tile_m, tile_n] = s.to(q.dtype)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _rank3_baddbmm_alibi_gpu(
    q: torch.Tensor, kt: torch.Tensor, alibi: torch.Tensor, scale: float
) -> torch.Tensor:
    batch, m, k = q.size()
    n = kt.size(2)
    out = torch.empty([batch, m, n], dtype=q.dtype, device=q.device)
    for tile_l, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_l, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, q[tile_l, tile_m, tile_k], kt[tile_l, tile_k, tile_n]
            )
        bias = alibi[tile_l, 0, tile_n].to(torch.float32)[:, None, :]
        out[tile_l, tile_m, tile_n] = (acc * scale + bias).to(q.dtype)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _rank3_nchw_gpu(
    xi: torch.Tensor, w: torch.Tensor, b: torch.Tensor, out_t: torch.Tensor
) -> torch.Tensor:
    batch, hw, k = xi.size()
    n = w.size(0)
    for tile_l, tile_m, tile_n in hl.tile([batch, hw, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, xi[tile_l.begin, tile_m, tile_k], w[tile_n, tile_k].T
            )
        y = torch.relu(
            (acc.to(xi.dtype).to(torch.float32) + b[tile_n].to(torch.float32)).to(
                xi.dtype
            )
        )
        out_t[tile_l.begin, tile_m, tile_n] = y
    return out_t


@helion.kernel(static_shapes=True, autotune_effort="none")
def _rank3_head_split_gpu(
    x: torch.Tensor,
    w3: torch.Tensor,
    b3: torch.Tensor,
    out3: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    m, k = x.size()
    h, d, _ = w3.size()
    for tile_h, tile_m, tile_d in hl.tile([h, m, d], block_size=[1, None, None]):
        acc = hl.zeros([tile_m, tile_d], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, x[tile_m, tile_k], w3[tile_h.begin, tile_d, tile_k].T
            )
        y = (
            acc.to(x.dtype).to(torch.float32)
            + b3[tile_h.begin, tile_d].to(torch.float32)
        ).to(x.dtype)
        out3[tile_h.begin, tile_m, tile_d] = (y.to(torch.float32) * scale).to(x.dtype)
    return out3


@helion.kernel(static_shapes=True, autotune_effort="none")
def _rank3_head_merge_gpu(
    p: torch.Tensor, v: torch.Tensor, out3: torch.Tensor
) -> torch.Tensor:
    h, m, k = p.size()
    d = v.size(2)
    for tile_h, tile_m, tile_d in hl.tile([h, m, d], block_size=[1, 128, None]):
        acc = hl.zeros([tile_m, tile_d], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, p[tile_h.begin, tile_m, tile_k], v[tile_h.begin, tile_k, tile_d]
            )
        out3[tile_h.begin, tile_m, tile_d] = acc.to(p.dtype)
    return out3


@onlyBackends(["cute"])
@skipIfNotCUDA()
class TestCuteTcgen05Rank3EpilogueAdmission(RefEagerTestDisabled, TestCase):
    def test_rank3_broadcast_aux_subscripts_match_torch(self) -> None:
        if torch.cuda.get_device_capability()[0] < 10:
            self.skipTest("tcgen05 requires SM100+")
        torch.manual_seed(0)
        q = torch.randn((4, 256, 64), device=DEVICE, dtype=torch.bfloat16) * 0.25
        kt = (
            torch.randn((4, 256, 64), device=DEVICE, dtype=torch.bfloat16).transpose(
                1, 2
            )
            * 0.25
        )
        mask = torch.randn((256, 256), device=DEVICE, dtype=torch.bfloat16)
        bk_s = _rank3_scores_mask_gpu._bind_isolated((q, kt, mask, 0.125))
        c_s = bk_s.config_spec.compiler_seed_configs[0]
        got_s = bk_s.compile_config(c_s, allow_print=False)(q, kt, mask, 0.125)
        ref_s = (
            (torch.bmm(q, kt).float() * 0.125).to(torch.bfloat16).float()
            + mask.float()[None, :, :]
        ).to(torch.bfloat16)
        torch.testing.assert_close(got_s, ref_s, rtol=1e-2, atol=2e-2)

        alibi = torch.randn((4, 1, 256), device=DEVICE, dtype=torch.bfloat16)
        bk_a = _rank3_baddbmm_alibi_gpu._bind_isolated((q, kt, alibi, 0.125))
        c_a = bk_a.config_spec.compiler_seed_configs[0]
        got_a = bk_a.compile_config(c_a, allow_print=False)(q, kt, alibi, 0.125)
        ref_a = torch.baddbmm(alibi, q, kt, beta=1.0, alpha=0.125)
        torch.testing.assert_close(got_a, ref_a, rtol=1e-2, atol=2e-2)

    def test_slice_tiled_nchw_and_head_split_match_torch(self) -> None:
        if torch.cuda.get_device_capability()[0] < 10:
            self.skipTest("tcgen05 requires SM100+")
        torch.manual_seed(0)
        xi = torch.randn((4, 320, 64), device=DEVICE, dtype=torch.bfloat16) * 0.25
        w = torch.randn((256, 64), device=DEVICE, dtype=torch.bfloat16) * 0.25
        b = torch.randn((256,), device=DEVICE, dtype=torch.bfloat16)
        out_nchw = torch.empty((4, 256, 320), device=DEVICE, dtype=torch.bfloat16)
        bk_n = _rank3_nchw_gpu._bind_isolated((xi, w, b, out_nchw.transpose(1, 2)))
        c_n = bk_n.config_spec.compiler_seed_configs[0]
        bk_n.compile_config(c_n, allow_print=False)(xi, w, b, out_nchw.transpose(1, 2))
        ref_n = torch.relu(
            ((xi @ w.t()).float() + b.float()).to(torch.bfloat16)
        ).transpose(1, 2)
        torch.testing.assert_close(out_nchw, ref_n, rtol=1e-2, atol=2e-2)

        x = torch.randn((512, 128), device=DEVICE, dtype=torch.bfloat16) * 0.25
        w3 = torch.randn((8, 128, 128), device=DEVICE, dtype=torch.bfloat16) * 0.25
        b3 = torch.randn((8, 128), device=DEVICE, dtype=torch.bfloat16)
        ref_h = (
            (
                torch.einsum("mk,hdk->hmd", x.float(), w3.float())
                .to(torch.bfloat16)
                .float()
                + b3.float()[:, None, :]
            )
            .to(torch.bfloat16)
            .float()
            * 0.125
        ).to(torch.bfloat16)
        for col_major in (False, True):
            out = (
                torch.empty((8, 128, 512), device=DEVICE, dtype=torch.bfloat16)
                if col_major
                else torch.empty((8, 512, 128), device=DEVICE, dtype=torch.bfloat16)
            )
            view = out.transpose(1, 2) if col_major else out
            bk_h = _rank3_head_split_gpu._bind_isolated((x, w3, b3, view, 0.125))
            c_h = bk_h.config_spec.compiler_seed_configs[0]
            bk_h.compile_config(c_h, allow_print=False)(x, w3, b3, view, 0.125)
            torch.testing.assert_close(
                out.transpose(1, 2) if col_major else out, ref_h, rtol=1e-2, atol=2e-2
            )

    def test_fixed_block_size_head_merge_matches_torch(self) -> None:
        if torch.cuda.get_device_capability()[0] < 10:
            self.skipTest("tcgen05 requires SM100+")
        torch.manual_seed(0)
        p = torch.randn((8, 256, 128), device=DEVICE, dtype=torch.bfloat16) * 0.25
        v = torch.randn((8, 128, 128), device=DEVICE, dtype=torch.bfloat16) * 0.25
        o = torch.empty((256, 8 * 128), device=DEVICE, dtype=torch.bfloat16)
        view_o = o.view(256, 8, 128).permute(1, 0, 2)
        bk_m = _rank3_head_merge_gpu._bind_isolated((p, v, view_o))
        ref_m = torch.bmm(p, v).permute(1, 0, 2).reshape(256, 8 * 128)
        cm1_cfg = dict(bk_m.config_spec.default_config().config) | {
            "block_sizes": [128, 64],
            "tcgen05_cluster_m": 1,
            "tcgen05_ab_stages": 6,
            "pid_type": "persistent_blocked",
            "tcgen05_persistence_model": "static_persistent",
        }
        bk_m.config_spec.normalize(cm1_cfg, _fix_invalid=False)
        for cfg in (
            bk_m.config_spec.compiler_seed_configs[0],
            helion.Config(**cm1_cfg),
        ):
            o.zero_()
            bk_m.compile_config(cfg, allow_print=False)(p, v, view_o)
            torch.testing.assert_close(o, ref_m, rtol=1e-2, atol=2e-2)
        torch.cuda.synchronize()


if __name__ == "__main__":
    unittest.main()
