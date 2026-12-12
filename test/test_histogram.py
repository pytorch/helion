from __future__ import annotations

import unittest

import torch

import helion
from helion import exc
from helion._testing import DEVICE
from helion._testing import RefEagerTestBase
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import skipIfRefEager
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing import skipUnlessGluon
import helion.language as hl


def _row_histograms(x: torch.Tensor, num_bins: hl.constexpr) -> torch.Tensor:
    """Each row's counts of its values in [0, num_bins); the others are masked off."""
    rows, cols = x.size()
    out = torch.empty([rows, num_bins], dtype=torch.int32, device=x.device)
    for r in hl.grid(rows):
        counts = hl.zeros([num_bins], dtype=torch.int32)
        for c in hl.tile(cols):
            v = x[r, c]
            counts = counts + hl.histogram(v, num_bins, mask=(v >= 0) & (v < num_bins))
        out[r, :] = counts
    return out


def _unmasked_histograms(x: torch.Tensor, num_bins: hl.constexpr) -> torch.Tensor:
    """``_row_histograms`` of values all in range, without a mask: only the
    lanes past the end of the last tile are left out."""
    rows, cols = x.size()
    out = torch.empty([rows, num_bins], dtype=torch.int32, device=x.device)
    for r in hl.grid(rows):
        counts = hl.zeros([num_bins], dtype=torch.int32)
        for c in hl.tile(cols):
            counts = counts + hl.histogram(x[r, c], num_bins)
        out[r, :] = counts
    return out


def _histogram_and_sum(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's counts in 64 bins beside its sum: both reduce the row's dim."""
    rows, _ = x.size()
    out = torch.empty([rows, 64], dtype=torch.int32, device=x.device)
    sums = torch.empty([rows], dtype=torch.int32, device=x.device)
    for r in hl.grid(rows):
        v = x[r, :]
        out[r, :] = hl.histogram(v, 64)
        sums[r] = v.sum()
    return out, sums


row_histograms = helion.kernel(static_shapes=True)(_row_histograms)
histogram_and_sum = helion.kernel(static_shapes=True)(_histogram_and_sum)
unmasked_histograms = helion.kernel(static_shapes=True)(_unmasked_histograms)
gluon_row_histograms = helion.kernel(static_shapes=True, backend="gluon")(
    _row_histograms
)
gluon_unmasked_histograms = helion.kernel(static_shapes=True, backend="gluon")(
    _unmasked_histograms
)

# (num_bins, columns, the column tile): a ragged last tile, keys outside
# [0, num_bins) (negative and past the end), hot bins, and 16 to 2048 bins.
_CASES = ((16, 1000, 128), (256, 3000, 1024), (2048, 5000, 2048), (2048, 300, 512))


def _values(rows: int, cols: int, num_bins: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    x = torch.randint(
        -num_bins // 4,
        num_bins + num_bins // 4,
        (rows, cols),
        generator=g,
        device=DEVICE,
    )
    # A hot bin: a quarter of every row in bin 3.
    x[:, ::4] = 3
    return x.to(torch.int32)


def _expected(x: torch.Tensor, num_bins: int) -> torch.Tensor:
    return torch.stack(
        [
            torch.bincount(
                row[(row >= 0) & (row < num_bins)].long(), minlength=num_bins
            )
            for row in x
        ]
    ).to(torch.int32)


class TestHistogram(RefEagerTestBase, TestCase):
    def _check(self, masked: helion.Kernel, unmasked: helion.Kernel) -> None:
        for num_bins, cols, block in _CASES:
            with self.subTest(num_bins=num_bins, cols=cols):
                x = _values(3, cols, num_bins, num_bins + cols)
                _, out = code_and_output(masked, (x, num_bins), block_sizes=[block])
                torch.testing.assert_close(out, _expected(x, num_bins))
                inside = x.remainder(num_bins)
                _, out = code_and_output(
                    unmasked, (inside, num_bins), block_sizes=[block]
                )
                torch.testing.assert_close(out, _expected(inside, num_bins))

    @skipUnlessBackends(["triton"])
    @skipIfTileIR("hl.histogram does not lower on TileIR")
    def test_counts_match_bincount(self) -> None:
        self._check(row_histograms, unmasked_histograms)

    @skipUnlessBackends(["triton"])
    @skipIfTileIR("hl.histogram does not lower on TileIR")
    @skipUnlessGluon()
    def test_gluon_counts_match_bincount(self) -> None:
        self._check(gluon_row_histograms, gluon_unmasked_histograms)

    @skipUnlessBackends(["triton"])
    @skipIfTileIR("hl.histogram does not lower on TileIR")
    @skipIfRefEager("reads the generated code")
    def test_lanes_past_the_tile_are_not_counted(self) -> None:
        x = _values(2, 1000, 64, 0).remainder(64)
        code, _ = code_and_output(unmasked_histograms, (x, 64), block_sizes=[256])
        # The ragged last tile's mask is the histogram's.
        self.assertRegex(code, r"tl\.histogram\(\w+, 64, mask=mask_\d+\)")

    @skipUnlessBackends(["triton"])
    @skipIfTileIR("hl.histogram does not lower on TileIR")
    @skipIfRefEager("reads the config spec")
    def test_a_histogram_keeps_its_dim_persistent(self) -> None:
        # Rolled, the row's dim would count each chunk alone: the sum beside
        # it gets no reduction loop either.
        x = _values(3, 1024, 64, 1).remainder(64)
        self.assertEqual(
            list(histogram_and_sum.bind((x,)).config_spec.reduction_loops), []
        )
        _, (out, sums) = code_and_output(histogram_and_sum, (x,))
        torch.testing.assert_close(out, _expected(x, 64))
        torch.testing.assert_close(sums, x.sum(-1).to(torch.int32))

    @skipUnlessBackends(["triton"])
    @skipIfTileIR("hl.histogram does not lower on TileIR")
    @skipIfRefEager("ref mode checks no arguments")
    def test_num_bins_must_be_a_power_of_two(self) -> None:
        x = _values(1, 100, 16, 0)
        with self.assertRaisesRegex(exc.InvalidAPIUsage, "power of two"):
            row_histograms.bind((x, 12))

    @skipUnlessBackends(["tileir"])
    def test_tileir_refuses(self) -> None:
        x = _values(1, 100, 16, 0)
        with self.assertRaisesRegex(exc.BackendUnsupported, "hl.histogram"):
            row_histograms.bind((x, 16))


if __name__ == "__main__":
    unittest.main()
