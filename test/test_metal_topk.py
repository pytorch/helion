"""``torch.topk`` on an Apple GPU against torch (``metal/topk.py``): rows
rolled over a reduction loop and kept persistent over threads and lanes,
both directions, the dtypes it keys, and rows whose order stresses the keys
(NaN, signed zeros, ties)."""

from __future__ import annotations

import sys
import unittest

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.metal import run_with_msl
from helion._testing.metal_topk import biased_topk
from helion._testing.metal_topk import check_topk
from helion._testing.metal_topk import flagged_topk
from helion._testing.metal_topk import gated_topk
from helion._testing.metal_topk import positive_topk
from helion._testing.metal_topk import row_topk
from helion._testing.metal_topk import softcapped_top
from helion._testing.metal_topk import special_rows
from helion._testing.metal_topk import tile_topk

pytestmark = [
    pytest.mark.skipif(sys.platform != "darwin", reason="Metal tests require macOS"),
    skipUnlessBackends(["metal"]),
]


def _rows(rows: int, n: int, dtype: torch.dtype) -> torch.Tensor:
    gen = torch.Generator().manual_seed(0)
    if dtype.is_floating_point:
        x = torch.randn(rows, n, generator=gen) * 3
    else:
        low = 0 if dtype == torch.uint8 else -100
        x = torch.randint(low, 100, (rows, n), generator=gen)
    return x.to(dtype).to("mps")


def _config(**kwargs: object) -> helion.Config:
    return helion.Config.from_dict(kwargs)


@unittest.skipUnless(
    sys.platform == "darwin" and torch.backends.mps.is_available(),
    "requires a Metal GPU",
)
class TestMetalTopk(unittest.TestCase):
    def _run(
        self,
        x: torch.Tensor,
        k: int,
        largest: bool,
        config: helion.Config | None,
        key: str,
    ) -> str:
        args = (x, k, largest)
        if config is None:
            config = row_topk.bind(args).config_spec.default_config()
        (values, indices), _, msl = run_with_msl(row_topk, args, config, key)
        check_topk(x, k, largest, values, indices)
        return msl

    def test_rolled_rows(self) -> None:
        """A row longer than a threadgroup rolls: each chunk's elements enter
        the selections of 4 and of 32 SIMD groups, which merge after the
        loop in one round and, 100 results to a list, in two."""
        x = _rows(3, 20011, torch.float16)
        for k, config in (
            (16, _config(block_sizes=[1], num_warps=4, reduction_loops=[128])),
            (16, _config(block_sizes=[1], num_warps=32, reduction_loops=[1024])),
            (16, _config(block_sizes=[2], num_warps=8, reduction_loops=[128])),
            (100, _config(block_sizes=[1], num_warps=32, reduction_loops=[1024])),
        ):
            with self.subTest(k=k, config=config):
                msl = self._run(x, k, True, config, f"rolled{k}{config}")
                self.assertIn("for (int roffset_1", msl)

    def test_persistent_rows(self) -> None:
        """A row a threadgroup covers: one element per thread, lanes per
        thread, several rows per SIMD group (segments of 8 and 4 lanes) and
        a row on strided threads."""
        for n, config in (
            (1000, _config(block_sizes=[1], num_warps=32)),
            (1000, _config(block_sizes=[8], num_warps=4)),
            (300, _config(block_sizes=[4], num_warps=1)),
            (64, _config(block_sizes=[4], num_warps=2)),
        ):
            x = _rows(19, n, torch.float32)
            with self.subTest(n=n, config=config):
                msl = self._run(x, 16, False, config, f"persistent{n}{config}")
                self.assertNotIn("roffset", msl)

    def test_k(self) -> None:
        """k of zero, of one (no dim holds the results), past a SIMD group
        (two slots a lane), past the lanes a jam unrolls (the selection
        runs in the results' first lane, rolled and persistent), the whole
        row (a sort; past a threadgroup's threads it stays persistent), and
        results on more threads than there are (a padded dim's threads)."""
        one_row = _config(block_sizes=[1], num_warps=32)
        for n, k, config in (
            (900, 0, None),
            (900, 1, None),
            (900, 33, None),
            (4000, 100, None),
            (900, 100, None),
            (48, 48, None),
            (2048, 2048, one_row),
            (3, 3, _config(block_sizes=[1], num_warps=4)),
        ):
            x = _rows(5, n, torch.float16)
            with self.subTest(n=n, k=k):
                self._run(x, k, True, config, f"k{n},{k}")

    def test_lane_dependent_if(self) -> None:
        """Results stored under an if their lanes take apart: the first lane
        selects, and every lane reads its slots."""
        gen = torch.Generator().manual_seed(0)
        x = (torch.randn(15, 1024, generator=gen) - 2.2).to(torch.float16)
        config = _config(block_sizes=[4], num_warps=4)
        values, _, _ = run_with_msl(positive_topk, (x.to("mps"), 16), config)
        expected = torch.topk(x, 16).values
        torch.testing.assert_close(
            values.cpu(), torch.where(expected > 0, expected, 0), rtol=0, atol=0
        )

    def test_one_element(self) -> None:
        """A selection from a row of one is that element, at index 0."""
        rows = _rows(3, 1, torch.float16)
        msl = self._run(rows, 1, True, None, "one_element")
        # No selection runs: the shortcut reads the element itself.
        self.assertNotRegex(msl, r"_topk\w*_push\(")

    def test_dtypes(self) -> None:
        # 14 cases: each dtype's sort key has its own form (float bits,
        # signed or unsigned integers, 8 to 64 bits), and largest=False
        # complements that key, so each pair runs its own selection code.
        for dtype in (
            torch.bfloat16,
            torch.float32,
            torch.int8,
            torch.uint8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            for largest in (True, False):
                x = _rows(6, 3000, dtype)
                with self.subTest(dtype=dtype, largest=largest):
                    self._run(x, 16, largest, None, f"dtype{dtype}{largest}")

    def test_special_rows(self) -> None:
        """NaN orders above infinity, the zeros are equal, and equal values
        take their lowest indices first, rolled and persistent.  24 cases
        from 4 compiles: largest=False complements the key, which moves NaN
        and the zeros' signs to the other end, so each kind runs both ways,
        in both configs."""
        kinds = ("ties", "nan", "zeros", "few", "ascending", "descending")
        for kind in kinds:
            for largest in (True, False):
                for n, config in (
                    (2000, None),
                    (300, _config(block_sizes=[1], num_warps=2)),
                ):
                    x = special_rows(kind, 3, n, torch.float16).to("mps")
                    with self.subTest(kind=kind, largest=largest, n=n):
                        self._run(x, 16, largest, config, f"special{largest}{n}")

    def test_results_lanes_outside(self) -> None:
        """The results' lane loop enclosing the selection's (a ':' slice of
        extent k read before the top-k): the selection still runs once."""
        x = _rows(16, 64, torch.float16)
        bias = torch.arange(16, dtype=torch.float16, device=x.device)
        for config in (
            None,
            _config(block_sizes=[4], num_warps=4),
        ):
            args = (x, bias)
            if config is None:
                config = biased_topk.bind(args).config_spec.default_config()
            with self.subTest(config=config):
                (values, indices), _, _ = run_with_msl(
                    biased_topk, args, config, f"biased{config}"
                )
                top = torch.topk(x.cpu(), 16).values
                self.assertTrue(torch.equal(values.cpu(), top + bias.cpu()))
                check_topk(x, 16, True, x.cpu().gather(1, indices.cpu()), indices)

    def test_uniform_if(self) -> None:
        """A selection under an if that every lane takes alike, its 100
        results read in more lanes than a jam unrolls: the first lane
        selects inside the if, and every lane reads the results."""
        x = _rows(5, 900, torch.float16)
        for flag in (1, 0):
            args = (x, 100, flag)
            config = flagged_topk.bind(args).config_spec.default_config()
            with self.subTest(flag=flag):
                (values, indices), _, msl = run_with_msl(
                    flagged_topk, args, config, "flagged"
                )
                self.assertRegex(msl, r"if \(\(slice_lane_\d+ == 0\)\)")
                if flag:
                    check_topk(x, 100, True, values, indices)
                else:
                    self.assertFalse(bool(values.any() or indices.any()))

    def test_gated_rows(self) -> None:
        """Rows a thread walks in lanes around a loop that shares a load
        between them: the selection is not jammed across the rows."""
        device = torch.device("mps")
        gen = torch.Generator(device=device).manual_seed(1)
        x = torch.randn(128, 8, generator=gen, device=device).to(torch.float16)
        w = (torch.randn(128, 256, generator=gen, device=device) * 0.1).to(
            torch.float16
        )
        g = torch.randn(256, generator=gen, device=device).to(torch.float16)
        # The two zeros straddle the top-4 cutoff regardless of the gate's sign.
        x[0] = torch.tensor([-3, -2, -1, 0, 0, 1, 2, 3], dtype=x.dtype, device=device)
        args = (x, w, g, 4)
        for config in (
            _config(block_sizes=[64, 16], num_warps=1),
            gated_topk.bind(args).config_spec.default_config(),
        ):
            with self.subTest(config=config):
                (values, indices), _, _ = run_with_msl(
                    gated_topk, args, config, f"gated{config}"
                )
                # The gate's adds run in another order than torch's.
                gate = (w.float() * g.float()[None, :]).sum(-1)
                scaled = (x.float() * gate[:, None]).cpu()
                # Match Metal's lower-index tie break, including at the cutoff.
                expected = torch.sort(scaled, dim=-1, descending=True, stable=True)
                values, indices = values.cpu(), indices.cpu()
                torch.testing.assert_close(
                    values, expected.values[:, :4], rtol=1e-5, atol=1e-5
                )
                torch.testing.assert_close(
                    scaled.gather(1, indices), values, rtol=1e-5, atol=1e-5
                )
                self.assertTrue(torch.equal(indices, expected.indices[:, :4]))

    def test_tiles(self) -> None:
        """A top-k of each tile of a row: one element per thread, and lanes
        per thread past the threads."""
        x = _rows(5, 4096, torch.float16)
        for block in (512, 2048):
            config = _config(num_warps=4)
            with self.subTest(block=block):
                (values, indices), _, _ = run_with_msl(
                    tile_topk, (x, 16, block), config, f"tile{block}"
                )
                tiles = x.cpu().view(5, -1, block)
                self.assertTrue(torch.equal(values.cpu(), torch.topk(tiles, 16).values))
                self.assertTrue(
                    torch.equal(
                        x.cpu().gather(1, indices.cpu().flatten(1)).view_as(values),
                        values.cpu(),
                    )
                )

    def test_softcapped_logits(self) -> None:
        """The DFlash2 candidate selector's top-16: values softcapped after
        the selection."""
        args = (_rows(7, 20480, torch.float16), 16, 0.0098)
        config = softcapped_top.bind(args).config_spec.default_config()
        (values, indices), _, _ = run_with_msl(softcapped_top, args, config)
        logits = args[0]
        selected = logits.cpu().gather(1, indices.cpu())
        self.assertTrue(torch.equal(selected, torch.topk(logits.cpu(), 16).values))
        torch.testing.assert_close(
            values.cpu(),
            torch.tanh(selected.float() * 0.0098) * 20.0,
            rtol=1e-6,
            atol=1e-6,
        )


if __name__ == "__main__":
    unittest.main()
