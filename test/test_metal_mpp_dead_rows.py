"""Rows past M's extent that nothing reads (``mpp_matmul.rows_unobserved``):
a stepped-form MPP group with no materialized tensor has its row-masked
loads in its element loops read the loop's last row unmasked
(``operand_elements.clamp_past_end``), and its gather reads those rows'
words unmasked where its view's rows are the tile's; its stores keep
their masks.  Renders on CPU tensors; the GPU module
``test_metal_mpp_matmul.py`` checks the live rows bit for bit."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.metal import mpp_matmul
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_code_and_msl
from helion._testing.metal import w4a8_rows
from helion._testing.metal import w4a8_rows_args
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

STEPPED = helion.Config(
    block_sizes=[64, 64],
    num_warps=4,
    metal_mpp_stage_nibbles=3,
    metal_mpp_stage_buffers=2,
)
VIEW = helion.Config(block_sizes=[64, 64], num_warps=4)
I32 = torch.int32
F32 = torch.float32


@helion.kernel(backend="metal", static_shapes=True)
def w4a8_rows_variants(
    xq: torch.Tensor, xs: torch.Tensor, wks: torch.Tensor, sx: torch.Tensor
) -> torch.Tensor:
    """``w4a8_rows``' fold over M from row 4, its activation 4 rows on,
    which reads past the tensor at the last tile, and its row scales at
    half the row index, which M's index reaches through a computed name."""
    m, k = xq.size()
    n = wks.size(1)
    out = torch.zeros([m, n], dtype=F32, device=xq.device)
    for tm, tn in hl.tile([4, 0], [m, n]):
        acc = hl.zeros([tm, tn], dtype=F32)
        for tk in hl.tile(k, block_size=256):
            g = tk.begin // 256
            byte = wks[g, tn, (tk.index - tk.begin) // 2].to(I32)
            nib = (byte >> ((tk.index % 2) * 4)[None, :]) & 0xF
            d = hl.dot(
                xq[tm.index + 4, tk], ((nib ^ 8) - 8).to(torch.int8).T, out_dtype=I32
            )
            acc = acc + d.to(F32) + xs[tm, g][:, None]
        out[tm, tn] = acc * sx[tm.index // 2][:, None]
    return out


def test_rows_past_m_read_the_last_row() -> None:
    """At 508 rows over 64-row tiles the stepped form's fold reads its group
    sums and its epilogue its row scales at row min(row, 507), unmasked, and
    its gather has no row masks; the store keeps its mask.  At 512 rows,
    whole tiles, and in the view form, the loads keep their masks."""
    code, msl = render_code_and_msl(w4a8_rows, w4a8_rows_args(508), STEPPED)
    assert "rows=('mask_0', 'indices_0', 'offset_0', 508)" in code
    assert "_helion_masked(" not in msl
    assert "_clamped_indices_0 = ((indices_0 < 507) ? indices_0 : 507);" in msl
    assert "xs[((_clamped_indices_0 * 2) + " in msl
    assert "sx[_clamped_indices_0]" in msl
    assert "_g0mk" not in msl
    # The store still writes only where M's mask holds, and stepped kernels
    # skip _RunStore vec4 coalescing.
    assert "if (mask_0) {\n            out[" in msl
    assert "_rs_o" not in msl
    assert "auto mask_0 = ((tid[0] < 8) && (indices_0 < 508));" in msl
    for rows, config in ((512, STEPPED), (508, VIEW)):
        code, msl = render_code_and_msl(w4a8_rows, w4a8_rows_args(rows), config)
        assert "rows=" not in code
        assert "_clamped_indices_0" not in msl


def test_rows_the_tile_reaches_otherwise_keep_their_masks() -> None:
    """Over M from row 4, the clamp is the loop's last row, 507, not its
    length less one; an activation view 4 rows on keeps its gather's row
    masks, since its live rows aren't the tile's; a load whose address M's
    index reaches through a computed name (``tm.index // 2``) keeps its
    mask."""
    xq, xs, wks, _, sx = w4a8_rows_args(508)
    code, msl = render_code_and_msl(
        w4a8_rows_variants, (xq, xs, wks, sx[:254]), STEPPED
    )
    assert "rows=('mask_0', 'indices_0', 'offset_0', 508)" in code
    assert "_clamped_indices_0 = ((indices_0 < 507) ? indices_0 : 507);" in msl
    assert "xs[((_clamped_indices_0 * 2) + " in msl
    assert "_g0mk0" in msl
    assert "_helion_masked(sx[" in msl


@helion.kernel(backend="metal", static_shapes=True)
def w4a8_rows_past_int32(
    xq: torch.Tensor, xs: torch.Tensor, wks: torch.Tensor, sx: torch.Tensor
) -> torch.Tensor:
    """``w4a8_rows``' fold over M's last 508 rows below 2**31: its last
    tile's padded rows, uint, pass int32's range."""
    m, k = xq.size()
    n = wks.size(1)
    out = torch.zeros([m, n], dtype=F32, device=xq.device)
    for tm, tn in hl.tile([2**31 - 508, 0], [m, n]):
        acc = hl.zeros([tm, tn], dtype=F32)
        for tk in hl.tile(k, block_size=256):
            g = tk.begin // 256
            byte = wks[g, tn, (tk.index - tk.begin) // 2].to(I32)
            nib = (byte >> ((tk.index % 2) * 4)[None, :]) & 0xF
            d = hl.dot(xq[tm, tk], ((nib ^ 8) - 8).to(torch.int8).T, out_dtype=I32)
            acc = acc + d.to(F32) + xs[tm, g][:, None]
        out[tm, tn] = acc * sx[tm][:, None]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def w4a8_rows_below_int32(
    xq: torch.Tensor, xs: torch.Tensor, wks: torch.Tensor, sx: torch.Tensor
) -> torch.Tensor:
    """``w4a8_rows``' fold over M from -(2**31) - 4, rebased to row 0 at
    every access: its rows are long."""
    m, k = xq.size()
    n = wks.size(1)
    out = torch.zeros([m, n], dtype=F32, device=xq.device)
    for tm, tn in hl.tile([-(2**31) - 4, 0], [-(2**31) - 4 + m, n]):
        row = tm.index + (2**31 + 4)
        acc = hl.zeros([tm, tn], dtype=F32)
        for tk in hl.tile(k, block_size=256):
            g = tk.begin // 256
            byte = wks[g, tn, (tk.index - tk.begin) // 2].to(I32)
            nib = (byte >> ((tk.index % 2) * 4)[None, :]) & 0xF
            d = hl.dot(xq[row, tk], ((nib ^ 8) - 8).to(torch.int8).T, out_dtype=I32)
            acc = acc + d.to(F32) + xs[row, g][:, None]
        out[row, tn] = acc * sx[row][:, None]
    return out


def test_rows_clamp_without_narrowing() -> None:
    """The clamp narrows no row: it compares and selects, with no cast, for
    a uint row whose padded rows pass int32's range, and for a long one
    below it."""
    meta = torch.device("meta")
    m = 2**31
    args = (
        torch.empty(m, 512, dtype=torch.int8, device=meta),
        torch.empty(m, 2, device=meta),
        torch.empty(2, 256, 128, dtype=torch.uint8, device=meta),
        torch.empty(m, device=meta),
    )
    code, msl = render_code_and_msl(w4a8_rows_past_int32, args, STEPPED)
    assert "rows=('mask_0', 'indices_0', 'offset_0', 2147483648)" in code
    assert (
        "_clamped_indices_0 = ((indices_0 < 2147483647) ? indices_0 : 2147483647);"
        in msl
    )
    assert "static_cast<int>(indices_0)" not in msl
    code, msl = render_code_and_msl(
        w4a8_rows_below_int32,
        w4a8_rows_args(508)[:3] + w4a8_rows_args(508)[4:],
        STEPPED,
    )
    assert (
        "auto offset_0 = (begin_0 + (static_cast<long>(pid_0) * _BLOCK_SIZE_0));" in msl
    )
    assert (
        "_clamped_indices_0 = ((indices_0 < (-2147483145)) ? indices_0 : (-2147483145));"
        in msl
    )
    assert "sx[(_clamped_indices_0 + 2147483652)]" in msl


def test_rows_something_reads_keep_their_masks() -> None:
    """Where something reads the rows past M (a materialization,
    ``mpp_matmul.rows_unobserved``), the stepped form's loads keep M's mask
    and its gather zeroes those rows."""
    with patch.object(mpp_matmul, "rows_unobserved", return_value=False):
        code, msl = render_code_and_msl(w4a8_rows, w4a8_rows_args(508), STEPPED)
    assert "rows=" not in code
    assert "_clamped_indices_0" not in msl
    assert "_helion_masked(xs[" in msl and "_g0mk0" in msl
