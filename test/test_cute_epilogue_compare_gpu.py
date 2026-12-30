"""Runtime numerics of comparison masks in the tcgen05 fused epilogue (sm_100 GPU).

``out = acc.to(fp16) * (c[tile] > 0.3)`` compares ``c`` against fp16(0.3), as
torch eager, the SIMT lowering and the Triton backend do; a row planted at
exactly fp16(0.3) separates that from a comparison against the wider 0.3.
"""

from __future__ import annotations

from typing import Callable

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import pairwise
import helion.language as hl

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="tcgen05 requires an sm_100 GPU",
)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _vector_masks_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    fill: hl.constexpr,
) -> torch.Tensor:
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), dtype=torch.float32, device=a.device)
    for i, j in hl.tile((m, n)):
        acc = hl.zeros((i, j), dtype=torch.float32)
        for r in hl.tile(k):
            acc = torch.addmm(acc, a[i, r], b[r, j])
        row, col = rows[i][:, None], cols[j]
        if fill:
            v = torch.where(row == 1, 0.5, torch.where(col > 0, acc, -1.0))
        else:
            v = acc * row.to(torch.float32) * col.to(torch.float32)
        out[i, j] = v
    return out


_MASK_TILES: dict[str, tuple[int, tuple[int, int], dict[str, object]]] = {
    "rows64": (1000, (64, 128), {"pid_type": "flat", "tcgen05_cluster_m": 1}),
    "rows128": (1000, (128, 128), {"pid_type": "flat", "tcgen05_cluster_m": 1}),
    # Whole tiles of the pair read a row's value once per row.
    "pair256": (
        1024,
        (256, 256),
        {"pid_type": "persistent_interleaved", "tcgen05_cluster_m": 2},
    ),
}


# Each dtype has a load and a conversion of its own. A fill compares the
# loaded value, a scale converts it. The three tiles read the row's vector in
# different ways. The axes are independent, so cover their pairs.
@pytest.mark.parametrize(
    "dtype,tiles,fill",
    pairwise(
        dtype=(torch.bool, torch.uint8, torch.int8, torch.int32, torch.int64),
        tiles=tuple(_MASK_TILES),
        fill=(False, True),
    ),
)
def test_masks_of_rows_and_columns_match_eager(
    dtype: torch.dtype, tiles: str, fill: bool
) -> None:
    """The small integer inputs make every product exact. True must convert to
    1, not -1, and the byte 200 not to -56. 1 + 2**32 equals 1 only once it is
    narrowed to 32 bits."""
    size, tile, overrides = _MASK_TILES[tiles]
    m = n = size
    k = 192
    generator = torch.Generator(DEVICE).manual_seed(0)

    def integers(low: int, high: int, *shape: int) -> torch.Tensor:
        return torch.randint(low, high, shape, device=DEVICE, generator=generator)

    a = integers(-2, 3, m, k).to(torch.bfloat16)
    b = integers(-2, 3, k, n).to(torch.bfloat16)
    low = 0 if dtype in (torch.bool, torch.uint8) else -4
    high = 2 if dtype is torch.bool else 5
    rows, cols = integers(low, high, m).to(dtype), integers(low, high, n).to(dtype)
    if dtype is torch.uint8:
        rows[::7] = 200
    elif dtype is torch.int64:
        rows[::7] += 2**32
        cols[::5] -= 2**32
    bound = _vector_masks_mm.bind((a, b, rows, cols, fill))
    config = helion.Config(block_sizes=[*tile, 64], **overrides)
    assert "tcgen05_acc_pipeline" in bound.to_code(config)
    bound.set_config(config)
    out = bound(a, b, rows, cols, fill)
    acc = a.float() @ b.float()
    if fill:
        expected = torch.where(
            rows[:, None] == 1, 0.5, torch.where(cols > 0, acc, -1.0)
        )
    else:
        expected = acc * rows.float()[:, None] * cols.float()
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _promoted_vectors_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    product: hl.constexpr,
) -> torch.Tensor:
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), dtype=torch.float32, device=a.device)
    for i, j in hl.tile((m, n)):
        acc = hl.zeros((i, j), dtype=torch.float32)
        for r in hl.tile(k):
            acc = torch.addmm(acc, a[i, r], b[r, j])
        if product:
            v = acc + rows[i][:, None] * cols[j]
        else:
            v = acc * rows[i][:, None] + cols[j]
        out[i, j] = v
    return out


@pytest.mark.parametrize(
    ("dtype", "low", "high", "product"),
    [
        (torch.uint8, 0, 256, False),
        (torch.int8, -128, 128, False),
        (torch.int32, -1000, 1001, False),
        (torch.int64, -1000, 1001, False),
        (torch.uint8, 0, 256, True),
        (torch.int32, -(10**5), 10**5, True),
    ],
)
def test_integer_vectors_promote_like_torch(
    dtype: torch.dtype, low: int, high: int, product: bool
) -> None:
    """The kernels leave the conversion to FP32 to the compiler. A product of
    two integers wraps before it."""
    generator = torch.Generator(DEVICE).manual_seed(0)

    def integers(low: int, high: int, *shape: int) -> torch.Tensor:
        return torch.randint(low, high, shape, device=DEVICE, generator=generator)

    a = integers(-2, 3, 1024, 192).to(torch.bfloat16)
    b = integers(-2, 3, 192, 1024).to(torch.bfloat16)
    rows = integers(low, high, 1024).to(dtype)
    cols = integers(low, high, 1024).to(dtype)
    bound = _promoted_vectors_mm.bind((a, b, rows, cols, product))
    config = helion.Config(
        block_sizes=[256, 256, 64],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=2,
    )
    assert "tcgen05_acc_pipeline" in bound.to_code(config)
    bound.set_config(config)
    out = bound(a, b, rows, cols, product)
    acc = a.float() @ b.float()
    expected = acc + rows[:, None] * cols if product else acc * rows[:, None] + cols
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


def _masked_gemm_gt(x: torch.Tensor, w: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(1)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(x.dtype) * (c[tile_m, tile_n] > 0.3)
    return out


def _masked_gemm_eq(x: torch.Tensor, w: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(1)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(x.dtype) * (c[tile_m, tile_n] == 0.3)
    return out


@pytest.mark.parametrize(
    ("kernel_fn", "mask"),
    [
        (_masked_gemm_gt, lambda c: c > 0.3),
        (_masked_gemm_eq, lambda c: c == 0.3),
    ],
    ids=["gt", "eq"],
)
def test_fp16_comparison_mask_matches_eager(
    kernel_fn: Callable[..., torch.Tensor],
    mask: Callable[[torch.Tensor], torch.Tensor],
) -> None:
    torch.manual_seed(0)
    m, k, n = 256, 128, 256
    x = torch.randn(m, k, device=DEVICE, dtype=torch.float16)
    w = torch.randn(k, n, device=DEVICE, dtype=torch.float16)
    c = torch.randn(m, n, device=DEVICE, dtype=torch.float16)
    planted = torch.tensor(0.3, dtype=torch.float16)
    rows = {
        0: planted,
        1: torch.nextafter(planted, torch.tensor(0.0, dtype=torch.float16)),
        2: torch.nextafter(planted, torch.tensor(1.0, dtype=torch.float16)),
    }
    for row, value in rows.items():
        c[row, :64] = value.item()
    kernel = helion.kernel(
        kernel_fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    bound = kernel.bind((x, w, c))
    assert bound.config_spec.tcgen05.search_enabled
    config = bound.config_spec.default_config()
    bound.set_config(config)
    source = bound.to_code(config)
    assert "tcgen05_aux" in source
    assert "0.300048828125" in source and " 0.3\n" not in source
    out = bound(x, w, c)
    torch.cuda.synchronize()
    expected = (x.float() @ w.float()).to(torch.float16) * mask(c)
    torch.testing.assert_close(out, expected, rtol=2e-2, atol=5e-2)
    for row in rows:
        eager = bool(mask(c[row, :64]).any().item())
        assert bool(out[row, :64].ne(0).any().item()) == eager, row


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fp8_scales_mm(
    a: torch.Tensor, b: torch.Tensor, cols: torch.Tensor
) -> torch.Tensor:
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), dtype=torch.float32, device=a.device)
    for i, j in hl.tile((m, n)):
        acc = hl.zeros((i, j), dtype=torch.float32)
        for r in hl.tile(k):
            acc = torch.addmm(acc, a[i, r], b[r, j])
        out[i, j] = acc * cols[j].to(torch.float8_e4m3fn).to(torch.float32)
    return out


@pytest.mark.parametrize("dtype", (torch.int8, torch.int32, torch.int64, torch.bool))
def test_integer_columns_convert_to_fp8(dtype: torch.dtype) -> None:
    """49 rounds to 48 in FP8. The compiler read the bits of an int8 instead,
    which gave 0.5625, and it did not compile the other types."""
    a = torch.zeros(256, 128, device=DEVICE, dtype=torch.bfloat16)
    b = torch.zeros(128, 512, device=DEVICE, dtype=a.dtype)
    a[:, 0], b[0] = 1, 1
    cols = torch.arange(512, device=DEVICE) % (2 if dtype is torch.bool else 100)
    cols = cols.to(dtype)
    expected = cols.to(torch.float8_e4m3fn).float().expand(256, 512)
    result = _fp8_scales_mm(a, b, cols)
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
