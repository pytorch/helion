"""GPU tests: a reduction over a slice that reads its transposed tensors from
shared memory (``cute_staged_load``) computes what eager PyTorch does. The
values are small integers, so that every sum is exact, and NaNs fill the
elements between the rows, which no kernel may use."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
import helion.language as hl


def _dot(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.size()):
        product = a[tile_y, tile_x, :].float() * b[tile_y, tile_x, :].float()
        out[tile_y, tile_x] = torch.sum(product, -1)


def _largest(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.size()):
        product = a[tile_y, tile_x, :].float() * b[tile_y, tile_x, :].float()
        out[tile_y, tile_x] = torch.amax(product, -1)


def _centered(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, total: torch.Tensor
) -> None:
    """The sum reads ``a`` alone, the transposed ``b`` is read after it."""
    for tile_y, tile_x in hl.tile(total.size()):
        row = a[tile_y, tile_x, :].float()
        sums = torch.sum(row, -1)
        out[tile_y, tile_x, :] = (row - sums[:, :, None]) * b[tile_y, tile_x, :].float()
        total[tile_y, tile_x] = sums


def _added(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, total: torch.Tensor
) -> None:
    """Both tensors go through an image, and ``out`` takes the row of values."""
    for tile_y, tile_x in hl.tile(total.size()):
        row = a[tile_y, tile_x, :] + b[tile_y, tile_x, :]
        out[tile_y, tile_x, :] = row
        total[tile_y, tile_x] = torch.sum(row.float(), -1)


def _rows(y: int, x: int, r: int, gap: int, dtype: torch.dtype) -> torch.Tensor:
    """Integers of -3 to 3 in rows along the last dim, ``gap`` NaNs behind each."""
    storage = torch.full((y, x, r + gap), torch.nan, device=DEVICE, dtype=dtype)
    values = storage[:, :, :r]
    values.copy_(torch.randint(-3, 4, values.shape, device=DEVICE))
    return values


# Packets of 16 bytes along the sum, four per thread, in one chunk.
_ALONG_SUM = {
    "block_sizes": [1, 32],
    "num_threads": [1, 16, 8],
    "loop_orders": [[1, 0]],
    "reduction_loops": [None],
    "cute_vector_widths": [8, 1, 1],
    "cute_lane_layouts": ["strided", "blocked", "blocked"],
    "cute_reduction_reloads": ["register"],
    "cute_lane_unroll": 16,
    "cute_staged_load": True,
}
# Packets of 16 bytes along ``tile_x``. The 32 threads of a sum are spread over the
# eight warps of the block and add up in shared memory.
_ALONG_X = {
    "block_sizes": [1, 64],
    "num_threads": [1, 8, 32],
    "loop_orders": [[1, 0]],
    "reduction_loops": [32],
    "cute_vector_widths": [1, 1, 8],
    "cute_vloop_sink": True,
    "cute_lane_unroll": 8,
    "cute_staged_load": True,
}


@pytest.mark.parametrize(
    ("shape", "gap", "dtype", "config"),
    [
        # Whole tiles, and a last tile that ends inside a packet.
        ((3, 96, 128), 16, torch.bfloat16, _ALONG_SUM),
        ((3, 100, 128), 4, torch.float16, _ALONG_SUM),
        (
            (2, 53, 256),
            11,
            torch.float32,
            {**_ALONG_SUM, "cute_vector_widths": [4, 1, 1]},
        ),
        # 160 values in lanes of 64: some lanes read nothing.
        ((3, 100, 160), 28, torch.bfloat16, {**_ALONG_SUM, "reduction_loops": [256]}),
        # A chunk whose first packet is loaded one chunk ahead.
        ((3, 96, 128), 0, torch.bfloat16, {**_ALONG_SUM, "reduction_loops": [32]}),
        # Rows of 112 values without a gap, in chunks of 32: the last chunk
        # would read the next row.
        ((3, 176, 112), 0, torch.bfloat16, _ALONG_X),
        ((3, 176, 112), 16, torch.bfloat16, _ALONG_X),
        # Two planes in a block and 24 values in a pass of 32: the lanes past the last
        # value never read, and they start in row 0, which the others read.
        (
            (12, 176, 24),
            16,
            torch.bfloat16,
            {
                **_ALONG_SUM,
                "block_sizes": [2, 16],
                "num_threads": [1, 16, 8],
                "reduction_loops": [32],
                "cute_lane_layouts": ["blocked", "blocked", "blocked"],
                "cute_reduction_reloads": ["auto"],
                "cute_lane_unroll": 8,
            },
        ),
        # 160 rows in passes of 64: in the last one whole lanes never read, and they
        # start where the image ends.
        (
            (1, 96, 160),
            8,
            torch.bfloat16,
            {
                **_ALONG_SUM,
                "block_sizes": [1, 64],
                "num_threads": [1, 1, 2],
                "reduction_loops": [64],
                "cute_lane_unroll": 2,
                "cute_reduction_reloads": ["auto"],
            },
        ),
    ],
)
def test_a_staged_sum_matches_eager(
    shape: tuple[int, int, int],
    gap: int,
    dtype: torch.dtype,
    config: dict[str, object],
) -> None:
    y, x, r = shape
    along_sum = _rows(y, x, r, gap, dtype)
    along_x = _rows(y, r, x, gap, dtype).transpose(1, 2)
    out = torch.full((y, x), torch.nan, device=DEVICE)
    kernel = helion.kernel(
        _dot,
        backend="cute",
        static_shapes=True,
        config=helion.Config.from_dict(config),
    )
    args = (along_sum, along_x, out)
    bound = kernel.bind(args)
    code = bound.to_code(bound.config_spec.normalized_config(kernel.configs[0]))
    assert "_cta_image = cute.arch.alloc_smem" in code
    kernel(*args)
    expected = (along_sum.float() * along_x.float()).sum(-1)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_a_staged_maximum_matches_eager() -> None:
    a = _rows(3, 100, 128, 0, torch.bfloat16)
    b = _rows(3, 128, 100, 28, torch.bfloat16).transpose(1, 2)
    out = torch.full((3, 100), torch.nan, device=DEVICE)
    kernel = helion.kernel(
        _largest,
        backend="cute",
        static_shapes=True,
        config=helion.Config.from_dict(_ALONG_SUM),
    )
    bound = kernel.bind((a, b, out))
    code = bound.to_code(bound.config_spec.normalized_config(kernel.configs[0]))
    assert "_cta_image = cute.arch.alloc_smem" in code
    kernel(a, b, out)
    torch.testing.assert_close(out, (a * b).float().amax(-1), rtol=0, atol=0)


@pytest.mark.parametrize("transposed", ["b", "out"])
def test_a_row_read_after_its_sum_matches_eager(transposed: str) -> None:
    # The second sweep over the row takes its indices from the first.
    a = _rows(3, 100, 128, 0, torch.bfloat16)
    b = _rows(3, 100, 128, 8, torch.bfloat16)
    out = _rows(3, 100, 128, 0, torch.float32)
    if transposed == "b":
        b = _rows(3, 128, 100, 28, torch.bfloat16).transpose(1, 2)
    else:
        out = _rows(3, 128, 100, 28, torch.float32).transpose(1, 2)
    total = torch.full((3, 100), torch.nan, device=DEVICE)
    kernel = helion.kernel(
        _centered,
        backend="cute",
        static_shapes=True,
        config=helion.Config.from_dict(_ALONG_SUM),
    )
    args = (a, b, out, total)
    bound = kernel.bind(args)
    code = bound.to_code(bound.config_spec.normalized_config(kernel.configs[0]))
    staged = "_cta_image = " if transposed == "b" else "_cta_store = "
    assert staged + "cute.arch.alloc_smem" in code
    kernel(*args)
    sums = a.float().sum(-1)
    torch.testing.assert_close(total, sums, rtol=0, atol=0)
    expected = (a.float() - sums[:, :, None]) * b.float()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("x", [256, 248])
def test_the_strips_of_threads_beside_a_sum_match_eager(x: int) -> None:
    # Every thread reads two packets of one image, 16 values of ``tile_x``, the last
    # tile of 248 ends after 56. The slices of 112 have 128 places in the other image,
    # which its packets swizzle over.
    a = _rows(4, x, 112, 0, torch.bfloat16)
    b = _rows(4, 112, x, 256 - x, torch.bfloat16).transpose(1, 2)
    out = _rows(4, x, 112, 0, torch.bfloat16)
    total = torch.full((4, x), torch.nan, device=DEVICE)
    kernel = helion.kernel(
        _added,
        backend="cute",
        static_shapes=True,
        config=helion.Config(
            block_sizes=[1, 64], num_threads=[1, 4, 0], cute_staged_load=True
        ),
    )
    args = (a, b, out, total)
    bound = kernel.bind(args)
    code = bound.to_code(bound.config_spec.normalized_config(kernel.configs[0]))
    assert "_cta_strip" in code
    assert "_cta_image = " in code
    assert "_cta_image_1 = " in code
    assert "_cta_store = " in code
    kernel(*args)
    torch.testing.assert_close(out, a + b, rtol=0, atol=0)
    torch.testing.assert_close(total, (a + b).float().sum(-1), rtol=0, atol=0)
