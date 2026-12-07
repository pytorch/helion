"""GPU tests: a transposing kernel's loads staged in a shared-memory image
(``cute_staged_load``: packet/scalar fill, swizzled/padded image, relabeled
threads and CTAs) read exactly what eager reads, in bf16 and fp32, beside a
direct load of another tensor, on partial tiles, sub-16B strides, multi-tensor
inputs, and outer batch loops."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
import helion.language as hl


def _copy(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_z, tile_y, tile_x in hl.tile(out.size()):
        out[tile_z, tile_y, tile_x] = x[tile_z, tile_y, tile_x]


def _copy2d(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.size()):
        out[tile_y, tile_x] = x[tile_y, tile_x]


def _copy4d(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_n, tile_h, tile_w, tile_c in hl.tile(out.size()):
        out[tile_n, tile_h, tile_w, tile_c] = x[tile_n, tile_h, tile_w, tile_c]


def _scaled(x: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for tile_z, tile_y, tile_x in hl.tile(out.size()):
        out[tile_z, tile_y, tile_x] = x[tile_z, tile_y, tile_x] * 2.0 + b[tile_x]


def _config(dtype: torch.dtype) -> dict[str, object]:
    # 16-byte stores along x: 8 bf16 or 4 fp32 per thread.
    vec = 16 // dtype.itemsize
    return {
        "block_sizes": [1, 64, 8 * vec],
        "num_threads": [1, 16, 8],
        "cute_vector_widths": [1, 1, vec],
        "cute_staged_load": True,
    }


@pytest.mark.parametrize(
    ("dtype", "shape", "scaled", "staged"),
    [
        # Every CTA stages; bf16 and fp32 (an image row of 128 bytes each).
        (torch.bfloat16, (3, 128, 192), False, True),
        (torch.float32, (2, 128, 96), True, True),
        # y of 100 in tiles of 64: masked loads stage with 8B predicated packets.
        (torch.bfloat16, (2, 100, 192), False, True),
    ],
)
def test_staged_loads_match_eager(
    dtype: torch.dtype, shape: tuple[int, int, int], scaled: bool, staged: bool
) -> None:
    z, y, x = shape
    source = torch.randn(z, x, y, device=DEVICE, dtype=dtype).transpose(1, 2)
    out = torch.full(shape, 12345.0, device=DEVICE, dtype=dtype)
    kernel = helion.kernel(
        _scaled if scaled else _copy,
        backend="cute",
        static_shapes=True,
        config=helion.Config.from_dict(_config(dtype)),
    )
    b = torch.randn(x, device=DEVICE, dtype=dtype)
    args = (source, b, out) if scaled else (source, out)
    bound = kernel.bind(args)
    code = bound.to_code(bound.config_spec.normalized_config(kernel.configs[0]))
    assert ("_cta_image" in code) == staged
    kernel(*args)
    expected = source * 2.0 + b if scaled else source
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "case", ["rank2_fp32", "nchw_to_nhwc_bf16", "element_per_thread"]
)
def test_other_ranks_match_eager(case: str) -> None:
    if case == "rank2_fp32":
        source = torch.randn(768, 512, device=DEVICE).t()
        out = torch.full((512, 768), 12345.0, device=DEVICE)
        fn, config = (
            _copy2d,
            {
                "block_sizes": [32, 32],
                "num_threads": [8, 8],
                "cute_vector_widths": [1, 4],
            },
        )
    elif case == "element_per_thread":
        # A thread per element of both tiles: the relabeled coordinates
        # open the body, ahead of the indices the grid strategy names there.
        source = torch.randn(
            2, 192, 128, device=DEVICE, dtype=torch.bfloat16
        ).transpose(1, 2)
        out = torch.full((2, 128, 192), 12345.0, device=DEVICE, dtype=torch.bfloat16)
        fn = _copy
        config = {"block_sizes": [1, 32, 32], "num_threads": [1, 32, 32]}
    else:
        source = torch.randn(
            4, 128, 16, 64, device=DEVICE, dtype=torch.bfloat16
        ).permute(0, 2, 3, 1)
        out = torch.full((4, 16, 64, 128), 12345.0, device=DEVICE, dtype=torch.bfloat16)
        fn = _copy4d
        config = {
            "block_sizes": [1, 1, 64, 64],
            "num_threads": [1, 1, 16, 8],
            "cute_vector_widths": [1, 1, 1, 8],
        }
    kernel = helion.kernel(
        fn,
        backend="cute",
        static_shapes=True,
        config=helion.Config.from_dict({**config, "cute_staged_load": True}),
    )
    bound = kernel.bind((source, out))
    code = bound.to_code(bound.config_spec.normalized_config(kernel.configs[0]))
    assert "_cta_image" in code
    kernel(source, out)
    torch.testing.assert_close(out, source, rtol=0, atol=0)


def _add3d(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    for tile_z, tile_y, tile_x in hl.tile(out.size()):
        out[tile_z, tile_y, tile_x] = (
            x[tile_z, tile_y, tile_x].to(torch.float32)
            + y[tile_z, tile_y, tile_x].to(torch.float32)
        ).to(torch.bfloat16)


def _add4d(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    for tile_w, tile_z, tile_y, tile_x in hl.tile(out.size()):
        out[tile_w, tile_z, tile_y, tile_x] = (
            x[tile_w, tile_z, tile_y, tile_x].to(torch.float32)
            + y[tile_w, tile_z, tile_y, tile_x].to(torch.float32)
        ).to(torch.bfloat16)


@pytest.mark.parametrize(
    "case",
    ["batch_multi_4b", "odd_stride_2b", "channel_shuffle_4d_8b", "full_row_4b_store"],
)
def test_masked_sub16b_and_batch_loop_staging_match_eager(case: str) -> None:
    if case == "batch_multi_4b":
        # Two transposed bf16 inputs, C=58 (4B aligned), batch loop range(4).
        x = torch.randn(8, 192, 58, device=DEVICE, dtype=torch.bfloat16).transpose(1, 2)
        y = torch.randn(8, 192, 58, device=DEVICE, dtype=torch.bfloat16).transpose(1, 2)
        out = torch.full((8, 58, 192), 12345.0, device=DEVICE, dtype=torch.bfloat16)
        fn = _add3d
        args: tuple[torch.Tensor, ...] = (x, y, out)
        expected = (x.float() + y.float()).to(torch.bfloat16)
        config = {
            "block_sizes": [4, 32, 64],
            "num_threads": [1, 16, 8],
            "cute_vector_widths": [1, 1, 8],
            "cute_staged_load": True,
        }
        want_smem = 2
    elif case == "odd_stride_2b":
        # Odd stride C=49 (2B scalar bank-padded SMEM fill), batch loop range(4).
        x = torch.randn(8, 160, 49, device=DEVICE, dtype=torch.bfloat16).transpose(1, 2)
        out = torch.full((8, 49, 160), 12345.0, device=DEVICE, dtype=torch.bfloat16)
        fn = _copy
        args = (x, out)
        expected = x
        config = {
            "block_sizes": [4, 32, 64],
            "num_threads": [1, 16, 8],
            "cute_vector_widths": [1, 1, 8],
            "cute_staged_load": True,
        }
        want_smem = 1
    elif case == "full_row_4b_store":
        # 4B-aligned store row (58 bf16) fitting inside one 64-wide CTA tile
        # (pid_2 == 0) paired with 16B-aligned fp32 loads (784).
        x = torch.randn(16, 58, 784, device=DEVICE, dtype=torch.float32).transpose(1, 2)
        out = torch.full((16, 784, 58), 12345.0, device=DEVICE, dtype=torch.bfloat16)
        fn = _copy
        args = (x, out)
        expected = x.to(torch.bfloat16)
        config = {
            "block_sizes": [4, 32, 64],
            "num_threads": [1, 16, 32],
            "cute_vector_widths": [1, 1, 2],
            "loop_orders": [[0, 1, 2]],
            "cute_staged_load": True,
        }
        want_smem = 1
    else:
        # 4D channel-shuffle: [8, 196, 58, 2] with in0/in1 contiguous along (58, 2)=116 (8B)
        # and out contiguous along 196 (8B).
        x = torch.randn(8, 196, 58, 2, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(8, 196, 58, 2, device=DEVICE, dtype=torch.bfloat16)
        out = torch.empty_strided(
            (8, 196, 58, 2), (22736, 1, 196, 11368), device=DEVICE, dtype=torch.bfloat16
        )
        out.fill_(12345.0)
        fn = _add4d
        args = (x, y, out)
        expected = (x.float() + y.float()).to(torch.bfloat16)
        config = {
            "block_sizes": [4, 32, 32, 2],
            "num_threads": [1, 8, 16, 1],
            "cute_vector_widths": [1, 4, 1, 1],
            "loop_orders": [[0, 2, 3, 1]],
            "cute_staged_load": True,
        }
        want_smem = 2

    kernel = helion.kernel(
        fn,
        backend="cute",
        static_shapes=True,
        config=helion.Config.from_dict(config),
    )
    bound = kernel.bind(args)
    code = bound.to_code(bound.config_spec.normalized_config(kernel.configs[0]))
    assert code.count("alloc_smem(") == want_smem, code
    kernel(*args)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
