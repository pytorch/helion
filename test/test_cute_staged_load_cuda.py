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


def _padded_copy(x: torch.Tensor, out: torch.Tensor) -> None:
    for y, x_tile in hl.tile(out.size()):
        values = hl.load(x, [y, x_tile], extra_mask=x_tile.index[None, :] < x.size(1))
        out[y, x_tile] = values.float() * 2.0 - 3.0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_matrix_transpose_keeps_tail_masks(dtype: torch.dtype) -> None:
    # Poison the omitted input tail, the destination and its guard elements.
    # A missing store leaves a NaN. A masked-off load must still produce 0
    # so the pointwise expression writes -3 on the padded part.
    source = torch.full((79, 64), torch.nan, device=DEVICE, dtype=dtype)
    x = source[:67, :56].t()
    x.normal_()
    storage = torch.full((56, 83), torch.nan, device=DEVICE, dtype=dtype)
    out = storage[:, :73]
    kernel = helion.kernel(
        _padded_copy,
        backend="cute",
        static_shapes=True,
        config=helion.Config(
            block_sizes=[32, 32],
            num_threads=[2, 32],
            loop_orders=[[1, 0]],
            cute_vector_widths=[1, 1],
            cute_lane_layouts=["blocked", "blocked"],
            cute_staged_load=True,
            cute_matrix_transpose=True,
        ),
    )
    bound = kernel.bind((x, out))
    code = bound.to_code(bound.config_spec.normalized_config(kernel.configs[0]))
    assert "_cta_strip" in code
    kernel(x, out)
    expected = (torch.nn.functional.pad(x.float(), (0, 6)) * 2 - 3).to(dtype)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    assert storage[:, 73:].isnan().all()


def _padded_batched_copy(x: torch.Tensor, out: torch.Tensor) -> None:
    for z, y, k in hl.tile(out.size()):
        t = hl.load(x, [z, y, k], extra_mask=k.index[None, None, :] < x.size(2))
        out[z, y, k] = t.float() * 2.0 - 3.0


@pytest.mark.parametrize(
    ("dtype", "height", "gap", "vector"),
    [
        (torch.float16, 56, 8, 8),
        (torch.bfloat16, 52, 4, 16),
        (torch.bfloat16, 52, 4, 4),
    ],
)
def test_matrix_transpose_padded_batches(
    dtype: torch.dtype, height: int, gap: int, vector: int
) -> None:
    if vector == 16 and torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("32-byte stores require Blackwell")
    # The input crop ends inside an output packet; its poison must not
    # appear there. Each batch starts a few elements past a row boundary.
    pitch = 96 * 64 + gap
    source = torch.full((3, pitch), torch.nan, device=DEVICE, dtype=dtype)
    x = source.as_strided((3, height, 67), (pitch, 1, 64))
    x.normal_()
    storage = torch.full((3, height, 112), torch.nan, device=DEVICE, dtype=dtype)
    out = storage[:, :, 16:96]
    kernel = helion.kernel(
        _padded_batched_copy,
        backend="cute",
        static_shapes=True,
        config=helion.Config(
            block_sizes=[1, 32, vector * 4],
            num_threads=[1, 16, 4],
            loop_orders=[[0, 1, 2]],
            cute_lane_layouts=["blocked", "strided", "blocked"],
            cute_vector_widths=[1, 1, vector],
            cute_staged_load=True,
            cute_matrix_transpose=True,
        ),
    )
    bound = kernel.bind((x, out))
    code = bound.to_code(bound.config_spec.normalized_config(kernel.configs[0]))
    if vector == 4:
        # The padded batch can still be staged, but four x values per
        # thread do not make an ldmatrix fragment. Read the image scalarly.
        assert "_cta_image" in code
        assert "_cta_matrix" not in code and "_cta_strip" not in code
    else:
        assert code.count("_cta_matrix.append(_cute_ldmatrix_x4_trans(") == 2 * (
            vector // 8
        )
    kernel(x, out)
    expected = (torch.nn.functional.pad(x.float(), (0, 13)) * 2 - 3).to(dtype)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    assert storage[:, :, :16].isnan().all()
    assert storage[:, :, 96:].isnan().all()


@pytest.mark.parametrize(
    ("shape", "crop", "blocks"),
    [
        ((40, 100, 72), 0, [1, 64, 64]),
        # y ends inside a packet of the image.
        ((40, 250, 24), 6, [1, 128, 32]),
        # Two z in one image, and an odd z at the end.
        ((321, 100, 8), 0, [2, 128, 8]),
        # Rows that take 8-byte stores, from a source of the same kind.
        ((40, 100, 76), 0, [1, 64, 64]),
        # Rows that take no packets, from sources that take 16, 4 and 2 bytes.
        ((40, 96, 133), 0, [1, 32, 64]),
        ((40, 90, 133), 0, [1, 16, 64]),
        ((40, 91, 45), 6, [1, 32, 32]),
    ],
    ids=["wide", "cropped", "short-y", "76", "odd", "odd-pitch-4", "odd-pitch-2"],
)
def test_a_staged_tile_of_the_seeds_copies_every_element(
    shape: tuple[int, int, int], crop: int, blocks: list[int]
) -> None:
    z, y, x = shape
    source = torch.full(
        (z, x, y + crop), torch.nan, device=DEVICE, dtype=torch.bfloat16
    )
    source[:, :, :y].normal_()
    src = source[:, :, :y].transpose(1, 2)
    storage = torch.full((z + 2, y, x), torch.nan, device=DEVICE, dtype=torch.bfloat16)
    out = storage[1:-1]
    untuned = helion.kernel(
        _copy, backend="cute", static_shapes=True, autotune_effort="none"
    )
    seeds = untuned.bind((src, out)).config_spec.compiler_seed_configs
    seed = next(
        seed
        for seed in seeds
        if seed.get("cute_matrix_transpose") and seed["block_sizes"] == blocks
    )
    kernel = helion.kernel(_copy, backend="cute", static_shapes=True, config=seed)
    bound = kernel.bind((src, out))
    code = bound.to_code(bound.config_spec.normalized_config(seed))
    assert "_cta_image" in code
    kernel(src, out)
    assert torch.equal(out, src)
    assert storage[0].isnan().all() and storage[-1].isnan().all()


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


def _dual_layout_add_cuda(
    a: torch.Tensor, b: torch.Tensor, out_nchw: torch.Tensor, out_nhwc: torch.Tensor
) -> None:
    for tile_z, tile_y, tile_x in hl.tile(out_nchw.size()):
        val = (
            a[tile_z, tile_y, tile_x].to(torch.float32)
            + b[tile_z, tile_y, tile_x].to(torch.float32)
        ).to(out_nchw.dtype)
        out_nchw[tile_z, tile_y, tile_x] = val
        out_nhwc[tile_z, tile_y, tile_x] = val


def _flat_shuffle_two_outputs_cuda(
    a: torch.Tensor, b_nhwc: torch.Tensor, out: torch.Tensor
) -> None:
    n, c, hw = a.size()
    for tile_z, tile_y, tile_x in hl.tile([n, c, hw]):
        v0 = a[tile_z, tile_y, tile_x]
        v1 = b_nhwc[tile_z, tile_y, tile_x]
        base = (
            tile_x.index
            + hw * (tile_y.index.reshape([tile_y, 1]) // 2)
            + (hw * c) * (tile_y.index.reshape([tile_y, 1]) % 2)
            + (2 * hw * c) * tile_z.index.reshape([tile_z, 1, 1])
        )
        out[base] = v0
        out[(hw * (c // 2)) + base] = v1


def test_staged_transposed_store_and_flat_shuffle_cuda() -> None:
    """GPU numerics for dual-layout staged loads+stores (single-slice and
    batch-loop with masked non-pow2 C=40), 1-D flat-row shifted vectorized
    stores beside a staged NHWC load against an independent eager reference,
    and partial-packet shifted stores staying scalar."""
    torch.manual_seed(0)
    a = torch.randn(8, 196, 40, device=DEVICE, dtype=torch.bfloat16).transpose(1, 2)
    b = torch.randn(8, 196, 40, device=DEVICE, dtype=torch.bfloat16).transpose(1, 2)
    expected = (a.float() + b.float()).to(torch.bfloat16)
    for z_block in (1, 2):
        out_nchw = torch.full(
            (8, 40, 196), 12345.0, device=DEVICE, dtype=torch.bfloat16
        )
        out_nhwc = torch.full(
            (8, 196, 40), 12345.0, device=DEVICE, dtype=torch.bfloat16
        ).transpose(1, 2)
        k_dual = helion.kernel(
            _dual_layout_add_cuda,
            backend="cute",
            static_shapes=True,
            config=helion.Config.from_dict(
                {
                    "block_sizes": [z_block, 32, 32],
                    "num_threads": [1, 16, 8],
                    "cute_vector_widths": [1, 1, 4],
                    "cute_staged_load": True,
                }
            ),
        )
        bound_dual = k_dual.bind((a, b, out_nchw, out_nhwc))
        code_dual = bound_dual.to_code(
            bound_dual.config_spec.normalized_config(k_dual.configs[0])
        )
        assert "_cta_store = cute.arch.alloc_smem(" in code_dual
        k_dual(a, b, out_nchw, out_nhwc)
        torch.testing.assert_close(out_nchw, expected, rtol=0, atol=0)
        torch.testing.assert_close(out_nhwc, expected, rtol=0, atol=0)

    n, c, hw = 8, 58, 196
    x0 = torch.randn(n, c, hw, device=DEVICE, dtype=torch.bfloat16)
    x1 = torch.randn(n, hw, c, device=DEVICE, dtype=torch.bfloat16).transpose(1, 2)
    out_stg = torch.full(
        (n * (2 * c) * hw,), 12345.0, device=DEVICE, dtype=torch.bfloat16
    )
    k_shuf_stg = helion.kernel(
        _flat_shuffle_two_outputs_cuda,
        backend="cute",
        static_shapes=True,
        config=helion.Config.from_dict(
            {
                "block_sizes": [1, 32, 32],
                "num_threads": [1, 16, 8],
                "cute_vector_widths": [1, 1, 4],
                "cute_staged_load": True,
            }
        ),
    )
    bound_shuf = k_shuf_stg.bind((x0, x1, out_stg))
    code_shuf = bound_shuf.to_code(
        bound_shuf.config_spec.normalized_config(k_shuf_stg.configs[0])
    )
    assert code_shuf.count("_cute_store_u16_vec(") == 2
    assert "_cta_image = cute.arch.alloc_smem(" in code_shuf
    k_shuf_stg(x0, x1, out_stg)
    # Independent eager PyTorch scatter reference.
    z_idx = torch.arange(n, device=DEVICE).view(n, 1, 1)
    y_idx = torch.arange(c, device=DEVICE).view(1, c, 1)
    x_idx = torch.arange(hw, device=DEVICE).view(1, 1, hw)
    base_idx = x_idx + hw * (y_idx // 2) + (hw * c) * (y_idx % 2) + (2 * hw * c) * z_idx
    out_eager = torch.full_like(out_stg, 12345.0)
    out_eager.scatter_(0, base_idx.reshape(-1), x0.reshape(-1))
    out_eager.scatter_(
        0, (base_idx + hw * (c // 2)).reshape(-1), x1.contiguous().reshape(-1)
    )
    torch.testing.assert_close(out_stg, out_eager, rtol=0, atol=0)

    # Shifted 1-D store with partial trailing packet (133 % 4 != 0) keeps
    # scalar stores and writes index 132 without dropping it.
    @helion.kernel(
        backend="cute",
        static_shapes=True,
        config=helion.Config.from_dict(
            {"block_sizes": [128], "num_threads": [32], "cute_vector_widths": [4]}
        ),
    )
    def _shifted_partial(src: torch.Tensor, dst: torch.Tensor) -> None:
        (m,) = src.size()
        for t in hl.tile(m):
            dst[t.index + 8] = src[t]

    src128 = torch.randn(128, device=DEVICE, dtype=torch.float32)
    dst133 = torch.zeros(133, device=DEVICE, dtype=torch.float32)
    _shifted_partial(src128, dst133)
    torch.testing.assert_close(dst133[8:133], src128[:125], rtol=0, atol=0)


def test_staged_load_scaled_extra_mask_matches_eager() -> None:
    """Execution check for a staged transposed load guarded by ``1 + 2*tile_x < 58``
    on both multi-CTA and single-CTA tile shapes."""

    @helion.kernel(backend="cute", static_shapes=True)
    def scaled_mask_transpose(x: torch.Tensor, out: torch.Tensor) -> None:
        n, h, w = out.size()
        for tile_z, tile_y, tile_x in hl.tile([n, h, w]):
            mask = (1 + 2 * tile_x.index) < 58
            val = hl.load(x, [tile_z, tile_y, tile_x], extra_mask=mask)
            out[tile_z, tile_y, tile_x] = val

    torch.manual_seed(0)
    x = torch.randn(4, 58, 64, device=DEVICE, dtype=torch.bfloat16).transpose(1, 2)
    ref = torch.where(
        (1 + 2 * torch.arange(58, device=DEVICE)) < 58,
        x,
        torch.zeros_like(x),
    )
    for bs in ([1, 32, 32], [1, 32, 64]):
        out = torch.empty(4, 64, 58, device=DEVICE, dtype=torch.bfloat16)
        bound = scaled_mask_transpose.bind((x, out))
        cfg = bound.config_spec.normalized_config(
            helion.Config.from_dict(
                {
                    "block_sizes": bs,
                    "num_threads": [1, 8, 16],
                    "cute_vector_widths": [1, 1, 2],
                    "cute_staged_load": True,
                }
            )
        )
        code = bound.to_code(cfg)
        assert "_cta_image = cute.arch.alloc_smem(" in code
        assert "< 29" in code
        fn = bound.compile_config(cfg)
        fn(x, out)
        torch.testing.assert_close(out, ref, atol=0.0, rtol=0.0)


def test_masked_padded_transpose_register_seed_matches_eager() -> None:
    """End-to-end CUDA numerics check for lane-invariant masked 2D
    register-transpose seeding."""

    @helion.kernel(backend="cute", static_shapes=True)
    def padded_transpose(in0: torch.Tensor, out0: torch.Tensor) -> None:
        for tile_z, tile_y, tile_x in hl.tile([16, 128, 56]):
            mask = tile_x.index < 49
            val = hl.load(in0, [tile_z, tile_y, tile_x], extra_mask=mask)
            out0[tile_z, tile_y, tile_x] = torch.where(mask, val, 0.0)

    torch.manual_seed(0)
    raw = torch.randn(16, 49, 128, device=DEVICE, dtype=torch.bfloat16)
    in_t = raw.transpose(1, 2)
    out_t = torch.empty(16, 128, 56, device=DEVICE, dtype=torch.bfloat16)
    bound_t = padded_transpose.bind((in_t, out_t))
    reg_seeds = [
        s
        for s in bound_t.config_spec.compiler_seed_configs
        if not s.config.get("cute_staged_load")
        and s.config.get("cute_vector_widths", [1, 1, 1])[1] > 1
        and s.config.get("cute_vector_widths", [1, 1, 1])[2] > 1
    ]
    assert reg_seeds
    cfg_t = bound_t.config_spec.normalized_config(reg_seeds[0])
    code_t = bound_t.to_code(cfg_t)
    assert "_reg2d_vec" in code_t
    assert "_cute_load_v16b_if(" in code_t or "_cute_load_v32b_if(" in code_t
    bound_t.compile_config(cfg_t)(in_t, out_t)
    expected_t = torch.nn.functional.pad(in_t.contiguous(), (0, 7))
    torch.testing.assert_close(out_t, expected_t, atol=0.0, rtol=0.0)


def test_gathered_maxpool_staged_store_matches_eager() -> None:
    """End-to-end CUDA numerics check for gathered-load NHWC->NCHW max-pool
    store staging via ``cute_staged_load`` with swizzled SMEM and CTA ordering."""

    @helion.kernel(backend="cute", static_shapes=True)
    def maxpool_nhwc_to_nchw(in0: torch.Tensor, out0: torch.Tensor) -> None:
        for tile_z, tile_y, tile_x in hl.tile([8, 64, 128]):
            base = (
                2 * (tile_y.index % 8)
                + 34 * (tile_y.index // 8)
                + 289 * tile_z.index.reshape([tile_z, 1])
            )
            acc = in0[base, tile_x].to(torch.float32)
            for dh in hl.static_range(3):
                for dw in hl.static_range(3):
                    if dh != 0 or dw != 0:
                        acc = torch.maximum(
                            acc, in0[base + 17 * dh + dw, tile_x].to(torch.float32)
                        )
            out0[tile_z, tile_y, tile_x] = acc.to(torch.bfloat16)

    torch.manual_seed(0)
    x_nhwc = torch.randn(8, 17, 17, 128, device=DEVICE, dtype=torch.bfloat16)
    in_p = x_nhwc.reshape(8 * 289, 128)
    out_buf = torch.empty(8, 128, 64, device=DEVICE, dtype=torch.bfloat16)
    out_p = out_buf.transpose(1, 2)
    bound_p = maxpool_nhwc_to_nchw.bind((in_p, out_p))
    assert bound_p.config_spec.cute_transposed_load_sites
    staged_seeds = [
        s
        for s in bound_p.config_spec.compiler_seed_configs
        if s.config.get("cute_staged_load")
    ]
    assert staged_seeds
    cfg_p = bound_p.config_spec.normalized_config(staged_seeds[0])
    code_p = bound_p.to_code(cfg_p)
    assert "_cta_store = cute.arch.alloc_smem(" in code_p
    assert "cute.arch.store(out0.iterator" in code_p
    assert "_cta_order_index" in code_p
    assert "^" in code_p
    bound_p.compile_config(cfg_p)(in_p, out_p)
    ref_p = (
        torch.nn.functional.max_pool2d(
            x_nhwc.permute(0, 3, 1, 2), kernel_size=3, stride=2
        )
        .reshape(8, 128, 64)
        .transpose(1, 2)
    )
    torch.testing.assert_close(out_p, ref_p, atol=0.0, rtol=0.0)


def test_permuted_inner_4d_head_permute_seed_matches_eager() -> None:
    """End-to-end CUDA numerics check for 4D ``[B, H, S, D] <-> [B, S, H, D]``
    same-inner-dim permute seeding."""

    @helion.kernel(backend="cute", static_shapes=True)
    def head_permute_4d(in0: torch.Tensor, out0: torch.Tensor) -> None:
        for tile_w, tile_z, tile_y, tile_x in hl.tile([32, 8, 56, 32]):
            mask = (tile_y.index < 49).reshape([1, 1, tile_y, 1])
            val = hl.load(in0, [tile_w, tile_z, tile_y, tile_x], extra_mask=mask)
            out0[tile_w, tile_z, tile_y, tile_x] = torch.where(mask, val, 0.0)

    torch.manual_seed(0)
    raw_4d = torch.randn(32, 49, 8, 32, device=DEVICE, dtype=torch.bfloat16)
    in_4d = raw_4d.permute(0, 2, 1, 3)
    out_4d = torch.empty(32, 8, 56, 32, device=DEVICE, dtype=torch.bfloat16)
    bound_4d = head_permute_4d.bind((in_4d, out_4d))
    perm_seeds = [
        s
        for s in bound_4d.config_spec.compiler_seed_configs
        if s.config.get("block_sizes") == [1, 8, 8, 32]
        and s.config.get("num_threads") in ([1, 8, 8, 2], [1, 8, 8, 4])
    ]
    assert perm_seeds
    cfg_4d = bound_4d.config_spec.normalized_config(perm_seeds[0])
    bound_4d.compile_config(cfg_4d)(in_4d, out_4d)
    ref_4d = torch.nn.functional.pad(in_4d.contiguous(), (0, 0, 0, 7))
    torch.testing.assert_close(out_4d, ref_4d, atol=0.0, rtol=0.0)
