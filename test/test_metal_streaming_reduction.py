from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
import helion.language as hl

DEVICE = "mps"
pytestmark = skipUnlessBackends(["metal"])


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def _center(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_x in hl.tile(m):
        acc = hl.zeros([tile_x], dtype=torch.float32)
        for tile_r in hl.tile(n):
            acc = acc + x[tile_x, tile_r].float().sum(-1)
        mean = (acc / n).reshape([tile_x, 1])
        for tile_r in hl.tile(n):
            out[tile_x, tile_r] = (x[tile_x, tile_r].float() - mean).to(x.dtype)
    return out


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "m,n,transpose,eligible",
    [
        (257, 131_073, False, True),
        (257, 32_769, False, False),
        (13, 131_073, False, False),
        (257, 131_073, True, False),
    ],
)
def test_streaming_reduction_default_scope(
    m: int, n: int, transpose: bool, eligible: bool
) -> None:
    x = torch.empty_strided(
        (m, n),
        (1, m) if transpose else (n, 1),
        dtype=torch.bfloat16,
        device=torch.device("meta"),
    )
    cfg = _center.bind((x,)).env.config_spec
    assert ("metal_streaming_reduction" in cfg.autotuner_heuristics) == eligible
    if eligible:
        assert cfg.default_config().block_sizes == [1, 4096, 4096]
        assert cfg.default_config().num_threads == [0, 1024, 1024]
        assert cfg.default_config().num_warps == 32


# The passes run over [2**31 - 132096, 2**31 - 512): a 1024-element step's last
# trip would take the loop's ``int`` counter to 2**31.
@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def _center_near_int_max(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_x in hl.tile(m):
        acc = hl.zeros([tile_x], dtype=torch.float32)
        for tile_r in hl.tile(2**31 - 132096, 2**31 - 512):
            acc = acc + x[tile_x, tile_r.index + (132096 - 2**31)].float().sum(-1)
        mean = (acc / n).reshape([tile_x, 1])
        for tile_r in hl.tile(2**31 - 132096, 2**31 - 512):
            row = x[tile_x, tile_r.index + (132096 - 2**31)].float()
            out[tile_x, tile_r.index + (132096 - 2**31)] = (row - mean).to(x.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def _center_capped(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    bk = hl.register_block_size(1, 4096)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_x in hl.tile(m):
        acc = hl.zeros([tile_x], dtype=torch.float32)
        for tile_r in hl.tile(n, block_size=bk):
            acc = acc + x[tile_x, tile_r].float().sum(-1)
        mean = (acc / n).reshape([tile_x, 1])
        for tile_r in hl.tile(n, block_size=bk):
            out[tile_x, tile_r] = x[tile_x, tile_r].float() - mean
    return out


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def _center_scaled(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_x in hl.tile(m):
        acc = hl.zeros([tile_x], dtype=torch.float32)
        for tile_r in hl.tile(n):
            acc = acc + x[tile_x, tile_r].float().sum(-1)
        mean = (acc / n).reshape([tile_x, 1])
        for tile_r in hl.tile(n):
            row = x[tile_x, tile_r].float() - mean
            out[tile_x, tile_r] = (row * weight[tile_r]).to(x.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def _center_tile_carry(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    bk = hl.register_block_size(1, 4096)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_x in hl.tile(m):
        acc = hl.zeros([tile_x, bk], dtype=torch.float32)
        for tile_r in hl.tile(n, block_size=bk):
            acc = acc + x[tile_x, tile_r].float()
        mean = (acc.sum(-1) / n).reshape([tile_x, 1])
        for tile_r in hl.tile(n, block_size=bk):
            out[tile_x, tile_r] = (x[tile_x, tile_r].float() - mean).to(x.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def _center_row_pairs(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    rows = hl.register_block_size(2, 64)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_x in hl.tile(m, block_size=rows):
        acc = hl.zeros([tile_x], dtype=torch.float32)
        for tile_r in hl.tile(n):
            acc = acc + x[tile_x, tile_r].float().sum(-1)
        mean = (acc / n).reshape([tile_x, 1])
        for tile_r in hl.tile(n):
            out[tile_x, tile_r] = (x[tile_x, tile_r].float() - mean).to(x.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def _center_shifted_scale(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_x in hl.tile(m):
        acc = hl.zeros([tile_x], dtype=torch.float32)
        for tile_r in hl.tile(n):
            acc = acc + x[tile_x, tile_r].float().sum(-1)
        mean = (acc / n).reshape([tile_x, 1])
        for tile_r in hl.tile(n):
            scale = hl.load(weight, [tile_r.index - 1], extra_mask=tile_r.index >= 1)
            row = x[tile_x, tile_r].float() - mean
            out[tile_x, tile_r] = (row * scale).to(x.dtype)
    return out


@pytest.mark.cpu_only
@pytest.mark.parametrize("kernel", [_center_scaled, _center_shifted_scale])
def test_streaming_reduction_needs_every_pass_load_2_byte(kernel) -> None:
    # An fp32 scale read only in the store pass, by its tile or by a computed
    # index, would get the 4 lanes a thread of the 2-byte layout.
    meta = torch.device("meta")
    x = torch.empty(257, 131_073, dtype=torch.bfloat16, device=meta)
    weight = torch.empty(131_073, dtype=torch.float32, device=meta)
    spec = kernel.bind((x, weight)).env.config_spec
    assert "metal_streaming_reduction" not in spec.autotuner_heuristics


@pytest.mark.cpu_only
def test_streaming_reduction_skips_a_pass_reduced_after_its_loop() -> None:
    # A tile carried across the first pass and reduced after it needs one
    # element per thread, not the default's 4 lanes.
    x = torch.empty(257, 131_073, dtype=torch.bfloat16, device=torch.device("meta"))
    spec = _center_tile_carry.bind((x,)).env.config_spec
    assert "metal_streaming_reduction" not in spec.autotuner_heuristics


@pytest.mark.cpu_only
def test_streaming_reduction_takes_only_2_byte_loads() -> None:
    # A 1-byte load: the default's 4-lane runs are 8-byte moves of 2-byte
    # elements.
    x = torch.empty(257, 131_073, dtype=torch.int8, device=torch.device("meta"))
    spec = _center_capped.bind((x,)).env.config_spec
    assert "metal_streaming_reduction" not in spec.autotuner_heuristics


@pytest.mark.cpu_only
def test_streaming_reduction_needs_a_one_row_block() -> None:
    # Two rows at least would put 2 x 1024 threads in a threadgroup.
    x = torch.empty(257, 131_073, dtype=torch.bfloat16, device=torch.device("meta"))
    spec = _center_row_pairs.bind((x,)).env.config_spec
    assert "metal_streaming_reduction" not in spec.autotuner_heuristics


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def _row_copy(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty_like(x)
    for tile_x in hl.tile(m):
        for tile_r in hl.tile(n):
            out[tile_x, tile_r] = x[tile_x, tile_r]
    return out


@pytest.mark.cpu_only
def test_streaming_reduction_needs_a_pass_reduction() -> None:
    # A row stream that reduces nothing keeps the search.
    x = torch.empty(257, 131_073, dtype=torch.bfloat16, device=torch.device("meta"))
    spec = _row_copy.bind((x,)).env.config_spec
    assert "metal_streaming_reduction" not in spec.autotuner_heuristics


@pytest.mark.cpu_only
def test_streaming_reduction_keeps_loop_counters_in_int() -> None:
    x = torch.empty(257, 131_584, dtype=torch.bfloat16, device=torch.device("meta"))
    spec = _center_near_int_max.bind((x,)).env.config_spec
    assert "metal_streaming_reduction" not in spec.autotuner_heuristics
    assert spec.default_config().block_sizes != [1, 1024, 1024]


# The passes run over [2**31 - 133120, 2**31 - 1536): a 1024-element step's last
# trip ends at 2**31 - 1024, a 4096-element step's would take the loop's
# ``int`` counter to 2**31 + 2048.
@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def _center_near_int_max_4096(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_x in hl.tile(m):
        acc = hl.zeros([tile_x], dtype=torch.float32)
        for tile_r in hl.tile(2**31 - 133120, 2**31 - 1536):
            acc = acc + x[tile_x, tile_r.index + (133120 - 2**31)].float().sum(-1)
        mean = (acc / n).reshape([tile_x, 1])
        for tile_r in hl.tile(2**31 - 133120, 2**31 - 1536):
            row = x[tile_x, tile_r.index + (133120 - 2**31)].float()
            out[tile_x, tile_r.index + (133120 - 2**31)] = (row - mean).to(x.dtype)
    return out


@pytest.mark.cpu_only
def test_streaming_reduction_keeps_the_packed_default_past_4096_counters() -> None:
    x = torch.empty(257, 131_584, dtype=torch.bfloat16, device=torch.device("meta"))
    default = _center_near_int_max_4096.bind((x,)).env.config_spec.default_config()
    assert default.block_sizes == [1, 1024, 1024]
    assert default.num_threads == [0, 128, 128]


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def _center_subsampled(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    width = n // 2
    out = torch.empty([m, width], dtype=x.dtype, device=x.device)
    for tile_x in hl.tile(m):
        acc = hl.zeros([tile_x], dtype=torch.float32)
        for tile_r in hl.tile(width):
            acc = acc + x[tile_x, 2 * tile_r.index].float().sum(-1)
        mean = (acc / width).reshape([tile_x, 1])
        for tile_r in hl.tile(width):
            out[tile_x, tile_r] = (x[tile_x, 2 * tile_r.index].float() - mean).to(
                x.dtype
            )
    return out


@pytest.mark.cpu_only
def test_streaming_reduction_skips_scaled_indices() -> None:
    x = torch.empty((257, 262_146), dtype=torch.bfloat16, device=torch.device("meta"))
    spec = _center_subsampled.bind((x,)).env.config_spec
    assert any(2 in m.subscript_index_scales for m in spec.memory_op_facts)
    assert "metal_streaming_reduction" not in spec.autotuner_heuristics


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_streaming_reduction_default_handles_ragged_extent() -> None:
    # FP16 tail plus signed, order-sensitive contributions; no empty comparison.
    x = torch.rand((257, 131_073), dtype=torch.float16, device=DEVICE) - 0.5
    assert (
        "metal_streaming_reduction"
        in _center.bind((x,)).env.config_spec.autotuner_heuristics
    )
    got = _center(x).cpu()
    ref = x.cpu().float()
    expected = (ref - ref.double().mean(-1, keepdim=True).float()).half()
    torch.testing.assert_close(got, expected, rtol=2e-3, atol=5e-5)
