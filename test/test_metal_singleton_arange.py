"""CPU codegen tests for singleton and active-tile Metal ranges."""

from __future__ import annotations

import pytest
import torch

import helion
from helion import exc
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


@helion.kernel(backend="metal", static_shapes=True)
def _add_singleton(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        start = hl.arange(-3, -2, dtype=torch.int64)
        out[tile, :] = x[tile, :] + start
    return out


@helion.kernel(backend="metal", static_shapes=True)
def _active_tile_coords(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty((m, n), dtype=torch.int64, device=x.device)
    for tm in hl.tile(m):
        row = tm.begin + hl.arange(-3, -3 + tm.block_size, dtype=torch.int64)
        for tn in hl.tile(n):
            col = tn.begin + hl.arange(tn.block_size, dtype=torch.int64)
            out[tm, tn] = x[tm, tn].to(torch.int64) + row[:, None] + col[None, :]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def _inactive_tile_block(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.shape
    out1 = torch.zeros_like(x)
    out2 = torch.zeros_like(x)
    block_n = hl.register_block_size(n)
    for t in hl.tile(n, block_size=block_n):
        out1[t] = x[t]
    for g in hl.grid(n // 16):
        idx = g * 16 + hl.arange(block_n)
        out2[idx] = x[idx] + 1
    return out1 + out2


@helion.kernel(backend="metal", static_shapes=True)
def _mpp_partial_k_tile_arange(
    a: torch.Tensor, b: torch.Tensor, base: int, k_end: int
) -> torch.Tensor:
    m, _ = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=torch.float32, device=a.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(0, k_end):
            k_idx = base + hl.arange(tk.block_size)
            acc = hl.dot(a[tm, tk], b[k_idx, tn], acc=acc)
        out[tm, tn] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def _mpp_partial_k_tile_begin_arange(
    a: torch.Tensor, b: torch.Tensor, k_end: int
) -> torch.Tensor:
    m, _ = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=torch.float32, device=a.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(0, k_end):
            k_idx = tk.begin + hl.arange(tk.block_size)
            acc = hl.dot(a[tm, tk], b[k_idx, tn], acc=acc)
        out[tm, tn] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def _root_tile_begin(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = tile.begin
    return out


def test_literal_singleton_takes_its_start_and_dtype() -> None:
    msl = render_msl(
        _add_singleton,
        (torch.empty((64, 1), dtype=torch.int64),),
        helion.Config(block_sizes=[16]),
    )
    assert "start = static_cast<long>((-3));" in msl


def test_active_tile_arange_renders_local_offsets_with_lanes() -> None:
    msl = render_msl(
        _active_tile_coords,
        (torch.empty((32, 32), dtype=torch.int32),),
        helion.Config(block_sizes=[16, 16], num_threads=[4, 4]),
    )
    assert (
        "static_cast<long>(((-3) + static_cast<long>((indices_0 - offset_0))))" in msl
    )
    assert "static_cast<long>((indices_1 - offset_1))" in msl


def test_inactive_tile_block_still_rejects() -> None:
    with pytest.raises(
        exc.BackendUnsupported,
        match=r"hl\.arange\(\) of length u\d+: Metal lowers only a range over a "
        r"block size that no loop owns",
    ):
        render_msl(
            _inactive_tile_block,
            (torch.empty((64,), dtype=torch.float32),),
            helion.Config(block_sizes=[16]),
        )


def test_flattened_root_tile_begin_is_uniform_across_tile() -> None:
    msl = render_msl(
        _root_tile_begin,
        (torch.empty((64,), dtype=torch.int32),),
        helion.Config(block_sizes=[16]),
    )
    assert "(indices_0 - (indices_0 % 16))" in msl


def test_mpp_partial_k_tile_arange_preserves_k_loop_mask() -> None:
    # `base + hl.arange(tk.block_size)` inherits `tk`'s loop mask (`index < k_end`).
    # MPP must keep that mask (via register/staged loading) instead of binding an
    # unmasked device view that would read past `k_end`.
    msl = render_msl(
        _mpp_partial_k_tile_arange,
        (
            torch.empty((16, 64), dtype=torch.float16),
            torch.empty((64, 16), dtype=torch.float16),
            8,
            10,
        ),
        helion.Config(block_sizes=[16, 16, 16], num_warps=1, metal_matmul="mpp"),
    )
    assert "matmul2d" in msl
    assert "auto _mpp_b0" not in msl
    assert "mask_2 = (indices_2 < k_end);" in msl
    assert "_helion_masked(b[" in msl


def test_mpp_bounded_view_for_tile_begin_plus_arange() -> None:
    # `tk.begin + hl.arange(tk.block_size)` is the tile's own index: MPP keeps
    # the direct device view, starting at the tile origin and clamped to `k_end`.
    msl = render_msl(
        _mpp_partial_k_tile_begin_arange,
        (
            torch.empty((16, 64), dtype=torch.float16),
            torch.empty((64, 16), dtype=torch.float16),
            10,
        ),
        helion.Config(block_sizes=[16, 16, 16], num_warps=1, metal_matmul="mpp"),
    )
    assert "matmul2d" in msl
    assert "long _mpp_b_o0 = (long)(offset_2);" in msl
    assert "long _mpp_b_e0 = metal::min((long)(end_0), (long)(64));" in msl
    assert "auto _mpp_b = tensor<device half," in msl
