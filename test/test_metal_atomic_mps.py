"""Numerical checks for relaxed float32 atomics on Metal."""

from __future__ import annotations

import sys

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
import helion.language as hl

pytestmark = [
    pytest.mark.skipif(
        sys.platform != "darwin" or not torch.backends.mps.is_available(),
        reason="requires a Metal GPU",
    ),
    skipUnlessBackends(["metal"]),
]

_CONFIG = helion.Config(block_sizes=[32], num_warps=4, reduction_loops=[None])


@helion.kernel(backend="metal", static_shapes=True)
def _scatter_add(xs: torch.Tensor, indices: torch.Tensor, out: torch.Tensor) -> None:
    for tile in hl.tile(xs.size(1)):
        hl.atomic_add(out, [indices[tile]], xs[:, tile].to(torch.float32).sum(0))


@helion.kernel(backend="metal", static_shapes=True)
def _scalar_add(out: torch.Tensor, idx: torch.Tensor, delta: torch.Tensor) -> None:
    for _ in hl.grid(2):
        hl.atomic_add(out, [idx], delta)


@helion.kernel(backend="metal", static_shapes=True)
def _gather_add(out: torch.Tensor, indices: torch.Tensor) -> None:
    for tile in hl.tile(indices.size(0)):
        hl.atomic_add(out, [indices[tile]], 1.0)


@helion.kernel(backend="metal", static_shapes=True)
def _value_add(out: torch.Tensor, indices: torch.Tensor, vals: torch.Tensor) -> None:
    for tile in hl.tile(indices.size(0)):
        hl.atomic_add(out, [indices[tile]], vals[tile])


@helion.kernel(backend="metal", static_shapes=True)
def _tile_add(out: torch.Tensor) -> None:
    for tile in hl.tile(out.size(0)):
        hl.atomic_add(out, [tile], 1.0)


@helion.kernel(backend="metal", static_shapes=True)
def _tile_past_end(out: torch.Tensor) -> None:
    for tile in hl.tile(5):
        hl.atomic_add(out, [tile], 1.0)


@helion.kernel(backend="metal", static_shapes=True)
def _tile_before(out: torch.Tensor) -> None:
    for tile in hl.tile(out.size(0)):
        hl.atomic_add(out, [tile.index - 1], 1.0)


def test_masked_colliding_atomic_add_after_lane_fold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Supported Torch such as 2.9 has no torch._C._mps_host_alias_storage,
    # so nothing proves that distinct MTLBuffers come from its allocator:
    # separately allocated buffers must launch without it all the same.
    monkeypatch.delattr(torch._C, "_mps_host_alias_storage", raising=False)
    # Odd tail and collisions across threadgroups. Small integers make the
    # result exact irrespective of the atomic update order.
    n = 259
    indices = torch.arange(n) % 5
    xs = ((torch.arange(8 * n).reshape(8, n) % 11) - 3).to(torch.bfloat16)
    ref = torch.zeros(5).scatter_add_(0, indices, xs.float().sum(0))
    # Start nonzero to check true RMW, not just a store to a fresh output.
    out = (torch.arange(5, dtype=torch.float32) + 1).to("mps")
    args = (xs.to("mps"), indices.to("mps"), out)
    _scatter_add.bind(args).compile_config(_CONFIG)(*args)
    torch.testing.assert_close(out.cpu(), ref + torch.arange(1, 6), rtol=0, atol=0)


def test_rank_zero_index_wraps_and_past_the_view_adds_nothing() -> None:
    # The target is the middle of a buffer: no add may land beside it. The
    # addend is a rank-zero host tensor.
    idx = torch.tensor(-1, device=DEVICE)
    delta = torch.tensor(0.5, device=DEVICE)
    args = (torch.zeros(5, device=DEVICE)[1:4], idx, delta)
    kernel = _scalar_add.bind(args).compile_config(helion.Config())
    for value in (-1, 1, 3, -4):
        backing = torch.zeros(5, device=DEVICE)
        idx.fill_(value)
        kernel(backing[1:4], idx, delta)
        expected = torch.zeros(5)
        if -3 <= value < 3:
            expected[1 + value % 3] = 1.0
        torch.testing.assert_close(backing.cpu(), expected, rtol=0, atol=0)


def test_index_tensor_wraps_and_past_the_view_adds_nothing() -> None:
    backing = torch.zeros(5, device=DEVICE)
    indices = torch.tensor([-1, 0, 2, 3, -4, -3, 5, 1], device=DEVICE)
    args = (backing[1:4], indices)
    _gather_add.bind(args).compile_config(helion.Config(block_sizes=[8]))(*args)
    expected = torch.tensor([0.0, 2.0, 1.0, 2.0, 0.0])
    torch.testing.assert_close(backing.cpu(), expected, rtol=0, atol=0)


def test_writer_lanes_each_add_once() -> None:
    out = torch.zeros(200, device=DEVICE)
    config = helion.Config(block_sizes=[64], num_threads=[32])
    _tile_add.bind((out,)).compile_config(config)(out)
    torch.testing.assert_close(out.cpu(), torch.ones(200), rtol=0, atol=0)


def test_tile_indices_wrap_and_past_the_view_add_nothing() -> None:
    # The loop runs to 5 over a view of 3: tile elements past it add nothing.
    backing = torch.zeros(6, device=DEVICE)
    args = (backing[1:4],)
    _tile_past_end.bind(args).compile_config(helion.Config(block_sizes=[2]))(*args)
    expected = torch.tensor([0.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    torch.testing.assert_close(backing.cpu(), expected, rtol=0, atol=0)
    # tile.index - 1 wraps its -1 to the last element, as PyTorch does.
    out = torch.zeros(32, device=DEVICE)
    _tile_before.bind((out,)).compile_config(helion.Config(block_sizes=[32]))(out)
    torch.testing.assert_close(out.cpu(), torch.ones(32), rtol=0, atol=0)


def test_atomic_target_cannot_alias_a_loaded_mps_buffer() -> None:
    xs = torch.zeros(8, 67, device=DEVICE)
    indices = torch.zeros(67, dtype=torch.int64, device=DEVICE)
    args = (xs, indices, xs.view(-1)[:5])
    compiled = _scatter_add.bind(args).compile_config(_CONFIG)
    with pytest.raises(helion.exc.BackendUnsupported, match="aliases an ordinary"):
        compiled(*args)


@helion.kernel(backend="metal", static_shapes=True)
def _named_like_the_intrinsics(
    atomic_fetch_add_explicit: torch.Tensor, memory_order_relaxed: torch.Tensor
) -> None:
    for tile in hl.tile(memory_order_relaxed.size(0)):
        hl.atomic_add(atomic_fetch_add_explicit, [tile], memory_order_relaxed[tile])


def test_arguments_named_like_the_atomic_intrinsics() -> None:
    out = torch.ones(40, device=DEVICE)
    values = torch.arange(40, dtype=torch.float32, device=DEVICE)
    config = helion.Config(block_sizes=[32], num_warps=1)
    _named_like_the_intrinsics.bind((out, values)).compile_config(config)(out, values)
    torch.testing.assert_close(out.cpu(), values.cpu() + 1, rtol=0, atol=0)


@pytest.mark.parametrize("combine", [False, True])
def test_combined_atomic_adds_match_eager(combine: bool) -> None:
    # metal_atomic_combine sums each SIMD group's adds to one address
    # first.  Small integers make every sum exact in any order: runs of 7
    # equal buckets (many lanes to one address), a ragged tail, and a
    # nonzero target that the adds must keep.
    n = 10_007
    indices = torch.arange(n) // 7 % 37
    out = (torch.arange(37, dtype=torch.float32) - 5).to(DEVICE)
    config = helion.Config(block_sizes=[256], num_warps=8, metal_atomic_combine=combine)
    _gather_add.bind((out, indices.to(DEVICE))).compile_config(config)(
        out, indices.to(DEVICE)
    )
    ref = torch.arange(37, dtype=torch.float32) - 5
    ref += torch.bincount(indices, minlength=37).float()
    torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)
    # Each lane to its own address.
    out = torch.zeros(300, device=DEVICE)
    _tile_add.bind((out,)).compile_config(config)(out)
    torch.testing.assert_close(out.cpu(), torch.ones(300), rtol=0, atol=0)
    # Under the lane fold's masks.
    scatter = torch.arange(259) % 5
    xs = ((torch.arange(8 * 259).reshape(8, 259) % 11) - 3).to(torch.bfloat16)
    out = torch.zeros(5, device=DEVICE)
    args = (xs.to(DEVICE), scatter.to(DEVICE), out)
    _scatter_add.bind(args).compile_config(
        helion.Config(**_CONFIG.config, metal_atomic_combine=combine)
    )(*args)
    ref = torch.zeros(5).scatter_add_(0, scatter, xs.float().sum(0))
    torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)
    # Bucket 4 takes only negative zeros, from SIMD groups whose other lanes
    # add to the other buckets: it stays a negative zero.
    vals = torch.where(scatter == 4, -0.0, 2.0)
    out = torch.full((5,), -0.0, device=DEVICE)
    args = (out, scatter.to(DEVICE), vals.to(DEVICE))
    _value_add.bind(args).compile_config(config)(*args)
    ref = torch.full((5,), -0.0).scatter_add_(0, scatter, vals)
    assert ref[4].item() == 0.0 and ref[4].signbit()
    assert torch.equal(out.cpu().view(torch.int32), ref.view(torch.int32))
