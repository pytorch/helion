"""The mask of a store's full slice is that of the axis that addresses it,
for plain and stack-tensor stores: ``out[tile_z, :, tile_c]`` over a
reduction dim and a tile ``tile_c`` of the same extent, the rows rolled
eight at a time, used to take ``tile_c``'s mask for the slice and store the
rows past the extent into the next plane."""

from __future__ import annotations

import ast
import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_past_equal_extent(x: torch.Tensor, out: torch.Tensor) -> None:
    """``out[z, r, c] = x[z, r, c] - sum_r x``: the reduction dim r, a full
    slice ahead of the tile c in the store, has c's extent."""
    for tile_z, tile_c in hl.tile([out.size(0), out.size(2)]):
        row = x[tile_z, :, tile_c]
        out[tile_z, :, tile_c] = row - torch.sum(row, 1, keepdim=True)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stack_store_past_equal_extent(
    x: torch.Tensor, dev_ptrs: torch.Tensor, example: torch.Tensor
) -> None:
    """The same values stored into each tensor of a stack (pointer table)."""
    hl.specialize(dev_ptrs.size(0))
    for tile_z, tile_c in hl.tile([example.size(0), example.size(2)]):
        row = x[tile_z, :, tile_c]
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        tensors[tile_z, :, tile_c] = (row - torch.sum(row, 1, keepdim=True))[None]


def _config(bound: BoundKernel[object]) -> helion.Config:
    # Two columns per tile, the rows rolled eight at a time: the last trip's
    # lanes run past the 107 rows.
    config = dict(bound.config_spec.default_config())
    config["block_sizes"] = [1, 2]
    config["reduction_loops"] = [8]
    return helion.Config(**config)


def _store_guards(source: str) -> list[str]:
    """The tests of the ``if`` statements whose own body holds a store."""
    return [
        ast.unparse(node.test)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.If)
        and any(
            isinstance(child, ast.Expr)
            and isinstance(child.value, ast.Call)
            and isinstance(child.value.func, ast.Attribute)
            and child.value.func.attr == "store"
            for child in node.body
        )
    ]


def _assert_rows_mask_the_store(source: str) -> None:
    rows = re.findall(r"(mask_\d+) = rindex_\d+ < 107", source)
    guards = _store_guards(source)
    assert rows
    assert guards
    assert all(re.search(rf"\b{rows[-1]}\b", guard) for guard in guards), guards


def test_full_slice_store_takes_its_own_axis_mask() -> None:
    x = torch.randn(4, 107, 107)
    bound = cpu_bind(_store_past_equal_extent, (x, torch.empty_like(x)))
    _assert_rows_mask_the_store(bound.to_code(_config(bound)))


def test_stack_tensor_store_takes_its_own_axis_mask() -> None:
    x = torch.randn(4, 107, 107)
    ptrs = torch.zeros(2, dtype=torch.uint64)
    bound = cpu_bind(_stack_store_past_equal_extent, (x, ptrs, torch.empty_like(x)))
    _assert_rows_mask_the_store(bound.to_code(_config(bound)))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_full_slice_stores_of_equal_extents_match_eager() -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 107, 107, device=DEVICE)
    expected = x - x.sum(1, keepdim=True)
    out = torch.zeros_like(x)
    bound = _store_past_equal_extent.bind((x, out))
    bound.set_config(_config(bound))
    bound(x, out)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-4)
    stack = [torch.zeros_like(x) for _ in range(2)]
    ptrs = torch.as_tensor(
        [t.data_ptr() for t in stack], device=DEVICE, dtype=torch.uint64
    )
    bound = _stack_store_past_equal_extent.bind((x, ptrs, stack[0]))
    bound.set_config(_config(bound))
    bound(x, ptrs, stack[0])
    for tensor in stack:
        torch.testing.assert_close(tensor, expected, rtol=1e-5, atol=1e-4)
