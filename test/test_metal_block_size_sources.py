"""On Metal a block size tied to a value without a source keeps rendering."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


@pytest.fixture(autouse=True)
def _no_cuda_work() -> Iterator[None]:
    with forbid_cuda_work():
        yield


@helion.kernel(backend="metal", static_shapes=False, autotune_effort="none")
def _offset_added_to_the_block_size(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(y)
    bs = hl.register_block_size(y.size(0))
    for tile in hl.tile(y.size(0), block_size=bs):
        out[tile] = y[tile] + z[int(tile.block_size + x.storage_offset()) % 16]
    return out


def test_block_size_tied_to_a_storage_offset_renders():
    # Metal's tile codegen drops the loop's block-size argument, so the
    # flattened element loop does not ask whether the block size's expression
    # can be printed, and the kernel renders.  At a block size of 16, the one
    # the trace assumed, the number it took is eager's: (16 + 2) % 16.
    base = torch.arange(160, dtype=torch.float32)
    x = base[2:10].reshape(2, 4)
    y = torch.arange(16, dtype=torch.float32) * 0.25
    z = torch.arange(32, dtype=torch.float32) + 1
    bound = cpu_bind(_offset_added_to_the_block_size, (x, y, z))
    config = dict(bound.config_spec.default_config())
    config["block_sizes"] = [16]
    code = bound.to_code(helion.Config(**config))
    assert "_BLOCK_SIZE_0 = 16" in code
    assert "tl.load(z + 2 * z_stride_0" in code
