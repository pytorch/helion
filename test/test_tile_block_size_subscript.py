"""A tile's block size as a subscript.

``x[tile.block_size]`` names one index, the block size.  The trace hands
every backend the tile's own symbol for it, and each lowering addresses the
tile instead (KNOWN_GAPS.md, tile-block-size-subscript-read-as-the-tile).
This module holds Triton's render of the entry's kernel;
test/test_cute_mma_batch_scalars.py holds CuTe's.  Reference mode runs the
source and stores the batch it names.
"""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion._testing import onlyBackends
from helion._testing import skipIfRefEagerMark
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("reads generated code, which reference mode does not make"),
]

BATCHES, M, K, N = 4, 512, 256, 512


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _store_at_the_block_size(
    a: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, out: torch.Tensor, form: str
) -> torch.Tensor:
    """``out[batch.block_size] = a[batch.begin] @ w[batch.begin]`` over a root
    in tiles one batch wide: batch 1 on every tile.  The form ``scaled``
    multiplies the stored value by ``scale[batch.end]``."""
    batches, m, k = a.shape
    for batch, tile_m, tile_n in hl.tile(
        [batches, m, w.shape[2]], block_size=[1, None, None]
    ):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, a[batch.begin, tile_m, tile_k], w[batch.begin, tile_k, tile_n]
            )
        if form == "scaled":
            out[batch.block_size, tile_m, tile_n] = (acc * scale[batch.end]).to(
                out.dtype
            )
        else:
            out[batch.block_size, tile_m, tile_n] = acc.to(out.dtype)
    return out


@onlyBackends(["triton"])
@pytest.mark.parametrize("form", ["plain", "scaled"])
def test_a_block_size_subscript_stores_the_tiles_own_batch_under_triton_pin(
    form: str,
) -> None:
    """Triton's default config stores at the tile's index, where the source
    names the block size: the plain product, and the product scaled by one
    entry of a table."""
    a = torch.empty([BATCHES, M, K], dtype=torch.bfloat16)
    w = torch.empty([BATCHES, K, N], dtype=torch.bfloat16)
    scale = torch.empty([BATCHES + 1], dtype=torch.float32)
    out = torch.empty([BATCHES + 1, M, N], dtype=torch.bfloat16)
    bound = cpu_bind(_store_at_the_block_size, (a, w, scale, out, form))
    code = bound.to_code(bound.config_spec.default_config())
    assert re.search(r"\n\s+indices_0 = offset_0 \+ tl\.zeros\(\[1\], ", code)
    assert "tl.store(out + (indices_0[:, None, None] * " in code
