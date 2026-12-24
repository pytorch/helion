"""Chunked BF16 products with a sequence mask, as in Mamba's SSD forward."""

from __future__ import annotations

from pathlib import Path

import torch

import helion
from helion._testing import import_path
import helion.language as hl

_HOME = Path(__file__).resolve().parents[1]
_example = import_path(_HOME.parent / "examples/bmm.py")
_example_kernel = import_path(_HOME / "_example_kernel.py")
_product = _example_kernel.pretuned_cute_kernel(_example.bmm, __file__)

# Batch, tokens, chunk width, reduction width.
SHAPES = ((8, 16384, 128, 128), (8, 16384, 256, 128))


@helion.aot_kernel(backend="cute", static_shapes=True)
def zero_between_segments(values: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    # Only write zeros where the two sequence IDs differ. The wrapper
    # passes a fresh product so it can keep all other entries in place.
    batch, n = ids.size()
    assert values.shape == (batch, n, n)
    for z, i, j in hl.tile([batch, n, n]):
        drop = ids[z, i, None] != ids[z, None, j]
        hl.store(
            values, [z, i, j], hl.zeros([z, i, j], dtype=values.dtype), extra_mask=drop
        )
    return values


def chunk_bmm_cute(
    a: torch.Tensor, b: torch.Tensor, segments: torch.Tensor
) -> torch.Tensor:
    """Compute A @ B.T per full chunk, zeroing pairs from different sequences."""
    batch, count, width = segments.shape
    k = a.size(-1)
    assert a.shape == b.shape == (batch, count * width, k)
    lhs = a.reshape(-1, width, k)
    rhs = b.reshape(-1, width, k).mT
    values = _product(lhs, rhs)
    masked = zero_between_segments(values, segments.reshape(-1, width))
    return masked.view(batch, count, width, width)


def reference(a: torch.Tensor, b: torch.Tensor, segments: torch.Tensor) -> torch.Tensor:
    shape = (*segments.shape, a.size(-1))
    product = a.view(shape) @ b.view(shape).mT
    return product.masked_fill(segments[..., None] != segments[..., None, :], 0)


def inputs(batch: int, tokens: int, width: int, k: int) -> tuple[torch.Tensor, ...]:
    a = torch.randn((batch, tokens, k), device="cuda", dtype=torch.bfloat16)
    # Offset boundaries so they also fall inside chunks.
    ids = torch.arange(tokens, device=a.device, dtype=torch.int32) // (width // 2 + 7)
    return a, torch.randn_like(a), ids.repeat(batch, 1).view(batch, -1, width)


def use_cudagraph() -> bool:
    return True


def main(verbose: bool = True) -> dict:
    bench = import_path(_HOME / "_torch_bench.py")
    return bench.measure(
        chunk_bmm_cute,
        reference,
        inputs,
        SHAPES,
        verbose=verbose,
        rtol=0.008,
        atol=0.002,
    )


if __name__ == "__main__":
    main()
