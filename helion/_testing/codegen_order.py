"""Kernels for the tests that every render of a bound kernel starts from the
shape facts its first render started from (``BoundKernel._start_codegen``):
one whose code generation guards on an input size (``chunk_sums``) and one
whose code reads a tunable's float arithmetic (``tunable_scale``)."""

from __future__ import annotations

import torch

from helion.autotuner import EnumFragment
import helion.language as hl


def chunk_sums(x: torch.Tensor, chunk: int) -> torch.Tensor:
    """The sums of each ``chunk`` columns of ``x`` [B, S]: [ceil(S / chunk), B].
    Its key loop runs from a chunk's start to ``min(S, its end)``, so a tile
    over it can't be shown to cover ``x``'s columns, and code generation
    guards ``S == 1`` where the tile indexes them
    (``CompileEnvironment.resolve_broadcast_dim``), as attention's key loop
    over a split's chunk does."""
    b, s = x.size()
    chunk = hl.specialize(chunk)
    nchunks = (s + chunk - 1) // chunk
    out = torch.empty([nchunks, b], dtype=torch.float32, device=x.device)
    for tile_c, tile_b in hl.tile([nchunks, b], block_size=[1, None]):
        acc = hl.zeros([tile_b], dtype=torch.float32)
        end = torch.sym_min(s, (tile_c.begin + 1) * chunk)
        for tile_n in hl.tile(tile_c.begin * chunk, end):  # pyrefly: ignore[no-matching-overload]
            acc = acc + x[tile_b, tile_n].sum(-1)
        out[tile_c, tile_b] = acc[None, :]
    return out


def chunk_sums_reference(x: torch.Tensor, chunk: int) -> torch.Tensor:
    """``chunk_sums`` in float64 on the CPU."""
    columns = x.cpu().double().split(chunk, dim=1)
    return torch.stack([c.sum(1) for c in columns])


def tunable_scale(x: torch.Tensor) -> torch.Tensor:
    """``x`` times a tunable that is an int or a float, truncated, plus the
    tunable's square: the square's fresh float symbol is the one Helion
    recorded for the tunable's arithmetic (``tunable_symbols``)."""
    selected = hl.register_tunable("selected", EnumFragment((2, 0.5)))
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        value = x[tile] * selected
        out[tile] = value.int().float() + selected * selected
    return out
