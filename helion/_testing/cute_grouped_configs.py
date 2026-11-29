"""Arguments and seed filters that the paired prefix recipes' test modules share."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    import helion
    from helion.autotuner.config_spec import ConfigSpec


def prefix_recipe_args(
    *,
    groups: int = 16,
    m: int = 2048,
    n: int = 1536,
    k: int = 2048,
    dtype: torch.dtype = torch.bfloat16,
    offset_dtype: torch.dtype = torch.int32,
) -> tuple[torch.Tensor, ...]:
    """CPU arguments of a grouped GEMM over device offsets that split ``m``
    rows evenly between ``groups``; the defaults lie in the domain of the
    paired prefix recipes."""
    return (
        torch.empty((m, k), dtype=dtype),
        torch.empty((groups, n, k), dtype=dtype),
        torch.arange(groups + 1, dtype=offset_dtype) * (m // groups),
    )


def prefix_recipes(
    spec: ConfigSpec, source_m_tile: int | None = 128
) -> list[helion.Config]:
    """The compiler seeds of ``spec`` that carry a paired prefix recipe
    (``tcgen05_grouped_prefix_adaptive_n``) with ``source_m_tile`` rows per
    source tile; every such seed for ``None``."""
    return [
        seed
        for seed in spec.compiler_seed_configs
        if seed.get("tcgen05_grouped_prefix_adaptive_n") is True
        and (
            source_m_tile is None
            or seed.get("tcgen05_grouped_worklist_source_m_tile") == source_m_tile
        )
    ]
