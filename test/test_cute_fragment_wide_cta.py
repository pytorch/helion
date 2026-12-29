"""Starting configs of programs that run in one CTA (``cute_fragment_wide_cta``)."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

import pytest
import torch

import helion
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
import helion.language as hl

if TYPE_CHECKING:
    from helion.autotuner.config_spec import ConfigSpec

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True)
def _offsets(counts: torch.Tensor, out: torch.Tensor) -> None:
    """The end of every block in a list, a block of its own per four counts."""
    for _ in hl.grid(1):
        size = counts[:, :].amax(1)
        used = torch.cumsum((size > 0).to(torch.int32), 0)
        out[:] = (torch.cumsum(size, 0) + used).to(torch.int32)


@helion.kernel(backend="cute", static_shapes=True)
def _offsets_per_row(counts: torch.Tensor, out: torch.Tensor) -> None:
    for r in hl.grid(counts.size(0)):
        size = counts[r, :, :].amax(1)
        used = torch.cumsum((size > 0).to(torch.int32), 0)
        out[r, :] = (torch.cumsum(size, 0) + used).to(torch.int32)


def _wide_seeds(spec: ConfigSpec) -> list[helion.Config]:
    """The seeds that name more threads than the default, as a search gets them."""
    return [
        seed
        for _flat, seed in spec.create_config_generation().seed_flat_config_pairs()
        if cast("int", seed.config.get("cute_fragment_threads", 0)) > 128
    ]


@pytest.mark.parametrize("rows", [None, 512])
def test_one_wide_block_starts_the_search(rows: int | None) -> None:
    shape = (2048,) if rows is None else (rows, 2048)
    counts = torch.ones((*shape, 4), dtype=torch.int32)
    args = counts, torch.empty(shape, dtype=torch.int32)
    with cpu_target():
        bound = cpu_bind(_offsets if rows is None else _offsets_per_row, args)
        # (As the bind left them: what a search starts from.)
        spec = bound.config_spec
        seeds = _wide_seeds(spec)
        if rows is not None:
            # (Many rows keep every multiprocessor busy with narrow CTAs.)
            assert not seeds
            return
        threads = [seed.config["cute_fragment_threads"] for seed in seeds]
        assert threads == [1024, 512, 256]
        assert seeds[0].config["cute_fragment_warp_scan"] is True
        code = bound.to_code(spec.normalized_config(seeds[0]))
        assert "block=(1024, 1, 1)" in code
        # A kernel that runs untuned keeps its default.
        assert "block=(128, 1, 1)" in bound.to_code(spec.default_config())


@helion.kernel(backend="cute", static_shapes=True)
def _ranks(keys: torch.Tensor, out: torch.Tensor) -> None:
    for _ in hl.grid(1):
        out[:] = (keys[None, :] < keys[:, None]).sum(1, dtype=torch.int32)


def test_the_warps_share_the_sums() -> None:
    args = torch.ones(64, dtype=torch.int32), torch.empty(64, dtype=torch.int32)
    with cpu_target():
        bound = cpu_bind(_ranks, args)
        wide = _wide_seeds(bound.config_spec)
        assert wide[0].config["cute_fragment_reduction"] == "warp"
        bound.to_code(bound.config_spec.normalized_config(wide[0]))


@helion.kernel(backend="cute", static_shapes=True)
def _sums(x: torch.Tensor, out: torch.Tensor) -> None:
    for _ in hl.grid(1):
        out[:] = torch.cumsum(x[:] + 1, 0)


@pytest.mark.parametrize("size", [1024, 1025])
def test_a_scan_that_warps_cannot_share_keeps_its_own_way(size: int) -> None:
    """Warps share a floating-point scan of at most 1024 elements."""
    args = torch.ones(size), torch.empty(size)
    with cpu_target():
        bound = cpu_bind(_sums, args)
        wide = _wide_seeds(bound.config_spec)
        assert wide[0].config["cute_fragment_threads"] == 1024
        assert wide[0].config.get("cute_fragment_warp_scan", False) == (size == 1024)
        code = bound.to_code(bound.config_spec.normalized_config(wide[0]))
        assert "block=(1024, 1, 1)" in code


@helion.kernel(backend="cute", static_shapes=True)
def _two_launches(x: torch.Tensor, between: torch.Tensor, out: torch.Tensor) -> None:
    for _ in hl.grid(1):
        between[:] = torch.cumsum(x[:] + 1, 0, dtype=torch.int32)
    hl.barrier()
    for _ in hl.grid(1):
        out[:] = torch.cumsum(between[:] + 1, 0, dtype=torch.int32)


def test_several_launches_get_no_wide_block() -> None:
    args = [torch.ones(64, dtype=torch.int32) for _ in range(3)]
    with cpu_target():
        spec = cpu_bind(_two_launches, tuple(args)).config_spec
    assert len(spec.cute_fragment_thread_root_ids) == 2
    assert "cute_fragment_wide_cta" not in spec.autotuner_heuristics


@helion.kernel(backend="cute", static_shapes=True)
def _sums_of_tiles(x: torch.Tensor, out: torch.Tensor) -> None:
    for _ in hl.grid(1):
        for t in hl.tile(x.size(0)):
            out[t] = torch.cumsum(x[t] + 1, 0)


def test_a_scan_over_a_tile_of_the_block_has_seeds() -> None:
    with cpu_target():
        bound = cpu_bind(_sums_of_tiles, (torch.ones(256), torch.empty(256)))
        spec = bound.config_spec
        assert spec.cute_fragment_thread_root_ids
        wide = _wide_seeds(spec)
        assert wide[0].config["cute_fragment_threads"] == 1024
        bound.to_code(spec.normalized_config(wide[0]))
