"""Batched products with one column (or one row), written as a sum of ``hl.dot``: the tile
that the register products (``cute_mma_dag``) give an axis of one element."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion.exc import InvalidConfig
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["cute"]),
    skipIfRefEagerMark("starting configs need the compiled path"),
]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _batched(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for b, i, j in hl.tile(out.shape):
        acc = hl.zeros([b, i, j], dtype=torch.float32)
        for k in hl.tile(x.size(2)):
            acc = acc + hl.dot(x[b, i, k], w[b, j, k].mT)
        out[b, i, j] = acc.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_of_the_rows(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        out[j] = (hl.dot(x[i, :], w[:, j]) + 1.0).sum(dim=0)


def _bind(batch: int, m: int, k: int, n: int) -> BoundKernel:
    x = torch.empty(batch, m, k, dtype=torch.bfloat16)
    w = torch.empty(batch, n, k, dtype=torch.bfloat16)
    return _batched._bind_isolated((x, w, torch.empty(batch, m, n, dtype=x.dtype)))


@pytest.mark.parametrize(
    ("shape", "axis"),
    [((2, 33, 512, 1), 2), ((5, 17, 256, 1), 2), ((2, 1, 512, 100), 1)],
)
def test_an_axis_of_one_element_is_counted_at_its_tile(
    shape: tuple[int, int, int, int], axis: int
) -> None:
    """The frontend tiles one element by one under every config, and a multiplication
    computes it with 16 rows or 8 columns: the warps have to fit into those."""
    with gb300_target():
        bound = _bind(*shape)
        spec = bound.config_spec
        seeds = [
            seed
            for seed in spec.compiler_seed_configs
            if seed.config.get("cute_mma_dag") == "warp"
        ]
        assert seeds
        assert {seed.config["block_sizes"][axis] for seed in seeds} == {1}
        default = spec.default_config()
        assert default.config["cute_mma_dag"] == "warp"
        for config in (default, seeds[-1]):
            assert "_helion_mma_dag" in bound.to_code(spec.normalized_config(config))
        # A fragment of 64 x 8 (or 16 x 32) has four 16 x 8 atoms, too few for eight warps
        # whatever block size a config gives the axis. The search repairs such a config to
        # one that renders.
        for size, stages in ((16, 1), (16, 2), (1, 1)):
            blocks = [1, 64, 32, 32]
            blocks[axis] = size
            config = helion.Config(
                block_sizes=blocks,
                cute_mma_dag="warp",
                cute_mma_dag_warps=8,
                cute_mma_dag_stages=stages,
            )
            with pytest.raises(InvalidConfig, match="8 warps cannot tile"):
                spec.normalized_config(config)
            repaired = dict(config.config)
            spec.normalize(repaired, _fix_invalid=True)
            assert repaired["cute_mma_dag"] == "warp"
            assert "_helion_mma_dag" in bound.to_code(helion.Config(**repaired))


def test_a_row_that_is_summed_keeps_its_starting_configs() -> None:
    """The ranking of the tiles lays out fragments of 16 rows, not of one."""
    with gb300_target():
        spec = _sum_of_the_rows._bind_isolated(
            (
                torch.empty(1, 64, dtype=torch.bfloat16),
                torch.empty(64, 2**16, dtype=torch.bfloat16),
                torch.empty(2**16),
            )
        ).config_spec
        assert spec.cute_mma_dag_facts is not None
        assert spec.cute_mma_dag_facts.axes[0].fixed == 1
        assert any(
            seed.config.get("cute_mma_dag") == "warp"
            for seed in spec.compiler_seed_configs
        )


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(("m", "n"), [(33, 1), (1, 33)])
def test_the_starting_config_computes_one_column_or_row(m: int, n: int) -> None:
    generator = torch.Generator("cpu").manual_seed(m)
    x = torch.randn(2, m, 512, generator=generator).to(torch.bfloat16).cuda()
    w = torch.randn(2, n, 512, generator=generator).to(torch.bfloat16).cuda()
    out = torch.empty(2, m, n, dtype=x.dtype, device=x.device)
    _batched(x, w, out)
    want = x.double() @ w.double().mT
    torch.testing.assert_close(
        out.double(), want, rtol=1e-2, atol=1e-2 * float(want.abs().max())
    )
