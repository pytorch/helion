"""CPU code generation for the additive Metal partial-reduction seed."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.metal.partial_reduction_heuristic import (
    MetalThreadedPartialReductionHeuristic,
)
from helion._compiler.metal.strided_reduction_heuristic import (
    MetalStridedReductionHeuristic,
)
from helion._testing import skipUnlessBackends
from helion._testing.metal import heuristic_seeds
from helion._testing.metal import render_msl
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


@helion.kernel(backend="metal", static_shapes=True)
def partials(x: torch.Tensor, out: torch.Tensor, take_max: hl.constexpr) -> None:
    m, n, k = x.shape
    for row, col in hl.tile([m, k]):
        acc = hl.zeros([row, col], dtype=torch.float32)
        for red in hl.tile(n):
            xs = x[row, red, col].float()
            if take_max:
                acc = acc + xs.amax(1)
            else:
                acc = acc + xs.sum(1)
        out[row, col] = acc


def test_threads_long_partial_pass_beside_the_column_default() -> None:
    x = torch.empty(65, 1089, 128, dtype=torch.bfloat16)
    out = torch.empty(65, 128)
    args = (x, out, False)
    bound = partials.bind(args)
    spec = bound.config_spec
    assert MetalThreadedPartialReductionHeuristic.name in spec.autotuner_heuristics
    reference = spec.autotune_reference_config()
    (seed,) = heuristic_seeds(MetalThreadedPartialReductionHeuristic, bound)
    # Beside the coalesced column layouts, the first of which is the default.
    columns = heuristic_seeds(MetalStridedReductionHeuristic, bound)
    assert spec.compiler_seed_configs == [*columns, seed]
    assert spec.compiler_default_config == columns[0]
    assert seed.config == reference.config | {
        "block_sizes": [16, 16, 8],
        "num_threads": [1, 0, 0],
    }
    msl = render_msl(partials, args, seed)
    assert "required_threads_per_threadgroup(8, 16, 1)" in msl
    assert "helion_red::group_sum_compensated" in msl[msl.index("kernel void") :]


@pytest.mark.parametrize(
    "variation", ["short", "strided_store", "max", "fast_math", "dynamic"]
)
def test_partial_seed_declines_other_topologies(variation: str) -> None:
    x = torch.empty(65, 63 if variation == "short" else 1089, 128, dtype=torch.bfloat16)
    out = (
        torch.empty(128, 65).T if variation == "strided_store" else torch.empty(65, 128)
    )
    kernel = partials
    if variation in ("fast_math", "dynamic"):
        kernel = helion.kernel(
            partials.fn,
            backend="metal",
            static_shapes=variation != "dynamic",
            fast_math=variation == "fast_math",
        )
    bound = kernel.bind((x, out, variation == "max"))
    assert (
        MetalThreadedPartialReductionHeuristic.name
        not in bound.config_spec.autotuner_heuristics
    )
