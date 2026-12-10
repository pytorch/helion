"""The collective for a reduction whose operand is the same along the thread
axes below the reduced one (``reduction.uniform_below``, ``group_uniform_*``
in ``msl_reduction.UNIFORM_PREAMBLE``): which reductions take it, and that
kernels without one keep their MSL.  Numerics on an Apple GPU:
``test_metal_uniform_reduction_mps.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.metal import reduction
from helion._compiler.metal.msl_reduction import UNIFORM_PREAMBLE
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.metal import render_msl
from helion._testing.metal_uniform import column_sums
from helion._testing.metal_uniform import sums_in_loop
from helion._testing.metal_uniform import two_axis
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


@pytest.fixture(autouse=True)
def _no_cuda_work() -> Iterator[None]:
    with forbid_cuda_work():
        yield


# A deferred FP32 sum keeps its rounding residual (``group_sum_compensated``,
# which has no uniform form) unless fast_math is on.
sums_in_loop_fast = helion.kernel(
    sums_in_loop.fn, backend="metal", static_shapes=True, fast_math=True
)


def _calls(msl: str, name: str) -> int:
    return msl.count(f"helion_red::{name}(")


@pytest.mark.parametrize("op", ["sum", "amax", "amin", "prod"])
def test_second_stage_of_a_two_axis_reduction_folds_one_copy_per_run(op: str) -> None:
    """``x[tm, tg, :]`` reduced over its lanes (axis 0), then over the groups
    (axis 1): the second stage reduces a value with no dim on axis 0, which
    takes ``group_uniform_*``; the first stays an ordinary collective."""
    msl = render_msl(
        two_axis,
        (torch.randn(4, 26, 32), op),
        helion.Config(block_sizes=[32], num_warps=32),
    )
    name = {"sum": "sum", "amax": "max", "amin": "min", "prod": "prod"}[op]
    assert _calls(msl, f"group_{name}") == 1
    assert _calls(msl, f"group_uniform_{name}") == 1
    assert "HELION_UNIFORM_REDUCE" in msl


def test_group_within_one_simd_group_keeps_the_strided_butterfly() -> None:
    """Four groups of four lanes: the whole reduction lies in one SIMD group,
    where the strided collective's butterfly folds one copy per run already,
    so ``metal_jit`` keeps the plain collective and adds no uniform helper."""
    msl = render_msl(
        two_axis,
        (torch.randn(4, 4, 4), "sum"),
        helion.Config(block_sizes=[4], num_warps=1),
    )
    assert _calls(msl, "group_sum") == 2
    assert "group_uniform_" not in msl
    assert "HELION_UNIFORM_REDUCE" not in msl


@pytest.mark.parametrize(
    ("kernel", "args", "config"),
    [
        (
            sums_in_loop_fast,
            (torch.randn(37, 300, 16),),
            helion.Config(block_sizes=[1, 32], num_threads=[1, 32], num_warps=16),
        ),
        (
            two_axis,
            (torch.randn(4, 26, 32), "sum"),
            helion.Config(block_sizes=[32], num_warps=32),
        ),
    ],
)
def test_uniform_sites_only_rename_their_calls(
    kernel: helion.Kernel,
    args: tuple[object, ...],
    config: helion.Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The passes that match ``group_*`` by name (sums deferred out of a
    loop, the online softmax fold) run before ``metal_jit`` names a site's
    uniform collective, so they rewrite the kernel as they would without it:
    the MSL differs from the one rendered with no site marked uniform only in
    the renamed calls and the uniform helpers.  ``sums_in_loop`` adds a
    two-axis sum to a loop-carried accumulator, under fast_math, where the
    sum deferred out of its loop keeps no residual."""
    msl = render_msl(kernel, args, config)
    assert "group_uniform_sum(" in msl
    monkeypatch.setattr(reduction, "uniform_below", lambda *_: False)
    plain = render_msl(kernel, args, config)
    assert "group_uniform_" not in plain
    renamed = msl.replace(f"\n\n{UNIFORM_PREAMBLE}", "").replace(
        "group_uniform_", "group_"
    )
    assert renamed == plain


def test_reduction_of_values_that_differ_along_a_lower_axis_stays_strided() -> None:
    """Summing over the groups (axis 1) a value that keeps its lanes (axis 0):
    every lane reduces its own column, so the strided collective stays and no
    uniform helper is emitted."""
    msl = render_msl(
        column_sums,
        (torch.randn(4, 26, 32),),
        helion.Config(block_sizes=[32], num_warps=32),
    )
    assert _calls(msl, "group_sum") == 1
    assert "group_uniform_" not in msl
    assert "HELION_UNIFORM_REDUCE" not in msl


def test_row_reduction_on_one_axis_has_no_uniform_helpers() -> None:
    """A lane-walk row sum reduces on axis 0, where every collective is an
    ordinary one: its MSL carries none of the uniform helpers."""

    @helion.kernel(backend="metal", static_shapes=True)
    def row_sum(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
        for rows in hl.tile(x.size(0)):
            out[rows] = x[rows, :].to(torch.float32).sum(-1)
        return out

    msl = render_msl(
        row_sum,
        (torch.randn(8, 6656),),
        helion.Config(block_sizes=[1], num_warps=32, reduction_loops=[None]),
    )
    assert "group_uniform_" not in msl
    assert "HELION_UNIFORM_REDUCE" not in msl
