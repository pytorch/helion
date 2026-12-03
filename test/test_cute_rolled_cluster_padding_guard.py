from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import sympy

import helion
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute.reduction_emitter import CuteLoopedReductionEmitter
from helion._compiler.reduction_strategy import LoopedReductionStrategy

pytestmark = pytest.mark.cpu_only


def _planned_strategy(numel: sympy.Expr, extent: int, chunk: int, cluster: int) -> Any:
    """The rolled reduction's strategy after the cluster split was decided
    for a row of ``numel`` elements (``extent`` of them: the integer itself,
    or the hint a dynamic extent is keyed to) rolled in chunks of ``chunk``."""

    def hint(expr: sympy.Expr) -> int:
        return int(expr.subs(dict.fromkeys(expr.free_symbols, extent)))

    env = SimpleNamespace(
        backend=SimpleNamespace(name="cute"),
        shape_env=SimpleNamespace(size_hint=hint),
        block_sizes=[SimpleNamespace(numel=numel)],
        config_spec=SimpleNamespace(cute_indexed_reduction_block_ids=set()),
        specialize_expr=lambda expr: expr,
        specialized_multiple=lambda expr, multiple: hint(expr) % multiple == 0,
    )
    fn = SimpleNamespace(
        config=helion.Config(cute_cluster_n=cluster),
        cute_state=SimpleNamespace(lanes=SimpleNamespace(simt_cluster_n=1)),
    )
    strategy: Any = object.__new__(LoopedReductionStrategy)
    strategy._fn = lambda: fn
    strategy.block_ids = [0]
    strategy._thread_count = 128
    strategy._loop_block_size = chunk
    strategy._mask_var = "mask_0"
    strategy._cute_reduction_vec_width = 1
    strategy._cute_rolled_cluster_n = 1
    strategy._cute_rolled_cluster_slice_len = 0
    strategy._cute_rolled_cluster_checked = False
    state = SimpleNamespace(
        codegen=SimpleNamespace(
            current_grid_state=SimpleNamespace(thread_axis_sizes={}, lane_loops=[])
        )
    )
    with (
        patch.object(CompileEnvironment, "current", return_value=env),
        # Nothing here races: the test is about the bounds.
        patch(
            "helion._compiler.cute.reduction_emitter.cluster_split_races",
            return_value=False,
        ),
    ):
        CuteLoopedReductionEmitter(strategy)._maybe_apply_cute_rolled_cluster(state)
    return strategy


@pytest.mark.parametrize(
    "extent,chunk,cluster,expected_cluster",
    [
        (7168, 1024, 8, 8),
        (8196, 2048, 2, 2),
        (2**31 - 2049, 1024, 2, 2),
        (2**31 - 1, 1024, 2, 1),
        (1024, 2**28, 8, 1),
    ],
)
def test_static_padded_cluster_bounds_fit_int32(
    extent: int, chunk: int, cluster: int, expected_cluster: int
) -> None:
    strategy = _planned_strategy(sympy.Integer(extent), extent, chunk, cluster)
    assert strategy._cute_rolled_cluster_n == expected_cluster
    if expected_cluster > 1:
        assert strategy._cute_rolled_cluster_slice_len * cluster <= 2**31 - 1
    else:
        assert strategy._cute_rolled_cluster_slice_len == 0
    assert strategy._mask_var == "mask_0"


@pytest.mark.parametrize(
    "extent,chunk,cluster,expected_cluster",
    [
        (8192, 1024, 2, 2),
        (2**31 - 2048, 1024, 2, 2),
        # Not a whole number of chunks per CTA: a dynamic extent is not padded.
        (7168, 1024, 8, 1),
    ],
)
def test_dynamic_cluster_slices_are_exact(
    extent: int, chunk: int, cluster: int, expected_cluster: int
) -> None:
    """A dynamic extent, keyed to its hint by the input-metadata guard, is
    split into exact slices or not at all."""
    numel = sympy.Symbol("n", integer=True, positive=True)
    strategy = _planned_strategy(numel, extent, chunk, cluster)
    assert strategy._cute_rolled_cluster_n == expected_cluster
    if expected_cluster > 1:
        assert strategy._cute_rolled_cluster_slice_len * cluster == extent
        # Exact slices cover the row: the roll needs no mask.
        assert strategy._mask_var is None
    else:
        assert strategy._cute_rolled_cluster_slice_len == 0
        assert strategy._mask_var == "mask_0"


@pytest.mark.parametrize(
    "dynamic,extent,cluster",
    [
        # Split exactly, the last rank's exclusive stop is the extent itself:
        # 2**31 wraps to a negative Int32 and that CTA would skip its slice.
        (True, 2**31, 2),
        (True, 2**32, 4),
        (False, 2**31, 2),
    ],
)
def test_extent_past_int32_refuses_the_cluster_split(
    dynamic: bool, extent: int, cluster: int
) -> None:
    """A row longer than Int32, which a 64-bit index type admits, has no
    Int32 slice bounds: the config is refused, where the split of a dynamic
    row was taken with a last CTA that reduced nothing."""
    numel = (
        sympy.Symbol("n", integer=True, positive=True)
        if dynamic
        else sympy.Integer(extent)
    )
    with pytest.raises(
        helion.exc.BackendUnsupported, match="slice bounds exceed Int32"
    ):
        _planned_strategy(numel, extent, 1024, cluster)
