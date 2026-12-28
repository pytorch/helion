"""The scalar matmul lowerings of the CuTe backend refuse a K axis that a
config splits across synthetic lanes where they cannot read the whole K
again in every thread: ``torch.mm`` and ``torch.addmm`` over a full slice
without a static K, and the ``baddbmm`` that collapses its N axis, with or
without one.  Renders on the CPU; nothing is launched."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only

REFUSAL = "cannot reduce a K axis split across synthetic lanes"


def _full_slice_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    n = b.size(1)
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = torch.mm(a[tile_m, :], b[:, tile_n])
    return out


def _full_slice_addmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    n = b.size(1)
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=a.dtype)
        out[tile_m, tile_n] = torch.addmm(acc, a[tile_m, :], b[:, tile_n])
    return out


def _collapsed_baddbmm(q: torch.Tensor) -> torch.Tensor:
    """``attn[b, c, n]`` summed over ``n``: the N axis of the ``baddbmm``
    collapses, and its K is the full slice along the last dim of ``q``."""
    channels = q.size(2)
    out = torch.empty([q.size(1), channels], dtype=torch.float32, device=q.device)
    for tile_b in hl.tile(q.size(1)):
        attn = hl.zeros([tile_b, channels, channels], dtype=torch.float32)
        for step in hl.tile(q.size(0), block_size=1):
            qt = q[step.begin, tile_b, :, :]
            attn = torch.baddbmm(attn, qt, qt.transpose(-2, -1))
        out[tile_b, :] = attn.sum(-1)
    return out


def _render(
    fn: Callable[..., torch.Tensor],
    inputs: tuple[torch.Tensor, ...],
    *,
    static_shapes: bool,
    **config: object,
) -> str:
    with (
        mock_cuda_unavailable(),
        patch("torch.cuda._lazy_init", side_effect=AssertionError("GPU forbidden")),
    ):
        kernel = helion.kernel(
            fn,
            backend="cute",
            static_shapes=static_shapes,
            autotune_effort="none",
            dot_precision="ieee",
        )
        bound = cpu_bind(kernel, inputs)
        defaults = bound.config_spec.default_config().config
        return bound.to_code(helion.Config(**{**defaults, **config}))


@pytest.mark.parametrize("matmul", [_full_slice_mm, _full_slice_addmm])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_a_matmul_over_a_dynamic_k_on_synthetic_lanes_is_refused(
    matmul: Callable[..., torch.Tensor], dtype: torch.dtype
) -> None:
    """K (64) on one thread and 64 synthetic lanes.  With a static K each
    thread folds the whole K; without one the fold has no extent to read
    again, and the scalar matmul ran once per lane, each trip storing one
    element's product where the sum belongs (64 ones gave 1): refused, as
    ``hl.dot`` is."""
    inputs = (torch.ones((130, 64), dtype=dtype), torch.ones((64, 70), dtype=dtype))
    config = {
        "block_sizes": [64, 32],
        "num_threads": [4, 32, 1],
        "cute_vector_widths": [1, 1, 1],
        "cute_collective_mma": False,
    }
    assert (
        _render(matmul, inputs, static_shapes=True, **config).count("_cute_fold_dot(")
        == 1
    )
    with pytest.raises(exc.BackendUnsupported, match=REFUSAL):
        _render(matmul, inputs, static_shapes=False, **config)


@pytest.mark.parametrize("threads", [1, 4])
def test_a_collapsed_baddbmm_over_k_on_synthetic_lanes_is_refused(threads: int) -> None:
    """The N-collapse sums each K element across the threads of K and came
    ahead of the fold: with K (64) on fewer threads than elements its
    statements ran once per synthetic lane, and each trip stored the sum
    over N of one lane's products (2 * 16 where 2 * 16 * 64 is due, for
    ones).  Refused, with a static K too; K on a thread an element reduces
    across the threads as before."""
    q = torch.ones(2, 8, 16, 64)
    with pytest.raises(exc.BackendUnsupported, match="not a serial lane loop"):
        _render(
            _collapsed_baddbmm, (q,), static_shapes=True, num_threads=[1, 16, threads]
        )
    whole = _render(
        _collapsed_baddbmm, (q,), static_shapes=True, num_threads=[1, 16, 64]
    )
    assert "dot_n_acc" in whole and "for synthetic_lane" not in whole
