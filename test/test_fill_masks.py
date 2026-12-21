"""The masks the device IR keeps before a reduction over a fill
(``fill_value.fill_masked_value``), counted in kernels bound on CPU.

A reduction over a tile needs no mask where the lanes past the tile's
extent hold its identity.  The mask analysis knows what a fill's lanes hold
only for a number that the fill's dtype holds exactly: a number that the
dtype rounds, wraps or truncates, a NaN and -0.0 leave the mask in place.
test_masking.py runs such kernels and checks their values.
"""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl
from helion.language._tracing_ops import _mask_to

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton", "cute"]),
    skipIfRefEagerMark("inspects the device IR; ref mode has none"),
]


def _masks(kernel: helion.Kernel, *args: object) -> int:
    """The number of ``_mask_to`` nodes in the device IR of ``kernel``
    bound for ``args`` on CPU."""
    with cpu_render_target():
        bound = cpu_bind(kernel, args)
    return sum(
        len(info.graph.find_nodes(op="call_function", target=_mask_to))
        for info in bound.host_function.device_ir.graphs
    )


@helion.kernel(static_shapes=True, autotune_effort="none")
def not_held(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Sums over a fill less its number, a row each, in a tile of the three
    elements of ``x`` that a block of four holds: 2049 and 0.1."""
    for tile in hl.tile(x.size(0), block_size=4):
        out[0, tile] = (torch.full_like(x[tile], 2049).float() - 2049).sum()
        out[1, tile] = (hl.full([tile], 0.1, dtype=x.dtype).float() - 0.1).sum()
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def held(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """The same sums with numbers that every dtype tried holds: 3 and 0."""
    for tile in hl.tile(x.size(0), block_size=4):
        out[0, tile] = (torch.full_like(x[tile], 3).float() - 3).sum()
        out[1, tile] = hl.zeros([tile], dtype=x.dtype).float().sum()
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def not_a_number(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0), block_size=4):
        out[tile] = (torch.full_like(x[tile], float("nan")).float() * 2).sum()
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def negative_zero(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0), block_size=4):
        out[tile] = torch.full_like(x[tile], -0.0).float().sum()
    return out


# The dtype of the fill, and how many of the two sums of ``not_held`` keep
# their mask: float32 holds 2049 and an int32 fill of 2049 holds it too.
_NOT_HELD = [
    (torch.float16, 2),
    (torch.bfloat16, 2),
    (torch.float32, 1),
    (torch.int32, 1),
]


@pytest.mark.parametrize(("dtype", "masks"), _NOT_HELD, ids=lambda case: str(case))
def test_a_sum_over_a_fill_that_the_dtype_does_not_hold_keeps_its_mask(
    dtype: torch.dtype, masks: int
) -> None:
    out = torch.zeros((2, 3), dtype=torch.float32)
    assert _masks(not_held, torch.zeros(3, dtype=dtype), out) == masks


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.int32])
def test_a_sum_over_a_fill_that_the_dtype_holds_needs_no_mask(
    dtype: torch.dtype,
) -> None:
    out = torch.zeros((2, 3), dtype=torch.float32)
    assert _masks(held, torch.zeros(3, dtype=dtype), out) == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_a_sum_over_a_fill_of_a_nan_binds_and_keeps_its_mask(
    dtype: torch.dtype,
) -> None:
    """The analysis cannot compare a NaN (``TypeError: Could not compare
    nan <= nan``): the fill's lanes are not known to it."""
    out = torch.zeros(3, dtype=torch.float32)
    assert _masks(not_a_number, torch.zeros(3, dtype=dtype), out) == 1


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_a_sum_over_a_fill_of_negative_zero_keeps_its_mask(
    dtype: torch.dtype,
) -> None:
    """A masked lane of a sum holds +0.0; a lane of -0.0 in its place makes
    the sum of a tile of -0.0 a -0.0."""
    out = torch.zeros(3, dtype=torch.float32)
    assert _masks(negative_zero, torch.zeros(3, dtype=dtype), out) == 1
