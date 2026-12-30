"""The masks that ``hl.dot`` operands keep past a partial K tile, counted in
code generated on CPU.

The lanes past K are loaded as 0. The other operand's 0 cancels what a function
makes of that, unless it is inf or NaN. test_masking.py runs such kernels and
checks their values.
"""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl
from helion.runtime.settings import _get_backend

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton", "cute", "metal"]),
    skipIfRefEagerMark("inspects generated code; ref mode has none"),
]


def _code(kernel: helion.Kernel, k: int, **config: str) -> str:
    args = (torch.empty(32, k), torch.empty(k, 32))
    with cpu_render_target():
        return cpu_bind(kernel, args).to_code(
            helion.Config(block_sizes=[16, 16, 16], **config)
        )


def _masks(kernel: helion.Kernel, k: int) -> int:
    # Metal multiplies past K on the scalar contraction only.
    metal = _get_backend() == "metal"
    return _count_masks(
        _code(kernel, k, **({"metal_matmul": "scalar"} if metal else {}))
    )


def _count_masks(code: str) -> int:
    # With the dtype asserts a mask is assigned twice: _mask_to = tl.cast(_mask_to, ...)
    return len(
        set(re.findall(r"^ *((?:_mask_to|_mask_select)\w*) = ", code, re.MULTILINE))
    )


@helion.kernel(static_shapes=True, autotune_effort="none")
def not_finite(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Eight products with an operand that may be inf or NaN past K."""
    m, k = x.size()
    n = w.size(1)
    out = torch.empty([8, m, n], device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        logs = hl.zeros([tile_m, tile_n])
        left = hl.zeros([tile_n, tile_m])
        inverses = hl.zeros([tile_m, tile_n])
        filled = hl.zeros([tile_m, tile_n])
        flushed = hl.zeros([tile_m, tile_n])
        shares = hl.zeros([tile_m, tile_n])
        overflown = hl.zeros([tile_m, tile_n])
        rounded = hl.zeros([tile_m, tile_n])
        first = x[tile_m, 0]
        for tile_k in hl.tile(k):
            a, b = x[tile_m, tile_k], w[tile_k, tile_n]
            logs = hl.dot(a, torch.log(b), acc=logs)
            left = hl.dot(torch.log(b).T, a.T, acc=left)
            inverses = hl.dot(a, 1.0 / b, acc=inverses)
            filled = hl.dot(a, torch.where(b > 0, b, float("inf")), acc=filled)
            # A device that flushes exp(-100), a subnormal number, takes log(0).
            flushed = hl.dot(a, torch.log(torch.exp(b - 100.0)), acc=flushed)
            shares = hl.dot(torch.exp(a - first[:, None]), b, acc=shares)
            # exp(100) is finite in Python and inf in fp32, and inf * 0 is NaN.
            overflown = hl.dot(a, torch.exp(b + 100.0) * b, acc=overflown)
            # In fp32, 1 - 0.99999999 is 0, and 0 / 0 is NaN.
            rounded = hl.dot(a, b / (b + 1.0 - 0.99999999), acc=rounded)
        out[0, tile_m, tile_n] = logs
        out[1, tile_m, tile_n] = left.T
        out[2, tile_m, tile_n] = inverses
        out[3, tile_m, tile_n] = filled
        out[4, tile_m, tile_n] = flushed
        out[5, tile_m, tile_n] = shares
        out[6, tile_m, tile_n] = overflown
        out[7, tile_m, tile_n] = rounded
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def finite(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Products whose operands are finite past K: 0, 1, 0.5 and 2**63."""
    m, k = x.size()
    n = w.size(1)
    out = torch.empty([4, m, n], device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        loaded = hl.zeros([tile_m, tile_n])
        exps = hl.zeros([tile_m, tile_n])
        halves = hl.zeros([tile_m, tile_n])
        filled = hl.zeros([tile_m, tile_n])
        for tile_k in hl.tile(k):
            a, b = x[tile_m, tile_k], w[tile_k, tile_n]
            loaded = hl.dot(a, b, acc=loaded)
            exps = hl.dot(a, torch.exp(b), acc=exps)
            halves = hl.dot(a, torch.sigmoid(b), acc=halves)
            large = hl.full([tile_k, tile_n], 2**63, dtype=torch.float32)
            filled = hl.dot(a, large, acc=filled)
        out[0, tile_m, tile_n] = loaded
        out[1, tile_m, tile_n] = exps
        out[2, tile_m, tile_n] = halves
        out[3, tile_m, tile_n] = filled
    return out


def test_a_dot_masks_an_operand_that_may_not_be_finite_past_k() -> None:
    assert _masks(not_finite, 40) == 8
    # K fills its tiles.
    assert _masks(not_finite, 32) == 0


@helion.kernel(static_shapes=True, autotune_effort="none")
def overflown_sum(x: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    out = torch.empty([m], device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m])
        for tile_k in hl.tile(k):
            a = x[tile_m, tile_k]
            acc = acc + (torch.exp(a + 100.0) * a).sum(-1)
        out[tile_m] = acc
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def fused_sum(x: torch.Tensor) -> torch.Tensor:
    """1 past K if (0 + c) * c - d is a fused multiply-add, and 0 if it is not."""
    m, k = x.size()
    out = torch.empty([m], device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m])
        for tile_k in hl.tile(k):
            root = x[tile_m, tile_k] + (1 + 2.0**-23)
            rest = root * (1 + 2.0**-23) - (1 + 2.0**-22)
            acc = acc + (rest * 2.0**46).sum(-1)
        out[tile_m] = acc
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def sum_of_products(x: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    out = torch.empty([m], device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m])
        for tile_k in hl.tile(k):
            row = x[tile_m, tile_k]
            acc = acc + (row * torch.exp(row - 1.0)).sum(-1)
        out[tile_m] = acc
    return out


@pytest.mark.parametrize(
    ("kernel", "dtype", "masks"),
    [
        (overflown_sum, torch.float32, 1),
        (fused_sum, torch.float32, 1),
        # exp(-1) is another number in bf16. The product is 0 with either.
        (sum_of_products, torch.float32, 0),
        (sum_of_products, torch.bfloat16, 0),
    ],
)
def test_a_sum_masks_a_row_that_may_not_be_zero_past_k(
    kernel: helion.Kernel, dtype: torch.dtype, masks: int
) -> None:
    with cpu_render_target():
        code = cpu_bind(kernel, (torch.empty(32, 40, dtype=dtype),)).to_code(
            helion.Config(block_sizes=[16, 16])
        )
    assert _count_masks(code) == masks


def test_a_dot_does_not_mask_a_finite_operand() -> None:
    assert _masks(finite, 40) == 0


@helion.kernel(static_shapes=True, autotune_effort="none")
def not_finite_in_a_later_pass(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """exp(0) is 1 past K in the first pass, and exp(100) is inf in the second one."""
    out = torch.empty([x.size(0), w.size(1)], device=x.device)
    for tile_m, tile_n in hl.tile(out.size()):
        acc = hl.zeros([tile_m, tile_n])
        for tile_k in hl.tile(x.size(1)):
            a, b = x[tile_m, tile_k], w[tile_k, tile_n]
            step = hl.full([], 0, dtype=torch.int32)
            while step < 2:
                acc = hl.dot(torch.exp(a), b, acc=acc)
                a = a + 100.0
                step = step + 1
        out[tile_m, tile_n] = acc
    return out


@onlyBackends(["triton"])  # CuTe takes no product in a while loop.
def test_a_dot_masks_an_operand_that_a_while_loop_changes() -> None:
    # Of both operands: main masks the unchanged one, too, a carry of the loop.
    assert _masks(not_finite_in_a_later_pass, k=40) == 2


@onlyBackends(["metal"])
def test_metal_mpp_ops_take_the_bare_operands() -> None:
    # An MPP op reads its K tile up to the live length, so it needs no mask.
    code = _code(not_finite, 40, metal_matmul="mpp")
    assert code.count(" = _helion_mpp_run(") == 8
    assert "_mask_to" not in code


@helion.kernel(static_shapes=True, autotune_effort="none")
def bytes_as_floats(
    a: torch.Tensor, a_scale: torch.Tensor, w: torch.Tensor, w_scale: torch.Tensor
) -> torch.Tensor:
    m, k = a.size()
    n = w.size(1)
    out = torch.empty([m, n], device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n])
        for tile_k in hl.tile(k):
            groups = hl.arange(tile_k.begin // 32, tile_k.begin // 32 + 2)
            acc = hl.dot_scaled(
                a[tile_m, tile_k],
                a_scale[tile_m, groups],
                "e5m2",
                124 - w[tile_k, tile_n],
                w_scale[tile_n, groups],
                "e5m2",
                acc=acc,
            )
        out[tile_m, tile_n] = acc
    return out


@onlyBackends(["triton"])
def test_a_scaled_dot_masks_bytes_that_are_not_zero_past_k() -> None:
    # The byte 124 past K is the inf of e5m2.
    byte = {"dtype": torch.uint8}
    args = (
        torch.empty(64, 96, **byte),
        torch.empty(64, 3, **byte),
        torch.empty(96, 64, **byte),
        torch.empty(64, 3, **byte),
    )
    with cpu_render_target():
        code = cpu_bind(bytes_as_floats, args).to_code(
            helion.Config(block_sizes=[32, 32, 64])
        )
    assert _count_masks(code) == 1
