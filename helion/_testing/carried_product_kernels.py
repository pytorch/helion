"""Kernels with an fp32 product, an addition that reads its name, and a
device loop that carries the product's variable, with their torch
references.  The CuTe backend contracts a product into the addition that
reads it: the variable has to keep the product for what reads it next (the
code after the loop, the loop's next iteration), and an addition behind a
loop that binds the variable anew reads the loop's value, not the product.
Shared by ``test_cute_fuse_fma_carries.py`` (the generated code) and
``test_cute_pointwise_vec.py`` (the results on a GPU).
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import NamedTuple

import torch

import helion
from helion import exc
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

# The default config; ``exp`` and ``tanh`` are here to give the products
# fp32 operands, not to be approximated.
_kernel = helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[exc.FastMathUnused],
)


@_kernel
def scaled_row_minimum(x: torch.Tensor) -> torch.Tensor:
    """The minimum of the tiles so far, scaled: read by one addition of the
    tile loop and by the store after it."""
    m, n = x.size()
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        low = hl.full([tile_m], float("inf"), dtype=torch.float32)
        other = hl.zeros([tile_m], dtype=torch.float32)
        last = hl.full([tile_m], 100.0, dtype=torch.float32)
        for tile_n in hl.tile(n):
            low = torch.minimum(low, torch.amin(x[tile_m, tile_n], dim=-1))
            last = low * 0.01
            other = last + 0.5
        out[tile_m] = other * 1000.0 + last
    return out


def _scaled_row_minimum(x: torch.Tensor) -> torch.Tensor:
    last = torch.amin(x, dim=-1) * 0.01
    return (last + 0.5) * 1000.0 + last


@_kernel
def power_series(x: torch.Tensor) -> torch.Tensor:
    """``r + r**2 + ...``: each term is the last one times ``r``, read by
    the sum and by the next iteration."""
    m, n = x.size()
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        r = torch.tanh(x[tile_m, 0])
        term = hl.full([tile_m], 1.0, dtype=torch.float32)
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for _ in hl.grid(n):
            term = term * r
            acc = acc + term
        out[tile_m] = acc
    return out


def _power_series(x: torch.Tensor) -> torch.Tensor:
    r = torch.tanh(x[:, 0])
    term = torch.ones_like(r)
    acc = torch.zeros_like(r)
    for _ in range(x.size(1)):
        term = term * r
        acc = acc + term
    return acc


@_kernel
def previous_column(x: torch.Tensor) -> torch.Tensor:
    """The product is read by one addition and, as the carried variable, by
    the next iteration only."""
    m, n = x.size()
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        other = hl.zeros([tile_m], dtype=torch.float32)
        last = hl.full([tile_m], 100.0, dtype=torch.float32)
        for j in hl.grid(n):
            acc = acc + last
            last = torch.exp(x[tile_m, j]) * 0.01
            other = last + 0.5
        out[tile_m] = acc + other
    return out


def _previous_column(x: torch.Tensor) -> torch.Tensor:
    scaled = torch.exp(x) * 0.01
    return 100.0 + scaled[:, :-1].sum(dim=-1) + scaled[:, -1] + 0.5


@_kernel
def read_in_a_branch(x: torch.Tensor) -> torch.Tensor:
    """The next iteration reads the product in one arm of a branch."""
    m, n = x.size()
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        other = hl.zeros([tile_m], dtype=torch.float32)
        last = hl.full([tile_m], 100.0, dtype=torch.float32)
        for j in hl.grid(n):
            if j > 1:
                acc = acc + last
            last = torch.exp(x[tile_m, j]) * 0.01
            other = last + 0.5
        out[tile_m] = acc + other
    return out


def _read_in_a_branch(x: torch.Tensor) -> torch.Tensor:
    scaled = torch.exp(x) * 0.01
    return scaled[:, 1:-1].sum(dim=-1) + scaled[:, -1] + 0.5


@_kernel
def while_loop(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        e = torch.exp(x[tile_m, 0])
        other = hl.zeros([tile_m], dtype=torch.float32)
        last = hl.full([tile_m], 100.0, dtype=torch.float32)
        steps = hl.full([], 0, dtype=torch.int32)
        while steps < 3:
            last = e * 0.01
            other = last + 0.5
            steps = steps + 1
        out[tile_m] = other * 1000.0 + last
    return out


def _first_column(x: torch.Tensor) -> torch.Tensor:
    last = torch.exp(x[:, 0]) * 0.01
    return (last + 0.5) * 1000.0 + last


@_kernel
def nested_loops(x: torch.Tensor) -> torch.Tensor:
    """Two loops carry the product out to its second reader."""
    m, n = x.size()
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        other = hl.zeros([tile_m], dtype=torch.float32)
        last = hl.full([tile_m], 100.0, dtype=torch.float32)
        for _ in hl.grid(2):
            for j in hl.grid(n):
                last = torch.exp(x[tile_m, j]) * 0.01
                other = last + 0.5
        out[tile_m] = other * 1000.0 + last
    return out


def _last_column(x: torch.Tensor) -> torch.Tensor:
    last = torch.exp(x[:, -1]) * 0.01
    return (last + 0.5) * 1000.0 + last


@_kernel
def unread_carry(x: torch.Tensor) -> torch.Tensor:
    """The loop rebinds ``last``, which nothing reads but the addition."""
    m, n = x.size()
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        other = hl.zeros([tile_m], dtype=torch.float32)
        last = hl.full([tile_m], 100.0, dtype=torch.float32)
        for j in hl.grid(n):
            last = torch.exp(x[tile_m, j]) * 0.01
            other = last + 0.5
        out[tile_m] = other * 1000.0
    return out


def _unread_carry(x: torch.Tensor) -> torch.Tensor:
    return (torch.exp(x[:, -1]) * 0.01 + 0.5) * 1000.0


@_kernel
def name_read_ahead_of_the_loop(x: torch.Tensor) -> torch.Tensor:
    """``t`` is read ahead of the loop, which binds it anew in every
    iteration for one addition: the carried variable has other readers, the
    product does not."""
    m, n = x.size()
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        t = torch.exp(x[tile_m, 0])
        acc = t + 1.0
        for j in hl.grid(n):
            t = torch.exp(x[tile_m, j]) * 0.01
            acc = acc + t
        out[tile_m] = acc
    return out


def _name_read_ahead_of_the_loop(x: torch.Tensor) -> torch.Tensor:
    return torch.exp(x[:, 0]) + 1.0 + (torch.exp(x) * 0.01).sum(dim=-1)


@_kernel
def rebound_by_a_loop(x: torch.Tensor) -> torch.Tensor:
    """A product, a loop that binds its variable anew without reading it,
    and one addition behind the loop: the addition reads the loop's value."""
    m, n = x.size()
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        f = torch.exp(x[tile_m, 0]) * 0.5
        for j in hl.grid(n):
            f = torch.exp(x[tile_m, j]) * 0.25
        out[tile_m] = f + 1.0
    return out


def _rebound_by_a_loop(x: torch.Tensor) -> torch.Tensor:
    return torch.exp(x[:, -1]) * 0.25 + 1.0


class CarriedProduct(NamedTuple):
    kernel: helion.Kernel
    reference: Callable[[torch.Tensor], torch.Tensor]
    # The variable the loop binds to the product, and whether something
    # other than the fused addition reads that product.
    variable: str
    read_again: bool


CARRIED_PRODUCTS = [
    CarriedProduct(scaled_row_minimum, _scaled_row_minimum, "last", True),
    CarriedProduct(power_series, _power_series, "term", True),
    CarriedProduct(previous_column, _previous_column, "last", True),
    CarriedProduct(read_in_a_branch, _read_in_a_branch, "last", True),
    CarriedProduct(while_loop, _first_column, "last", True),
    CarriedProduct(nested_loops, _last_column, "last", True),
    CarriedProduct(unread_carry, _unread_carry, "last", False),
    CarriedProduct(
        name_read_ahead_of_the_loop, _name_read_ahead_of_the_loop, "t", False
    ),
]


# Every kernel of this module with its reference.
KERNELS = [
    *((case.kernel, case.reference) for case in CARRIED_PRODUCTS),
    (rebound_by_a_loop, _rebound_by_a_loop),
]


def carried_product_input(device: torch.device | str = "cpu") -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.randn(64, 48, generator=generator).to(device)
