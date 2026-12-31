"""Runtime numerics of tcgen05 epilogues whose stores differ in element type
or read epilogue inputs alone (sm_100 GPU).

The CPU side, which pins the rendered subtiles, is
``test_cute_tcgen05_mixed_stores``.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.cute_dense_tcgen05 import plain_mm_into
from helion._testing.cute_mixed_stores import bmm_three_stores
from helion._testing.cute_mixed_stores import bmm_three_stores_args
from helion._testing.cute_mixed_stores import mm_add_in_a_loop
from helion._testing.cute_mixed_stores import mm_and_copy
from helion._testing.cute_mixed_stores import mm_and_copy_args
from helion._testing.cute_mixed_stores import mm_and_decay
from helion._testing.cute_mixed_stores import mm_and_products_in_a_loop
from helion._testing.cute_mixed_stores import mm_exchange
from helion._testing.cute_mixed_stores import mm_mixed_stores
from helion._testing.cute_mixed_stores import mm_mixed_stores_args
from helion._testing.cute_mixed_stores import mm_momentum
from helion._testing.cute_mixed_stores import mm_reload_copy
from helion._testing.cute_mixed_stores import mm_store_twice
from helion._testing.cute_mixed_stores import mm_three_updates
from helion._testing.cute_mixed_stores import mm_two_stores_in_a_branch
from helion._testing.cute_mixed_stores import mm_two_stores_in_a_loop
from helion._testing.cute_mixed_stores import mm_weight_decay
from helion._testing.cute_mixed_stores import mm_weight_decay_and_sums
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import CompiledConfig

pytestmark = [
    skipUnlessBackends(["cute"]),
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
        reason="tcgen05 requires an sm_100 GPU",
    ),
]


# The default flat tile, and the persistent 128x64 tile whose BF16 store walks
# the FP32 stores' (128, 16) subtiles.
@pytest.mark.parametrize(
    "overrides",
    ({}, {"block_sizes": [1, 128, 64, 64], "pid_type": "persistent_blocked"}),
    ids=("default", "persistent_128x64"),
)
def test_three_stores_match_torch(overrides: dict[str, object]) -> None:
    args = bmm_three_stores_args(4, 512, 64, 256, device=DEVICE, random=True)
    a, b, aux, acc_out, aux_out, sum_out = args
    bound = bmm_three_stores.bind(args)
    config = bound.config_spec.default_config().config
    if overrides:
        config = {
            key: value
            for key, value in config.items()
            if key != "tcgen05_persistence_model"
        }
    bound.set_config(helion.Config(**{**config, **overrides}))
    bound(*args)
    acc = torch.bmm(a.float(), b.float())
    torch.testing.assert_close(acc_out, acc, atol=1e-2, rtol=1e-3)
    torch.testing.assert_close(aux_out, aux.float(), atol=0, rtol=0)
    torch.testing.assert_close(
        sum_out, (acc + aux.float()).to(torch.bfloat16), atol=0.25, rtol=1.6e-2
    )


# The epilogue-issued aux ring (``epi_tma``), which holds the plan's FP32-sized
# subtile the BF16 store walks too, and the two-CTA 256x64 tile.
_MIXED_CONFIGS = {
    "epi_tma_128x64": (
        (1024, 512, 256),
        {
            "block_sizes": [128, 64, 64],
            "pid_type": "persistent_blocked",
            "tcgen05_aux_load_mode": "epi_tma",
        },
    ),
    "two_cta_256x64": (
        (2048, 1024, 512),
        {
            "block_sizes": [256, 64, 64],
            "tcgen05_cluster_m": 2,
            "pid_type": "persistent_interleaved",
        },
    ),
}


@pytest.mark.parametrize("config_name", sorted(_MIXED_CONFIGS))
def test_mixed_stores_match_torch(config_name: str) -> None:
    (m, n, k), overrides = _MIXED_CONFIGS[config_name]
    args = mm_mixed_stores_args(m, n, k, device=DEVICE, random=True)
    a, b, aux, acc_out, sum_out = args
    bound = mm_mixed_stores.bind(args)
    config = {
        key: value
        for key, value in bound.config_spec.default_config().config.items()
        if key != "tcgen05_persistence_model"
    }
    bound.set_config(helion.Config(**{**config, **overrides}))
    bound(*args)
    acc = a.float() @ b.float()
    torch.testing.assert_close(acc_out, acc, atol=1e-2, rtol=1e-3)
    torch.testing.assert_close(
        sum_out, (acc + aux.float()).to(torch.bfloat16), atol=0.25, rtol=1.6e-2
    )


@pytest.mark.parametrize("copy_first", (True, False), ids=("first", "last"))
def test_aux_only_store_first_or_last_matches_torch(copy_first: bool) -> None:
    """The copy that waits for the accumulator, or releases it, without a TMEM
    load of its own."""
    args = mm_and_copy_args(1024, 512, 256, device=DEVICE, random=True)
    a, b, aux, acc_out, aux_out = args
    mm_and_copy(*args, copy_first)
    torch.testing.assert_close(acc_out, a.float() @ b.float(), atol=1e-2, rtol=1e-3)
    torch.testing.assert_close(aux_out, aux.float() * 2.0, atol=0, rtol=0)


# Partial M and N tiles (1000 x 520), whose default config stores both outputs
# from the SIMT store body, and a collective-MMA config.
@pytest.mark.parametrize("config_kind", ("edge_tiles", "collective_mma"))
def test_aux_only_store_on_other_epilogue_paths_matches_torch(config_kind: str) -> None:
    args = mm_and_copy_args(1000, 520, 256, device=DEVICE, random=True)
    a, b, aux, acc_out, aux_out = args
    bound = mm_and_copy.bind((*args, False))
    config = {
        "edge_tiles": bound.config_spec.default_config(),
        "collective_mma": helion.Config(
            block_sizes=[64, 64, 32],
            cute_collective_mma=True,
            cute_collective_compute="tcgen05",
            cute_collective_copy="async_cached",
            cute_collective_stages=2,
        ),
    }[config_kind]
    bound.set_config(config)
    bound(*args, False)
    torch.testing.assert_close(acc_out, a.float() @ b.float(), atol=1e-2, rtol=1e-3)
    torch.testing.assert_close(aux_out, aux.float() * 2.0, atol=0, rtol=0)


@pytest.mark.parametrize(
    ("kernel", "rows"),
    [(mm_two_stores_in_a_branch, 128), (mm_two_stores_in_a_loop, 256)],
)
def test_two_stores_in_a_branch_or_a_loop_finish(
    kernel: Callable[..., None], rows: int
) -> None:
    a = torch.randint(-1, 2, (256, 128), device=DEVICE).bfloat16()
    b = torch.randint(-1, 2, (128, 128), device=DEVICE).bfloat16()
    acc_out, twice_out = torch.zeros((2, 256, 128), device=DEVICE)
    kernel(a, b, acc_out, twice_out)
    expected = a.float() @ b.float()
    expected[rows:] = 0
    torch.testing.assert_close(acc_out, expected, atol=0, rtol=0)
    torch.testing.assert_close(twice_out, expected * 2, atol=0, rtol=0)


def test_a_pass_of_a_loop_reads_what_the_last_one_stored() -> None:
    a = torch.randint(-1, 2, (256, 128), device=DEVICE).bfloat16()
    b = torch.randint(-1, 2, (128, 128), device=DEVICE).bfloat16()
    out = torch.ones((256, 128), device=DEVICE)
    mm_add_in_a_loop(a, b, out)
    expected = 1 + 3 * (a.float() @ b.float())
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


def _early(kernel: helion.Kernel, *args: object, **config: object) -> CompiledConfig:
    """``kernel`` under a config that lets the next one start before it ends."""
    early = {"pid_type": "flat", "cute_pdl": True, "tcgen05_acc_stages": 2}
    config = helion.Config(**early, **config)
    return kernel.bind(args).compile_config(config, allow_print=False)


# Two CTAs of this tile fit into the shared memory of an SM, and each product takes all of
# its TMEM.
_ALL_COLUMNS = {"block_sizes": [128, 256, 8], "tcgen05_ab_stages": 4}


@functools.cache
def _tmem_operands() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    a = torch.randint(-1, 2, (2048, 512), device=DEVICE).bfloat16()
    b = torch.randint(-1, 2, (512, 1024), device=DEVICE).bfloat16()
    return a, b, a.float() @ b.float()


@functools.cache
def _plain_with_all_columns() -> CompiledConfig:
    a, b, product = _tmem_operands()
    return _early(plain_mm_into, a, b, product.bfloat16(), **_ALL_COLUMNS)


def test_launches_in_a_row_leave_each_other_the_tmem() -> None:
    a, b, product = _tmem_operands()
    total = torch.zeros_like(product)
    add = _early(mm_add_in_a_loop, a, b, total, **_ALL_COLUMNS)
    for _ in range(20):
        add(a, b, total)
    torch.testing.assert_close(total, 60 * product, atol=0, rtol=0)


@pytest.mark.parametrize("store_first", (True, False))
def test_ctas_with_two_products_leave_each_other_the_tmem(store_first: bool) -> None:
    a, b, product = _tmem_operands()
    out, total = torch.zeros((2, *product.shape), device=DEVICE).unbind()
    plain_out = torch.empty_like(product, dtype=torch.bfloat16)
    args = (a, b, out, total, store_first)
    # Each product takes half of the TMEM of an SM.
    half = {"block_sizes": [128, 128, 16], "tcgen05_ab_stages": 2}
    both = _early(mm_and_products_in_a_loop, *args, **half)
    plain = _plain_with_all_columns()
    for _ in range(20):
        both(*args)
    for _ in range(20):
        both(*args)
        plain(a, b, plain_out)
    torch.testing.assert_close(out, product, atol=0, rtol=0)
    torch.testing.assert_close(total, 120 * product, atol=0, rtol=0)
    torch.testing.assert_close(plain_out, product.bfloat16(), atol=0, rtol=0)


# TMA stores on whole tiles, direct stores on partial ones.
@pytest.mark.parametrize("m, n", ((1024, 512), (1000, 264)))
def test_in_place_updates_read_the_old_values(m: int, n: int) -> None:
    a = torch.randint(-1, 2, (m, 256), device=DEVICE).bfloat16()
    b = torch.randint(-1, 2, (256, n), device=DEVICE).bfloat16()
    first, second = torch.randint(-3, 4, (2, m, n), device=DEVICE).float()
    acc = a.float() @ b.float()
    buf, param = first.clone(), second.clone()
    mm_momentum(a, b, buf, param)
    expected = first * 0.5 + acc
    torch.testing.assert_close(buf, expected, atol=0, rtol=0)
    torch.testing.assert_close(param, second - expected * 0.25, atol=0, rtol=0)
    buf, param = first.clone(), second.clone()
    mm_weight_decay(a, b, buf, param)
    expected = first * 0.5 + (acc + second * 0.5)
    torch.testing.assert_close(buf, expected, atol=0, rtol=0)
    torch.testing.assert_close(param, second - expected * 0.25, atol=0, rtol=0)
    for between in (False, True):
        buf, param, sums = first.clone(), second.clone(), acc.new_zeros(m)
        mm_weight_decay_and_sums(a, b, buf, param, sums, between)
        torch.testing.assert_close(buf, expected, atol=0, rtol=0)
        torch.testing.assert_close(param, second - expected * 0.25, atol=0, rtol=0)
        torch.testing.assert_close(sums, acc.sum(-1), atol=0, rtol=0)
    h, c = first.clone(), second.clone()
    mm_exchange(a, b, h, c)
    torch.testing.assert_close(h, acc + second, atol=0, rtol=0)
    torch.testing.assert_close(c, acc - first, atol=0, rtol=0)
    h, c, out = first.clone(), second.clone(), first.clone()
    mm_three_updates(a, b, h, c, out)
    torch.testing.assert_close(h, acc + second, atol=0, rtol=0)
    torch.testing.assert_close(c, acc * 0.5, atol=0, rtol=0)
    torch.testing.assert_close(out, acc - first, atol=0, rtol=0)
    h, out = first.clone(), second.clone()
    mm_and_decay(a, b, h, out)
    torch.testing.assert_close(out, acc + first, atol=0, rtol=0)
    torch.testing.assert_close(h, first * 0.5, atol=0, rtol=0)
    acc_out, copy, total = first.clone(), first.clone(), first.bfloat16()
    aux = second.bfloat16()
    mm_reload_copy(a, b, aux, acc_out, copy, total)
    torch.testing.assert_close(acc_out, acc, atol=0, rtol=0)
    torch.testing.assert_close(copy, second, atol=0, rtol=0)
    torch.testing.assert_close(total, (acc + second).bfloat16(), atol=0, rtol=0)


def test_in_place_updates_in_torch_compile() -> None:
    a = torch.randint(-1, 2, (1024, 256), device=DEVICE).to(torch.bfloat16)
    b = torch.randint(-1, 2, (256, 512), device=DEVICE).to(torch.bfloat16)
    buf, param = torch.randint(-3, 4, (2, 1024, 512), device=DEVICE).float()
    new = buf * 0.5 + (a.float() @ b.float())
    want = param - new * 0.25

    def step(buf: torch.Tensor, param: torch.Tensor) -> torch.Tensor:
        mm_momentum(a, b, buf, param)
        return param + 1

    out = torch.compile(step, backend="inductor")(buf, param)
    assert torch.equal(buf, new)
    assert torch.equal(param, want)
    assert torch.equal(out, want + 1)


def test_a_search_finishes_when_one_value_has_two_stores() -> None:
    """Its first config staged ``c`` in a ring that the loop of the second
    store waited on forever."""
    a = torch.randint(-1, 2, (4096, 512), device=DEVICE).bfloat16()
    b = torch.randint(-1, 2, (512, 1024), device=DEVICE).bfloat16()
    c = torch.randint(-3, 4, (4096, 1024), device=DEVICE).float()
    expected = (a.float() @ b.float()) * c
    out = torch.empty_like(c)
    bound = mm_store_twice.bind((a, b, c, out))
    _, first = ConfigGeneration(bound.config_spec).seed_flat_config_pairs()[0]
    bound.set_config(first)
    bound(a, b, c, out)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    torch.testing.assert_close(c, expected, atol=0, rtol=0)


def test_byte_cast_before_widening() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def wrap(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        out = x.new_empty([x.size(0), w.size(1)], dtype=torch.int16)
        for i, j in hl.tile(out.shape):
            acc = hl.zeros([i, j], dtype=torch.float32)
            for k in hl.tile(x.size(1)):
                acc = torch.addmm(acc, x[i, k], w[k, j])
            out[i, j] = acc.to(torch.uint8).to(torch.int16)
        return out

    # A direct FP32 -> Uint8 in the accumulator fragment gave 0 for
    # -1. The byte value 255 must survive the following widening cast.
    x = torch.zeros((256, 64), dtype=torch.bfloat16, device=DEVICE)
    w = x.T.contiguous()
    x[:, 0] = 1
    w[0] = torch.arange(-128, 128, device=DEVICE)
    expected = (x @ w).to(torch.uint8).to(torch.int16)
    torch.testing.assert_close(wrap(x, w), expected, rtol=0, atol=0)
