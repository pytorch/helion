"""Few outputs of a product: one output per CTA, whose threads split K."""

from __future__ import annotations

import math
import re

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import patch_target_facts
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", dot_precision="ieee"
)
def linear(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        y[tile_m, tile_n] = (acc + b[tile_n]).to(x.dtype)
    return y


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", dot_precision="ieee"
)
def linear2(
    x: torch.Tensor, w: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w.size(0)
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    z = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc = torch.addmm(acc, xa, w[tile_n, tile_k].T)
            acc1 = torch.addmm(acc1, xa, v[tile_n, tile_k].T)
        y[tile_m, tile_n] = acc.to(x.dtype)
        z[tile_m, tile_n] = acc1.to(x.dtype)
    return y, z


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", dot_precision="ieee"
)
def linear_and_sum(
    x: torch.Tensor, w: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w.size(0)
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    z = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc = torch.addmm(acc, xa, w[tile_n, tile_k].T)
            acc1 = acc1 + torch.sum(xa[:, :, None] * v[tile_m, tile_k, tile_n], -2)
        y[tile_m, tile_n] = acc
        z[tile_m, tile_n] = acc1
    return y, z


def _default(kernel, *args: torch.Tensor) -> tuple[helion.Config, str]:
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        bound = kernel._bind_isolated(args)
        config = bound.config_spec.default_config()
        return config, bound.to_code(config)


@pytest.mark.parametrize(
    "dtype,m,n,k,threads,width",
    (
        (torch.bfloat16, 16, 64, 1008, 128, 8),
        # Rows 600 bytes apart start on 8 bytes, not on 16.
        (torch.bfloat16, 16, 64, 300, 128, 4),
        (torch.float16, 16, 64, 128, 32, 4),
        # Two elements per thread at least.
        (torch.bfloat16, 16, 64, 64, 32, 2),
        (torch.bfloat16, 16, 64, 101, 64, 1),
        (torch.float32, 16, 64, 1008, 256, 4),
        # 2560 outputs fit in one wave of 152 SMs on 64 threads.
        (torch.float32, 40, 64, 1008, 64, 4),
        (torch.bfloat16, 40, 64, 300, 64, 4),
    ),
)
def test_each_output_takes_a_cta(
    dtype: torch.dtype, m: int, n: int, k: int, threads: int, width: int
) -> None:
    # A tile of the warp MMA reads 16 rows of x and of w through one CTA, and
    # FP32 had one thread per output: 16 x 64 x 1008 took 78 us, now 2.1.
    x = torch.empty((m, k), dtype=dtype)
    w = torch.empty((n, k), dtype=dtype)
    config, code = _default(linear, x, w, torch.empty((n,), dtype=dtype))
    assert config.config["block_sizes"][:2] == [1, 1]
    assert config.config["cute_vector_widths"] == [1, 1, width]
    assert re.search(rf"\({m * n},\), .*block=\({threads}, 1, 1\)\)", code)


@pytest.mark.parametrize(
    "dtype,m,n,k,columns,threads,ctas",
    (
        (torch.bfloat16, 15, 4, 6192, 1, 1024, 60),
        (torch.bfloat16, 16, 16, 4096, 2, 512, 128),
        (torch.bfloat16, 16, 100, 2048, 8, 128, 208),
        (torch.float32, 16, 64, 1008, 8, 128, 128),
        # x is loaded one element at a time, four by each thread.
        (torch.float32, 2, 1498, 1195, 8, 128, 376),
        (torch.bfloat16, 13, 9, 807, 1, 256, 117),
    ),
)
def test_the_columns_of_w_are_shared_by_one_cta_per_sm(
    dtype: torch.dtype, m: int, n: int, k: int, columns: int, threads: int, ctas: int
) -> None:
    # A column of w[K, N] lies on K cache lines, which up to eight columns of a
    # CTA share. One warp MMA tile holds 15 x 4 outputs: one CTA ran all of K.
    x, w = torch.empty((m, k), dtype=dtype), torch.empty((k, n), dtype=dtype)
    config, code = _default(linear, x, w.T, torch.empty((n,), dtype=dtype))
    assert config.config["block_sizes"][:2] == [1, columns]
    assert config.config["num_threads"] == [1, columns, threads]
    # (a K loop with a thread for each element is several times slower)
    assert config.config["block_sizes"][2] >= 4 * threads
    launch = re.search(r"\((\d+),\), .*block=\((\d+), (\d+), 1\)\)", code)
    assert launch is not None
    grid, *block = map(int, launch.groups())
    assert grid == ctas
    assert math.prod(block) == columns * threads


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def linear_swapped_pairs(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    y = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        even, odd = hl.split(acc.view(tile_m.block_size, tile_n.block_size // 2, 2))
        swapped = hl.join(odd, even)
        y[tile_m, tile_n] = swapped.view(tile_m.block_size, tile_n.block_size)
    return y


def test_a_kernel_that_computes_with_its_tile_sizes_keeps_whole_tiles() -> None:
    # A tile of one column holds no pair to swap:
    #     a reshape of tile shape [1, 1] to [1, 0, 2] consumed by split
    x, w = torch.empty((16, 1008)), torch.empty((64, 1008))
    config, _ = _default(linear_swapped_pairs, x, w)
    assert config.config["block_sizes"][:2] == [16, 16]


def test_products_of_one_loop_share_the_cta_of_an_output() -> None:
    x = torch.empty((100, 1000), dtype=torch.bfloat16)
    w = torch.empty((12, 1000), dtype=torch.bfloat16)
    config, code = _default(linear2, x, w, torch.empty_like(w))
    assert config.config["block_sizes"] == [1, 1, 1024]
    assert re.search(r"\(1200,\), .*block=\(128, 1, 1\)\)", code)


def test_a_loop_with_another_sum_keeps_its_default() -> None:
    # The threads that split K add up what they computed of a product. No lane
    # loop folds another sum over them, and the kernel did not compile:
    #     reduction in lane_2 is not a plain assignment of the lane body
    x, w = torch.empty((8, 1024)), torch.empty((256, 1024))
    config, _ = _default(linear_and_sum, x, w, torch.empty((8, 256, 1024)).mT)
    assert config.config["block_sizes"] == [8, 16, 16]


def test_other_products_keep_their_default() -> None:
    def empty(*shape: int) -> torch.Tensor:
        return torch.empty(shape, dtype=torch.bfloat16)

    # 2560 outputs of 128 threads are two waves, as are 320 CTAs of 1024 for
    # eight columns each. 2048 CTAs, or tiles of eight columns, cost more than
    # a short K saves. All four run on the warp MMA.
    for x, w in (
        (empty(40, 1008), empty(64, 1008)),
        (empty(32, 256), empty(64, 256)),
        (empty(40, 2048), empty(2048, 64).T),
        (empty(16, 1008), empty(1008, 64).T),
    ):
        config, _ = _default(linear, x, w, empty(64))
        assert config.config["cute_mma_dag"] == "warp"


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability(DEVICE) not in ((10, 0), (10, 3)),
    reason="the default of one output per CTA is for SM100 and SM103",
)
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
@pytest.mark.parametrize(
    "m,n,k,offset",
    [(16, 64, 1008, 0), (24, 40, 301, 0), (8, 16, 2000, 3), (16, 45, 1100, 0)],
)
def test_values_match_torch(
    dtype: torch.dtype, m: int, n: int, k: int, offset: int
) -> None:
    # NaN surrounds each row. Integer inputs: exact.
    g = torch.Generator(device=DEVICE).manual_seed(5)

    def rows(count: int) -> torch.Tensor:
        t = torch.full((count, offset + k + 8), float("nan"), device=DEVICE)
        row = t.to(dtype)[:, offset : offset + k]
        return row.copy_(torch.randint(-1, 2, (count, k), generator=g, device=DEVICE))

    x, w, v = rows(m), rows(n), rows(n)
    b = torch.randint(-9, 9, (n,), generator=g, device=DEVICE).to(dtype)
    expected = (x.float() @ w.float().T + b.float()).to(dtype)
    columns = torch.full((k, n + 4), float("nan"), device=DEVICE, dtype=dtype)
    columns[:, :n] = w.T
    for stored in (w, columns[:, :n].T):
        y = linear.bind((x, stored, b))
        config = y.config_spec.default_config().config
        # (The warp MMA keeps a w[K, N] in BF16 up to K = 1024.)
        assert config["block_sizes"][0] == 1 or (stored is not w and k <= 1024)
        assert torch.equal(y(x, stored, b), expected)
    for out, rhs in zip(linear2(x, w, v), (w, v), strict=True):
        assert torch.equal(out, (x.float() @ rhs.float().T).to(dtype))
