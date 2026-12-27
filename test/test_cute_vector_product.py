"""``CuteVectorProductHeuristic``: the default of a product of one row that is
written as a sum over K."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import cpu_render_target
from helion._testing import patch_target_facts
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

pytest.importorskip("cutlass")


@pytest.fixture(autouse=True)
def cpu_only() -> Iterator[None]:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        yield


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _across(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for tile_n in hl.tile(w.size(1)):
        a = x[:].to(torch.float32)
        b = w[:, tile_n].to(torch.float32)
        out[tile_n] = torch.sum(a[:, None] * b, 0).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _along(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for tile_n in hl.tile(w.size(0)):
        a = x[:].to(torch.float32)
        b = w[tile_n, :].to(torch.float32)
        out[tile_n] = torch.sum(a * b, -1).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _batched(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for tile_b, tile_n in hl.tile([w.size(0), w.size(2)]):
        a = x[tile_b, :].to(torch.float32)
        b = w[tile_b, :, tile_n].to(torch.float32)
        out[tile_b, tile_n] = torch.sum(a[:, :, None] * b, 1).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_and_cast(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, cast: torch.Tensor
) -> None:
    for tile_n in hl.tile(w.size(0)):
        row = w[tile_n, :].to(torch.float32)
        out[tile_n] = torch.sum(x[:].to(torch.float32) * row, -1).to(out.dtype)
        cast[tile_n, :] = row.to(cast.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_and_gradient(
    g: torch.Tensor,
    w: torch.Tensor,
    x: torch.Tensor,
    out: torch.Tensor,
    grad: torch.Tensor,
) -> None:
    for tile_n in hl.tile(w.size(1)):
        k = g[:].size(0)
        column = g[:].to(torch.float32).reshape([k, 1])
        total = torch.sum(column * w[:, tile_n].to(torch.float32), -2)
        out[tile_n] = total.to(out.dtype)
        rows = x[:].to(torch.float32).reshape([k, 1])
        grad[:, tile_n] = (total * rows).to(grad.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _norm(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for tile_n in hl.tile(w.size(0)):
        row = w[tile_n, :].to(torch.float32) * x[:].to(torch.float32)
        norm = torch.rsqrt(torch.mean(row * row, -1))
        out[tile_n, :] = (row * norm[:, None]).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_sum(w: torch.Tensor, out: torch.Tensor) -> None:
    for tile_n in hl.tile(w.size(1)):
        out[tile_n] = torch.sum(w[:, tile_n].to(torch.float32), 0).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_products(
    x: torch.Tensor, w: torch.Tensor, v: torch.Tensor, out: torch.Tensor
) -> None:
    for tile_n in hl.tile(w.size(0)):
        a = torch.relu(x[:].to(torch.float32)).to(torch.bfloat16).to(torch.float32)
        up = torch.sum(a * w[tile_n, :].to(torch.float32), -1)
        gate = torch.sum(a * (v[tile_n, :].to(torch.float32) * 0.5), -1)
        out[tile_n] = (up * torch.sigmoid(gate)).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_of_sums(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for tile_n in hl.tile(w.size(0)):
        row = x[:].to(torch.float32) + w[tile_n, :].to(torch.float32)
        out[tile_n] = torch.sum(row, -1).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _logsumexp(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for tile_n in hl.tile(w.size(0)):
        row = x[:].to(torch.float32) * w[tile_n, :].to(torch.float32)
        top = torch.amax(row, -1)
        total = torch.sum(torch.exp(row - top[:, None]), -1)
        out[tile_n] = (top + torch.log(total)).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fixed_tiles(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for tile_b, tile_q in hl.tile([w.size(0), w.size(1)], block_size=[None, 8]):
        row = x[:].to(torch.float32) * w[tile_b, tile_q, :].to(torch.float32)
        out[tile_b] = torch.sum(torch.sum(row, -1), -1).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _mean_of_rows(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for tile_x, tile_q in hl.tile([w.size(0), w.size(1)], block_size=[None, 8]):
        total = torch.sum(x[:] + w[tile_x, tile_q, :], -1)
        out[tile_x] = torch.sum(total, -1) / 168.0


def _bind(
    kernel: object, *shapes: tuple[int, ...], dtype: torch.dtype = torch.bfloat16
) -> BoundKernel:
    with patch_target_facts(num_sm=148):
        return cpu_bind(kernel, tuple(torch.empty(s, dtype=dtype) for s in shapes))


def test_default_gives_each_sm_a_tile_of_packets() -> None:
    # 1200 columns over 148 SMs are tiles of 16. Four threads read four columns
    # of a row each, for 1024 threads per CTA.
    for n, k, width, threads in (
        (1200, 7312, 16, [4, 256]),
        (512, 2048, 8, [2, 256]),
        (512, 512, 8, [2, 64]),
        (32000, 4096, 64, [16, 64]),
    ):
        bound = _bind(_across, (k,), (k, n), (n,))
        config = bound.config_spec.default_config()
        assert config["block_sizes"] == [width]
        assert config["num_threads"] == threads
        assert "_vsink_vec" in bound.to_code(config)


def test_chunks_leave_few_rows_empty() -> None:
    # Two chunks of 1024 would read 1152 rows in 2048 slots.
    config = _bind(_across, (1152,), (1152, 4608), (4608,)).config_spec.default_config()
    assert config["block_sizes"] == [32]
    assert config["num_threads"] == [8, 128]
    assert config["reduction_loops"] == [256]


def test_default_reads_rows_along_k() -> None:
    config = _bind(_along, (2048,), (1000, 2048), (1000,)).config_spec.default_config()
    assert config["block_sizes"] == [2]
    assert config["num_threads"] == [2, 128]
    assert config["reduction_loops"] == [1024]


def test_batches_share_the_sms() -> None:
    spec = _bind(_batched, (64, 1024), (64, 1024, 64), (64, 64)).config_spec
    assert spec.default_config()["block_sizes"] == [1, 32]
    assert "cute_vector_product" in spec.autotuner_heuristics


def test_sums_beside_stored_matrices() -> None:
    # As in a training step: the weight in bf16, and the gradient of another.
    spec = _bind(
        _sum_and_cast, (2048,), (1000, 2048), (1000,), (1000, 2048)
    ).config_spec
    assert spec.default_config()["block_sizes"] == [2]
    assert spec.default_config()["reduction_loops"] == [1024]
    spec = _bind(
        _sum_and_gradient, (2048,), (2048, 512), (2048,), (512,), (2048, 512)
    ).config_spec
    assert spec.default_config()["block_sizes"] == [8]
    assert spec.default_config()["reduction_loops"] == [2048]


def test_only_sums_of_floating_point_products() -> None:
    spec = _bind(_norm, (2048,), (256, 2048), (256, 2048)).config_spec
    assert "cute_vector_product" not in spec.autotuner_heuristics
    spec = _bind(_column_sum, (4096, 768), (768,)).config_spec
    assert "cute_vector_product" not in spec.autotuner_heuristics
    spec = _bind(_across, (2048,), (2048, 768), (768,), dtype=torch.int8).config_spec
    assert "cute_vector_product" not in spec.autotuner_heuristics


def test_two_products_of_one_row() -> None:
    spec = _bind(_two_products, (2048,), *[(1000, 2048)] * 2, (1000,)).config_spec
    assert spec.default_config()["block_sizes"] == [2]
    assert "cute_vector_product" in spec.autotuner_heuristics


def test_sums_of_other_terms_keep_their_default() -> None:
    # Two rows per CTA took 3.5 us instead of 1.9 for the sum of two sums, and
    # 3.5 instead of 2.6 for a logsumexp.
    for kernel in (_sum_of_sums, _logsumexp):
        spec = _bind(kernel, (2048,), (1000, 2048), (1000,)).config_spec
        assert "cute_vector_product" not in spec.autotuner_heuristics


def test_a_fixed_tile_keeps_its_threads() -> None:
    # (x @ w.T + b).mean((-1, -2)) of a batch sums over a tile of its rows as
    # well. That tile of 8 runs on one thread per element, or on one for all.
    # Two threads were a default that failed the bind.
    for kernel, *shapes in (
        (_fixed_tiles, (1536,), (32, 7, 1536), (32,)),
        (_mean_of_rows, (24,), (6, 7, 24), (6,)),
    ):
        bound = _bind(kernel, *shapes)
        assert "cute_vector_product" not in bound.config_spec.autotuner_heuristics
        assert bound.to_code(bound.config_spec.default_config())


def test_short_rows_keep_their_default() -> None:
    for k in (32, 56, 128):
        spec = _bind(_along, (k,), (65536, k), (65536,)).config_spec
        assert ("cute_vector_product" in spec.autotuner_heuristics) is (k == 128)
