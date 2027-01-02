"""Kernels whose top-level loops launch in turn (``cute/loop_launches.py``), on a GPU
against PyTorch."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import pytest
import torch

import helion
from helion._compiler.cute.loop_launch_config import CONFIGS_KEY
from helion._compiler.cute.loop_launch_config import loop_launches_of
from helion._testing.cute_loop_kernels import centered_product
from helion._testing.cute_loop_kernels import doubled_product
from helion._testing.cute_loop_kernels import normalized_rows
from helion._testing.cute_loop_kernels import scaled_softmax
from helion._testing.cute_loop_kernels import two_scales
from helion._testing.cute_loop_kernels import weighted_counts
from helion._testing.cute_loop_kernels import wider_above_64
from helion.experimental import backward
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Sequence

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA device"
)
CUDA_DEVICE = torch.device("cuda")


def _each_alone(kernel: helion.Kernel[Any], args: Sequence[object]) -> Any:
    """``kernel`` with a launch for each loop, whatever it starts from."""
    own = helion.kernel(kernel.fn, static_shapes=True, autotune_effort="none")
    bound = own.bind(tuple(args))
    state = loop_launches_of(bound.config_spec)
    assert state is not None
    return bound.compile_config(
        bound.config_spec.normalized_config({CONFIGS_KEY: state.defaults})
    )


def _close(got: torch.Tensor, want: torch.Tensor) -> None:
    tolerance = 2e-2 if got.dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(
        got.float(), want.float(), rtol=tolerance, atol=tolerance
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
def test_a_loop_overwrites_what_the_last_one_stored(dtype: torch.dtype) -> None:
    x = torch.randn(192, 1000, device=CUDA_DEVICE).to(dtype)
    run = _each_alone(scaled_softmax, (x,))
    want = torch.softmax((x * 2).float(), -1)
    _close(run(x), want)
    # A call allocates its own output, and leaves the one before alone.
    first, second = run(x), run(-x)
    _close(first, want)
    _close(second, torch.softmax((-x * 2).float(), -1))


def test_a_product_and_the_means_of_its_columns() -> None:
    x = torch.randn(384, 256, device=CUDA_DEVICE).to(torch.bfloat16)
    w = torch.randn(256, 320, device=CUDA_DEVICE).to(torch.bfloat16)
    out = torch.empty(384, 320, device=CUDA_DEVICE, dtype=torch.bfloat16)
    means = _each_alone(centered_product, (x, w, out))(x, w, out)
    want = (x.double() @ w.double()).to(torch.bfloat16)
    torch.testing.assert_close(out.float(), want.float(), rtol=1e-2, atol=0.2)
    torch.testing.assert_close(means, out.float().mean(0), rtol=1e-4, atol=1e-4)


def test_loops_that_do_not_wait_for_each_other() -> None:
    x = torch.randn(300, 77, device=CUDA_DEVICE)
    a, b = torch.empty_like(x), torch.empty(300, device=CUDA_DEVICE)
    assert _each_alone(two_scales, (x, a, b, 3.0))(x, a, b, 3.0) is None
    _close(a, x * 3)
    _close(b, x.amax(-1))


def test_a_loop_waits_for_what_it_reads_without_a_barrier() -> None:
    """Also where the output is the input, and where no row of a view starts a packet."""
    buffer = torch.randn(130, 515, device=CUDA_DEVICE)
    kernel = helion.kernel(
        normalized_rows.fn, static_shapes=True, autotune_effort="none"
    )
    for x in (buffer[:, :512], buffer[:, 1:513]):
        want = x / x.abs().sum(-1, keepdim=True)
        out = torch.empty_like(x)
        _close(kernel(x, out), want)
        same = x.clone()
        _close(kernel(same, same), want)
    (bound, *_rest) = kernel._bound_kernels.values()
    assert loop_launches_of(bound.config_spec) is not None


def test_zeros_are_filled_in_for_every_call() -> None:
    ids = torch.randint(0, 40, (5000,), device=CUDA_DEVICE, dtype=torch.int32)
    weights = torch.rand(40, device=CUDA_DEVICE)
    run = _each_alone(weighted_counts, (ids, weights))
    want = torch.bincount(ids, minlength=40).float() * weights
    for _ in range(2):
        _close(run(ids, weights), want)


def test_a_product_that_sums_parts_of_k_in_a_workspace() -> None:
    """The module of this loop has other kernels than one of the loop's name."""
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires SM100-family")
    x = torch.randn(256, 8192, device=CUDA_DEVICE).to(torch.bfloat16)
    w = torch.randn(8192, 256, device=CUDA_DEVICE).to(torch.bfloat16)
    out = torch.empty(256, 256, device=CUDA_DEVICE, dtype=torch.bfloat16)
    own = helion.kernel(doubled_product.fn, static_shapes=True, autotune_effort="none")
    bound = own.bind((x, w, out))
    start = bound._unsearched_default_config().config[CONFIGS_KEY]
    _product, double = cast("list[dict[str, object]]", start)
    split = {
        "block_sizes": [128, 128, 64],
        "cute_split_k_workspace": True,
        "cute_split_k_partitions": 4,
        "cute_split_k_stages": 4,
    }
    config = bound.config_spec.normalized_config({CONFIGS_KEY: [split, double]})
    bound.compile_config(config)(x, w, out)
    want = 2 * (x.double() @ w.double())
    torch.testing.assert_close(out.double(), want, rtol=1e-2, atol=2.0)


@helion.kernel(static_shapes=True, autotune_effort="none")
def _part_of_an_allocation(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    scaled = torch.empty([m + 1, n], dtype=x.dtype, device=x.device)[1:]
    for i, j in hl.tile([m, n]):
        scaled[i, j] = x[i, j] * 2
    hl.barrier()
    for r in hl.tile(m):
        scaled[r, :] = torch.softmax(scaled[r, :], dim=-1)
    return scaled


def test_a_part_of_an_allocation_keeps_one_launch() -> None:
    """Its rows start between two packets, and those of a stand-in would not."""
    x = torch.randn(130, 515, device=CUDA_DEVICE)
    _close(_part_of_an_allocation(x), torch.softmax(x * 2, -1))
    (bound,) = _part_of_an_allocation._bound_kernels.values()
    assert loop_launches_of(bound.config_spec) is None


def test_an_allocation_that_another_number_makes_wider() -> None:
    """The second call runs the code of the first one, over rows of another length."""
    x = torch.randn(64, 96, device=CUDA_DEVICE)
    kernel = helion.kernel(
        wider_above_64.fn, static_shapes=True, autotune_effort="none"
    )
    for n in (16, 65):
        want = torch.nn.functional.pad(torch.exp(x * 2), (0, n > 64))
        _close(kernel(x, n), want)


def test_several_loops_have_no_backward() -> None:
    """It says so, whatever form the config of the forward has."""
    x = torch.randn(192, 1000, device=CUDA_DEVICE)
    kernel = helion.kernel(
        scaled_softmax.fn, static_shapes=True, autotune_effort="none"
    )
    out = kernel(x)
    with pytest.raises(helion.exc.AutodiffNotSupported, match="multiple root graphs"):
        backward(kernel, torch.ones_like(out), x)


@pytest.mark.slow
def test_a_search_tunes_the_loops() -> None:
    x = torch.randn(512, 1024, device=CUDA_DEVICE)
    kernel = helion.kernel(
        scaled_softmax.fn, static_shapes=True, autotune_budget_seconds=45
    )
    _close(kernel(x), torch.softmax(x * 2, -1))
    (bound,) = kernel._bound_kernels.values()
    assert bound._config is not None
    assert loop_launches_of(bound.config_spec) is not None
