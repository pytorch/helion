"""``x.T @ w``: products whose left operand has its columns along K.

TMA loads them for the tensor cores, in FP32 as in 16 bits.  Rows that are no whole
16-byte packets are copied to padded ones first, and the copy keeps the order of the
operand, whether the loop transposes it or the caller.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.stage_aligned_operands import _has_plain_loops
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import default_cute_mma_support
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only


def _transposed_in_the_loop(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(1), w.size(1)], dtype=x.dtype, device=x.device)
    for i, j in hl.tile(out.shape):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(0)):
            acc = hl.dot(x[k, i].T, w[k, j], acc=acc)
        out[i, j] = acc
    return out


def _both_transposed_in_the_loop(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(1), w.size(0)], dtype=x.dtype, device=x.device)
    for i, j in hl.tile(out.shape):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(0)):
            x_tile = x[k, i]
            acc = acc + x_tile.T @ w[j, k].T
        out[i, j] = acc
    return out


def _gram(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(1), x.size(1)], dtype=x.dtype, device=x.device)
    for i, j in hl.tile(out.shape):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(0)):
            acc = hl.dot(x[k, i].T, x[k, j], acc=acc)
        out[i, j] = acc
    return out


def _gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], dtype=a.dtype, device=a.device)
    for i, j in hl.tile(out.shape):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            acc = hl.dot(a[i, k], b[k, j], acc=acc)
        out[i, j] = acc
    return out


def _transposed_by_the_kernel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    a = x.T
    out = torch.empty([a.size(0), w.size(1)], dtype=x.dtype, device=x.device)
    for i, j in hl.tile(out.shape):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            acc = hl.dot(a[i, k], w[k, j], acc=acc)
        out[i, j] = acc
    return out


# The next two and ``_view_from_row_one`` name one row or one step more than there is: a loop
# that is shorter than the operand is no product for the tensor cores. Nothing launches them.
def _from_row_one(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(1), w.size(1)], dtype=x.dtype, device=x.device)
    for i, j in hl.tile([1, 0], [x.size(1) + 1, w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(0)):
            acc = hl.dot(x[k, i].T, w[k, j], acc=acc)
        out[i, j] = acc
    return out


def _without_the_first_step(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(1), w.size(1)], dtype=x.dtype, device=x.device)
    for i, j in hl.tile(out.shape):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(1, x.size(0) + 1):
            acc = hl.dot(x[k, i].T, w[k, j], acc=acc)
        out[i, j] = acc
    return out


def _under_a_branch(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(1), w.size(1)], dtype=x.dtype, device=x.device)
    for i, j in hl.tile(out.shape):
        if i.begin % 256 == 0:
            acc = hl.zeros([i, j], dtype=torch.float32)
            for k in hl.tile(x.size(0)):
                acc = hl.dot(x[k, i].T, w[k, j], acc=acc)
            out[i, j] = acc
    return out


def _gemm_under_a_branch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([a.size(0), b.size(1)], dtype=a.dtype, device=a.device)
    for i, j in hl.tile(out.shape):
        if i.begin % 256 == 0:
            acc = hl.zeros([i, j], dtype=torch.float32)
            for k in hl.tile(a.size(1)):
                acc = hl.dot(a[i, k], b[k, j], acc=acc)
            out[i, j] = acc
    return out


def _view_from_row_one(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    a = x.view(-1, w.size(0))
    out = torch.zeros([a.size(0), w.size(1)], dtype=x.dtype, device=x.device)
    for i, j in hl.tile([1, 0], [a.size(0) + 1, w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            acc = hl.dot(a[i, k], w[k, j], acc=acc)
        out[i, j] = acc
    return out


def _view_under_a_branch(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    a = x.view(-1, w.size(0))
    out = torch.zeros([a.size(0), w.size(1)], dtype=x.dtype, device=x.device)
    for i, j in hl.tile(out.shape):
        if i.begin % 256 == 0:
            acc = hl.zeros([i, j], dtype=torch.float32)
            for k in hl.tile(a.size(1)):
                acc = hl.dot(a[i, k], w[k, j], acc=acc)
            out[i, j] = acc
    return out


def _every_other_batch(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(0), x.size(2), w.size(1)], dtype=x.dtype, device=x.device)
    for t in hl.grid(0, x.size(0), step=2):
        for i, j in hl.tile([x.size(2), w.size(1)]):
            acc = hl.zeros([i, j], dtype=torch.float32)
            for k in hl.tile(x.size(1)):
                acc = hl.dot(x[t, k, i].T, w[k, j], acc=acc)
            out[t, i, j] = acc
    return out


def _the_later_batches(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(2), w.size(1)], dtype=x.dtype, device=x.device)
    for i, j in hl.tile(out.shape):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for t in range(1, 3):
            for k in hl.tile(x.size(1)):
                acc = hl.dot(x[t, k, i].T, w[k, j], acc=acc)
        out[i, j] = acc
    return out


def _in_fixed_tiles(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(2), w.size(1)], dtype=x.dtype, device=x.device)
    for i, j in hl.tile([0, 0], out.shape, [64, 64]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(0, x.size(1), 32):
            acc = hl.dot(x[0, k, i].T, w[k, j], acc=acc)
        out[i, j] = acc
    return out


def _gathered_right_operand(x: torch.Tensor, flat_w: torch.Tensor) -> torch.Tensor:
    n = flat_w.size(0) // x.size(0)
    out = torch.empty([x.size(1), n], dtype=x.dtype, device=x.device)
    for i, j in hl.tile(out.shape):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(0)):
            places = k.index[:, None] * n + j.index[None, :]
            acc = hl.dot(x[k, i].T, flat_w[places], acc=acc)
        out[i, j] = acc
    return out


def _batched(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), a.size(1), b.size(2)], dtype=a.dtype, device=a.device)
    for t, i, j in hl.tile(out.shape):
        acc = hl.zeros([t, i, j], dtype=torch.float32)
        for k in hl.tile(a.size(2)):
            acc = torch.baddbmm(acc, a[t, i, k], b[t, k, j])
        out[t, i, j] = acc.to(out.dtype)
    return out


def _bound(
    fn: Callable[..., torch.Tensor],
    dtype: torch.dtype,
    *args: torch.Tensor,
    config: helion.Config | None = None,
) -> tuple[BoundKernel, str]:
    """``fn`` bound for a B200, and the code of ``config`` or of its default."""
    kernel = helion.kernel(fn, backend="cute", static_shapes=True, dot_precision="tf32")
    with cpu_render_target(
        mma_support=default_cute_mma_support(tcgen05_tf32=True),
        forbid_native=False,
        fake_device_sm_count=148,
        reduction_smem_budget_bytes=232448,
    ):
        bound = kernel._bind_isolated([arg.to(dtype) for arg in args])
        return bound, bound.to_code(config or bound.config_spec.default_config())


def _copies(bound: BoundKernel) -> list[str]:
    """The statements that copy operands ahead of every launch."""
    return [
        text
        for statement in bound.host_function.body
        if "constant_pad_nd" in (text := ast.unparse(statement))
    ]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_large_operands_are_copied_in_their_own_order(dtype: torch.dtype) -> None:
    # 1001 columns are 2002 or 4004 bytes. Without the copies threads loaded single
    # elements: 774 us untuned on a GB300 for M x N x K = 1001 x 1000 x 1000 in BF16,
    # and 8.7 with them.
    x, w = torch.empty(512, 1001), torch.empty(512, 1024)
    bound, code = _bound(_transposed_in_the_loop, dtype, x, w)
    assert _copies(bound) == ["x = torch.constant_pad_nd(x, [0, 23])[:, :1001]"]
    assert "tma_atom_a" in code
    bound, code = _bound(_gemm, dtype, x.T, w)
    assert _copies(bound) == ["a = torch.constant_pad_nd(a.mT, [0, 23])[:, :1001].mT"]
    assert "tma_atom_a" in code
    # (One copy serves both reads.)
    bound, code = _bound(_gram, dtype, x)
    assert _copies(bound) == ["x = torch.constant_pad_nd(x, [0, 23])[:, :1001]"]
    assert "tma_atom_a" in code


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_small_operands_leave_the_copies_to_the_config(dtype: torch.dtype) -> None:
    x, w, narrow = torch.empty(500, 333), torch.empty(500, 256), torch.empty(256, 500)
    for fn, args, copied in (
        (_transposed_in_the_loop, (x, w), ["x"]),
        (_both_transposed_in_the_loop, (x, narrow), ["x", "w"]),
        (_gemm, (x.T, w), ["a"]),
    ):
        bound, code = _bound(fn, dtype, *args)
        assert not _copies(bound)
        targets = [copy.target for copy in bound.config_spec.tcgen05.precopies]
        # (500 FP32 elements are whole packets, 500 BF16 ones are not.)
        assert targets == (copied if dtype == torch.bfloat16 else copied[:1])
        assert "tma_atom_a" in code


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_a_view_of_an_operand_beside_the_copy_of_the_other(dtype: torch.dtype) -> None:
    """The copy is a tensor of its own, and leaves ``x.T`` where it was."""
    x, w = torch.empty(512, 1024), torch.empty(512, 1001)
    bound, code = _bound(_transposed_by_the_kernel, dtype, x, w)
    assert _copies(bound) == ["w = torch.constant_pad_nd(w, [0, 23])[:, :1001]"]
    assert "tma_atom_a" in code


@pytest.mark.parametrize("fn", [_view_from_row_one, _view_under_a_branch])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_a_view_in_other_loops_keeps_its_program(
    fn: Callable[..., torch.Tensor], dtype: torch.dtype
) -> None:
    """The copy of ``w`` kept such a product from the pipeline, which would compute other
    rows of the first one (``CuteTcgen05Config.plain_loops``)."""
    x, w = torch.empty(1024, 2, 512), torch.empty(512, 513)
    for config in (None, helion.Config(block_sizes=[128, 128, 32])):
        bound, code = _bound(fn, dtype, x, w, config=config)
        pad = 63 if dtype == torch.bfloat16 else 31
        assert _copies(bound) == [f"w = torch.constant_pad_nd(w, [0, {pad}])[:, :513]"]
        assert "tma_atom_a" not in code


def test_fp32_batches_load_the_columns_of_a() -> None:
    # 64 x 512 x 512 x 512 took 4150 us untuned on a GB300 in plain loops, and takes
    # 37.4 now (torch.bmm: 37.2).
    a, b = torch.empty(8, 512, 256).mT, torch.empty(8, 512, 256)
    bound, code = _bound(_batched, torch.float32, a, b)
    assert bound.config_spec.tcgen05.search_enabled
    assert "TFloat32" in code
    assert "tma_atom_a" in code


@pytest.mark.parametrize(
    "fn", [_from_row_one, _without_the_first_step, _under_a_branch]
)
@pytest.mark.parametrize("config", [None, helion.Config(block_sizes=[128, 128, 32])])
def test_fp32_products_that_the_pipeline_gets_wrong_stay_off_it(
    fn: Callable[..., torch.Tensor], config: helion.Config | None
) -> None:
    """It drops the start of a loop inside a tile, and has no persistent schedule under
    an ``if`` (KNOWN_GAPS.md, cute-tcgen05-gemm-misaddresses-offset-roots and
    cute-persistent-tcgen05-contraction-under-an-if)."""
    # (1001 columns are no whole packets, but nothing would load a copy.)
    for m in (1024, 1001):
        x, w = torch.empty(512, m), torch.empty(512, 256)
        bound, code = _bound(fn, torch.float32, x, w, config=config)
        assert not bound.config_spec.tcgen05.search_enabled
        assert not _copies(bound)
        assert not bound.config_spec.tcgen05.precopies
        assert "tma_atom" not in code


@pytest.mark.parametrize(
    ("fn", "by_columns"),
    [(_every_other_batch, False), (_the_later_batches, False), (_in_fixed_tiles, True)],
)
def test_the_copies_know_which_loops_the_pipeline_takes(
    fn: Callable[..., torch.Tensor], by_columns: bool
) -> None:
    """They are chosen from the source, and the pipeline from the graph of the kernel."""
    x, w = torch.empty(4, 512, 1001), torch.empty(512, 256)
    bound, _code = _bound(fn, torch.float32, x, w)
    assert bound.config_spec.tcgen05.plain_loops == by_columns
    assert _has_plain_loops(bound.host_function, set()) == by_columns
    assert by_columns or not _copies(bound)


def test_an_fp32_operand_under_a_branch_is_copied_by_rows() -> None:
    # The pipeline loads the rows of A there, not its columns.
    args = torch.empty(512, 1001).T, torch.empty(512, 256)
    bound, _code = _bound(_gemm_under_a_branch, torch.float32, *args)
    assert _copies(bound) == ["a = torch.constant_pad_nd(a, [0, 32])[:, :512]"]


def test_a_gathered_right_operand_binds() -> None:
    _bound(
        _gathered_right_operand,
        torch.bfloat16,
        torch.empty(512, 1001),
        torch.empty(512 * 64),
    )


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cuda_products_of_a_transposed_left_operand(dtype: torch.dtype) -> None:
    def whole_numbers(*size: int) -> torch.Tensor:
        return torch.randint(-3, 4, size, generator=generator).to(DEVICE, dtype)

    generator = torch.Generator().manual_seed(11)
    # Rows of whole packets, which TMA loads, and odd ones, of which it loads a copy.
    even, right = whole_numbers(264, 136), whole_numbers(264, 72)
    odd, beside = whole_numbers(261, 133), whole_numbers(261, 72)
    batches = whole_numbers(3, 264, 136), whole_numbers(3, 264, 72)
    for fn, args, wanted in (
        (_both_transposed_in_the_loop, (even, right.T.contiguous()), (even, right)),
        (_batched, (batches[0].mT, batches[1]), batches),
        (_transposed_in_the_loop, (odd, beside), (odd, beside)),
        (_gram, (odd,), (odd, odd)),
        (_gemm, (odd.T, beside), (odd, beside)),
    ):
        kernel = helion.kernel(
            fn,
            backend="cute",
            static_shapes=True,
            autotune_effort="none",
            dot_precision="tf32",
        )
        left, other = (operand.double() for operand in wanted)
        torch.testing.assert_close(
            kernel(*args), (left.mT @ other).to(dtype), rtol=0, atol=0
        )
