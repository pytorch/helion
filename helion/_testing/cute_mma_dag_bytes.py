"""Small matrix products for byte operand staging tests."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.cute.mma_support import get_cute_mma_support
import helion.language as hl


def byte_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    byte_rhs: hl.constexpr,
    transpose_byte: hl.constexpr,
    wrap_byte: hl.constexpr,
) -> torch.Tensor:
    m = a.size(1) if transpose_byte and not byte_rhs else a.size(0)
    n = hl.specialize(b.size(0) if transpose_byte and byte_rhs else b.size(1))
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for tm in hl.tile(m):
        av = a[:, tm].T if transpose_byte and not byte_rhs else a[tm, :]
        bv = b[:, :].T if transpose_byte and byte_rhs else b[:, :]
        result = hl.zeros([tm, n], dtype=torch.float32)
        for _repeat in hl.grid(2):
            if byte_rhs:
                byte_value = bv + 1 if wrap_byte else bv
                result = hl.dot(av, (byte_value.float() * 0.5).to(av.dtype), acc=result)
            else:
                byte_value = av + 1 if wrap_byte else av
                result = hl.dot((byte_value.float() * 0.5).to(bv.dtype), bv, acc=result)
        out[tm, :] = result
    return out


def byte_loop_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, n = a.size(1), hl.specialize(b.size(1))
    steps = hl.specialize(a.size(0))
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for tm in hl.tile(m):
        result = hl.zeros([tm, n], dtype=torch.float32)
        for step in hl.grid(steps):
            values = (a[step, tm, :].float() * 0.5).to(b.dtype)
            result = hl.dot(values, b[:, :], acc=result)
        out[tm, :] = result
    return out


def scaled_byte_matmul(
    x: torch.Tensor, w: torch.Tensor, s: torch.Tensor
) -> torch.Tensor:
    """``x @ (w * s).T`` with one factor of ``s`` for each 64 elements of a row of w."""
    out = torch.empty((x.size(0), w.size(0)), dtype=torch.float32, device=x.device)
    for tm, tn in hl.tile(out.size()):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(x.size(1)):
            scaled = w[tn, tk].to(torch.float32) * s[tn, tk.index // 64]
            acc = torch.addmm(acc, x[tm, tk], scaled.to(x.dtype).T)
        out[tm, tn] = acc
    return out


def byte_product(
    loop: bool, device: torch.device
) -> tuple[helion.Kernel, tuple[object, ...], torch.Tensor]:
    """A kernel for ``x @ w.T`` with an int8 w of 64 rows, its arguments and the product:
    one tile holds all 512 of K, or there is a ``loop`` over 2048 and a scale of w."""
    k = 2048 if loop else 512
    # (Small integers, so that FP32 holds every sum.)
    x = (torch.arange(64 * k) * 7 % 5 - 2).view(64, k).to(device, torch.bfloat16)
    w = (torch.arange(64 * k) * 11 % 7 - 3).view(64, k).to(device, torch.int8)
    if loop:
        s = (torch.arange(64 * 32) % 3 + 1).view(64, 32).to(device, torch.float32)
        kernel, args = scaled_byte_matmul, (x, w, s)
        scaled = w.float() * s.repeat_interleave(64, 1)
    else:
        # (w / 2 twice)
        kernel, args, scaled = byte_matmul, (x, w, True, True, False), w.float()
    kernel = helion.kernel(kernel, backend="cute", static_shapes=True)
    return kernel, args, x.float() @ scaled.T


def largest_in_rows(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The largest element of each row of ``x @ w.T``, over tiles of the rows of w."""
    out = torch.empty((x.size(0),), dtype=torch.float32, device=x.device)
    for tm in hl.tile(x.size(0)):
        largest = hl.full([tm], float("-inf"), dtype=torch.float32)
        for tn in hl.tile(w.size(0)):
            product = hl.dot(x[tm, :], w[tn, :].T, out_dtype=torch.float32)
            largest = torch.maximum(largest, product.amax(1))
        out[tm] = largest
    return out


def tcgen05_dag_config(tiles: list[int], warps: int) -> helion.Config:
    return helion.Config(
        block_sizes=tiles,
        cute_mma_dag="tcgen05",
        cute_mma_dag_warps=warps,
        cute_mma_dag_stages=1,
    )


def require_byte_mma_mode(mode: str) -> None:
    """Require SM100-family support for native tcgen05 F16/BF16 byte recipes."""
    if mode == "tcgen05" and (
        torch.cuda.get_device_capability()[0] != 10
        or not get_cute_mma_support().tcgen05_f16bf16
    ):
        pytest.skip("requires SM100-family TCgen05 F16/BF16 support")


def byte_rhs_tiled_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty((a.size(0), b.size(1)), dtype=torch.float32, device=a.device)
    for tm, tn in hl.tile((a.size(0), b.size(1))):
        result = hl.zeros((tm, tn), dtype=torch.float32)
        for _repeat in hl.grid(2):
            result = hl.dot(a[tm, :], (b[:, tn].float() * 0.5).to(a.dtype), acc=result)
        out[tm, tn] = result
    return out
