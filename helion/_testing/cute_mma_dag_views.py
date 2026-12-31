"""Register-MMA DAG kernels whose operands are transposed views."""

from __future__ import annotations

import importlib
import re
from typing import TYPE_CHECKING

import torch

import helion
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def sum_of_views_mm(
    xt: torch.Tensor, yt: torch.Tensor, w: torch.Tensor, out_t: torch.Tensor
) -> torch.Tensor:
    """``out.t() = w @ (x + y).t()`` over ``xt = x.t()`` and ``yt = y.t()``
    ([K, M] views with strides (1, K)): the derived B operand's columns
    are M's, K elements apart in memory."""
    n, k = w.size()
    _, m = xt.size()
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            summed = xt[tile_k, tile_m] + yt[tile_k, tile_m]
            acc = torch.addmm(acc, w[tile_n, tile_k], summed)
        out_t[tile_n, tile_m] = acc.to(out_t.dtype)
    return out_t


# The register-MMA DAG config the tests run: 128 x 64 x 32 tiles of the
# [N, M] output.
SUM_OF_VIEWS_CONFIG: dict[str, object] = {
    "block_sizes": [128, 64, 32],
    "cute_mma_dag": "warp",
    "cute_mma_dag_warps": 4,
    "cute_mma_dag_stages": 2,
}


def storage_transposed(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor``'s shape over storage whose last two dims are transposed: a
    row of the last dim is a column of memory (``[..., R, C]`` with strides
    ``(..., 1, R)``)."""
    return tensor.transpose(-1, -2).contiguous().transpose(-1, -2)


def _bind_engine(name: str, args: tuple[object, ...]) -> BoundKernel:
    fn = getattr(importlib.import_module("helion.experimental.linear_attention"), name)
    return helion.kernel(fn.fn, backend="cute", static_shapes=True).bind(args)


def transposed_seed_fwd() -> BoundKernel:
    """The row-rescaled linear-attention forward (``chunk_fwd_h_diag_fused``)
    seeded from an h0 in transposed storage: the carry init's columns are
    dv's, 64 elements (128 bytes) apart."""
    bf16, f32 = torch.bfloat16, torch.float32
    k = torch.empty((2, 8, 64, 64), dtype=bf16)
    v = torch.empty((2, 8, 64, 64), dtype=bf16)
    g_last = torch.empty((2, 8, 64), dtype=f32)
    h0 = storage_transposed(torch.empty((2, 64, 64), dtype=bf16))
    return _bind_engine(
        "chunk_fwd_h_diag_fused", (k, v, g_last, h0, None, True, False, False, True)
    )


def transposed_gram_wy() -> BoundKernel:
    """The anchored WY transform (``chunk_fwd_wy_delta_helion``) over a gram
    ``Akk`` in transposed storage: its carries ``A = -(beta * Akk[b])`` and
    ``T = eye + A`` are seeded from pairs whose columns are 128 bytes
    apart."""
    bf16, f32 = torch.bfloat16, torch.float32
    q = torch.empty((16, 64, 128), dtype=bf16)
    v = torch.empty((16, 64, 128), dtype=bf16)
    beta = torch.empty((16, 64), dtype=f32)
    gc = torch.empty((16, 64, 128), dtype=f32)
    akk = storage_transposed(torch.empty((16, 64, 64), dtype=bf16))
    return _bind_engine(
        "chunk_fwd_wy_delta_helion",
        (q, v, beta, gc, akk, torch.empty_like(q), False, True),
    )


def transposed_u_delta() -> BoundKernel:
    """The delta-rule state pass (``chunk_fwd_h_delta_helion``) over a ``u``
    in transposed storage: the derived ``u - w @ h`` reads pairs of u whose
    columns are 128 bytes apart."""
    bf16 = torch.bfloat16
    k = torch.empty((2, 8, 64, 128), dtype=bf16)
    w = torch.empty((2, 8, 64, 128), dtype=bf16)
    u = storage_transposed(torch.empty((2, 8, 64, 64), dtype=bf16))
    h0 = torch.empty((2, 128, 64), dtype=bf16)
    return _bind_engine(
        "chunk_fwd_h_delta_helion", (k, w, u, h0, None, None, False, False, False)
    )


def pair_load_offsets(code: str) -> list[tuple[int, int]]:
    """The offsets of each per-lane pair's two loads from their base, as the
    register-MMA DAG renders them over a tile whose columns are not
    contiguous::

        md_lo_1 = _helion_mma_dag.ldg_bf16_as_f32(md_lb + 16, nc=True)
        md_hi_1 = _helion_mma_dag.ldg_bf16_as_f32(md_lb + 144, nc=True)

    Both loads of each pair share their base."""
    loads: dict[tuple[str, str], tuple[str, int]] = {}
    for kind, index, base, offset in re.findall(
        r"md_(lo|hi)(_\d+)? = \w+\.ldg_bf16_as_f32\("
        r"(md_lb\w*)(?: \+ (\d+))?(?:, nc=True)?\)",
        code,
    ):
        loads[(kind, index)] = (base, int(offset or 0))
    pairs = []
    for (kind, index), (base, low) in loads.items():
        if kind == "lo":
            high_base, high = loads[("hi", index)]
            assert high_base == base, (index, base, high_base)
            pairs.append((low, high))
    return pairs


def pair_load_columns(code: str, *, readonly: bool) -> list[tuple[int, int, int]]:
    """Each per-lane pair's two columns and the column stride in bytes, as
    the tcgen05 DAG renders them over a tile whose columns are not
    contiguous: prefetched (``readonly``, ``nc=True``) at the top of a ring
    iteration::

        md_lo = ...ldg_bf16_as_f32(md_base + ... + cutlass.Int64(md_cb0 + 0) * 128, nc=True)
        md_hi = ...ldg_bf16_as_f32(md_base + ... + cutlass.Int64(md_cb0 + 1) * 128, nc=True)

    or loaded on demand, without ``nc=True``.  Both loads of each pair share
    their column base (``md_cb0``) and row."""
    nc = ", nc=True" if readonly else ""
    loads: dict[tuple[str, str], tuple[str, str, int, int]] = {}
    for kind, index, row, base, column, stride in re.findall(
        r"md_(lo|hi)(_\d+)? = \w+\.ldg_b?f16_as_f32\((.*) \+ "
        rf"cutlass\.Int64\((md_cb\d+) \+ (\d+)\) \* (\d+){nc}\)\n",
        code,
    ):
        loads[(kind, index)] = (row, base, int(column), int(stride))
    pairs = []
    for (kind, index), (row, base, low, stride) in loads.items():
        if kind == "lo":
            high_row, high_base, high, high_stride = loads[("hi", index)]
            assert (high_row, high_base, high_stride) == (row, base, stride), index
            pairs.append((low, high, stride))
    return pairs


def seeded_grad_x(
    grad_out: torch.Tensor, x: torch.Tensor, w: torch.Tensor, s: torch.Tensor
) -> torch.Tensor:
    """examples/se_block.py's ``se_block_bwd_dx`` before the example moved its
    matmul operands to the input dtype: an fp32 (tf32) dot whose A operand is
    the derived chain ``2 * g * x * s * (1 - s)`` over widened half tiles and
    whose B is the widened transposed w tile, with the half-typed ``acc +=
    2.0 * grad_out * s`` seeding the carry, a value derived at the root,
    outside any ring iteration.  The subject of the tf32 derived-chain tests
    of the register-MMA DAGs (``TF32_SE_BLOCK`` in
    ``helion._testing.cute_mma_dag``) and on the GPU."""
    m, n = x.size()
    grad_x = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc += 2.0 * grad_out[tile_m, tile_n] * s[tile_m, tile_n]
        for tile_k in hl.tile(n):
            grad_to_w = (
                2.0
                * grad_out[tile_m, tile_k].to(torch.float32)
                * x[tile_m, tile_k].to(torch.float32)
                * s[tile_m, tile_k].to(torch.float32)
                * (1.0 - s[tile_m, tile_k].to(torch.float32))
            )
            acc += grad_to_w @ w[tile_n, tile_k].to(torch.float32).T
        grad_x[tile_m, tile_n] = acc.to(x.dtype)
    return grad_x


def transposed_grad_seed_dx() -> BoundKernel:
    """``seeded_grad_x`` over a [256, 128] fp16 grad_out in transposed
    storage: the root-derived seed reads pairs of grad_out whose columns are
    256 elements (512 bytes) apart."""
    f16 = torch.float16
    x = torch.empty((256, 128), dtype=f16)
    w = torch.empty((128, 128), dtype=f16)
    grad_out = storage_transposed(torch.empty((256, 128), dtype=f16))
    return helion.kernel(seeded_grad_x, backend="cute", static_shapes=True).bind(
        (grad_out, x, w, x)
    )
