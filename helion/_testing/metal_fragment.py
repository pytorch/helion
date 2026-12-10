"""Kernels the Metal fragment-matmul tests share: the GPU module
(``test/test_metal_fragment_mma.py``) runs them, and the CPU-only
``test/test_metal_fragment_*.py`` modules read their config specs, seeds,
code and MSL."""

from __future__ import annotations

import contextlib
import re
from typing import TYPE_CHECKING
from unittest import mock

import torch

import helion
from helion._compiler.metal import fragment_mma
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Generator

F32 = torch.float32


def e4m3(b: torch.Tensor) -> torch.Tensor:
    """E4M3 byte (an integer tensor) -> float32, via half bits times 2^8."""
    h = ((b & 0x7F) << 7) | ((b & 0x80) << 8)
    return h.to(torch.int16).view(torch.float16).to(F32) * 256.0


def fragment_config(
    block_sizes: list[int], num_threads: list[int] | None = None, **knobs: object
) -> helion.Config:
    """A ``metal_matmul="fragment"`` config at ``num_warps=1`` (one SIMD
    group runs each K loop) unless ``knobs`` set it."""
    extra = {} if num_threads is None else {"num_threads": num_threads}
    return helion.Config.from_dict(
        {
            "block_sizes": block_sizes,
            **extra,
            "metal_matmul": "fragment",
            "num_warps": 1,
            **knobs,
        }
    )


@helion.kernel(backend="metal", static_shapes=True)
def k_from_16(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """x[:, 16:] @ y[16:]: a K loop from a known offset, over operands it
    converts to half, whose loads a fragment run can issue a tile early."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(16, k):
            a = x[tile_m, tile_k].to(torch.float16)
            b = y[tile_k, tile_n].to(torch.float16)
            acc = torch.addmm(acc, a, b)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def nvfp4_rows(x: torch.Tensor, wq: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """nvfp4 x @ W.T: an E2M1 code (nibble k % 8 of word k // 8) through
    half bits, times its E4M3 group scale; bf16 result."""
    m, k = x.size()
    n = wq.size(0)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            words = wq[tile_n, tile_k.index // 8]
            nib = (words >> ((tile_k.index % 8) * 4)[None, :]) & 0xF
            q = (((nib & 7) << 9) | ((nib & 8) << 12)).to(torch.int16)
            sc = e4m3(s[tile_n, tile_k.index // 16].to(torch.int32)) * 16384.0
            w = q.view(torch.float16).to(F32) * sc
            acc = torch.addmm(acc, x[tile_m, tile_k], w.T.to(x.dtype))
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def fp8_rows(x: torch.Tensor, wq: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """mxfp8 x @ W.T: an E4M3 code (byte k % 4 of word k // 4) times its
    E8M0 scale per 32 elements, as hl.dot."""
    m, k = x.size()
    n = wq.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            words = wq[tile_n, tile_k.index // 4]
            byte = (words >> ((tile_k.index % 4) * 8)[None, :]) & 0xFF
            sc = (s[tile_n, tile_k.index // 32].to(torch.int32) << 23).view(F32)
            w = (e4m3(byte) * sc).to(x.dtype)
            acc = hl.dot(x[tile_m, tile_k], w.T, acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def two_shared_rhs(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two products of x in one K loop, each with its own computed rhs (exact
    in half: powers of two), which ``metal_fragment_share`` shares through
    threadgroup tiles: two shared runs a K tile."""
    m, k = x.size()
    n = y.size(1)
    out_y = torch.empty([m, n], dtype=torch.float32, device=x.device)
    out_z = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc_y = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc_z = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc_y = torch.addmm(acc_y, x[tile_m, tile_k], y[tile_k, tile_n] * 2)
            acc_z = torch.addmm(acc_z, x[tile_m, tile_k], z[tile_k, tile_n] * 4)
        out_y[tile_m, tile_n] = acc_y
        out_z[tile_m, tile_n] = acc_z
    return out_y, out_z


@helion.kernel(backend="metal", static_shapes=True)
def views_epilogue(
    x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """Both operands device views; a stored epilogue reads a bias over N."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = torch.relu(acc + bias[tile_n][None, :])
    return out


@helion.kernel(backend="metal", static_shapes=True)
def held_bfloat(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The accumulator rounded to bfloat, which two stores read: a bfloat
    value held in a lane's registers (``fragment_lines.plan_holds``)."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    out2 = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        p = acc.to(torch.bfloat16)
        out[tile_m, tile_n] = p
        out2[tile_m, tile_n] = (p.float() * -2.0).to(torch.bfloat16)
    return out, out2


@helion.kernel(backend="metal", static_shapes=True)
def seeded_rhs(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Only the rhs computed, so the accumulator is transposed, and seeded
    from c."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = c[tile_m, tile_n].to(F32)
        for tile_k in hl.tile(k):
            b = (y[tile_k, tile_n].to(F32) * 2.0).to(x.dtype)
            acc = torch.addmm(acc, x[tile_m, tile_k], b)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def two_groups(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two matmuls of x in one K loop, each result stored."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    out2 = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        a = hl.zeros([tile_m, tile_n], dtype=F32)
        b = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            xt = x[tile_m, tile_k]
            a = torch.addmm(a, xt, y[tile_k, tile_n])
            b = torch.addmm(b, xt, z[tile_k, tile_n])
        out[tile_m, tile_n] = a
        out2[tile_m, tile_n] = b
    return out, out2


@helion.kernel(backend="metal", static_shapes=True)
def filled(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """x @ y + 0.5: an accumulator that starts from 0.5."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.full([tile_m, tile_n], 0.5, dtype=F32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


def nvfp4_cpu_args(rows: int = 8) -> tuple[torch.Tensor, ...]:
    """CPU arguments for ``nvfp4_rows`` (``rows`` rows, K 256, N 48), for
    the tests that read only its config spec and code."""
    return (
        torch.randn(rows, 256).to(torch.bfloat16),
        torch.randint(-(2**31), 2**31 - 1, (48, 32), dtype=torch.int32),
        torch.randint(0, 0x60, (48, 16), dtype=torch.uint8),
    )


@helion.kernel(backend="metal", static_shapes=True)
def affine_mm(
    x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor
) -> torch.Tensor:
    """x @ W.T for W in MLX's affine format: ``W[n, k] = scales[n, g] * code +
    biases[n, g]``, ``g = k // group``, with the codes packed little-endian in
    int16 words w [N, K * bits / 16]; the bit width and the group follow
    from the shapes.  A code that straddles two words (5 bits: 4 of every
    16; 6 bits: 2 of every 8) reads both.  The product runs on float
    operands, the weight unrounded."""
    m, k = x.size()
    n, kw = w.size()
    bits = 16 * kw // k
    group = k // scales.size(1)
    mask = (1 << bits) - 1
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            bit = tile_k.index * bits
            lo = w[tile_n, bit // 16].to(torch.int32) & 0xFFFF
            if 16 % bits == 0:
                q = (lo >> (bit % 16)[None, :]) & mask
            else:
                nxt = torch.clamp(bit // 16 + 1, max=kw - 1)
                hi = w[tile_n, nxt].to(torch.int32) & 0xFFFF
                q = ((lo | (hi << 16)) >> (bit % 16)[None, :]) & mask
            grp = tile_k.index // group
            deq = q.to(F32) * scales[tile_n, grp].to(F32) + biases[tile_n, grp].to(F32)
            acc = torch.addmm(acc, x[tile_m, tile_k].to(F32), deq.T)
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def affine_mm_f16(
    x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor
) -> torch.Tensor:
    """:func:`affine_mm` with the dequantized weight rounded to x's dtype, so
    the product runs on x as it is, a 16-bit device view beside the weight:
    MLX's quantized matmul over many rows on an M5.  The codes may be packed
    in 8-bit words too, and a row of w may hold one word past its codes,
    which a code's next word then reads unclamped (:func:`affine_args`)."""
    m, k = x.size()
    n, kw = w.size()
    word = 8 * w.element_size()
    padded = word * kw % k != 0
    bits = word * (kw - padded) // k
    group = k // scales.size(1)
    mask = (1 << bits) - 1
    ones = (1 << word) - 1
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            bit = tile_k.index * bits
            lo = w[tile_n, bit // word].to(torch.int32) & ones
            if word % bits == 0:
                q = (lo >> (bit % word)[None, :]) & mask
            else:
                if padded:
                    nxt = bit // word + 1
                else:
                    nxt = torch.clamp(bit // word + 1, max=kw - 1)
                hi = w[tile_n, nxt].to(torch.int32) & ones
                q = ((lo | (hi << word)) >> (bit % word)[None, :]) & mask
            grp = tile_k.index // group
            deq = q.to(F32) * scales[tile_n, grp].to(F32) + biases[tile_n, grp].to(F32)
            acc = torch.addmm(acc, x[tile_m, tile_k], deq.to(x.dtype).T)
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def affine_swiglu_f16(
    x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor
) -> torch.Tensor:
    """silu(g) * u for [g | u] = x @ W.T, W :func:`affine_mm_f16`'s weight in
    int16 words with its first N / 2 rows the gate's (an MLP's fused gate and
    up projection): the gate's and the up projection's ops side by side over
    the same x tiles, whose results the epilogue reads together at each
    element (partners, ``mpp_matmul._classify_partner_uses``)."""
    m, k = x.size()
    n2, kw = w.size()
    n = n2 // 2
    bits = 16 * kw // k
    group = k // scales.size(1)
    mask = (1 << bits) - 1
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc_g = hl.zeros([tile_m, tile_n], dtype=F32)
        acc_u = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            up = (tile_n.index + n)[:, None]
            bit = tile_k.index * bits
            grp = tile_k.index // group
            word = (bit // 16)[None, :]
            shift = (bit % 16)[None, :]
            nxt = torch.clamp(bit // 16 + 1, max=kw - 1)
            lo_g = w[tile_n, bit // 16].to(torch.int32) & 0xFFFF
            hi_g = w[tile_n, nxt].to(torch.int32) & 0xFFFF
            lo_u = w[up, word].to(torch.int32) & 0xFFFF
            hi_u = w[up, nxt[None, :]].to(torch.int32) & 0xFFFF
            q_g = ((lo_g | (hi_g << 16)) >> shift) & mask
            q_u = ((lo_u | (hi_u << 16)) >> shift) & mask
            deq_g = q_g.to(F32) * scales[tile_n, grp].to(F32) + biases[tile_n, grp].to(
                F32
            )
            deq_u = q_u.to(F32) * scales[up, grp[None, :]].to(F32) + biases[
                up, grp[None, :]
            ].to(F32)
            acc_g = torch.addmm(acc_g, x[tile_m, tile_k], deq_g.to(x.dtype).T)
            acc_u = torch.addmm(acc_u, x[tile_m, tile_k], deq_u.to(x.dtype).T)
        g = acc_g.to(x.dtype)
        u = acc_u.to(x.dtype)
        out[tile_m, tile_n] = g * torch.sigmoid(g) * u
    return out


def swiglu_reference(args: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """:func:`affine_swiglu_f16` in float64 on the CPU, the weight rounded to
    half as its ops round it."""
    full = affine_reference(args, torch.float16)
    n = full.size(1) // 2
    g, u = full[:, :n], full[:, n:]
    return g * torch.sigmoid(g) * u


def affine_args(
    bits: int,
    group: int,
    m: int,
    n: int,
    k: int,
    device: str = "cpu",
    words: torch.dtype = torch.int16,
    padded: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Arguments of :func:`affine_mm`: random fp16 rows, codes packed in
    ``words`` (``torch.int16`` or, for :func:`affine_mm_f16`, ``torch.uint8``),
    one word more a row if ``padded``, and scales and biases."""
    gen = torch.Generator().manual_seed(bits * 1000 + m)
    x = torch.randn(m, k, generator=gen).to(torch.float16)
    word = 8 * words.itemsize
    low, high = (0, 256) if words == torch.uint8 else (-(2**15), 2**15)
    w = torch.randint(
        low, high, (n, k * bits // word + padded), generator=gen, dtype=words
    )
    scales = (torch.rand(n, k // group, generator=gen) * 0.02).to(torch.float16)
    biases = (torch.randn(n, k // group, generator=gen) * 0.02).to(torch.float16)
    return tuple(t.to(device) for t in (x, w, scales, biases))


def affine_reference(
    args: tuple[torch.Tensor, ...], weight: torch.dtype = torch.float64
) -> torch.Tensor:
    """:func:`affine_mm` in float64 on the CPU, the dequantized weight rounded
    to ``weight`` first (:func:`affine_mm_f16`'s ``torch.float16``)."""
    x, w, scales, biases = (t.cpu() for t in args)
    n, kw = w.shape
    k = x.size(1)
    word = 8 * w.element_size()
    bits = word * (kw - (word * kw % k != 0)) // k
    group = k // scales.size(1)
    words = w.to(torch.int64) & ((1 << word) - 1)
    bit = torch.arange(k) * bits
    lo = words[:, bit // word]
    hi = words[:, torch.clamp(bit // word + 1, max=kw - 1)]
    codes = ((lo | (hi << word)) >> (bit % word)) & ((1 << bits) - 1)
    grp = torch.arange(k) // group
    deq = codes.double() * scales.double()[:, grp] + biases.double()[:, grp]
    return x.double() @ deq.to(weight).double().T


def fragment_transposed(msl: str) -> bool:
    """Whether a fragment matmul's accumulator is transposed in its MSL: its
    A fragments' rows run over N (``fragment_mma.transposed``), under a row
    split (``metal_fragment_row_split``) offset to the SIMD group's share,
    on either atom (``fragment_mma.FragmentAtom``)."""
    a_rows = re.search(
        r"int (_e_[mn]) = (?:8 \* \(_fi >> 1\)|16 \* \(_fi >> 4\) \+ "
        r"8 \* \(\(_fi >> 2\) & 1\)) \+ _fm(?: \+ _frag_sg \* \d+)?;",
        msl,
    )
    assert a_rows is not None, "no fragment run"
    return a_rows.group(1) == "_e_n"


@contextlib.contextmanager
def fragment_atom(nax: bool) -> Generator[None, None, None]:
    """Fragment runs take the M5's 16x16 atom (``nax``) wherever a plan
    admits it, or the 8x8 atom everywhere, whatever GPU (or none) runs the
    codegen: ``fragment_mma.nax_available`` patched.  Tests of one atom's
    MSL then hold on every machine; the 16x16 atom's kernels run correctly
    only on a GPU whose cooperative tensors take its layout (an M5)."""
    with mock.patch.object(fragment_mma, "nax_available", return_value=nax):
        yield


@helion.kernel(backend="metal", static_shapes=True)
def jagged_rows(
    a_packed: torch.Tensor, b: torch.Tensor, group_offsets: torch.Tensor
) -> torch.Tensor:
    """A jagged grouped GEMM over one ``hl.grid`` of (group, M tile, N tile)
    work items (the Metal benchmark's grouped_gemm): each group's rows of
    ``a_packed`` times ``b``, rows masked at the group's end, which is data,
    columns at N's and K at its tail."""
    block_m = hl.register_block_size(16, 128)
    block_n = hl.register_block_size(16, 128)
    total_m, k = a_packed.shape
    n = b.size(1)
    out = torch.zeros([total_m, n], dtype=F32, device=a_packed.device)
    groups = group_offsets.size(0) - 1
    num_m = (total_m + block_m - 1) // block_m
    num_n = (n + block_n - 1) // block_n
    for g, m_tile, n_tile in hl.grid([groups, num_m, num_n]):
        start = group_offsets[g]
        end = group_offsets[g + 1]
        base = start + m_tile * block_m
        if base < end:
            rows = base + hl.arange(block_m)
            cols = n_tile * block_n + hl.arange(block_n)
            rv = rows < end
            cv = cols < n
            acc = hl.zeros([block_m, block_n], dtype=F32)
            for tk in hl.tile(k):
                a_blk = hl.load(
                    a_packed,
                    [rows, tk.index],
                    extra_mask=rv[:, None],  # pyrefly: ignore[bad-index]
                )
                b_blk = hl.load(
                    b,
                    [tk.index, cols],
                    extra_mask=cv[None, :],  # pyrefly: ignore[bad-index]
                )
                acc = torch.addmm(acc, a_blk, b_blk)
            # pyrefly: ignore[bad-index]
            valid = rv[:, None] & cv[None, :]
            hl.store(out, [rows, cols], acc, extra_mask=valid)
    return out


def jagged_args(
    sizes: tuple[int, ...], k: int, n: int, dtype: torch.dtype, device: str
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    """``jagged_rows``' arguments for groups of ``sizes`` rows on ``device``,
    and its float64 reference on the CPU: every row of each group's ``a``
    times ``b``."""
    a = torch.randn(sum(sizes), k, device=device, dtype=dtype)
    b = torch.randn(k, n, device=device, dtype=dtype)
    starts = [0]
    for size in sizes:
        starts.append(starts[-1] + size)
    offsets = torch.tensor(starts, device=device, dtype=torch.int32)
    return (a, b, offsets), a.cpu().double() @ b.cpu().double()


@helion.kernel(backend="metal", static_shapes=True)
def batched_k_loop(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """x @ y per batch: a ``torch.baddbmm`` K loop on each batch tile, the
    lhs computed (scaled), the rhs a view, a stored epilogue."""
    b, m, k = x.size()
    n = y.size(2)
    out = torch.empty([b, m, n], dtype=F32, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            a = (x[tile_b, tile_m, tile_k] * 0.5).to(x.dtype)
            acc = torch.baddbmm(acc, a, y[tile_b, tile_k, tile_n])
        out[tile_b, tile_m, tile_n] = acc + 1.0
    return out


@helion.kernel(backend="metal", static_shapes=True)
def batched_whole_k(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """x @ y.T per batch over a ':' K, as attention's scores: one
    ``torch.bmm`` run per batch tile and N tile of an inner loop.  The lhs,
    loaded before the loop, is computed (re-run at each element); the rhs
    is a transposed view."""
    b, m, k = x.size()
    n = y.size(1)
    out = torch.empty([b, m, n], dtype=F32, device=x.device)
    for tile_b, tile_m in hl.tile([b, m]):
        q = x[tile_b, tile_m, :]
        for tile_n in hl.tile(n):
            s = torch.bmm(q, y[tile_b, tile_n, :].transpose(1, 2), F32)
            out[tile_b, tile_m, tile_n] = s
    return out


@helion.kernel(backend="metal", static_shapes=True)
def matmul_softmax(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """softmax(x @ y, dim=1), N whole: two row reductions of the K loop's
    accumulator (its max and the sum of its exponentials) that the store's
    element loop reads at each element."""
    m, k = x.size()
    n = hl.specialize(y.size(1))
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, n], dtype=F32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, :])
        mx = torch.amax(acc, 1)
        p = torch.exp(acc - mx[:, None])
        out[tile_m, :] = p / p.sum(1)[:, None]
    return out


#: :func:`matmul_softmax` under ``fast_math``.
matmul_softmax_fast = helion.kernel(
    matmul_softmax.fn, backend="metal", static_shapes=True, fast_math=True
)


@helion.kernel(backend="metal", static_shapes=True, fast_math=True)
def two_range_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kb: torch.Tensor,
    vb: torch.Tensor,
) -> torch.Tensor:
    """Attention per batch over keys in two ranges read in turn, ``k`` then
    ``kb`` (and ``v`` then ``vb``), as the DFlash drafter reads its
    context's keys and then its block's: the output accumulator, row max
    and row sum the first range's loop gives back start the second's.
    Scores in base 2: softmax(ln 2 * q [k; kb]^T) [v; vb]
    (:func:`two_range_reference`)."""
    b, m, d = q.size()
    hl.specialize(d)
    out = torch.empty([b, m, d], dtype=F32, device=q.device)
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=F32)
        l_i = hl.zeros([tile_b, tile_m], dtype=F32)
        acc = hl.zeros([tile_b, tile_m, d], dtype=F32)
        qt = q[tile_b, tile_m, :]
        for tile_n in hl.tile(k.size(1)):
            s = torch.bmm(qt, k[tile_b, tile_n, :].transpose(1, 2), out_dtype=F32)
            m_new = torch.maximum(m_i, torch.amax(s, -1))
            p = torch.exp2(s - m_new[:, :, None])
            alpha = torch.exp2(m_i - m_new)
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = acc * alpha[:, :, None]
            acc = torch.baddbmm(acc, p.to(v.dtype), v[tile_b, tile_n, :])
            m_i = m_new
        for tile_c in hl.tile(kb.size(1)):
            s = torch.bmm(qt, kb[tile_b, tile_c, :].transpose(1, 2), out_dtype=F32)
            m_new = torch.maximum(m_i, torch.amax(s, -1))
            p = torch.exp2(s - m_new[:, :, None])
            alpha = torch.exp2(m_i - m_new)
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = acc * alpha[:, :, None]
            acc = torch.baddbmm(acc, p.to(vb.dtype), vb[tile_b, tile_c, :])
            m_i = m_new
        out[tile_b, tile_m, :] = acc / l_i[:, :, None]
    return out


def two_range_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kb: torch.Tensor,
    vb: torch.Tensor,
) -> torch.Tensor:
    """:func:`two_range_attention`'s result in float64 on the CPU."""
    qd = q.cpu().double()
    keys = torch.cat([k.cpu().double(), kb.cpu().double()], 1)
    values = torch.cat([v.cpu().double(), vb.cpu().double()], 1)
    w = torch.softmax(qd @ keys.transpose(1, 2) * 0.6931471805599453, -1)
    return w @ values


@helion.kernel(backend="metal", static_shapes=True)
def row_lse(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """logsumexp(x @ y, dim=1), online over N tiles: a ':' K matmul per N
    tile, whose row max and row sum update a running max and sum the N loop
    carries, then stored per row."""
    m = x.size(0)
    hl.specialize(x.size(1))
    n = y.size(1)
    lse = torch.empty([m], dtype=F32, device=x.device)
    for tile_m in hl.tile(m):
        m_i = hl.full([tile_m], float("-inf"), dtype=F32)
        l_i = hl.zeros([tile_m], dtype=F32)
        q = x[tile_m, :]
        for tile_n in hl.tile(n):
            s = torch.mm(q, y[:, tile_n])
            m_new = torch.maximum(m_i, torch.amax(s, 1))
            p = torch.exp(s - m_new[:, None])
            l_i = l_i * torch.exp(m_i - m_new) + torch.sum(p, 1)
            m_i = m_new
        lse[tile_m] = m_i + torch.log(l_i)
    return lse


@helion.kernel(backend="metal", static_shapes=True)
def online_rescale(
    x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """An accumulator rescaled before each N tile's matmul by a row value,
    as attention rescales its output: ``acc = acc * exp(m - m_new)[:, None]
    + w[:, tile_n] @ v[tile_n]``, m the running row max of x @ y; the
    epilogue reads the final max."""
    m = x.size(0)
    hl.specialize(x.size(1))
    n = y.size(1)
    d = hl.specialize(v.size(1))
    out = torch.empty([m, d], dtype=F32, device=x.device)
    for tile_m in hl.tile(m):
        m_i = hl.full([tile_m], float("-inf"), dtype=F32)
        acc = hl.zeros([tile_m, d], dtype=F32)
        for tile_n in hl.tile(n):
            s = torch.mm(x[tile_m, :], y[:, tile_n])
            m_new = torch.maximum(m_i, torch.amax(s, 1))
            acc = acc * torch.exp(m_i - m_new)[:, None]
            acc = torch.addmm(acc, w[tile_m, tile_n], v[tile_n, :])
            m_i = m_new
        out[tile_m, :] = acc * torch.exp(m_i)[:, None]
    return out


def online_rescale_ref(
    x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, v: torch.Tensor, block_n: int
) -> torch.Tensor:
    """``online_rescale``'s result in float64 on the CPU, over N tiles of
    ``block_n``: each tile's product scaled by exp of the running max after
    it."""
    xd, yd, wd, vd = (t.cpu().double() for t in (x, y, w, v))
    s = xd @ yd
    out = torch.zeros(x.size(0), v.size(1), dtype=torch.float64)
    run = torch.full((x.size(0),), float("-inf"), dtype=torch.float64)
    for n0 in range(0, y.size(1), block_n):
        run = torch.maximum(run, s[:, n0 : n0 + block_n].amax(1))
        out += (wd[:, n0 : n0 + block_n] @ vd[n0 : n0 + block_n]) * run.exp()[:, None]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def chained_rhs(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``w @ exp(x @ y)`` over M tiles: each tile's scores, a ':' K matmul,
    feed the rhs of the accumulating matmul, whose K is their M (and whose
    M, w's rows, a ':' slice)."""
    m = x.size(0)
    hl.specialize(x.size(1))
    n = y.size(1)
    d = hl.specialize(w.size(0))
    out = torch.empty([d, n], dtype=F32, device=x.device)
    for tile_n in hl.tile(n):
        acc = hl.zeros([d, tile_n], dtype=F32)
        for tile_m in hl.tile(m):
            s = torch.mm(x[tile_m, :], y[:, tile_n])
            acc = torch.addmm(acc, w[:, tile_m], torch.exp(s))
        out[:, tile_n] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def chained_half(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``w @ (x @ y)`` over M tiles on 16-bit operands: each tile's product,
    accumulated in float and rounded to x's dtype, is the rhs of the
    accumulating matmul, whose K is its M (:func:`chained_rhs`'s chain)."""
    m = x.size(0)
    hl.specialize(x.size(1))
    n = y.size(1)
    d = hl.specialize(w.size(0))
    out = torch.empty([d, n], dtype=F32, device=x.device)
    for tile_n in hl.tile(n):
        acc = hl.zeros([d, tile_n], dtype=F32)
        for tile_m in hl.tile(m):
            s = hl.dot(x[tile_m, :], y[:, tile_n], out_dtype=F32)
            acc = torch.addmm(acc, w[:, tile_m], s.to(x.dtype))
        out[:, tile_n] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def mixed_dot(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A float32 accumulation of ``x @ y`` over a K loop, the operands of two
    float dtypes (``mpp_matmul._check_dtypes``)."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def mixed_pv_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """One head's ``softmax(q k^T) v`` with P rounded to float16 against v's
    bfloat16 tile: a chained lhs (P from its scores' fragments) of another
    float dtype than its rhs, the 8da4w build's "mix" attention product."""
    m, d = q.size()
    n = k.size(0)
    hl.specialize(d)
    out = torch.empty([m, d], dtype=F32, device=q.device)
    for tile_m in hl.tile(m):
        m_i = hl.full([tile_m], float("-inf"), dtype=F32)
        l_i = hl.zeros([tile_m], dtype=F32)
        acc = hl.zeros([tile_m, d], dtype=F32)
        for tile_n in hl.tile(n):
            s = hl.dot(q[tile_m, :], k[tile_n, :].T, out_dtype=F32)
            m_ij = torch.maximum(m_i, torch.amax(s, -1))
            p = torch.exp(s - m_ij[:, None])
            alpha = torch.exp(m_i - m_ij)
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = acc * alpha[:, None]
            acc = hl.dot(p.to(torch.float16), v[tile_n, :], acc=acc)
            m_i = m_ij
        out[tile_m, :] = acc / l_i[:, None]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def mixed_computed_rhs(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``x @ exp(y)`` accumulated in float32 over a K loop: a view times a
    computed operand of another float dtype."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], torch.exp(y[tile_k, tile_n]), acc=acc)
        out[tile_m, tile_n] = acc
    return out


#: The softmax scale of the grouped-scale attention kernels.
GROUPED_SCALE = 0.34206289052963257


#: The codes :func:`grouped_scale_attention` dequantizes, by its ``kind``:
#: bytes times a scale per group of 32 head-dim elements, nibbles (two to a
#: byte) times a scale, or nibbles times a scale plus a bias (each group's
#: pair interleaved in the scales tensor).
GROUPED_KINDS = ("bytes", "nibbles", "pairs")


def _grouped_dequant(
    codes: torch.Tensor,
    scales: torch.Tensor,
    tile_n: hl.Tile,
    g: hl.Tile | int,
    e: torch.Tensor,
    kind: object,
) -> torch.Tensor:
    """Head-dim element ``e`` of each key of ``tile_n`` in KV head ``g``,
    its group's scale (and bias) gathered through ``e``: a code of the kind
    ``GROUPED_KINDS[kind]`` names."""
    group = e // 32
    if kind == 0:
        return codes[tile_n, g, :].to(F32) * scales[tile_n, g, group].to(F32)
    q = (codes[tile_n, g, e // 2].to(torch.int32) >> ((e % 2) * 4)) & 15
    if kind == 1:
        return q.to(F32) * scales[tile_n, g, group].to(F32)
    scale = scales[tile_n, g, group * 2].to(F32)
    return q.to(F32) * scale + scales[tile_n, g, group * 2 + 1].to(F32)


@helion.kernel(backend="metal", static_shapes=True)
def grouped_scale_attention(
    q: torch.Tensor,
    kc: torch.Tensor,
    ks: torch.Tensor,
    vc: torch.Tensor,
    vs: torch.Tensor,
    didx: torch.Tensor,
    chunks: int,
    kind: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A flash-decoding partial in 3-D bmm form, each program one chunk of
    keys for a tile of KV heads (``baddbmm``), over K and V it dequantizes
    per head-dim element ``e = didx[:]`` (:func:`_grouped_dequant`): ``o``
    [chunks, g, r, d] normalized per chunk and ``lse`` [chunks, g, r] in
    base 2, which :func:`combine_chunks` merges."""
    g, r, d = q.size()
    n = kc.size(0)
    hl.specialize(d)
    span = (n + chunks - 1) // chunks
    o = torch.empty([chunks, g, r, d], dtype=F32, device=q.device)
    lse = torch.empty([chunks, g, r], dtype=F32, device=q.device)
    qk_scale = GROUPED_SCALE * 1.44269504
    for tile_c, tile_g, tile_r in hl.tile([chunks, g, r], block_size=[1, None, None]):
        begin = tile_c.begin * span
        end = min(begin + span, n)
        m_i = hl.full([tile_g, tile_r], float("-inf"), dtype=F32)
        l_i = hl.zeros([tile_g, tile_r], dtype=F32)
        acc = hl.zeros([tile_g, tile_r, d], dtype=F32)
        qt = q[tile_g, tile_r, :]
        for tile_n in hl.tile(begin, end):
            e = didx[:]
            kd = _grouped_dequant(kc, ks, tile_n, tile_g, e, kind)
            vd = _grouped_dequant(vc, vs, tile_n, tile_g, e, kind)
            qk = torch.baddbmm(
                hl.zeros([tile_g, tile_r, tile_n], dtype=F32),
                qt,
                kd.permute(1, 2, 0).to(q.dtype),
            )
            qk = qk * qk_scale
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp2(qk - m_ij[:, :, None])
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = torch.baddbmm(
                acc * alpha[:, :, None], p.to(q.dtype), vd.permute(1, 0, 2).to(q.dtype)
            )
            m_i = m_ij
        o[tile_c.begin, tile_g, tile_r, :] = acc / l_i[:, :, None]
        lse[tile_c.begin, tile_g, tile_r] = m_i + torch.log2(l_i)
    return o, lse


@helion.kernel(backend="metal", static_shapes=True)
def grouped_scale_attention_2d(
    q: torch.Tensor,
    kc: torch.Tensor,
    ks: torch.Tensor,
    vc: torch.Tensor,
    vs: torch.Tensor,
    didx: torch.Tensor,
    chunks: int,
    kind: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`grouped_scale_attention` in 2-D form: each program one chunk
    of keys for one KV head (``addmm``)."""
    g, r, d = q.size()
    n = kc.size(0)
    hl.specialize(d)
    span = (n + chunks - 1) // chunks
    o = torch.empty([chunks, g, r, d], dtype=F32, device=q.device)
    lse = torch.empty([chunks, g, r], dtype=F32, device=q.device)
    qk_scale = GROUPED_SCALE * 1.44269504
    for tile_c, tile_g, tile_r in hl.tile([chunks, g, r], block_size=[1, 1, None]):
        gi = tile_g.begin
        begin = tile_c.begin * span
        end = min(begin + span, n)
        m_i = hl.full([tile_r], float("-inf"), dtype=F32)
        l_i = hl.zeros([tile_r], dtype=F32)
        acc = hl.zeros([tile_r, d], dtype=F32)
        qt = q[gi, tile_r, :]
        for tile_n in hl.tile(begin, end):
            e = didx[:]
            kd = _grouped_dequant(kc, ks, tile_n, gi, e, kind)
            vd = _grouped_dequant(vc, vs, tile_n, gi, e, kind)
            qk = torch.addmm(
                hl.zeros([tile_r, tile_n], dtype=F32), qt, kd.T.to(q.dtype)
            )
            qk = qk * qk_scale
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp2(qk - m_ij[:, None])
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = torch.addmm(acc * alpha[:, None], p.to(q.dtype), vd.to(q.dtype))
            m_i = m_ij
        o[tile_c.begin, gi, tile_r, :] = acc / l_i[:, None]
        lse[tile_c.begin, gi, tile_r] = m_i + torch.log2(l_i)
    return o, lse


def _pack_nibbles(codes: torch.Tensor) -> torch.Tensor:
    """4-bit ``codes`` [rows, n] packed eight to an int32 word along their
    last dim, code ``j`` in nibble ``j % 8`` of word ``j // 8``."""
    rows, n = codes.shape
    shifts = (torch.arange(8) * 4).repeat(n // 8)
    words = (codes << shifts).view(rows, n // 8, 8).sum(-1)
    return torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)


def _packed_dequant(
    words: torch.Tensor, params: torch.Tensor, tile_n: hl.Tile, d: int
) -> torch.Tensor:
    """Each key of ``tile_n``'s ``d`` head-dim elements, 4-bit codes packed
    eight to an int32 word along the head dim (element ``e`` is nibble ``e %
    8`` of word ``e // 8``), each 32 elements with a scale and a zero point
    (``params[key, 2 g]`` and ``params[key, 2 g + 1]``): ``(code + zero) *
    scale`` in bfloat, as the 4-bit KV cache decodes them."""
    e = hl.arange(d)
    c = ((words[tile_n, e // 8] >> ((e % 8) * 4)) & 15).to(F32)
    scale = params[tile_n, (e // 32) * 2].to(F32)
    zero = params[tile_n, (e // 32) * 2 + 1].to(F32)
    return ((c + zero) * scale).to(torch.bfloat16)


@helion.kernel(backend="metal", static_shapes=True)
def packed_kv_attention(
    q: torch.Tensor,
    kc: torch.Tensor,
    kp: torch.Tensor,
    vc: torch.Tensor,
    vp: torch.Tensor,
) -> torch.Tensor:
    """One head's ``softmax(q k^T) v`` over keys and values packed along the
    head dim (:func:`_packed_dequant`): the scores' rhs, ``k^T``, packed along
    its K, and P @ V's, ``v``, along its N."""
    m, d = q.size()
    n = kc.size(0)
    hl.specialize(d)
    out = torch.empty([m, d], dtype=F32, device=q.device)
    for tile_m in hl.tile(m):
        m_i = hl.full([tile_m], float("-inf"), dtype=F32)
        l_i = hl.zeros([tile_m], dtype=F32)
        acc = hl.zeros([tile_m, d], dtype=F32)
        qt = q[tile_m, :]
        for tile_n in hl.tile(n):
            kd = _packed_dequant(kc, kp, tile_n, d)
            vd = _packed_dequant(vc, vp, tile_n, d)
            s = hl.dot(qt, kd.T, out_dtype=F32)
            m_ij = torch.maximum(m_i, torch.amax(s, -1))
            p = torch.exp(s - m_ij[:, None])
            alpha = torch.exp(m_i - m_ij)
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = torch.addmm(acc * alpha[:, None], p.to(q.dtype), vd)
            m_i = m_ij
        out[tile_m, :] = acc / l_i[:, None]
    return out


def packed_kv_args(
    rows: int, keys: int, device: torch.device | str | None = None
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    """:func:`packed_kv_attention`'s arguments for ``rows`` bfloat queries and
    ``keys`` keys at head dim 128 (scores scaled by 1/16, as q is), on
    ``device`` (the CPU's when None), and its float64 reference over the
    values the kernel decodes."""
    gen = torch.Generator().manual_seed(0)
    d = 128
    q = (torch.randn(rows, d, generator=gen) / 16).to(torch.bfloat16)

    def packed() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        codes = torch.randint(0, 16, (keys, d), generator=gen, dtype=torch.int64)
        words = _pack_nibbles(codes)
        scale = torch.rand(keys, d // 32, generator=gen) * 0.2 + 0.05
        zero = -torch.rand(keys, d // 32, generator=gen) * 8
        params = torch.stack([scale, zero], -1).flatten(-2).to(torch.bfloat16)
        sp, zp = (params.float()[:, i::2].repeat_interleave(32, -1) for i in (0, 1))
        values = ((codes.float() + zp) * sp).to(torch.bfloat16).double()
        return words, params, values

    kc, kp, kv = packed()
    vc, vp, vv = packed()
    ref = torch.softmax(q.double() @ kv.T, -1) @ vv
    tensors = [q, kc, kp, vc, vp]
    if device is not None:
        tensors = [t.to(device) for t in tensors]
    return tuple(tensors), ref


@helion.kernel(backend="metal", static_shapes=True)
def n_packed_mm(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """``x @ W`` for a half x and a 4-bit W packed along N: ``W[k, n]`` is
    nibble ``n % 8`` of the int32 ``w[k, n // 8]`` times the half ``s[k, n //
    32]``, rounded to half."""
    m, k = x.size()
    n = w.size(1) * 8
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            e = tile_n.index
            c = ((w[tile_k, e // 8] >> ((e % 8) * 4)) & 15).to(F32)
            wk = (c * s[tile_k, e // 32].to(F32)).to(torch.float16)
            acc = torch.addmm(acc, x[tile_m, tile_k], wk)
        out[tile_m, tile_n] = acc
    return out


def n_packed_args(
    m: int, k: int, n: int, device: torch.device | str | None = None
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    """:func:`n_packed_mm`'s arguments, on ``device`` (the CPU's when None),
    and its float64 reference with W rounded to half."""
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(m, k, generator=gen).half()
    codes = torch.randint(0, 16, (k, n), generator=gen, dtype=torch.int64)
    w = _pack_nibbles(codes)
    s = (torch.rand(k, n // 32, generator=gen) * 0.2 + 0.05).half()
    weight = (codes.float() * s.float().repeat_interleave(32, -1)).half().double()
    ref = x.double() @ weight
    tensors = [x, w, s]
    if device is not None:
        tensors = [t.to(device) for t in tensors]
    return tuple(tensors), ref


def grouped_scale_args(
    keys: int,
    kind: str,
    same: bool,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str | None = None,
    rows: int = 16,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    """:func:`grouped_scale_attention`'s tensor arguments for 2 KV heads of
    ``rows`` queries and head dim 128 over ``keys`` keys, 4-bit codes of
    ``kind`` (``GROUPED_KINDS``) with fp16 scales and biases, V the same
    tensors as K when ``same`` (else its codes reversed along the head dim,
    half the scales and minus twice the biases), on ``device`` (the CPU's
    when None); and the float64 reference of the merged output."""
    gen = torch.Generator().manual_seed(0)
    g, d = 2, 128
    q = torch.randn(g, rows, d, generator=gen).to(dtype)
    codes = torch.randint(0, 16, (keys, g, d), generator=gen, dtype=torch.uint8)
    scale = (torch.rand(keys, g, d // 32, generator=gen) * 0.2 + 0.05).half()
    bias = (torch.randn(keys, g, d // 32, generator=gen) * 0.1).half()

    def dequant(c: torch.Tensor, s: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        s, b = (t.double().repeat_interleave(32, -1) for t in (s, b))
        return c.double() * s + (b if kind == "pairs" else 0)

    def packed(c: torch.Tensor) -> torch.Tensor:
        return c if kind == "bytes" else c[..., 0::2] | (c[..., 1::2] << 4)

    def scales(s: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.stack([s, b], -1).flatten(-2) if kind == "pairs" else s

    codes_v, scale_v, bias_v = (
        (codes, scale, bias) if same else (codes.flip(-1), scale / 2, bias * -2)
    )
    s = torch.einsum("grd,ngd->grn", q.double(), dequant(codes, scale, bias))
    p = torch.softmax(s * GROUPED_SCALE, -1)
    ref = torch.einsum("grn,ngd->grd", p, dequant(codes_v, scale_v, bias_v))
    k = [packed(codes), scales(scale, bias)]
    v = k if same else [packed(codes_v), scales(scale_v, bias_v)]
    tensors = [q, *k, *v]
    if device is not None:
        moved = {id(t): t.to(device) for t in tensors}
        tensors = [moved[id(t)] for t in tensors]
    didx = torch.arange(d, dtype=torch.int32, device=device)
    return (*tensors, didx), ref


def combine_chunks(o: torch.Tensor, lse: torch.Tensor) -> torch.Tensor:
    """The merged output of :func:`grouped_scale_attention`'s chunks, in
    float64: ``sum_c 2^lse_c o_c / sum_c 2^lse_c``."""
    o, lse = o.cpu().double(), lse.cpu().double()
    w = torch.exp2(lse - lse.amax(0, keepdim=True))
    return (o * w[..., None]).sum(0) / w.sum(0)[..., None]


def matmul2d_copy_repro(copies: str) -> str:
    """A standalone MSL kernel ``pv_repro`` that Metal's compiler gets wrong
    when ``copies`` is ``"loop"`` and right when it is ``"constant"`` (macOS
    27.2.1, M5 Max), for a report to Apple: one SIMD group computes
    ``out[16, 128] = p[16, 64] @ v`` as two 32-deep steps of eight 16x16x32
    ``matmul2d`` ops whose cooperative tensors are filled from a lane's
    registers (the 16x16 atom's layout, ``fragment_mma.FragmentAtom``),
    ``v[k, n] = codes[k, n] * scales[k, didx[n] / 32]`` computed per element
    with a select on ``k < valid`` (a K tail's; with ``valid`` = 64 every
    select keeps its value) and held as bfloat bits.  ``"loop"`` copies a
    lane's elements into the op's tensors in loops (``for (short e ...)
    tb[e] = ...``), as the 16x16 atom's runs did, and drops some ops'
    contributions (a relative error of about 6); ``"constant"`` copies them
    at constant indices, as runs of bfloat fragments over a computed operand
    do now (``fragment_mma._nax_mmas``).
    Dispatch one SIMD group on ``(p, codes, scales, didx, out, valid)``."""
    assert copies in ("loop", "constant"), copies
    w = []
    w += [
        "#include <metal_stdlib>",
        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>",
        "using namespace metal;",
        "using namespace mpp::tensor_ops;",
        "kernel void pv_repro(device const bfloat* p [[buffer(0)]],",
        "                     device const uchar* codes [[buffer(1)]],",
        "                     device const half* scales [[buffer(2)]],",
        "                     device const int* didx [[buffer(3)]],",
        "                     device float* out [[buffer(4)]],",
        "                     constant int& valid [[buffer(5)]],",
        "                     ushort lane [[thread_index_in_simdgroup]]) {",
        "    const short fm = ((lane / 4) & 4) + ((lane / 2) % 4);",
        "    const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;",
        "    float acc[64];",
        "    for (short i = 0; i < 64; i++) acc[i] = 0.0f;",
    ]
    for s in range(2):
        w += [
            "    {",
            f"        constexpr short fs = {s};",
            "        ushort fa[16];",
            "        ushort fb[128];",
        ]
        for fi in range(16):
            w += [
                "        {",
                f"            constexpr short fi = {fi};",
                "            int m = 8 * ((fi >> 2) & 1) + fm;",
                "            int k = 32 * fs + 16 * ((fi >> 3) & 1) + 2 * fn + (fi & 3);",
                "            fa[fi] = as_type<ushort>(p[m * 64 + k]);",
                "        }",
            ]
        for b in range(8):
            for fi in range(16 * b, 16 * b + 16):
                w += [
                    "        {",
                    f"            constexpr short fi = {fi};",
                    "            int k = 32 * fs + 16 * ((fi >> 3) & 1) + 8 * ((fi >> 2) & 1) + fm;",
                    "            int n = 16 * (fi >> 4) + 2 * fn + (fi & 3);",
                    "            int g = didx[n] / 32;",
                    "            bool keep = k < valid;",
                    "            float c = float(codes[k * 128 + n]);",
                    "            float sc = float(scales[k * 4 + g]);",
                    "            bfloat val = keep ? bfloat(c * sc) : bfloat(0.0f);",
                    "            fb[fi] = as_type<ushort>(val);",
                    "        }",
                ]
            w += [
                "        {",
                (
                    "            matmul2d<matmul2d_descriptor(16, 16, 32, false, false, false, "
                    "matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> op;"
                ),
                "            auto ta = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();",
                "            auto tb = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();",
                (
                    "            auto tc = op.get_destination_cooperative_tensor<"
                    "remove_addrspace_t<decltype(ta)>, remove_addrspace_t<decltype(tb)>, float>();"
                ),
            ]
            if copies == "loop":
                w += [
                    "            for (short e = 0; e < 16; e++) ta[e] = as_type<bfloat>(fa[e]);",
                    f"            for (short e = 0; e < 16; e++) tb[e] = as_type<bfloat>(fb[{16 * b} + e]);",
                    f"            for (short e = 0; e < 8; e++) tc[e] = acc[{8 * b} + e];",
                    "            op.run(ta, tb, tc);",
                    f"            for (short e = 0; e < 8; e++) acc[{8 * b} + e] = tc[e];",
                ]
            else:
                w += [
                    "            "
                    + " ".join(
                        f"ta[{e}] = as_type<bfloat>(fa[{e}]);" for e in range(16)
                    ),
                    "            "
                    + " ".join(
                        f"tb[{e}] = as_type<bfloat>(fb[{16 * b + e}]);"
                        for e in range(16)
                    ),
                    "            "
                    + " ".join(f"tc[{e}] = acc[{8 * b + e}];" for e in range(8)),
                    "            op.run(ta, tb, tc);",
                    "            "
                    + " ".join(f"acc[{8 * b + e}] = tc[{e}];" for e in range(8)),
                ]
            w.append("        }")
        w.append("    }")
    w += [
        "    for (short i = 0; i < 64; i++) {",
        "        out[(8 * ((i >> 2) & 1) + fm) * 128 + 16 * (i >> 3) + 2 * fn + (i & 3)] = acc[i];",
        "    }",
        "}",
    ]
    return "\n".join(w) + "\n"
