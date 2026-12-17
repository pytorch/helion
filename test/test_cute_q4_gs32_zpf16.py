"""The q4_gs32_zpf16 KV format the SM120 q4-KV attention plans share (``helion._compiler.cute.q4_gs32_zpf16``).

The CPU tests check the PyTorch definition (``helion._testing.q4_kv_attention``) on rows whose values are known.  The
GPU tests run ``decode_chunk``, the PTX row the plans' runtimes decode with, over every code in every nibble of a code
word under a sweep of fp16 scales and offsets (subnormal and extreme ones, and offsets whose sum with a code rounds in
fp32), and, with the 16 code words that hold every code in every nibble, under every finite fp16 offset with 6 scales
and every finite fp16 scale with 7 offsets, and require the definition's bits.
"""

from __future__ import annotations

import itertools
import random

from cuda.bindings import driver
from cutlass import Int32
from cutlass import Int64
import cutlass.cute as cute
import pytest
import torch

from helion._compiler.cute.device.ptx import ldg_nc_b32
from helion._compiler.cute.device.ptx import stg_v4_b32
from helion._compiler.cute.q4_gs32_zpf16 import decode_chunk
from helion._compiler.cute.q4_gs32_zpf16 import pairs_offset
from helion._compiler.cute.q4_gs32_zpf16 import row_bytes
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing import skipIfFn
from helion._testing.cute_sm120 import not_sm100_or_sm120
from helion._testing.q4_kv_attention import decode_q4_gs32_zpf16_rows
from helion._testing.q4_kv_attention import quantize_q4_gs32_zpf16_rows

pytestmark = pytest.mark.cpu_only


def _row(words: list[int], scale: float, offset: float) -> torch.Tensor:
    """A packed D = 32 row of the code words ``words`` (4 words, 32 codes) and one (scale, offset) pair."""
    codes = torch.tensor(words, dtype=torch.int64).to(torch.int32).view(torch.uint8)
    pair = torch.tensor([scale, offset], dtype=torch.float16).view(torch.uint8)
    return torch.cat([codes, pair])


def test_definition_decodes_known_rows() -> None:
    # codes 0..15 then 15..0 at scale 1, offset 0 decode to themselves; at scale 0.5, offset -8 to (c - 8) / 2
    words = [0x76543210, 0xFEDCBA98, 0x89ABCDEF, 0x01234567]
    codes = torch.tensor([*range(16), *range(15, -1, -1)], dtype=torch.float32)
    assert torch.equal(decode_q4_gs32_zpf16_rows(_row(words, 1.0, 0.0)).float(), codes)
    assert torch.equal(
        decode_q4_gs32_zpf16_rows(_row(words, 0.5, -8.0)).float(), (codes - 8) / 2
    )


def test_definition_rounds_like_its_fp32_steps() -> None:
    # code 15, offset -2**-21 (an fp16 subnormal), scale 33/32: the sum 15 - 2**-21 is an fp32 tie that rounds to 15,
    # whose product 15.46875 is a bf16 tie that rounds to 15.5; without the sum's rounding the product lies just below
    # that tie and gives 15.4375
    offset, scale = -(2**-21), 33 / 32
    row = _row([0xFFFFFFFF] * 4, scale, offset)
    assert torch.equal(
        decode_q4_gs32_zpf16_rows(row), torch.full((32,), 15.5, dtype=torch.bfloat16)
    )
    unrounded = torch.tensor((15 + offset) * scale, dtype=torch.float64).float()
    assert unrounded.to(torch.bfloat16).item() == 15.4375


def test_quantize_round_trip() -> None:
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(64, 2, 128, generator=gen).to(torch.bfloat16)
    rows = quantize_q4_gs32_zpf16_rows(x)
    assert rows.shape == (64, 2, row_bytes(128)) and rows.dtype == torch.uint8
    # the first pair word holds group 0's scale: a whole number of steps spans its values
    scale0 = (
        rows[..., pairs_offset(128) : pairs_offset(128) + 2]
        .contiguous()
        .view(torch.float16)
    )
    span0 = x[..., :32].float().amax(-1) - x[..., :32].float().amin(-1)
    assert torch.allclose(scale0.float().squeeze(-1) * 15, span0, rtol=2e-3, atol=1e-6)
    decoded = decode_q4_gs32_zpf16_rows(rows).float()
    groups = x.float().unflatten(-1, (4, 32))
    step = (groups.amax(-1) - groups.amin(-1)) / 15
    error = (decoded - x.float()).abs().unflatten(-1, (4, 32)).amax(-1)
    # half a step, and the fp16 roundings of the scale and offset and the bf16 rounding of the value
    assert bool((error <= step * 0.51 + x.float().abs().amax() * 2**-8).all())


def _sweep() -> tuple[torch.Tensor, torch.Tensor]:
    """Code words (every code in every nibble, and random words) by (scale, offset) pairs, as int32 words."""
    rng = random.Random(0)
    words = [sum(((c + k) % 16) << (4 * k) for k in range(8)) for c in range(16)]
    words += [rng.getrandbits(32) for _ in range(16)]
    scales = [
        2**-24,
        2**-20,
        2**-14,
        2**-14 + 2**-24,
        1 / 15,
        0.0625,
        0.1,
        1.0,
        33 / 32,
        3.0,
        1000.0,
        65504.0,
    ]
    scales += [float(torch.tensor(rng.uniform(2**-10, 8.0)).half()) for _ in range(9)]
    offsets = [0.0, -0.0, -1.0, -7.5, -15.0, 2**-24, -(2**-24), -(2**-21), 2**-14 + 2**-24, -(2**-14) - 3 * 2**-24,
               0.333, -1234.5, 65504.0, -65504.0, 2047.0, -2048.0]  # fmt: skip
    offsets += [float(torch.tensor(rng.uniform(-30.0, 30.0)).half()) for _ in range(10)]
    # offsets with low fraction bits, whose sum with a code rounds in fp32
    offsets += [
        float(torch.tensor(rng.randint(1, 1023) * 2**-24).half()) * rng.choice((1, -1))
        for _ in range(5)
    ]
    combos = list(itertools.product(words, scales, offsets))
    w = torch.tensor([c[0] for c in combos], dtype=torch.int64).to(torch.int32)
    pairs = torch.tensor([[c[1], c[2]] for c in combos], dtype=torch.float16)
    return w, pairs.view(torch.int32).flatten()


@cute.kernel
def _decode_kernel(w: Int64, p: Int64, out: Int64, n: Int32) -> None:
    """``decode_chunk`` of code word ``w[i]`` under pair word ``p[i]`` into the 16 bytes at ``out + 16 i``."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 128 + tidx
    if i < n:
        r = decode_chunk(ldg_nc_b32(w + Int64(i) * 4), ldg_nc_b32(p + Int64(i) * 4))
        stg_v4_b32(out + Int64(i) * 16, r[0], r[1], r[2], r[3])


@cute.jit
def _decode_launch(
    w: Int64, p: Int64, out: Int64, n: Int32, stream: driver.CUstream
) -> None:
    _decode_kernel(w, p, out, n).launch(
        grid=[(n + 127) // 128, 1, 1], block=[128, 1, 1], stream=stream
    )


def _decode_chunks(words: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    """``decode_chunk`` of each (code word, pair word): bf16 ``[n, 8]``."""
    n = words.numel()
    out = torch.full((n, 8), float("nan"), dtype=torch.bfloat16, device=words.device)
    _decode_launch(
        Int64(words.data_ptr()),
        Int64(pairs.data_ptr()),
        Int64(out.data_ptr()),
        Int32(n),
        driver.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    torch.cuda.synchronize()
    return out


def _definition_chunks(words: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    """The PyTorch definition of each (code word, pair word): each chunk as the first 8 elements of a D = 32 row, its
    code word four times, then its pair word; bf16 ``[n, 8]``, in slices of 2**20 chunks."""
    out = []
    for i in range(0, words.numel(), 1 << 20):
        w, p = words[i : i + (1 << 20)], pairs[i : i + (1 << 20)]
        rows = torch.cat(
            [w[:, None].expand(-1, 4).contiguous().view(torch.uint8).view(-1, 16),
             p[:, None].contiguous().view(torch.uint8).view(-1, 4)],
            -1,
        )  # fmt: skip
        out.append(decode_q4_gs32_zpf16_rows(rows)[:, :8].clone())
    return torch.cat(out)


def _axis_sweeps(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """The 16 code words that hold every code in every nibble, under every finite fp16 offset with 6 scales and every
    finite fp16 scale with 7 offsets, as int32 words (about 13M chunks)."""
    words = torch.tensor(
        [sum(((c + k) % 16) << (4 * k) for k in range(8)) for c in range(16)],
        dtype=torch.int64,
    ).to(torch.int32)
    bits = torch.arange(1 << 16, dtype=torch.int32)
    finite = bits[
        (bits & 0x7C00) != 0x7C00
    ]  # 63488 fp16 bit patterns, the signed zeros among them
    fixed = {
        "scales": torch.tensor(
            [1.0, 0.0625, 3.0, 65504.0, 2**-24, 2**-14 + 2**-24], dtype=torch.float16
        ),
        "offsets": torch.tensor(
            [0.0, -0.0, -7.5, 2**-24, 65504.0, -2048.0, 0.333], dtype=torch.float16
        ),
    }
    fixed_bits = {
        k: v.view(torch.int16).to(torch.int32) & 0xFFFF for k, v in fixed.items()
    }
    pairs = torch.cat(
        [
            # every offset (high half) under each scale (low half), then every scale under each offset
            (finite[None, :] << 16 | fixed_bits["scales"][:, None]).flatten(),
            (fixed_bits["offsets"][:, None] << 16 | finite[None, :]).flatten(),
        ]
    )
    w = words[:, None].expand(-1, pairs.numel()).flatten()
    p = pairs[None, :].expand(16, -1).flatten()
    return w.to(device), p.to(device)


@pytest.mark.cuda
@skipIfFn(
    not_sm100_or_sm120,
    reason="needs SM120 or SM100 hardware (the mixed-precision add.rn.f32.f16)",
)
@onlyBackends(["cute"])
class TestDecodeChunk(TestCase):
    def _check(self, words: torch.Tensor, pairs: torch.Tensor) -> None:
        got = _decode_chunks(words, pairs)
        expected = _definition_chunks(words, pairs)
        # every scale and offset is a finite fp16, so every value is finite
        self.assertTrue(bool(expected.isfinite().all()))
        mismatch = (got.view(torch.int16) != expected.view(torch.int16)).any(-1)
        if mismatch.any():
            first = int(mismatch.nonzero()[0])
            self.fail(
                f"{int(mismatch.sum())} of {len(mismatch)} chunks differ; first: word "
                f"{int(words[first]) & 0xFFFFFFFF:#010x}, pair "
                f"{pairs[first : first + 1].view(torch.float16).tolist()}, got "
                f"{got[first].tolist()}, expected {expected[first].tolist()}"
            )

    def test_decode_chunk_is_the_definition(self) -> None:
        words, pairs = _sweep()
        self._check(words.cuda(), pairs.cuda())

    def test_every_finite_offset_and_scale(self) -> None:
        # along each axis every finite fp16 value: the subnormal offsets (the add keeps its fp16 operand unflushed),
        # the signed zeros and the extremes, and the negative scales the format's store never writes
        self._check(*_axis_sweeps(torch.device("cuda")))
