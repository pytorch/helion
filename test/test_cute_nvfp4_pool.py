"""The NVFP4 KV format of the SM120 BF16-KV attention plan's NVFP4 mode (``helion._compiler.cute.nvfp4_pool``).

The CPU tests check the PyTorch definition (``helion._testing.nvfp4_pool_attention``) on rows whose values are known and
against ExecuTorch's encode (its quantize round trip).  The GPU test runs ``decode_chunk``, the PTX row the runtime
decodes with, over every code byte in every byte of a code word (so every code pair at every position) under every
E4M3 scale byte but the two NaN encodings, in each of the four byte positions of the scale word, and requires the
definition's bits.
"""

from __future__ import annotations

from cuda.bindings import driver
from cutlass import Int32
from cutlass import Int64
import cutlass.cute as cute
import pytest
import torch

from helion._compiler.cute.device.ptx import ldg_nc_b32
from helion._compiler.cute.device.ptx import stg_v4_b32
from helion._compiler.cute.nvfp4_pool import decode_chunk
from helion._compiler.cute.nvfp4_pool import row_bytes
from helion._compiler.cute.nvfp4_pool import scales_offset
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing import skipIfFn
from helion._testing.cute_sm120 import not_sm100_or_sm120
from helion._testing.nvfp4_pool_attention import decode_nvfp4_pool_rows
from helion._testing.nvfp4_pool_attention import quantize_nvfp4_pool_rows

pytestmark = pytest.mark.cpu_only

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _row(code_bytes: list[int], scale_bytes: list[int]) -> torch.Tensor:
    """A packed row of the code bytes (D/2) and the scale bytes (D/16)."""
    return torch.tensor([*code_bytes, *scale_bytes], dtype=torch.uint8)


def test_definition_decodes_known_rows() -> None:
    # D = 32: codes 0..15 (two a byte, low nibble first) under scale 1.0 (E4M3 0x38), then under 0.5 (0x30)
    pairs = [
        lo | (hi << 4) for lo, hi in zip(range(0, 16, 2), range(1, 16, 2), strict=True)
    ]
    values = [*_E2M1, *(-v for v in _E2M1)]
    got = decode_nvfp4_pool_rows(_row(pairs + pairs, [0x38, 0x30]))
    assert got.dtype == torch.bfloat16
    assert got.float().tolist() == values + [v * 0.5 for v in values]
    # code 8 is -0.0: its sign survives the product
    assert torch.signbit(got[8]) and got[8] == 0
    # a zero scale gives (signed) zeros; the largest scale 448 (0x7E) times 6 is 2688, exact
    zero = decode_nvfp4_pool_rows(_row(pairs + pairs, [0x00, 0x7E]))
    assert bool((zero[:16] == 0).all()) and zero[23].item() == 6 * 448


def test_quantize_round_trip() -> None:
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(64, 2, 128, generator=gen).to(torch.bfloat16)
    rows = quantize_nvfp4_pool_rows(x)
    assert rows.shape == (64, 2, row_bytes(128)) and rows.dtype == torch.uint8
    scales = (
        rows[..., scales_offset(128) :].contiguous().view(torch.float8_e4m3fn).float()
    )
    # the stored scales are non-negative and at most 448, never the NaN encodings
    assert bool((scales >= 0).all()) and bool((scales <= 448).all())
    decoded = decode_nvfp4_pool_rows(rows).float()
    blocks = x.float().unflatten(-1, (8, 16))
    error = (decoded - x.float()).abs().unflatten(-1, (8, 16)).amax(-1)
    # half of the widest E2M1 step (2, between 4 and 6) times the block scale, plus the scale's E4M3 rounding
    scale = blocks.abs().amax(-1) / 6
    assert bool((error <= scale * 1.0 + blocks.abs().amax(-1) * 2**-3).all())
    # the encode is idempotent on decoded values
    assert torch.equal(quantize_nvfp4_pool_rows(decoded.to(torch.bfloat16)), rows)


@cute.kernel
def _decode_kernel(w: Int64, s: Int64, sel: Int64, out: Int64, n: Int32) -> None:
    """``decode_chunk`` of code word ``w[i]`` under scale word ``s[i]``, selector ``sel[i]``, into ``out + 16 i``."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 128 + tidx
    if i < n:
        r = decode_chunk(
            ldg_nc_b32(w + Int64(i) * 4),
            ldg_nc_b32(s + Int64(i) * 4),
            ldg_nc_b32(sel + Int64(i) * 4),
        )
        stg_v4_b32(out + Int64(i) * 16, r[0], r[1], r[2], r[3])


@cute.jit
def _decode_launch(
    w: Int64, s: Int64, sel: Int64, out: Int64, n: Int32, stream: driver.CUstream
) -> None:
    _decode_kernel(w, s, sel, out, n).launch(
        grid=[(n + 127) // 128, 1, 1], block=[128, 1, 1], stream=stream
    )


def _sweep(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Every code byte in every byte of the code word (word ``c * 0x01010101`` rotated so the four bytes hold
    ``c, c + 1, c + 2, c + 3``), under every non-NaN scale byte at each of the 4 positions of the scale word (the other
    bytes random): code words, scale words, prmt selectors, and the definition's rows (code bytes, scale byte)."""
    gen = torch.Generator().manual_seed(0)
    codes = torch.arange(256, dtype=torch.int64)
    words = (
        codes
        | ((codes + 1) % 256) << 8
        | ((codes + 2) % 256) << 16
        | ((codes + 3) % 256) << 24
    )
    scale_bytes = torch.tensor(
        [b for b in range(256) if b not in (0x7F, 0xFF)], dtype=torch.int64
    )
    ws, ss, sels, cbytes, sbytes = [], [], [], [], []
    for position in range(4):
        other = torch.randint(
            0, 256, (scale_bytes.numel(),), generator=gen, dtype=torch.int64
        )
        word = (other * 0x01010101) & ~(0xFF << (8 * position)) & 0xFFFFFFFF
        word = word | (scale_bytes << (8 * position))
        w = words[:, None].expand(-1, scale_bytes.numel()).flatten()
        s = word[None, :].expand(256, -1).flatten()
        ws.append(w)
        ss.append(s)
        sels.append(torch.full_like(w, position * 0x11))
        cbytes.append(torch.stack([(w >> (8 * k)) & 0xFF for k in range(4)], -1))
        sbytes.append(scale_bytes[None, :].expand(256, -1).flatten())
    w = torch.cat(ws)
    s = torch.cat(ss)
    sel = torch.cat(sels)

    def to32(t: torch.Tensor) -> torch.Tensor:
        # int32 words from their unsigned values
        return torch.where(t >= 1 << 31, t - (1 << 32), t).to(torch.int32)

    return (
        to32(w).to(device),
        to32(s).to(device),
        to32(sel).to(device),
        torch.cat(cbytes).to(torch.uint8),
        torch.cat(sbytes).to(torch.uint8),
    )


@pytest.mark.cuda
@skipIfFn(
    not_sm100_or_sm120,
    reason="needs SM120 or SM100 hardware (cvt.rn.f16x2.e2m1x2)",
)
@onlyBackends(["cute"])
class TestDecodeChunk(TestCase):
    def test_every_code_pair_under_every_scale(self) -> None:
        words, scales, selectors, code_bytes, scale_bytes = _sweep(torch.device(DEVICE))
        n = words.numel()
        got = torch.full((n, 8), float("nan"), dtype=torch.bfloat16, device=DEVICE)
        _decode_launch(
            Int64(words.data_ptr()), Int64(scales.data_ptr()), Int64(selectors.data_ptr()),
            Int64(got.data_ptr()), Int32(n), driver.CUstream(torch.cuda.current_stream().cuda_stream),
        )  # fmt: skip
        torch.cuda.synchronize()
        # the definition: a D = 16 row of the 4 code bytes twice (8 bytes) and the scale byte; its first 8 values
        rows = torch.cat([code_bytes, code_bytes, scale_bytes[:, None]], -1)
        expected = decode_nvfp4_pool_rows(rows)[:, :8]
        mismatch = (got.cpu().view(torch.int16) != expected.view(torch.int16)).any(-1)
        if mismatch.any():
            first = int(mismatch.nonzero()[0])
            self.fail(
                f"{int(mismatch.sum())} of {n} chunks differ; first: code bytes {code_bytes[first].tolist()}, scale "
                f"byte {int(scale_bytes[first]):#04x}, got {got[first].tolist()}, expected {expected[first].tolist()}"
            )
