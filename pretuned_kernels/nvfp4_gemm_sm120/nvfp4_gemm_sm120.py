"""NVFP4 W4A4 GEMM with a per-row and a per-tensor scale for SM120 (RTX 50xx, RTX PRO Blackwell) -- Helion CuTe
backend.

``out = (dequant(x) @ dequant(w).T) * g[:, None] * pts[0]`` in BF16 with FP32 accumulation: E2M1 operands packed
two per byte, low nibble first (``x [M, K / 2]``, ``w [N, K / 2]``, ``uint8``), each 16 consecutive K values
sharing one E4M3 scale (``sx [M, K / 16]``, ``sw [N, K / 16]``), an FP32 scale per activation row ``g [M]`` and a
per-tensor weight scale ``pts [1]``: the row-scale form of ExecuTorch's NVFP4 linear.

On SM120 the CuTe backend proves the kernel and lowers it to its native plan
(``helion._compiler.cute.nvfp4_sm120``): a warp-level block-scaled ``mma.sync`` GEMM (E2M1 x E2M1, UE4M3 scales)
with TMA operand loads and the scales applied in its epilogue, fed by a kernel that copies the scales into the
GEMM's blocked layout. The checked-in heuristic (``_helion_aot_nvfp4_gemm_sm120_cuda_sm120.py``) holds the CTA
tile K (``cute_scaled_tile_k``) that a sweep on an RTX 5080 selected. The entry ships no heuristic for another GPU, so
``pretuned_kernels/run.py`` runs it on SM120 alone.

The shapes are an ExecuTorch NVFP4 LLM's MLP projections (hidden 6656, intermediate 19968: one half of the
gate | up projection, N 19968 and K 6656, and the down projection, N 6656 and K 19968) at 16, 512 and 4096
tokens. The baseline is ``torch._scaled_mm`` (cuBLASLt NVFP4) followed by an in-place multiply of its BF16 output
by ``g * pts``; its scales are blocked and ``g * pts`` formed once per shape, outside the timed region.
"""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING

import torch

import helion
from helion._testing.dot_scaled import decode_e2m1
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable


@helion.aot_kernel(backend="cute", static_shapes=True)
def nvfp4_gemm_sm120(
    x: torch.Tensor,  # [M, K / 2] uint8, packed E2M1
    sx: torch.Tensor,  # [M, K / 16] float8_e4m3fn
    w: torch.Tensor,  # [N, K / 2] uint8, packed E2M1
    sw: torch.Tensor,  # [N, K / 16] float8_e4m3fn
    g: torch.Tensor,  # [M] float32
    pts: torch.Tensor,  # [1] float32
) -> torch.Tensor:
    """Return BF16 ``(dequant(x) @ dequant(w).T) * g[:, None] * pts[0]`` ``[M, N]``."""
    m, _ = x.shape
    n = w.size(0)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    for row, col in hl.tile([m, n]):
        acc = hl.zeros([row, col], dtype=torch.float32)
        acc = hl.dot_scaled(
            x[row, :], sx[row, :], "e2m1", w[col, :].T, sw[col, :], "e2m1", acc=acc
        )
        out[row, col] = ((acc * g[row][:, None]) * pts[0]).to(out.dtype)
    return out


# (M, N, K): one half of the gate | up projection (N 19968, K 6656) and the down projection (N 6656, K 19968) at
# 16, 512 and 4096 tokens.
SHAPES = [(m, n, k) for m in (16, 512, 4096) for n, k in ((19968, 6656), (6656, 19968))]


def make_inputs(
    m: int, n: int, k: int, *, device: torch.device | str = "cuda"
) -> tuple[torch.Tensor, ...]:
    """``(x, sx, w, sw, g, pts)``: random E2M1 codes, E4M3 scales in [0.25, 1.75], ``g`` in [0.5, 1.5);
    uninitialized on the CPU (for binding without a GPU)."""
    if str(device) == "cpu":
        return (
            torch.empty((m, k // 2), dtype=torch.uint8),
            torch.empty((m, k // 16), dtype=torch.float8_e4m3fn),
            torch.empty((n, k // 2), dtype=torch.uint8),
            torch.empty((n, k // 16), dtype=torch.float8_e4m3fn),
            torch.empty(m),
            torch.empty(1),
        )
    generator = torch.Generator(device=device).manual_seed(0)

    def codes(rows: int) -> torch.Tensor:
        return torch.randint(
            0,
            256,
            (rows, k // 2),
            dtype=torch.uint8,
            device=device,
            generator=generator,
        )

    def scales(rows: int) -> torch.Tensor:
        uniform = torch.rand(rows, k // 16, device=device, generator=generator)
        return (uniform * 1.5 + 0.25).to(torch.float8_e4m3fn)

    x, w = codes(m), codes(n)
    sx, sw = scales(m), scales(n)
    g = torch.rand(m, device=device, generator=generator) + 0.5
    pts = torch.tensor([0.75], device=device)
    return x, sx, w, sw, g, pts


def reference(
    x: torch.Tensor,
    sx: torch.Tensor,
    w: torch.Tensor,
    sw: torch.Tensor,
    g: torch.Tensor,
    pts: torch.Tensor,
) -> torch.Tensor:
    """The FP32 dequantize-then-matmul reference (each dequantized operand is exact in FP32), scaled and rounded
    to BF16 once."""

    def dequantize(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return decode_e2m1(packed, 1).float() * scale.float().repeat_interleave(16, 1)

    accumulator = dequantize(x, sx) @ dequantize(w, sw).T
    return ((accumulator * g[:, None]) * pts).to(torch.bfloat16)


def assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Within a BF16 rounding of the reference, plus an absolute term for the FP32 accumulation order."""
    torch.testing.assert_close(
        actual.float(),
        expected.float(),
        rtol=2**-7,
        atol=2**-12 * expected.abs().max().item(),
    )


def _blocked_scales(scales: torch.Tensor) -> torch.Tensor:
    """cuBLASLt's swizzled 32x4x4 block-scale layout of E4M3 ``scales [rows, K / 16]``."""
    rows, groups = scales.shape
    row_blocks, group_blocks = -(-rows // 128), -(-groups // 4)
    padded = torch.zeros(
        (row_blocks * 128, group_blocks * 4), dtype=torch.uint8, device=scales.device
    )
    padded[:rows, :groups] = scales.view(torch.uint8)
    blocked = (
        padded.view(row_blocks, 128, group_blocks, 4)
        .permute(0, 2, 1, 3)
        .reshape(-1, 4, 32, 4)
        .transpose(1, 2)
        .reshape(-1)
    )
    return blocked.view(torch.float8_e4m3fn)


def baselines(args: tuple[torch.Tensor, ...]) -> list[tuple[str, Callable[[], object]]]:
    """``torch._scaled_mm`` (cuBLASLt NVFP4) and the epilogue's scales as an in-place multiply."""
    x, sx, w, sw, g, pts = args
    x4, w4 = x.view(torch.float4_e2m1fn_x2), w.view(torch.float4_e2m1fn_x2)
    blocked_x, blocked_w = _blocked_scales(sx), _blocked_scales(sw)
    row_scale = (g * pts).to(torch.bfloat16)[:, None]

    def cublas() -> torch.Tensor:
        out = torch._scaled_mm(
            x4, w4.t(), blocked_x, blocked_w, out_dtype=torch.bfloat16
        )
        return out.mul_(row_scale)

    return [("cublas", cublas)]


def use_cudagraph() -> bool:
    """Whether main() benchmarks under CUDA graphs (read by pretuned_kernels/run.py).

    True: main() captures each implementation's call in a CUDA graph once per shape and times the replays
    (``_bench.bench_pre_captured_cudagraphs``: the L2 cleared before each replay, the implementations in a balanced
    order), as a serving engine replays its decode step; the small shapes would otherwise include the host's
    launch time."""
    return True


def correctness_check(shapes: list[tuple[int, int, int]] | None = None) -> None:
    """Check the kernel against the FP32 dequantization reference."""
    for m, n, k in shapes or SHAPES:
        args = make_inputs(m, n, k)
        assert_close(nvfp4_gemm_sm120(*args), reference(*args))


def main(verbose: bool = True) -> dict:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from _bench import captured_replay
    from _bench import run_sweep

    def make_calls(shape: tuple[int, int, int]) -> tuple:
        m, n, k = shape
        args = make_inputs(m, n, k)
        expected = reference(*args)
        assert_close(nvfp4_gemm_sm120(*args), expected)
        calls = baselines(args)
        # The baseline computes the same product (its output rounded to BF16 before the scale multiply).
        for _name, call in calls:
            torch.testing.assert_close(
                call().float(),  # pyrefly: ignore[missing-attribute]
                expected.float(),
                rtol=2**-6,
                atol=2**-10 * expected.abs().max().item(),
            )

        captured = [(name, captured_replay(call)) for name, call in calls]
        helion_call = captured_replay(lambda: nvfp4_gemm_sm120(*args))
        return helion_call, captured, f"{m:>6d}  {n:>6d}  {k:>6d}"

    return run_sweep(
        SHAPES,
        make_calls,
        # The closures replay graphs captured beforehand (no capture nested in the timer's).
        use_cudagraph=False,
        pre_captured_cudagraph=True,
        verbose=verbose,
        shape_header=f"{'M':>6s}  {'N':>6s}  {'K':>6s}",
    )


if __name__ == "__main__":
    main()
