"""Packed MXFP4 dense GEMM for AMD gfx950 (MI350X) -- Triton backend.

``out = dequant(x) @ dequant(w).T`` in BF16 with FP32 accumulation, where the
E2M1 operands ``x [M, K / 2]`` and ``w [N, K / 2]`` are packed two codes per
byte (low nibble first) and every 32 consecutive K values share one E8M0
exponent (MXFP4, OCP MX v1.0).

The exponents are plain row-major ``uint8`` bytes -- ``scale[row, g]`` is the
biased exponent of group ``g`` of ``row`` -- the layout gfx950's
``v_mfma_scale`` instruction consumes without repacking (unlike NVFP4's
blocked E4M3 layout, which the sm120 kernel ships).

On gfx950 Helion's Triton backend lowers ``hl.dot_scaled`` with ``"e2m1"``
operands and ``uint8`` E8M0 scales to the native scaled-MMA instruction;
targets without one decompose to a BF16 dot through Triton's fallback.

Benchmarked on MI350X against a BF16 ``torch.matmul`` over the dequantized
operands (the same arithmetic the kernel computes, so the ratio is MMA-path
only, not an accuracy-adjusted speedup): Helion wins all six sweep shapes,
geomean 1.56x, 1.86-1.87x at the M=4096 shapes (about 2.2 PFLOP/s under
cold-L2 CUDA-graph replay).

Config tuned on MI350X (gfx950): see
``_helion_aot_mxfp4_gemm_rocm_gfx950.py``.
"""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING

import torch

import helion
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable


@helion.aot_kernel(backend="triton", static_shapes=True)
def mxfp4_gemm(
    x: torch.Tensor,  # [M, K / 2] uint8, packed E2M1 (low nibble first)
    sx: torch.Tensor,  # [M, K / 32] uint8, biased E8M0 exponents
    w: torch.Tensor,  # [N, K / 2] uint8, packed E2M1 (low nibble first)
    sw: torch.Tensor,  # [N, K / 32] uint8, biased E8M0 exponents
) -> torch.Tensor:
    """Return BF16 ``dequant(x) @ dequant(w).T`` ``[M, N]``."""
    m, k_bytes = x.shape
    n, w_bytes = w.shape
    assert w_bytes == k_bytes and k_bytes % 16 == 0
    assert x.dtype == w.dtype == torch.uint8
    assert sx.dtype == sw.dtype == torch.uint8
    assert sx.shape == (m, k_bytes // 16) and sw.shape == (n, k_bytes // 16)
    groups = k_bytes // 16  # one E8M0 byte per 32 codes == per 16 packed bytes
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    block_m = hl.register_block_size(1, m)
    block_n = hl.register_block_size(1, n)
    # tl.dot_scaled with e2m1 operands returns infinities for a 1024-element
    # K block on gfx950 (silent wrong numerics); the assert keeps every
    # config, including hand-written ones that bypass the registered range,
    # at or below 512 K elements per dot.
    block_groups = hl.register_block_size(1, 16)
    assert block_groups * 32 <= 512
    for row, col in hl.tile([m, n], block_size=[block_m, block_n]):
        acc = hl.zeros([row, col], dtype=torch.float32)
        for g in hl.tile(groups, block_size=block_groups):
            columns = g.begin * 16 + hl.arange(block_groups * 16)
            lhs = hl.load(x, [row, columns], extra_mask=columns[None, :] < k_bytes)
            rhs = hl.load(w, [col, columns], extra_mask=columns[None, :] < k_bytes)
            ls = hl.load(sx, [row, g], extra_mask=g.index[None, :] < groups)
            rs = hl.load(sw, [col, g], extra_mask=g.index[None, :] < groups)
            acc = hl.dot_scaled(lhs, ls, "e2m1", rhs.T, rs, "e2m1", acc=acc)
        out[row, col] = acc.to(out.dtype)
    return out


E2M1 = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _dequant(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """FP32 ``[rows, K]`` codes from packed E2M1 bytes and E8M0 exponent bytes."""
    lut = torch.tensor(E2M1, dtype=torch.float32, device=packed.device)
    codes = torch.stack(
        [lut[(packed & 15).long()], lut[(packed >> 4).long()]], dim=-1
    ).reshape(packed.size(0), -1)
    return codes * torch.pow(2.0, scales.float() - 127.0).repeat_interleave(32, 1)


def reference_mxfp4_gemm(
    x: torch.Tensor, sx: torch.Tensor, w: torch.Tensor, sw: torch.Tensor
) -> torch.Tensor:
    """BF16 ``dequant(x) @ dequant(w).T`` from the packed operands (FP32 math)."""
    return (_dequant(x, sx) @ _dequant(w, sw).T).to(torch.bfloat16)


# MoE projection halves at decode-to-prefill token counts (M, N, K): one half
# of the gate | up projection (N 19968, K 6656) and the down projection
# (N 6656, K 19968), the shapes the sm120 NVFP4 pretuned kernel sweeps.
SHAPES = [(m, n, k) for m in (16, 512, 4096) for n, k in ((19968, 6656), (6656, 19968))]


def make_inputs(
    m: int, n: int, k: int, *, device: torch.device | str = "cuda"
) -> tuple[torch.Tensor, ...]:
    """``(x, sx, w, sw)``: random E2M1 code bytes and E8M0 exponents in
    ``2 ** [-1, 1]`` so FP32 accumulation stays in a sane range."""
    if str(device) == "cpu":
        return (
            torch.empty((m, k // 2), dtype=torch.uint8),
            torch.empty((m, k // 32), dtype=torch.uint8),
            torch.empty((n, k // 2), dtype=torch.uint8),
            torch.empty((n, k // 32), dtype=torch.uint8),
        )
    generator = torch.Generator(device=device).manual_seed(0)
    return (
        torch.randint(
            0, 256, (m, k // 2), generator=generator, device=device, dtype=torch.uint8
        ),
        126
        + torch.randint(
            0, 3, (m, k // 32), generator=generator, device=device, dtype=torch.uint8
        ),
        torch.randint(
            0, 256, (n, k // 2), generator=generator, device=device, dtype=torch.uint8
        ),
        126
        + torch.randint(
            0, 3, (n, k // 32), generator=generator, device=device, dtype=torch.uint8
        ),
    )


def baselines(
    args: tuple[torch.Tensor, ...], unpacked: tuple[()] = ()
) -> list[tuple[str, Callable[[], object]]]:
    """Named zero-argument baseline calls for one shape's inputs.

    The only baseline is a BF16 ``torch.matmul`` over the dequantized
    operands, i.e. the same arithmetic on the same data; the SUMMARY speedup
    is Helion against it. The dequantization is hoisted out of the timed call.
    """
    x, sx, w, sw = args
    lhs, rhs = (_dequant(p, s).to(torch.bfloat16) for p, s in ((x, sx), (w, sw)))
    return [("torch", lambda: torch.matmul(lhs, rhs.T))]


def use_cudagraph() -> bool:
    """Whether main() benchmarks under CUDA graphs (read by pretuned_kernels/run.py)."""
    return True


def correctness_check(
    kernel: object = mxfp4_gemm, shapes: list[tuple[int, int, int]] | None = None
) -> None:
    """Check ``kernel`` against the FP32 dequantization reference."""
    for m, n, k in shapes or SHAPES:
        args = make_inputs(m, n, k)
        actual = kernel(*args)  # pyrefly: ignore[not-callable]
        expected = reference_mxfp4_gemm(*args)
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=1.6e-2)


def main(verbose: bool = True, kernel: object = mxfp4_gemm) -> dict:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from _bench import run_sweep

    def make_calls(shape: tuple[int, int, int]) -> tuple:
        m, n, k = shape
        args = make_inputs(m, n, k)
        expected = reference_mxfp4_gemm(*args)
        torch.testing.assert_close(
            kernel(*args),  # pyrefly: ignore[not-callable]
            expected,
            atol=2e-2,
            rtol=1.6e-2,
        )

        def helion_call() -> None:
            kernel(*args)  # pyrefly: ignore[not-callable]

        return helion_call, baselines(args), f"{m:>6d}  {n:>6d}  {k:>6d}"

    return run_sweep(
        SHAPES,
        make_calls,
        use_cudagraph=use_cudagraph(),
        verbose=verbose,
        shape_header=f"{'M':>6s}  {'N':>6s}  {'K':>6s}",
    )


if __name__ == "__main__":
    main()
