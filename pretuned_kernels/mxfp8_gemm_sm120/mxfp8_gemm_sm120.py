"""MXFP8 x MXFP8 dense GEMM for SM120 (RTX 50xx, RTX PRO Blackwell) -- Helion CuTe backend.

``out = dequant(a) @ dequant(b).T`` in BF16 with FP32 accumulation: E4M3 operands ``a [M, K]`` and ``b [N, K]``,
both K-major, each 32 consecutive K values sharing one E8M0 exponent byte (``scale_a [M, K / 32]``,
``scale_b [N, K / 32]``, ``uint8``).

SM120 has no tcgen05 or TMEM. On SM120 the CuTe backend proves this kernel's full-K ``hl.dot_scaled`` and lowers
the whole kernel to its native plan (``helion._compiler.cute.mxfp8_sm120``): a warp-level block-scaled
``mma.sync`` GEMM with TMA operand loads, fed by a kernel that copies the scales into the GEMM's blocked
layout. The plan's CTA tile is fixed (128x128x128), so the checked-in heuristic
(``_helion_aot_mxfp8_gemm_sm120_cuda_sm120.py``) has one config. The entry ships no heuristic for another GPU, so
``pretuned_kernels/run.py`` runs it on SM120 alone.

The shapes are the attention projections of an ExecuTorch NVFP4 LLM (hidden 6656, 32 q / 2 kv heads of 128,
q | k | v | gate projection N = 8704; o projection K = 4096) at 16, 512 and 4096 tokens. The baseline is
``torch._scaled_mm`` with ``BlockWise1x32`` scales (cuBLASLt MXFP8); its scales are blocked once per shape,
outside the timed region.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING

import torch

import helion
from helion._testing import import_path
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

_mxfp8_gemm = import_path(
    Path(__file__).resolve().parents[1] / "mxfp8_gemm" / "mxfp8_gemm.py"
)


@helion.aot_kernel(backend="cute", static_shapes=True)
def mxfp8_gemm_sm120(
    a: torch.Tensor,  # [M, K] float8_e4m3fn
    b: torch.Tensor,  # [N, K] float8_e4m3fn
    scale_a: torch.Tensor,  # [M, K / 32] uint8 E8M0
    scale_b: torch.Tensor,  # [N, K / 32] uint8 E8M0
) -> torch.Tensor:
    """Return BF16 ``dequant(a) @ dequant(b).T`` ``[M, N]``."""
    m, _ = a.shape
    n = b.size(0)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    for row, col in hl.tile([m, n]):
        acc = hl.zeros([row, col], dtype=torch.float32)
        acc = hl.dot_scaled(
            a[row, :],
            scale_a[row, :],
            "e4m3",
            b[col, :].T,
            scale_b[col, :],
            "e4m3",
            acc=acc,
        )
        out[row, col] = acc.to(out.dtype)
    return out


# (M, N, K): the q | k | v | gate projection (N 8704, K 6656) and the o projection (N 6656, K 4096) at 16, 512
# and 4096 tokens.
SHAPES = [(m, n, k) for m in (16, 512, 4096) for n, k in ((8704, 6656), (6656, 4096))]


def make_inputs(
    m: int, n: int, k: int, *, device: torch.device | str = "cuda"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(a, b, scale_a, scale_b)`` with the value ranges of ``pretuned_kernels/mxfp8_gemm``; uninitialized on the
    CPU (for binding without a GPU)."""
    if str(device) == "cpu":
        return (
            torch.empty((m, k), dtype=torch.float8_e4m3fn),
            torch.empty((n, k), dtype=torch.float8_e4m3fn),
            torch.empty((m, k // 32), dtype=torch.uint8),
            torch.empty((n, k // 32), dtype=torch.uint8),
        )
    generator = torch.Generator(device=device).manual_seed(0)

    def operand(rows: int) -> torch.Tensor:
        values = torch.randn(rows, k, device=device, generator=generator) / 3
        return values.to(torch.float8_e4m3fn)

    def scales(rows: int) -> torch.Tensor:
        return torch.randint(
            125,
            129,
            (rows, k // 32),
            device=device,
            dtype=torch.uint8,
            generator=generator,
        )

    return operand(m), operand(n), scales(m), scales(n)


def reference(
    a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor
) -> torch.Tensor:
    """The FP32 dequantize-then-matmul reference, rounded to BF16."""
    return _mxfp8_gemm.reference_mxfp8_gemm(a, b, scale_a, scale_b)


def baselines(
    args: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> list[tuple[str, Callable[[], object]]]:
    """``torch._scaled_mm`` (cuBLASLt MXFP8) on the same operands, its scales blocked beforehand."""
    a, b, scale_a, scale_b = args
    blocked_a = _mxfp8_gemm._blocked_scales(scale_a)
    blocked_b = _mxfp8_gemm._blocked_scales(scale_b)
    return [
        ("cublas", lambda: _mxfp8_gemm._torch_scaled_mm(a, b, blocked_a, blocked_b))
    ]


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
        torch.testing.assert_close(
            mxfp8_gemm_sm120(*args), reference(*args), atol=2e-2, rtol=1.6e-2
        )


def main(verbose: bool = True) -> dict:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from _bench import captured_replay
    from _bench import run_sweep

    def make_calls(shape: tuple[int, int, int]) -> tuple:
        m, n, k = shape
        args = make_inputs(m, n, k)
        expected = reference(*args)
        calls = [("helion", lambda: mxfp8_gemm_sm120(*args)), *baselines(args)]
        for _name, call in calls:
            torch.testing.assert_close(call(), expected, atol=2e-2, rtol=1.6e-2)
        (_, helion_call), *captured = [
            (name, captured_replay(call)) for name, call in calls
        ]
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
