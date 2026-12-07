"""W4A8 GEMM (NVFP4 weight, MXFP8 activation) for SM120 (RTX 50xx, RTX PRO Blackwell) -- Helion CuTe backend.

``out = (a @ W.T) * per_row_scale[None, :]`` in BF16 with FP32 accumulation, where ``a`` is an MXFP8 activation
(E4M3 codes ``a [M, K]`` as ``uint8``, E8M0 scale bytes ``a_scale [M, K / 32]``) and ``W`` an NVFP4 weight (E2M1
codes packed two per byte, low nibble first, ``qdata [N, K / 2]``; E4M3 scale bytes ``scale [N, K / 16]``)
decoded to MXFP8 in the kernel by ``helion.experimental._w4a8_decode.decode_nvfp4_weight``: the W4A8 linear of
ExecuTorch's NVFP4 LLM (its ``_w4a8_mx`` Triton kernel). ``per_row_scale [N]`` is FP32.

On SM120 the CuTe backend proves the kernel, its weight decode op for op, and lowers it to its native plan
(``helion._compiler.cute.w4a8_sm120``): a pre-pass decodes the weight into an MXFP8 workspace and copies the scales
into the blocked layout, and a warp-level block-scaled ``mma.sync`` GEMM reads them, launched as a programmatic
dependent of the pre-pass with ``cute_pdl``. The checked-in heuristic (``_helion_aot_w4a8_gemm_sm120_cuda_sm120.py``)
holds the pre-pass and the GEMM tile schedule that a sweep on an RTX 5080 selected. The entry ships no heuristic for another GPU, so
``pretuned_kernels/run.py`` runs it on SM120 alone. (A model that keeps its weights can decode them once instead:
``helion.experimental.sm120_prepared``.)

The shapes are the attention projections of an ExecuTorch NVFP4 LLM (hidden 6656, 32 q / 2 kv heads of 128,
q | k | v | gate projection N = 8704; o projection K = 4096) at 16, 512 and 4096 tokens. The baseline is
``torch._scaled_mm`` (cuBLASLt MXFP8) on the weight decoded to MXFP8 beforehand
(``helion.experimental.sm120_prepared.nvfp4_weight_to_mxfp8``, the same E4M3 values and E8M0 scales the kernel's
decode gives), followed by an in-place multiply of its BF16 output by ``per_row_scale``: it skips the decode the
kernel does per call, and keeps a second copy of the weight at twice its size.  Its scales are blocked once per
shape, outside the timed region.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING

import torch

import helion
from helion._testing import import_path
from helion._testing.w4a8_mx import w4a8_inputs
from helion.experimental._w4a8_decode import decode_nvfp4_weight
from helion.experimental.sm120_prepared import nvfp4_weight_to_mxfp8
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

_mxfp8_gemm = import_path(
    Path(__file__).resolve().parents[1] / "mxfp8_gemm" / "mxfp8_gemm.py"
)


@helion.aot_kernel(backend="cute", static_shapes=True)
def w4a8_gemm_sm120(
    a: torch.Tensor,  # [M, K] uint8, E4M3 codes
    a_scale: torch.Tensor,  # [M, K / 32] uint8, E8M0
    qdata: torch.Tensor,  # [N, K / 2] uint8, packed E2M1
    scale: torch.Tensor,  # [N, K / 16] uint8, E4M3
    per_row_scale: torch.Tensor,  # [N] float32
) -> torch.Tensor:
    """Return BF16 ``(a @ W.T) * per_row_scale[None, :]`` ``[M, N]``."""
    m, _ = a.size()
    n = qdata.size(0)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        weight, weight_scale = decode_nvfp4_weight(
            qdata[tile_n, :], scale[tile_n, :], tile_n.block_size
        )
        acc = hl.dot_scaled(
            a[tile_m, :].view(torch.float8_e4m3fn),
            a_scale[tile_m, :],
            "e4m3",
            weight.T,
            weight_scale,
            "e4m3",
            acc=acc,
        )
        out[tile_m, tile_n] = (acc * per_row_scale[tile_n][None, :]).to(out.dtype)
    return out


# (M, N, K): the q | k | v | gate projection (N 8704, K 6656) and the o projection (N 6656, K 4096) at 16, 512
# and 4096 tokens.
SHAPES = [(m, n, k) for m in (16, 512, 4096) for n, k in ((8704, 6656), (6656, 4096))]


def make_inputs(
    m: int, n: int, k: int, *, device: torch.device | str = "cuda"
) -> tuple[torch.Tensor, ...]:
    """``(a, a_scale, qdata, scale, per_row_scale)`` (``helion._testing.w4a8_mx.w4a8_inputs``); uninitialized on the
    CPU (for binding without a GPU)."""
    torch.manual_seed(0)
    *args, _out = w4a8_inputs(m, n, k, device=device, random=str(device) != "cpu")
    return tuple(args)


def reference(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    per_row_scale: torch.Tensor,
) -> torch.Tensor:
    """The FP32 matmul of the dequantized activation and decoded weight (both exact in FP32), scaled and rounded to
    BF16 once."""

    def dequantize(codes: torch.Tensor, exponents: torch.Tensor) -> torch.Tensor:
        factors = exponents.view(torch.float8_e8m0fnu).float().repeat_interleave(32, 1)
        return codes.view(torch.float8_e4m3fn).float() * factors

    weight, group_scales = nvfp4_weight_to_mxfp8(qdata, scale)
    accumulator = dequantize(a, a_scale) @ dequantize(weight, group_scales).T
    return (accumulator * per_row_scale[None, :]).to(torch.bfloat16)


def assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Within a BF16 rounding of the reference, plus an absolute term for the FP32 accumulation order."""
    torch.testing.assert_close(
        actual.float(),
        expected.float(),
        rtol=2**-7,
        atol=2**-12 * expected.abs().max().item(),
    )


def baselines(args: tuple[torch.Tensor, ...]) -> list[tuple[str, Callable[[], object]]]:
    """``torch._scaled_mm`` (cuBLASLt MXFP8) on the weight decoded beforehand, and ``per_row_scale`` as an in-place
    multiply."""
    a, a_scale, qdata, scale, per_row_scale = args
    weight, group_scales = nvfp4_weight_to_mxfp8(qdata, scale)
    activation = a.view(torch.float8_e4m3fn)
    blocked_a = _mxfp8_gemm._blocked_scales(a_scale)
    blocked_w = _mxfp8_gemm._blocked_scales(group_scales)
    column_scale = per_row_scale.to(torch.bfloat16)[None, :]

    def cublas_predecoded() -> torch.Tensor:
        out = _mxfp8_gemm._torch_scaled_mm(activation, weight, blocked_a, blocked_w)
        return out.mul_(column_scale)

    return [("cublas_predecoded", cublas_predecoded)]


def use_cudagraph() -> bool:
    """Whether main() benchmarks under CUDA graphs (read by pretuned_kernels/run.py).

    True: main() captures each implementation's call in a CUDA graph once per shape and times the replays
    (``_bench.bench_pre_captured_cudagraphs``: the L2 cleared before each replay, the implementations in a balanced
    order), as a serving engine replays its decode step; the small shapes would otherwise include the host's
    launch time."""
    return True


def correctness_check(shapes: list[tuple[int, int, int]] | None = None) -> None:
    """Check the kernel against the FP32 reference."""
    for m, n, k in shapes or SHAPES:
        args = make_inputs(m, n, k)
        assert_close(w4a8_gemm_sm120(*args), reference(*args))


def main(verbose: bool = True) -> dict:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from _bench import captured_replay
    from _bench import run_sweep

    def make_calls(shape: tuple[int, int, int]) -> tuple:
        m, n, k = shape
        args = make_inputs(m, n, k)
        expected = reference(*args)
        assert_close(w4a8_gemm_sm120(*args), expected)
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
        helion_call = captured_replay(lambda: w4a8_gemm_sm120(*args))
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
