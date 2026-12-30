"""Untimed M5 checks: minimum ring capacities and exact centered INT8 arithmetic."""

from __future__ import annotations

import torch

from . import attention
from . import attention_configs as cfg
from . import bench
from . import linear
from . import linear_kernels


def _ring_checks() -> int:
    checks = 0
    for window, (_, hi), (start, end), name, chunks, merge in cfg.CHAINS:
        if not window:
            continue
        # At rows_hi the first visible token of row zero is one slot
        # past the last write. Exercise both ends of each start interval.
        slots = window + hi - 1
        for pos in (start, end):
            run, reference = attention._make(
                hi,
                pos + hi,
                window,
                False,
                chunks,
                cfg.PARTIALS[name],
                cfg.COMBINES[merge],
                ring=slots,
            )
            bench.compare(run(), reference(), 0.02)
            checks += 1
    return checks


def _centered_checks() -> int:
    # The 24-row down-projection tile; small synthetic data for exact oracles.
    m, n, k = 24, 128, 1024
    groups = k // linear.GROUP
    x = torch.zeros(m, k, dtype=torch.bfloat16)
    x[1] = 160 * 2**-24
    x[2] = -160 * 2**-24
    x[3:] = 127
    x[4, 127:] = 0
    x[4, 127:129] = torch.tensor([1, -1])
    quant = linear._compile(linear_kernels.w4a8_quant_i8_g256, linear.CENTERED_QUANT)
    codes, scales, sums = quant(x.to("mps").view(m, groups, linear.GROUP))
    scale = (x.float().abs().amax(1) / 127).clamp_min(2**-24).half().float()
    expected = (x.float() / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    expected = expected.view(m, groups, linear.GROUP)
    for actual, target in (
        (codes, expected),
        (scales, scale),
        (sums, expected.sum(-1).float()),
    ):
        torch.testing.assert_close(actual.cpu(), target, rtol=0, atol=0)

    gemm = linear._compile(
        linear_kernels.w4a8_i8_centered, linear.centered_config((32, 64, 4))
    )

    def project(packed: torch.Tensor, sc: float, off: float) -> torch.Tensor:
        return gemm(
            codes.view(m, k),
            scales,
            sums,
            packed.to("mps"),
            torch.full((groups, n), sc, dtype=torch.float16, device="mps"),
            torch.full((groups, n), off, dtype=torch.float16, device="mps"),
        ).cpu()

    packed = torch.zeros((n, k // 2), dtype=torch.uint8)
    # Combining the offset with +8 before restoring the unsigned dot loses it.
    tiny = project(packed, 1.0, -(2**-24))[3]
    torch.testing.assert_close(
        tiny, torch.full_like(tiny, -127 * k * 2**-24), rtol=0, atol=0
    )
    zero = project(packed.fill_(0x88), 8192.0, -8.0)
    torch.testing.assert_close(zero, torch.zeros_like(zero), rtol=0, atol=0)
    packed.zero_()
    packed[:, :63] = 0xFF
    packed[:, 63] = 0xEF
    packed[:, 64] = 0x0E
    cancel = project(packed, 1.0029296875, -15.0)[4]
    torch.testing.assert_close(cancel, torch.zeros_like(cancel), rtol=0, atol=0)
    return 6


@torch.no_grad()
def run() -> dict[str, int]:
    torch.manual_seed(17)
    return {"minimum_ring": _ring_checks(), "centered_int8": _centered_checks()}
