"""Scale a shared expert's BF16 output by one sigmoid gate per token."""

from __future__ import annotations

from functools import partial
from importlib.util import find_spec
from pathlib import Path

import torch

import helion
from helion._testing import import_path
import helion.language as hl

TOKENS = 16384
WIDTHS = (2048, 2560, 3072, 4096, 8192)


@helion.aot_kernel(backend="cute", static_shapes=True)
def shared_expert_gate_cute(gate: torch.Tensor, outputs: torch.Tensor) -> torch.Tensor:
    assert outputs.ndim == 2 and gate.shape == (outputs.size(0), 1)
    assert gate.dtype == outputs.dtype == torch.bfloat16
    out = torch.empty_like(outputs)
    for tile in hl.tile(outputs.size(0)):
        # Preserve the BF16 rounding between PyTorch's two operations.
        scale = torch.sigmoid(gate[tile, 0]).to(outputs.dtype)
        out[tile, :] = scale[:, None] * outputs[tile, :]
    return out


def inputs(width: int) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.randn((TOKENS, 1), device="cuda", dtype=torch.bfloat16),
        torch.randn((TOKENS, width), device="cuda", dtype=torch.bfloat16),
    )


def reference(gate: torch.Tensor, outputs: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(gate) * outputs


def use_cudagraph() -> bool:
    return True


def main(verbose: bool = True) -> dict:
    bench = import_path(Path(__file__).resolve().parents[1] / "_bench.py")

    def make_calls(width: int) -> tuple:
        gate, outputs = inputs(width)
        eager = partial(reference, gate, outputs)
        baselines = [("torch", eager)]
        if find_spec("torchtitan_kernels") is not None:
            from torchtitan_kernels.kernels.triton.shared_expert_gate import kernels

            official = partial(kernels.forward, gate, outputs)
            torch.testing.assert_close(official(), eager(), rtol=0, atol=0)
            baselines.append(("torchtitan", official))
        return (
            partial(shared_expert_gate_cute, gate, outputs),
            baselines,
            f"{width:>5d}",
        )

    return bench.run_sweep(
        WIDTHS,
        make_calls,
        use_cudagraph=True,
        rounds=5,
        shape_header="Width",
        verbose=verbose,
    )


if __name__ == "__main__":
    main()
