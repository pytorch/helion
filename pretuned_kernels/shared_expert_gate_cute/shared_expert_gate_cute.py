"""Scale a shared expert's BF16 output by one sigmoid gate per token, and its gradients."""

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


@helion.aot_kernel(backend="cute", static_shapes=True)
def shared_expert_gate_grad_cute(
    gate: torch.Tensor, outputs: torch.Tensor, grad: torch.Tensor, lanes: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor]:
    """The gradients of the gate and of the outputs.

    ``lanes`` is the number of threads among which PyTorch splits a row's sum.
    Each reads groups of eight values and adds them up in eight sums. With the
    saved configs those sums are added in PyTorch's order too, so the gradients are
    PyTorch's bit for bit. (A PyTorch from before pytorch/pytorch#207780 rounds the
    gate's gradient after each operation, and here it is rounded once.) Another config
    may add them in another order.
    """
    assert outputs.ndim == 2 and gate.shape == (outputs.size(0), 1)
    assert grad.shape == outputs.shape and outputs.size(1) % (8 * lanes) == 0
    assert gate.dtype == outputs.dtype == grad.dtype == torch.bfloat16
    gate_grad = torch.empty_like(gate)
    outputs_grad = torch.empty_like(outputs)
    steps = outputs.size(1) // (8 * lanes)
    values = outputs.view(outputs.size(0), steps, lanes, 8)
    incoming = grad.view(outputs.size(0), steps, lanes, 8)
    scaled = outputs_grad.view(outputs.size(0), steps, lanes, 8)
    for tile in hl.tile(outputs.size(0)):
        scale = torch.sigmoid(gate[tile, 0]).to(outputs.dtype)
        sums = hl.zeros([tile, lanes, 8], dtype=torch.float32)
        for step in hl.static_range(steps):
            part = incoming[tile, step, :, :]
            product = (part * values[tile, step, :, :]).to(outputs.dtype)
            sums = sums + product.float()
            scaled[tile, step, :, :] = (part * scale[:, None, None]).to(outputs.dtype)
        total = sums.sum(2).sum(1).to(outputs.dtype).float()
        gate_grad[tile, 0] = ((total * (1 - scale.float())) * scale.float()).to(
            outputs.dtype
        )
    return gate_grad, outputs_grad


def lanes(width: int) -> int:
    """The threads among which PyTorch splits the sum of a row of ``width`` BF16 values."""
    return 512 if width >= 8192 else 32


def inputs(width: int) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.randn((TOKENS, 1), device="cuda", dtype=torch.bfloat16),
        torch.randn((TOKENS, width), device="cuda", dtype=torch.bfloat16),
    )


def reference(gate: torch.Tensor, outputs: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(gate) * outputs


def reference_grad(
    gate: torch.Tensor, outputs: torch.Tensor, grad: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The gradients of ``reference`` in eager PyTorch, from the inputs of the kernel.

    Autograd would keep the sigmoid of the forward pass. The kernel computes it again,
    and so does this.
    """
    scale = torch.sigmoid(gate)
    total = (grad * outputs).sum(1, keepdim=True)
    return torch.ops.aten.sigmoid_backward(total, scale), grad * scale


def use_cudagraph() -> bool:
    return True


def main(verbose: bool = True) -> dict:
    bench = import_path(Path(__file__).resolve().parents[1] / "_bench.py")

    official = None
    if find_spec("torchtitan_kernels") is not None:
        from torchtitan_kernels.kernels.triton.shared_expert_gate import kernels

        official = {"forward": kernels.forward, "backward": kernels.backward}

    def make_calls(case: tuple[str, int]) -> tuple:
        direction, width = case
        args = inputs(width)
        if direction == "forward":
            helion_call = partial(shared_expert_gate_cute, *args)
            eager = partial(reference, *args)
        else:
            args = (*args, torch.randn_like(args[1]))
            helion_call = partial(shared_expert_gate_grad_cute, *args, lanes(width))
            eager = partial(reference_grad, *args)
        baselines = [("torch", eager)]
        if official is not None:
            other = partial(official[direction], *args)
            torch.testing.assert_close(other(), eager(), rtol=0, atol=0)
            baselines.append(("torchtitan", other))
        return helion_call, baselines, f"{direction:>8s}  {width:>5d}"

    return bench.run_sweep(
        [(direction, w) for direction in ("forward", "backward") for w in WIDTHS],
        make_calls,
        use_cudagraph=True,
        rounds=5,
        shape_header="    Pass  Width",
        verbose=verbose,
    )


if __name__ == "__main__":
    main()
