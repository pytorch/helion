"""Mask padding tokens before routing, and mask the gradient of the route scores.

Each row holds a token's top-k routes, as in TorchTitan's mask_padded_routes.
Use contiguous tensors with the same route count for every token.
"""

from __future__ import annotations

from pathlib import Path

import torch

import helion
from helion._testing import import_path
import helion.language as hl

ROUTES = (6, 8, 10, 16)
TOKENS = 262144


@helion.aot_kernel(backend="cute", static_shapes=True)
def mask_padded_routes_cute(
    ids: torch.Tensor, scores: torch.Tensor, padding: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Set each padding token's expert IDs to -1 and scores to zero."""
    assert ids.ndim == 2 and scores.shape == ids.shape
    assert padding.shape == (ids.size(0),) and padding.dtype == torch.bool
    width = ids.size(1)
    assert width > 0
    ids_flat = ids.view(-1)
    scores_flat = scores.view(-1)
    ids_result = torch.empty_like(ids_flat)
    scores_result = torch.empty_like(scores_flat)
    # A tile can cross row boundaries even when the route count is not a power of two.
    for route in hl.tile(ids_flat.size(0)):
        drop = padding[route.index // width]
        ids_result[route] = torch.where(drop, -1, ids_flat[route])
        scores_result[route] = torch.where(drop, 0.0, scores_flat[route])
    return ids_result.view(ids.size()), scores_result.view(scores.size())


@helion.aot_kernel(backend="cute", static_shapes=True)
def mask_route_grad_cute(grad: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
    """Apply the score gradient explicitly. IDs and padding take no gradient."""
    assert grad.ndim == 2
    assert padding.shape == (grad.size(0),) and padding.dtype == torch.bool
    width = grad.size(1)
    assert width > 0
    values = grad.view(-1)
    result = torch.empty_like(values)
    for route in hl.tile(values.size(0)):
        drop = padding[route.index // width]
        result[route] = torch.where(drop, 0.0, values[route])
    return result.view(grad.size())


def inputs(width: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ids = torch.randint(0, 256, (TOKENS, width), device="cuda")
    scores = torch.rand((TOKENS, width), device="cuda", dtype=torch.float32)
    padding = torch.rand(TOKENS, device="cuda") < 0.25
    return ids, scores, padding


def reference(
    ids: torch.Tensor, scores: torch.Tensor, padding: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return ids.masked_fill(padding[:, None], -1), scores.masked_fill(
        padding[:, None], 0.0
    )


def reference_grad(grad: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
    return grad.masked_fill(padding[:, None], 0.0)


def use_cudagraph() -> bool:
    return True


def main(verbose: bool = True) -> dict:
    bench = import_path(Path(__file__).resolve().parents[1] / "_bench.py")
    compiled = torch.compile(reference, fullgraph=True, dynamic=False)
    compiled_grad = torch.compile(reference_grad, fullgraph=True, dynamic=False)

    def make_calls(case: tuple[str, int]) -> tuple:
        direction, width = case
        if direction == "forward":
            ids, scores, padding = inputs(width)
            return (
                lambda: mask_padded_routes_cute(ids, scores, padding),
                [
                    ("torch", lambda: reference(ids, scores, padding)),
                    ("torch_compile", lambda: compiled(ids, scores, padding)),
                ],
                f"{direction:>8s}  {width:>2d}",
            )
        grad = torch.randn((TOKENS, width), device="cuda", dtype=torch.float32)
        padding = torch.rand(TOKENS, device="cuda") < 0.25
        return (
            lambda: mask_route_grad_cute(grad, padding),
            [
                ("torch", lambda: reference_grad(grad, padding)),
                ("torch_compile", lambda: compiled_grad(grad, padding)),
            ],
            f"{direction:>8s}  {width:>2d}",
        )

    return bench.run_sweep(
        [(d, k) for d in ("forward", "backward") for k in ROUTES],
        make_calls,
        use_cudagraph=True,
        rounds=5,
        shape_header="    Pass   K",
        verbose=verbose,
    )


if __name__ == "__main__":
    main()
