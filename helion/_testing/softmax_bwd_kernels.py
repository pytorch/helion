"""A softmax backward whose tile sums are rounded to the inputs' dtype.

This is ``softmax_bwd`` of ``examples/softmax.py`` as it was written before the
example kept its tile sums in its accumulation dtype (``torch.sum(...,
dtype=acc_dtype)``, FP32 for half-precision inputs):
each tile's ``torch.sum(y * dy)`` is rounded to the dtype of ``y`` and ``dy``
(FP16 in the tests) and widened again when the FP32 carry adds it.  The CuTe
resident-sequence tests read the code of this form (the rounded tile sum
``sum_1 = cutlass.Float16(...)`` and its widening into the carry), so they
bind this copy rather than the example.
"""

from __future__ import annotations

import torch

import helion.language as hl


def softmax_bwd_rounded_tile_sums(
    grad_output: torch.Tensor, softmax_output: torch.Tensor
) -> torch.Tensor:
    """``softmax_output * (grad_output - sum(softmax_output * grad_output))``
    over rows, with every tile's sum in the inputs' dtype."""
    m, n = grad_output.size()
    grad_input = torch.empty_like(grad_output)

    for tile_m in hl.tile(m):
        sum_per_row = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            sum_per_row += torch.sum(
                softmax_output[tile_m, tile_n] * grad_output[tile_m, tile_n], dim=1
            )
        for tile_n in hl.tile(n):
            grad_input[tile_m, tile_n] = softmax_output[tile_m, tile_n] * (
                grad_output[tile_m, tile_n] - sum_per_row[:, None]
            )

    return grad_input
