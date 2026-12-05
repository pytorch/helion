"""A matmul adds its accumulator to the product element by element, so the SIMT
lowering refuses an accumulator whose dims are bound to the other tile's lanes
(``acc = t[tm, tn].T``, which tracing admits with equal block sizes): Triton
adds the blockwise ``t.T`` to the product, the SIMT fallback would add each
thread's own element.  The check reads the product's dims from the operands
(``rebound_dims.matmul_product_sizes``), whichever dims ``hl.dot``'s result
carries."""

from __future__ import annotations

import pytest
import torch

import helion
from helion import exc
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True)
def dot_transposed_accumulator(
    a: torch.Tensor, b: torch.Tensor, t: torch.Tensor
) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for tm, tn in hl.tile([m, n]):
        acc = t[tm, tn].T
        for tk in hl.tile(k):
            acc = hl.dot(a[tm, tk], b[tk, tn], acc=acc)
        out[tm, tn] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True)
def addmm_transposed_accumulator(
    a: torch.Tensor, b: torch.Tensor, t: torch.Tensor
) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for tm, tn in hl.tile([m, n]):
        acc = t[tm, tn].T
        for tk in hl.tile(k):
            acc = torch.addmm(acc, a[tm, tk], b[tk, tn])
        out[tm, tn] = acc
    return out


@pytest.mark.parametrize(
    "kernel", [dot_transposed_accumulator, addmm_transposed_accumulator]
)
def test_transposed_accumulator_refused(kernel: helion.Kernel) -> None:
    args = (torch.randn(64, 32), torch.randn(32, 64), torch.randn(64, 64))
    with cpu_target():
        bound = cpu_bind(kernel, args)
        with pytest.raises(
            exc.BackendUnsupported, match="at the position of another block's lane"
        ):
            bound.to_code(helion.Config(block_sizes=[16, 16, 32]))
