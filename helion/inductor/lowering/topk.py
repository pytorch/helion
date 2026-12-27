"""Preserve the rank dimension of a selection through Inductor lowering."""

from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import sympy
import torch
from torch._inductor import config as inductor_config
from torch._inductor import decomposition
from torch._inductor import ir
from torch._inductor import lowering
from torch._inductor.utils import sympy_product

from ..._compiler.backend_registry import get_backend
from .. import config
from ..support import TOPK_REDUCTIONS

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

TOPK = torch.ops.aten.topk.default


def supported(
    device: torch.device | None,
    dtype: torch.dtype,
    size: Sequence[Any],
    k: int,
    dim: int,
    largest: bool,
) -> bool:
    if (
        inductor_config.cuda_backend != "helion"
        or device is None
        or device.type != "cuda"
        or inductor_config.triton.decompose_sort_ops
        or type(k) is not int
        or k <= 1
        or not -len(size) <= dim < len(size)
        or not all(isinstance(d, (int, sympy.Integer)) and d > 0 for d in size)
    ):
        return False
    return math.prod(size) > size[dim] and get_backend(
        config.backend
    ).supports_row_topk(dtype, int(size[dim]), k, largest=largest, matmul=False)


def lower_topk(prior: Callable[..., Any] | None) -> Callable[..., Any]:
    # Keep aten.topk until lowering. Otherwise k calls to argmax have
    # already turned the two [m,k] results into 2*k vectors of length m.
    def preserve(decomp: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(decomp)
        def apply(
            self: torch.Tensor,
            k: int,
            dim: int = -1,
            largest: bool = True,
            sorted: bool = True,  # noqa: A002  Match aten.topk.
        ) -> object:
            if supported(self.device, self.dtype, self.shape, k, dim, largest):
                return NotImplemented
            return decomp(self, k, dim, largest, sorted)

        return apply

    tables = [decomposition.decompositions]
    if decomposition.fast_random_decomps.cache_info().currsize:
        tables.append(decomposition.fast_random_decomps())
    for table in tables:
        if TOPK in table:
            table[TOPK] = preserve(table[TOPK])

    def lower(
        self: ir.TensorBox,
        k: int,
        dim: int = -1,
        largest: bool = True,
        sorted: bool = True,  # noqa: A002  Match aten.topk.
    ) -> object:
        if not supported(
            self.get_device(), self.get_dtype(), self.get_size(), k, dim, largest
        ):
            return prior(self, k, dim, largest, sorted) if prior else None
        dim %= len(self.get_size())
        order = [i for i in range(len(self.get_size())) if i != dim] + [dim]
        last = dim == len(order) - 1
        x = self if last else lowering.permute(self, order)
        *rows, n = x.get_size()
        if len(rows) > 1:
            x = lowering.view(x, [sympy_product(rows), n])
            if not ir.is_storage_and_layout(x):
                x = ir.ExternKernel.require_contiguous(x)
        x.realize()
        if ir.is_storage_and_layout(x) and 0 in x.get_stride():
            # An expanded input needs real columns. Otherwise the
            # loader indexes inp[tile_x] and loses the selection axis.
            x = ir.ExternKernel.require_contiguous(x)
        read = x.make_loader()

        def load(
            index: Sequence[sympy.Expr], reduction: Sequence[sympy.Expr]
        ) -> object:
            return read([*index[:-1], *reduction])

        size = [sympy_product(rows), sympy.Integer(k)]
        results = []
        for i, dtype in enumerate((self.get_dtype(), torch.int64)):
            kind = TOPK_REDUCTIONS[i + 2 * int(not largest)]
            box = ir.TensorBox.create(
                ir.Reduction(
                    device=self.get_device_or_error(),
                    dtype=dtype,
                    src_dtype=self.get_dtype(),
                    inner_fn=load,
                    ranges=size,
                    reduction_ranges=[n],
                    reduction_type=cast("Any", kind),
                    reduction_hint=ir.ReductionHint.INNER,
                )
            )
            box.realize()
            ir.as_storage_and_layout(box, exact_strides=[k, 1])
            if len(rows) > 1:
                box = lowering.view(box, [*rows, sympy.Integer(k)])
            results.append(
                box
                if last
                else lowering.permute(box, [order.index(i) for i in range(len(order))])
            )
        return tuple(results)

    return lower
