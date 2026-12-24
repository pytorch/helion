"""Small sorted selections over a fixed last axis."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import sympy
import torch
from torch._inductor import config as inductor_config
from torch._inductor import decomposition
from torch._inductor import ir
from torch._inductor.lowering import user_lowerings

from .. import config
from ..selection import Selection

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from torch._inductor.ops_handler import ReductionType

TOPK = torch.ops.aten.topk.default


def enabled(
    device: torch.device | None,
    dtype: torch.dtype,
    size: Sequence[object],
    k: int,
    dim: int,
    largest: bool,
) -> bool:
    if not all(type(s) is int or isinstance(s, sympy.Integer) for s in size):
        return False
    dims = tuple(map(int, cast("Sequence[int]", size)))
    return (
        inductor_config.cuda_backend == "helion"
        and config.backend == "cute"
        and not inductor_config.triton.decompose_sort_ops
        and not inductor_config.emulate_precision_casts
        and device is not None
        and device.type == "cuda"
        and torch.version.hip is None
        and dtype == torch.float32
        and len(size) >= 2
        and dim in (-1, len(size) - 1)
        and min(dims) > 0
        and type(k) is int
        and 1 < k <= 8
        and k <= dims[-1] <= 256
        and largest
    )


def register_selection() -> None:
    """Keep aten.topk until lowering on rows CuTe can select directly.

    The default decomposition emits one max, mask and bitcast per slot.
    It runs before user lowerings can see a shared selection. Preserve the
    original decomposition and lowering for all other compilations.
    """
    tables = [decomposition.decompositions]
    if decomposition.fast_random_decomps.cache_info().currsize:
        tables.append(decomposition.fast_random_decomps())

    def wrap(decomp: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(decomp)
        def select(
            self: torch.Tensor,
            k: int,
            dim: int = -1,
            largest: bool = True,
            sorted: bool = True,  # noqa: A002
        ) -> object:
            if (
                enabled(self.device, self.dtype, self.shape, k, dim, largest)
                and self.is_contiguous()
                and type(self.storage_offset()) is int
                and self.storage_offset() == 0
            ):
                return NotImplemented
            return decomp(self, k, dim, largest, sorted)

        cast("Any", select)._helion_topk = True
        return select

    for table in tables:
        if TOPK in table and not getattr(table[TOPK], "_helion_topk", False):
            table[TOPK] = wrap(table[TOPK])
    prior = user_lowerings.get(TOPK)
    if getattr(prior, "_helion_topk", False):
        return

    def lower(
        self: object,
        k: int,
        dim: int = -1,
        largest: bool = True,
        sorted: bool = True,  # noqa: A002
    ) -> object:
        if (
            inductor_config.cuda_backend != "helion"
            or config.backend != "cute"
            or not isinstance(self, ir.TensorBox)
        ):
            return prior(self, k, dim, largest, sorted) if prior else None
        size = self.get_size()
        if not enabled(self.get_device(), self.get_dtype(), size, k, dim, largest):
            return prior(self, k, dim, largest, sorted) if prior else None
        device = self.get_device()
        assert device is not None
        self.realize()
        source = ir.ExternKernel.require_contiguous(self)
        read = source.make_loader()

        def load(indices: Sequence[sympy.Expr], reduce: Sequence[sympy.Expr]) -> object:
            return read([*indices[:-1], *reduce])

        # The kernel stores [m, k] rows. Without a fixed layout, a reader that
        # asks for (1, m) strides would set them for this buffer, and Inductor
        # pads the 1200 of a [2, 300, 4] output to 1216.
        shape = [*map(int, size[:-1]), k]
        strides = [*map(int, ir.FlexibleLayout.contiguous_strides(shape))]
        outputs = []
        for dtype, op in ((self.get_dtype(), "topk"), (torch.int64, "topk_index")):
            out = ir.TensorBox.create(
                Selection(
                    device=device,
                    dtype=dtype,
                    src_dtype=self.get_dtype(),
                    inner_fn=load,
                    ranges=[*size[:-1], sympy.Integer(k)],
                    reduction_ranges=[size[-1]],
                    reduction_type=cast("ReductionType", op),
                    reduction_hint=ir.ReductionHint.INNER,
                )
            )
            out.realize()
            ir.as_storage_and_layout(out, exact_strides=strides)
            outputs.append(out)
        return tuple(outputs)

    cast("Any", lower)._helion_topk = True
    user_lowerings[TOPK] = lower
