"""Lowerings helion.inductor puts in torch._inductor.lowering.user_lowerings,
which Inductor consults before its own (one returning None falls back to
them).

register_mm() and register_bmm() act where HelionChoices is the compile's
choices, the lowerings of register_lowerings() where cuda_backend is
"helion" on a CUDA device; each hands the op to the entry it replaced (a
user's lowering, or none, which leaves the op to Inductor's own) wherever it
declines."""

from __future__ import annotations

import functools

from torch._inductor import lowering as inductor_lowering

from .complex_outputs import CONVERT
from .complex_outputs import lowering_of_complex_conversion
from .max_pool_gradient import SCATTER_ADD
from .max_pool_gradient import lowering_of_max_pool_gradient
from .mm import register_bmm
from .mm import register_mm
from .padded_softmax import ONLINE
from .padded_softmax import lowering_of_padded_softmax
from .padded_softmax import record_softmax_scores
from .reduction_order import REDUCTIONS
from .reduction_order import reduce_in_memory_order
from .softmax_division import DIV
from .softmax_division import lowering_of_softmax_division
from .transposed_pads import PAD
from .transposed_pads import lowering_of_pads
from .wide_index_put import INDEX_PUT
from .wide_index_put import lowering_of_index_put

__all__ = ["register_bmm", "register_lowerings", "register_mm"]


def register_lowerings() -> None:
    """Replace user_lowerings entries for aten.index_put, aten.index_put_,
    aten.scatter_add, each reduction of REDUCTIONS, aten.constant_pad_nd,
    prims.convert_element_type, of prepare_softmax_online and of
    aten.div.Tensor with the lowering that wraps it, once: registering again
    (helion.inductor._register() runs again in tests) keeps the one wrapper,
    where wrapping it would apply it twice (reduce_in_memory_order() would
    permute its input twice, which undoes a swap of two dims, the
    [0, 1, 3, 2] of an H/W-swapped tensor). A pad tries the padded softmax
    first, then the transposed pads; online softmax records its scores for
    it; a division by an online softmax's sum multiplies by its
    reciprocal."""
    for op, wrap in [
        *((op, functools.partial(lowering_of_index_put, op)) for op in INDEX_PUT),
        (SCATTER_ADD, lowering_of_max_pool_gradient),
        *((op, functools.partial(reduce_in_memory_order, op)) for op in REDUCTIONS),
        (PAD, lambda replaced: lowering_of_padded_softmax(lowering_of_pads(replaced))),
        (CONVERT, lowering_of_complex_conversion),
        (ONLINE, record_softmax_scores),
        (DIV, lowering_of_softmax_division),
    ]:
        current = inductor_lowering.user_lowerings.get(op)
        if not getattr(current, _WRAPPER, False):
            lowering = wrap(current)
            setattr(lowering, _WRAPPER, True)
            inductor_lowering.user_lowerings[op] = lowering


# Marks the user lowerings register_lowerings() installed.
_WRAPPER = "_helion_lowering"
