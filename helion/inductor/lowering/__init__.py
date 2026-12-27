"""Lowerings helion.inductor puts in torch._inductor.lowering.user_lowerings,
which Inductor consults before its own (one returning None falls back to
them).

register_mm() and register_bmm() act where HelionChoices is the compile's
choices, the lowerings of register_lowerings() where cuda_backend is
"helion", on a CUDA device or, for as_strided, on any; each hands the op to
the entry it replaced (a user's lowering, or none, which leaves the op to
Inductor's own) wherever it declines."""

from __future__ import annotations

import functools

from torch._inductor import lowering as inductor_lowering

from ..fx_passes.explicit_casts import FOREACH_MAP
from ..fx_passes.explicit_casts import lowering_of_explicit_cast
from ..fx_passes.explicit_casts import lowering_of_foreach_map
from .attention_copy import CLONE
from .attention_copy import lowering_of_attention_copy
from .cat import CAT
from .cat import lowering_of_cat
from .complex_outputs import CONVERT
from .complex_outputs import lowering_of_complex_conversion
from .division_modes import DIV_MODES
from .division_modes import lowering_of_division_modes
from .max_pool_gradient import SCATTER_ADD
from .max_pool_gradient import lowering_of_max_pool_gradient
from .mm import ADDMM
from .mm import lowering_of_addmm
from .mm import register_bmm
from .mm import register_mm
from .padded_softmax import ONLINE
from .padded_softmax import lowering_of_padded_softmax
from .padded_softmax import record_softmax_scores
from .reduction_order import REDUCTIONS
from .reduction_order import reduce_in_memory_order
from .softmax_division import DIV
from .softmax_division import lowering_of_softmax_division
from .strided_inputs import AS_STRIDED
from .strided_inputs import lowering_of_as_strided
from .transposed_pads import PAD
from .transposed_pads import lowering_of_pads

__all__ = ["register_bmm", "register_lowerings", "register_mm"]


def register_lowerings() -> None:
    """Replace the user_lowerings entry of aten.scatter_add, of each
    reduction of REDUCTIONS, of aten.addmm, aten.baddbmm and aten.cat, of
    aten.constant_pad_nd, of
    prims.convert_element_type, of foreach_map, of prepare_softmax_online, of
    as_strided and as_strided_copy and of aten.div (Tensor, Tensor_mode,
    Scalar_mode) once. Registering again
    (helion.inductor._register() runs again in tests) keeps the one wrapper,
    where wrapping it would apply it twice (reduce_in_memory_order() would
    permute its input twice, which undoes a swap of two dims, the
    [0, 1, 3, 2] of an H/W-swapped tensor). A pad tries the padded softmax
    first, then the transposed pads; online softmax records its scores for
    it; a downcast that the program asks for rounds, also in the body of a
    foreach_map; a division by an online softmax's sum multiplies by its
    reciprocal. Float floor division takes out the remainder first and
    truncating tensor division rounds the quotient before truncation. A cat
    with shared pointwise producers can write its slices alongside their
    other output. The aten.clone that attention ops read in slices is stored."""
    for op, wrap in [
        (SCATTER_ADD, lowering_of_max_pool_gradient),
        (CAT, lowering_of_cat),
        (CLONE, lowering_of_attention_copy),
        *((op, functools.partial(reduce_in_memory_order, op)) for op in REDUCTIONS),
        (PAD, lambda replaced: lowering_of_padded_softmax(lowering_of_pads(replaced))),
        (
            CONVERT,
            lambda replaced: lowering_of_explicit_cast(
                lowering_of_complex_conversion(replaced)
            ),
        ),
        (FOREACH_MAP, lowering_of_foreach_map),
        (ONLINE, record_softmax_scores),
        (DIV, lowering_of_softmax_division),
        *((op, lowering_of_division_modes) for op in DIV_MODES),
        *((op, lowering_of_as_strided) for op in AS_STRIDED),
        *((op, functools.partial(lowering_of_addmm, op)) for op in ADDMM),
    ]:
        current = inductor_lowering.user_lowerings.get(op)
        if not getattr(current, _WRAPPER, False):
            lowering = wrap(current)
            setattr(lowering, _WRAPPER, True)
            inductor_lowering.user_lowerings[op] = lowering


# Marks the user lowerings register_lowerings() installed.
_WRAPPER = "_helion_lowering"
