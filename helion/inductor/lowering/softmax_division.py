"""The division that normalizes a softmax: a product with its sum's reciprocal.

Softmax and its online rewrite (prepare_softmax_online) divide each exp by
the sum of exps over its rdim, a division per element:

    tmp15 = torch.where(tmp10, tmp14, tmp13)    # the sum, [tile_z, tile_y, tile_x]
    tmp16 = tmp15.reshape([tile_z, tile_y, tile_x, 1])
    tmp17 = tmp9 / tmp16

A float32 / is div.full.f32 on both of Helion's backends on NVIDIA GPUs
(the CuTe launcher compiles with -prec-div=0; Triton's / is div.full):
where the divisor lies outside [2**-126, 2**126] ptxas scales both operands
by a power of two, then it multiplies the dividend by the divisor's
approximate reciprocal (MUFU.RCP). The reciprocal is loop-invariant and
computed once, but the scaling of the dividend is not: two predicated
multiplies per element, which issue whether their predicate holds or not.

An online softmax's sum never needs that scaling: the max adds exp(0)
= 1 and every other term lies in [0, 1], so the sum lies in [1, rdim], or
is NaN for an rdim of only -inf, with +inf or with a NaN (in every form: one
block, a loop that rescales its accumulator, or a split's combine of its
partial sums, whose partial with the max adds at least 1). Inside
that range div.full(x, s) is x * div.full(1.0, s), and NaN is NaN either
way, so the division lowers as the product with the reciprocal, bit for bit
the same values, the reciprocal computed once for each x (once in one
block, once per block of r in a loop):

    tmp17 = torch.reciprocal(tmp16)
    tmp18 = tmp9 * tmp17

The quotients stay the same bit for bit on both backends. A value the same
kernel computes from them can still round differently on Triton, which
contracts the product into an add that reads it (an FMA: one rounding where
the quotient and the add rounded twice): a sum of the probabilities taken in
the softmax's kernel can move by an ulp, no less accurate.

Declines (Inductor's division, as before): a divisor other than the sum
prepare_softmax_online computes (a sum of exps without the max subtracted
has no lower bound), operands or a quotient other than float32, scores
whose kernel Helion indexes with Int64 (int32_indexed(): the search lands
on slower configs there with the reciprocal), and every division that
rounds the quotient once, where the product rounds twice: a float64
division, the CuTe backend's IEEE division (Settings.cute_exact_division,
HELION_CUTE_EXACT_DIVISION, which helion.inductor's kernels take as their
default), a ROCm build (whose float32 / is not div.full), ref eager mode
(Settings.ref_mode, HELION_INTERPRET=1, whose kernels run in eager
PyTorch), and Inductor's IEEE division (eager_numerics.division_rounding;
helion.inductor refuses that mode today, support.NUMERICS_MODES)."""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch
from torch._inductor import config as inductor_config
from torch._inductor import ir
from torch._inductor import lowering as inductor_lowering
from torch._inductor.virtualized import V

from ...runtime.ref_mode import RefMode
from ...runtime.settings import Settings
from .. import config as helion_config
from ..support import indexes_with_int32

if TYPE_CHECKING:
    from collections.abc import Callable

aten = torch.ops.aten
prims = torch.ops.prims

DIV = aten.div.Tensor
ONLINE = prims.prepare_softmax_online.default


def _float32(value: object) -> bool:
    return (
        isinstance(value, torch.fx.Node)
        and isinstance(val := value.meta.get("val"), torch.Tensor)
        and val.dtype == torch.float32
    )


def divides_by_softmax_sum(div: torch.fx.Node) -> bool:
    """Whether `div` divides a float32 tensor by the float32 sum of exps an
    online softmax computes (prepare_softmax_online's second output)."""
    if div.target is not DIV or div.kwargs or len(div.args) != 2:
        return False
    dividend, total = div.args
    return (
        _float32(div)
        and _float32(dividend)
        and _float32(total)
        and isinstance(total, torch.fx.Node)
        and total.target is operator.getitem
        and total.args[1:] == (1,)
        and isinstance(online := total.args[0], torch.fx.Node)
        and online.target is ONLINE
    )


def normalize(exps: object, total: object) -> ir.TensorBox:
    """`exps` times the reciprocal of `total`, the sum of exps of an online
    softmax, lowered with Inductor's lowerings; both float32."""
    lowerings = inductor_lowering.lowerings
    product = lowerings[aten.mul.Tensor](
        exps, lowerings[aten.reciprocal.default](total)
    )
    return cast("ir.TensorBox", product)


def ieee_division() -> bool:
    """Whether helion.inductor's kernels divide float32 with the IEEE
    quotient: CuTe kernels under the default of Settings.cute_exact_division
    (their @helion.kernel sets none of its own), kernels in ref eager mode
    (the default of Settings.ref_mode), which run in eager PyTorch, and
    Inductor's eager_numerics.division_rounding. The settings are those of
    the kernels' backend (config.backend), not of HELION_BACKEND, which
    can name one helion.inductor does not write (tileir, whose Settings
    require ENABLE_TILE)."""
    settings = Settings(backend=helion_config.backend)
    return (
        inductor_config.eager_numerics.division_rounding
        or settings.ref_mode is RefMode.EAGER
        or (helion_config.backend == "cute" and settings.cute_exact_division)
    )


def reciprocal_applies(exps: object, total: object) -> bool:
    """Whether the float32 division of `exps` by `total`, an online softmax's
    sum, may be the product with its reciprocal: cuda_backend "helion" on an
    NVIDIA device, where / is div.full (not ieee_division()), and a kernel
    Helion indexes with Int32 (int32_indexed())."""
    return (
        inductor_config.cuda_backend == "helion"
        and isinstance(total, ir.TensorBox)
        and (device := total.get_device()) is not None
        and device.type == "cuda"
        and torch.version.hip is None
        and not ieee_division()
        and int32_indexed(exps)
    )


def int32_indexed(exps: object) -> bool:
    """Whether Helion indexes the softmax's kernel with Int32, by the test
    its automatic choice applies (support.indexes_with_int32()) to the
    scores, the dividend.  The scores are the largest tensor of the kernel
    that normalizes them: its inputs are read inside the scores' iteration
    space or broadcast into it, and its outputs are that space or smaller.
    A kernel that gathers from a larger tensor, or reads a slice of one, can
    be indexed with Int64 where this says Int32; the reciprocal then stays,
    with the same values bit for bit.  Fusion, which decides the kernel's
    tensors, comes after this lowering.

    Under Int64 the reciprocal was not slower at any config measured, but
    the search landed on slower configs with it."""
    return isinstance(exps, ir.TensorBox) and indexes_with_int32(exps.get_size())


def lowering_of_softmax_division(
    replaced: Callable[..., Any] | None,
) -> Callable[..., Any]:
    """The user lowering of aten.div.Tensor: normalize() for a division by
    an online softmax's sum (divides_by_softmax_sum()) where
    reciprocal_applies(), else the replaced entry (a user's lowering, or None
    for Inductor's)."""

    def lowering(a: object, b: object, *args: object, **kwargs: object) -> object:
        node = V.graph.current_node
        if (
            not args
            and not kwargs
            and node is not None
            and divides_by_softmax_sum(node)
            and reciprocal_applies(a, b)
        ):
            return normalize(a, b)
        return replaced(a, b, *args, **kwargs) if replaced is not None else None

    return lowering
