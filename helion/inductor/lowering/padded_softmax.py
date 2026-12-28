"""A softmax whose output is padded: its reductions over the padded scores.

Swin's shifted-window attention normalizes scores over rdims of 49 and pads
the probabilities back to the 56 x 56 tiles its batched matmul takes (timm
swin_base_patch4_window7_224):

    probs = torch.softmax(scores[:, :49, :49] + bias + mask, -1)
    out = torch.nn.functional.pad(probs.to(torch.bfloat16), [0, 7, 0, 7])

Inductor's scheduler fuses a reduction with consumers of its own ranges, so
the pad's [*, 56, 56] ranges keep it in a kernel of its own: one kernel
computes the max and the sum of exps over each rdim, and another reads the
scores and gathers the bias again to write exp(x - max) / sum and the pad's
zeros:

    for tile_z, tile_y, tile_x in hl.tile([8192, 4, 49]):
        rdim = hl.zeros([tile_x, 49]).size(1)
        ...
    for tile_z, tile_y, tile_x in hl.tile([32768, 56, 56]):
        tmp7 = hl.load(in0, [tile_z, tile_y, tile_x], extra_mask=tmp6)

The softmax of the scores padded with -inf is the padded softmax: a padded
key adds exp(-inf) = 0 to its rdim's sum and is 0 itself, and a padded x,
-inf throughout, is NaN, which a select by the index replaces with the pad's
value. Lowered so, the pad lowers the scores' views and the pad with -inf,
the softmax of that and its conversions, and the select, and one kernel
reduces the padded rdims of 56 and writes every element of the output:

    for tile_z, tile_y, tile_x in hl.tile([8192, 4, 56]):
        rdim = hl.zeros([tile_x, 56]).size(1)
        tmp7 = hl.load(in0, [tile_z, tile_y, tile_x, slice(None)], extra_mask=tmp6)
        ...
        tmp22 = torch.amax(tmp20, -1)

The reductions the softmax lowered first have no reader left, and the
scheduler drops them. The values of the unpadded elements are the softmax's:
the same exps, summed with the padded keys' zeros.

Declines (the pad then pads the lowered softmax, as before): a pad of other
than constant, non-negative sizes, or of an integer dtype; a softmax not
rewritten to online softmax (inductor_config.online_softmax off), over
another dim than the last, whose max, exps or sum another op reads too, or
with an alpha; an
op between the softmax and the pad other than dtype conversions, views that
keep the rdim the last dim and expands to its own shape, or one another op
reads; scores something wrote into before the pad lowers, or a scatter
computed (it writes into the buffer it stores), through any buffer sharing
their storage (V.graph.mutated_buffers)."""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
import weakref

import torch
from torch._inductor import config as inductor_config
from torch._inductor import ir
from torch._inductor import lowering as inductor_lowering
from torch._inductor.virtualized import V
from torch._inductor.virtualized import ops

from ..fx_passes.explicit_casts import is_explicit
from ..fx_passes.explicit_casts import round_to
from .softmax_division import divides_by_softmax_sum
from .softmax_division import normalize
from .softmax_division import reciprocal_applies
from .transposed_pads import PAD
from .transposed_pads import VIEWS
from .transposed_pads import _pad_args
from .transposed_pads import _stored_pointwise
from .transposed_pads import _view_args
from .transposed_pads import _written

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    import sympy

aten = torch.ops.aten
prims = torch.ops.prims

CONVERT = prims.convert_element_type.default
EXPAND = aten.expand.default
ONLINE = prims.prepare_softmax_online.default


def _only_user(node: object, user: torch.fx.Node) -> bool:
    return isinstance(node, torch.fx.Node) and set(node.users) == {user}


def _last_dim(dim: object, rank: int) -> bool:
    return isinstance(dim, int) and dim % rank == rank - 1


class PaddedSoftmax:
    """The softmax a pad pads: `div` = `exp` / sum with `exp` = exp(`sub`)
    and `sub` = `x` - max, the max and the sum of exps over x's last dim from
    prepare_softmax_online, then the dtype conversions (`converts`) and the
    views (`views`) between it and the pad, which keep that dim last, in
    graph order."""

    def __init__(
        self,
        x: torch.fx.Node,
        sub: torch.fx.Node,
        exp: torch.fx.Node,
        div: torch.fx.Node,
        views: list[torch.fx.Node],
        converts: list[torch.fx.Node],
    ) -> None:
        self.x = x
        self.sub = sub
        self.exp = exp
        self.div = div
        self.views = views
        self.converts = converts

    @staticmethod
    def find(pad: torch.fx.Node) -> PaddedSoftmax | None:
        """The PaddedSoftmax of the pad `pad`; None where it declines."""
        pads, value = pad.args[1], pad.args[2] if len(pad.args) > 2 else 0
        if (
            pad.kwargs
            or not isinstance(pads, (list, tuple))
            or not all(isinstance(p, int) and p >= 0 for p in pads)
            or not any(pads)
            or not isinstance(value, (int, float))
            or not all(isinstance(s, int) for s in pad.meta["val"].shape)
        ):
            return None
        views: list[torch.fx.Node] = []
        converts: list[torch.fx.Node] = []
        user, node = pad, pad.args[0]
        while isinstance(node, torch.fx.Node) and (
            node.target in VIEWS or node.target in (CONVERT, EXPAND)
        ):
            parent = node.args[0]
            if node.kwargs or not _only_user(node, user):
                return None
            before = cast("torch.fx.Node", parent).meta["val"].shape
            after = node.meta["val"].shape
            if node.target is EXPAND and before != after:
                return None
            if node.target in VIEWS:
                # The rdim stays the last dim, so the softmax over the view's
                # last dim is the view of the softmax.
                if not before or not after or before[-1] != after[-1]:
                    return None
                views.append(node)
            elif node.target is CONVERT:
                converts.append(node)
            user, node = node, parent
        div = node
        if not (
            isinstance(div, torch.fx.Node)
            and div.target is aten.div.Tensor
            and not div.kwargs
            and _only_user(div, user)
            # A probability made an integer has no pad value of its dtype to
            # select (an int64 fill past 2**53 would round as a float).
            and pad.meta["val"].dtype.is_floating_point
        ):
            return None
        exp, total = div.args
        if not (
            isinstance(exp, torch.fx.Node)
            and exp.target is aten.exp.default
            and not exp.kwargs
            and isinstance(total, torch.fx.Node)
        ):
            return None
        sub = exp.args[0]
        if not (
            isinstance(sub, torch.fx.Node)
            and sub.target is aten.sub.Tensor
            # x - max alone, without an alpha that lowering it again drops.
            and len(sub.args) == 2
            and not sub.kwargs
            and _only_user(sub, exp)
        ):
            return None
        x, top = sub.args
        if not (isinstance(x, torch.fx.Node) and isinstance(top, torch.fx.Node)):
            return None
        rank = x.meta["val"].dim()
        # The online form, HelionPostGradPass's rewrite of every softmax
        # (inductor_config.online_softmax), whose lowering recorded its
        # scores (record_softmax_scores()).
        if not (top.target is operator.getitem and total.target is operator.getitem):
            return None
        online = cast("torch.fx.Node", top.args[0])
        if not (
            online.target is ONLINE
            and total.args[0] is online
            and (top.args[1], total.args[1]) == (0, 1)
            and online.args[0] is x
            and set(online.users) == {top, total}
            and _only_user(top, sub)
            and _only_user(total, div)
            and _only_user(exp, div)
            and _last_dim(online.args[1], rank)
        ):
            return None
        return PaddedSoftmax(x, sub, exp, div, views[::-1], converts[::-1])


# The scores each graph's softmaxes lowered, by their fx node: Inductor frees
# a node's lowered value after its last reader, which comes before the pad.
_SCORES: weakref.WeakKeyDictionary[object, dict[torch.fx.Node, object]] = (
    weakref.WeakKeyDictionary()
)


def record_softmax_scores(replaced: Callable[..., Any] | None) -> Callable[..., Any]:
    """The user lowering of prepare_softmax_online: the replaced entry (a
    user's lowering, or None for Inductor's), its lowered scores recorded
    with cuda_backend "helion" for a pad of the softmax to lower again
    (padded_softmax())."""

    def lowering(x: object, *args: object, **kwargs: object) -> object:
        node = V.graph.current_node
        if (
            inductor_config.cuda_backend == "helion"
            and node is not None
            and node.target is ONLINE
            and isinstance(scores := node.args[0], torch.fx.Node)
        ):
            _SCORES.setdefault(V.graph, {})[scores] = x
        return replaced(x, *args, **kwargs) if replaced is not None else None

    return lowering


def _scores(region: PaddedSoftmax) -> object:
    """The lowered scores of `region`'s softmax, recomputed where Inductor
    stored them (the softmax reads them twice), so that the padded softmax
    inlines them rather than read a buffer a kernel of their own writes (as
    transposed_pads recomputes a stored value; _stored_pointwise()); None
    where they were not recorded, or something wrote into a buffer they read
    or into their own."""
    lowered = _SCORES.get(V.graph, {}).get(region.x)
    if not isinstance(lowered, ir.TensorBox):
        return None
    pointwise = _stored_pointwise(lowered, region.x)
    if pointwise is None:
        # A stored buffer's get_read_names() names what its Pointwise reads,
        # not the buffer: a write into the scores' own storage (a scatter
        # into them, or the scatter that computed them) declines too.
        if _written([*lowered.get_read_names(), *_storage_names(lowered)]):
            return None
        return lowered
    if _written(pointwise.get_read_names()):
        return None
    return ir.Pointwise.create(
        device=pointwise.device,
        dtype=pointwise.dtype,
        inner_fn=pointwise.inner_fn,
        ranges=pointwise.ranges,
    )


def _storage_names(x: ir.TensorBox) -> list[str]:
    """The name of the buffer `x` views, if its storage is one."""
    storage: object = x.data
    while isinstance(storage, ir.BaseView):
        storage = storage.data
    if isinstance(storage, ir.StorageBox) and isinstance(storage.data, ir.Buffer):
        return [storage.data.get_name()]
    return []


def _select_inside(
    probs: ir.TensorBox, pairs: list[tuple[int, int]], value: float
) -> ir.TensorBox:
    """`probs` where the index lies inside the unpadded tensor, the pad's
    `value` elsewhere; `pairs` holds the (low, high) padding of each dim."""
    size = [int(s) for s in probs.get_size()]
    dtype = probs.get_dtype()
    loader = probs.make_loader()
    bounds = [
        (dim, low, size[dim] - high)
        for dim, (low, high) in enumerate(pairs)
        if low or high
    ]

    def inner_fn(index: Sequence[sympy.Expr]) -> object:
        inside = None
        for dim, low, end in bounds:
            position = ops.index_expr(index[dim], torch.int64)
            terms = []
            if low:
                terms.append(ops.ge(position, ops.constant(low, torch.int64)))
            if end < size[dim]:
                terms.append(ops.lt(position, ops.constant(end, torch.int64)))
            for term in terms:
                inside = term if inside is None else ops.and_(inside, term)
        return ops.where(inside, loader(index), ops.constant(value, dtype))

    return ir.Pointwise.create(
        device=probs.get_device(),
        dtype=dtype,
        inner_fn=inner_fn,  # pyrefly: ignore[bad-argument-type]
        ranges=size,
    )


def padded_softmax(x: object) -> object:
    """The lowering of the pad V.graph.current_node lowers, with cuda_backend
    "helion" on a CUDA device, when it pads a softmax PaddedSoftmax.find()
    accepts: the softmax of the scores padded with -inf, the pad's value at
    the padded positions; None otherwise."""
    node = V.graph.current_node
    if not (
        inductor_config.cuda_backend == "helion"
        and isinstance(x, ir.TensorBox)
        and (device := x.get_device()) is not None
        and device.type == "cuda"
        and node is not None
        and node.target is PAD
        and (region := PaddedSoftmax.find(node)) is not None
        and (scores := _scores(region)) is not None
    ):
        return None
    lowerings = inductor_lowering.lowerings
    for view in region.views:
        scores = lowerings[view.target](scores, *_view_args(view))
    pairs, value = _pad_args(node)
    pads = cast("list[int]", node.args[1])
    # Not padded in place (config.inplace_padding: a pad that only a matmul
    # reads), which would realize the scores to write the -inf into their
    # buffer, as transposed_pads keeps its pad from doing.
    with inductor_config.patch(inplace_padding=False):
        padded = lowerings[PAD](scores, pads, float("-inf"))
    top, total = lowerings[ONLINE](padded, -1)
    exps = lowerings[region.exp.target](lowerings[region.sub.target](padded, top))
    if divides_by_softmax_sum(region.div) and reciprocal_applies(exps, total):
        probs = normalize(exps, total)
    else:
        probs = lowerings[region.div.target](exps, total)
    for convert in region.converts:
        # Not by the user lowering of the prim, which lays a complex result out in
        # the strides of `convert`, those of the unpadded probabilities.
        lower = round_to if is_explicit(convert) else lowerings[CONVERT]
        probs = lower(probs, cast("torch.dtype", convert.args[1]))
    return _select_inside(probs, pairs, float(cast("float", value)))


def lowering_of_padded_softmax(
    replaced: Callable[..., Any] | None,
) -> Callable[..., Any]:
    """The user lowering of aten.constant_pad_nd: padded_softmax(), else
    the replaced entry (helion.inductor's lowering of transposed pads, a
    user's lowering, or None for Inductor's)."""

    def lowering(x: object, *args: object, **kwargs: object) -> object:
        out = padded_softmax(x)
        if out is None and replaced is not None:
            out = replaced(x, *args, **kwargs)
        return out

    return lowering
