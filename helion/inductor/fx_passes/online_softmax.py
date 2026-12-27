"""Online reductions for guarded logsumexp and ordinary softmax.

All supported versions lower the guarded sum through prepare_softmax_online.
HelionPostGradPass also applies the ordinary softmax rewrite before
PyTorch 2.17, whose Inductor registers it in its own post-grad passes for
Triton kernels only. From 2.17 on, Inductor's pattern pass applies it to a
backend with BackendFeature.ONLINE_SOFTMAX
(https://github.com/pytorch/pytorch/pull/207498), which HelionScheduling
declares, after HelionPostGradPrePass has split the reductions over a cat."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch._inductor.fx_passes import post_grad
from torch._inductor.inductor_prims import prepare_softmax_online
from torch._inductor.pattern_matcher import PatternMatcherPass
from torch._inductor.pattern_matcher import compute_mutation_region_ids
from torch._inductor.pattern_matcher import fwd_only
from torch._inductor.pattern_matcher import init_once_fakemode
from torch._inductor.pattern_matcher import register_replacement
from torch._inductor.pattern_matcher import same_mutation_regions

from ..support import ONLINE_SOFTMAX
from .reduction_views import reduction_source

if TYPE_CHECKING:
    from torch._inductor.pattern_matcher import Match


def online_softmax_check(match: Match) -> bool:
    """Inductor's prepare_softmax_extra_check, which before PyTorch 2.17
    rewrites softmax to online softmax for Triton only ("We only have triton
    online softmax kernels currently"), for a floating-point x on CUDA
    (HelionPostGradPass checks the settings). An integer x, as in
    (x - x.amax(-1, keepdim=True)).exp().sum(-1), would sum its exps in an
    accumulator of x's dtype: prepare_softmax_online's reductions take it."""
    x = match.kwargs["x"].meta["val"]
    return x.device.type == "cuda" and x.dtype.is_floating_point


def normalize_online_inputs(graph: torch.fx.Graph) -> bool:
    """Expose the guarded shift and sum to the existing online reduction."""
    aten = torch.ops.aten
    sums = graph.find_nodes(op="call_function", target=aten.sum.dim_IntList)
    if not sums:
        return False
    changed = False
    for total in sums:
        if total.kwargs or len(total.args) not in (2, 3):
            continue
        view, axes = total.args[:2]
        if (
            not isinstance(view, torch.fx.Node)
            or view.target != aten.permute.default
            or not isinstance(axes, (list, tuple))
            or len(axes) != 1
            or not isinstance(axes[0], int)
        ):
            continue
        source = reduction_source(view, axes[0])
        if source is None:
            continue
        x, dim = source
        if x.target != aten.exp.default:
            continue
        keep = len(total.args) == 3 and total.args[2]
        axis = axes[0] % x.meta["val"].ndim
        if keep and dim != axis:
            # Dropping a moved singleton is safe only when it is squeezed.
            if len(total.users) != 1:
                continue
            squeeze = next(iter(total.users))
            if (
                squeeze.target != aten.squeeze.dim
                or not isinstance(squeeze.args[1], int)
                or squeeze.args[1] % x.meta["val"].ndim != axis
            ):
                continue
            squeeze.replace_all_uses_with(total)
            total.meta["val"] = squeeze.meta["val"]
            graph.erase_node(squeeze)
            keep = False
        total.args = (x, [dim], True) if keep else (x, [dim])
        while view is not x and not view.users:
            parent = view.all_input_nodes[0]
            graph.erase_node(view)
            view = parent
        changed = True

    # where(~isinf(peak), peak, 0) and where(isinf(peak), 0, peak)
    # have the same NaN behavior. Testing isfinite instead would lose NaNs.
    guards = graph.find_nodes(op="call_function", target=aten.where.self)
    if guards:
        compute_mutation_region_ids(graph)
    for shift in guards:
        if len(shift.args) != 3:
            continue
        condition, peak, fill = shift.args
        if (
            not isinstance(peak, torch.fx.Node)
            or peak.target != aten.amax.default
            or not isinstance(condition, torch.fx.Node)
            or len(condition.users) != 1
            or not same_mutation_regions(condition, shift)
        ):
            continue
        if condition.target in (aten.bitwise_not.default, aten.logical_not.default):
            predicate = condition.args[0]
            if (
                not isinstance(predicate, torch.fx.Node)
                or predicate.meta["val"].dtype != torch.bool
            ):
                continue
            shift.args = (predicate, fill, peak)
            graph.erase_node(condition)
        elif condition.target == aten.ne.Scalar:
            condition.target = aten.eq.Scalar
            shift.args = (condition, fill, peak)
        else:
            continue
        changed = True
    return changed


def _guarded_pair(patterns: PatternMatcherPass, *, keepdim: bool, isinf: bool) -> None:
    def search(
        x: torch.Tensor, dim: int, sum_dim: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        peak = x.amax(dim, keepdim=True)
        infinite = peak.isinf() if isinf else peak.abs() == torch.inf
        zero = torch.full(
            (),
            0.0,
            dtype=x.dtype,
            device=x.device,
            layout=torch.strided,
            pin_memory=False,
        )
        shift = torch.where(infinite, zero, peak)
        return shift, (x - shift).exp().sum(sum_dim, keepdim=keepdim)

    def replace(
        x: torch.Tensor, dim: int, sum_dim: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        peak, total = prepare_softmax_online(x, dim)
        # logsumexp subtracts zero for either infinite peak. Its exp sum
        # is then +inf if any input is +inf, or zero for a row of -inf.
        # A NaN peak matches neither comparison.
        shift = torch.where(peak.abs() == torch.inf, 0.0, peak)
        total = torch.where(peak == torch.inf, torch.inf, total)
        total = torch.where(peak == -torch.inf, 0.0, total)
        return shift, total if keepdim else total.squeeze(sum_dim)

    def check(match: Match) -> bool:
        x = match.kwargs["x"].meta["val"]
        return (
            online_softmax_check(match)
            and x.dtype == torch.float32
            and x.ndim > 0
            and match.kwargs["dim"] % x.ndim == match.kwargs["sum_dim"] % x.ndim
        )

    register_replacement(
        search,
        replace,
        [torch.empty(4, 8)],
        scalar_workaround={"dim": -1, "sum_dim": -2},
        trace_fn=fwd_only,
        pass_dicts=patterns,  # pyrefly: ignore[bad-argument-type]
        extra_check=check,
    )


@init_once_fakemode
def online_softmax_patterns() -> PatternMatcherPass:
    """Match logsumexp's guarded shift on every supported version.
    Register the ordinary pair here only when Inductor does not already
    apply its prepare_softmax_online rewrite to Helion.
    """
    patterns = PatternMatcherPass(pass_name="helion_online_softmax")
    for keepdim in (False, True):
        for isinf in (False, True):
            _guarded_pair(patterns, keepdim=keepdim, isinf=isinf)
    if ONLINE_SOFTMAX is not None:
        return patterns
    register_replacement(
        post_grad.prepare_softmax_pattern,  # pyrefly: ignore[bad-argument-type]
        post_grad.prepare_softmax_replacement,  # pyrefly: ignore[bad-argument-type]
        [torch.empty(4, 8)],
        scalar_workaround={"dim": -1},
        trace_fn=fwd_only,  # pyrefly: ignore[bad-argument-type]
        pass_dicts=patterns,  # pyrefly: ignore[bad-argument-type]
        extra_check=online_softmax_check,
    )
    return patterns
