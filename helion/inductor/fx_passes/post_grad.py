"""The post-grad passes helion.inductor adds to Inductor's, for cuda_backend
"helion": explicit downcasts, split_cat_reductions() and, before PyTorch
2.17, one that Inductor's own passes keep to Triton, which Helion kernels can
take too."""

from __future__ import annotations

import torch
from torch._inductor import config as inductor_config
from torch._inductor.codegen.common import custom_backend_passes
from torch._inductor.custom_graph_pass import CustomGraphModulePass
from torch._inductor.custom_graph_pass import CustomGraphPass
from torch._inductor.custom_graph_pass import get_custom_graph_passes
from torch._inductor.custom_graph_pass import get_hash_for_files
from torch._inductor.utils import get_all_devices

from ..lowering.softmax_division import ieee_division
from ..support import ONLINE_SOFTMAX
from ..support import emulate_half_erf
from ..support import reduced_precision_reductions
from .cat_reductions import split_cat_reductions
from .explicit_casts import restore_conversions
from .online_softmax import online_softmax_patterns


class HelionPostGradPrePass(CustomGraphPass):
    """Runs before Inductor's pattern passes, as one of its
    config.post_grad_custom_pre_pass (register_pre_pass()). With cuda_backend
    "helion" it prepares explicit casts for lowering if the CUDA pass
    will not run. It splits a reduction over a concatenated dim into the reductions
    of the parts (split_cat_reductions()), as softmax with attention sinks.
    An online softmax rewrite of the softmax over the cat, such as Inductor's
    pattern pass makes for Triton, leaves prepare_softmax_online(cat), which
    split_cat_reductions() does not split. For 100 scores and a sink
    (test_sink_softmax), one kernel then reads the cat's rdims of 101 as masked
    loads of its parts, and a second one writes the probabilities,

        rdim = hl.zeros([tile_x, 101]).size(1)
        tmp5 = hl.load(in0, [hl.arange(rdim) + ...], extra_mask=tmp4)

    where the split leaves one kernel, which reads the scores as tiles and
    combines the sink with each reduction:

        tmp0 = in0[tile_y, tile_x, :]
        tmp4 = torch.maximum(tmp1, tmp3)

    Inductor's post-grad remove_noop_ops runs after it, but its joint-graph
    passes (use_joint_graph_passes, on by default) remove the no-ops before
    it; with them off, a no-op between the cat and its reductions, such as an
    alias, can stop the split."""

    def __call__(self, graph: torch.fx.Graph) -> None:
        # As Inductor applies its replacements, under pattern_matcher.
        if (
            inductor_config.cuda_backend == "helion"
            and inductor_config.pattern_matcher
            and split_cat_reductions(graph)
        ):
            graph.lint()
        # Inductor chooses device passes by graph inputs and outputs.
        # For CPU x, (x.cuda().half().float() * 2).cpu() has neither on
        # CUDA. An unrestored aten._to_copy would reach lowering, where
        # Inductor rejects a fallback for an op with a decomposition.
        if inductor_config.cuda_backend == "helion" and graph.find_nodes(
            op="call_function", target=torch.ops.aten._to_copy.default
        ):
            gm = graph.owning_module
            if (
                not isinstance(custom_backend_passes.get("cuda"), HelionPostGradPass)
                or not isinstance(gm, torch.fx.GraphModule)
                or not any(d.type == "cuda" for d in get_all_devices(gm))
            ):
                restore_conversions(graph, direct=True)

    def uuid(self) -> object:
        # Inductor's cache key also includes the input devices, the
        # custom backend passes, cuda_backend and pattern_matcher.
        return get_hash_for_files((__file__,))


def register_pre_pass() -> None:
    """Appends HelionPostGradPrePass to config.post_grad_custom_pre_pass,
    after the passes set there before, unless it is there already. A pass set
    there later, by the config or by torch.compile's options, replaces it, as
    it replaces any other, and so does the end of a config.patch() of these
    passes around the first import of helion.inductor (which Dynamo makes on
    looking up backend="helion"): the softmax over a cat then reads its parts
    with masked loads."""
    passes = get_custom_graph_passes(inductor_config.post_grad_custom_pre_pass)
    if not any(isinstance(p, HelionPostGradPrePass) for p in passes):
        inductor_config.post_grad_custom_pre_pass = [*passes, HelionPostGradPrePass()]


class HelionPostGradPass(CustomGraphModulePass):
    """Runs after Inductor's post-grad passes on a graph with a CUDA tensor, as
    the CUDA device's custom backend pass. It restores the conversions
    marked by ExplicitCasts before calling the previously registered pass
    (`inner`). With cuda_backend "helion" before PyTorch 2.17 it
    rewrites softmax to online softmax, as Inductor does for Triton:
    torch.softmax(x, -1) is then one pass over each row for the max and the
    sum of exps (online_softmax_reduce), and one that writes
    exp(x - max) / sum, rather than three. From 2.17 on, Inductor's own
    pattern pass rewrites it, for HelionScheduling's feature ONLINE_SOFTMAX.
    A softmax over a cat is its parts' by then (HelionPostGradPrePass)."""

    def __init__(self, inner: CustomGraphModulePass | None) -> None:
        self.inner = inner

    def __call__(self, gm: torch.fx.GraphModule) -> None:
        restore_conversions(gm.graph)
        if self.inner is not None:
            self.inner(gm)
        # As Inductor applies its replacements, under pattern_matcher.
        if (
            ONLINE_SOFTMAX is None
            and inductor_config.cuda_backend == "helion"
            and inductor_config.pattern_matcher
            and inductor_config.online_softmax
            and online_softmax_patterns().apply(gm.graph)
        ):
            gm.graph.lint()
            gm.recompile()

    def uuid(self) -> object:
        # Inductor's FX graph cache key holds it, with cuda_backend,
        # online_softmax and pattern_matcher, which __call__ reads. None, which
        # asks to skip caching, stays None.
        inner = None
        if self.inner is not None and (inner := self.inner.uuid()) is None:
            return None
        # Inductor's key lacks the _split_k halves of torch's reduced-precision
        # flags, which split_k_reduction reads, and Helion's IEEE division
        # default, under which a softmax keeps its division
        # (lowering.softmax_division).
        helion = inductor_config.cuda_backend == "helion"
        reductions = tuple(reduced_precision_reductions().values()) if helion else None
        division = ieee_division() if helion else None
        # HELION_FAST_MATH also controls the emulated half erf lowering.
        half_erf = emulate_half_erf() if helion else None
        return (get_hash_for_files((__file__,)), inner, reductions, division, half_erf)
