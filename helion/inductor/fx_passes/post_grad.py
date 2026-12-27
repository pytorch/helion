"""Helion's post-grad passes for Inductor. Split cat reductions, preserve
output view layouts for CuTe matmul epilogues and, before PyTorch 2.17,
apply the online softmax rewrite Inductor only enables for Triton."""

from __future__ import annotations

import torch
from torch._inductor import config as inductor_config
from torch._inductor.custom_graph_pass import CustomGraphModulePass
from torch._inductor.custom_graph_pass import CustomGraphPass
from torch._inductor.custom_graph_pass import get_custom_graph_passes
from torch._inductor.custom_graph_pass import get_hash_for_files
from torch._inductor.fx_passes.reinplace import _get_view_base
from torch._inductor.pattern_matcher import compute_mutation_region_ids
from torch._inductor.pattern_matcher import get_mutation_region_id
from torch._inductor.pattern_matcher import same_mutation_regions
from torch._inductor.pattern_matcher import stable_topological_sort
from torch._prims_common import is_non_overlapping_and_dense_or_false

from .. import config
from ..lowering.softmax_division import ieee_division
from ..support import emulate_half_erf
from ..support import native_matmul_enabled
from ..support import reduced_precision_reductions
from .cat_reductions import pointwise
from .cat_reductions import split_cat_reductions
from .explicit_casts import restore_conversions
from .online_softmax import normalize_online_inputs
from .online_softmax import online_softmax_patterns
from .row_gather import reduce_row_gather


class HelionPostGradPrePass(CustomGraphPass):
    """Runs before Inductor's pattern passes, as one of its
    config.post_grad_custom_pre_pass (register_pre_pass()). With cuda_backend
    "helion" it splits a reduction over a concatenated dim into the reductions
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

    def uuid(self) -> object:
        # Inductor's FX graph cache key holds it, with cuda_backend and
        # pattern_matcher, which __call__ reads.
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


def reads_matmul(node: torch.fx.Node) -> bool:
    """Whether a pointwise expression reads a product through views."""
    aten = torch.ops.aten
    pending = list(node.all_input_nodes)
    seen: set[torch.fx.Node] = set()
    while pending:
        base = _get_view_base(pending.pop())
        if base in seen:
            continue
        seen.add(base)
        if isinstance(
            base.target, torch._ops.OpOverload
        ) and base.target.overloadpacket in (
            aten.mm,
            aten.bmm,
            aten.addmm,
            aten.baddbmm,
        ):
            return True
        if pointwise(base):
            pending.extend(base.all_input_nodes)
    return False


def preserve_matmul_output_strides(graph: torch.fx.Graph) -> None:
    """Let the epilogue write directly to its output view's storage.

    For y = (a @ b).T + c.T, return y.T, y.sum(0), letting lowering
    choose a contiguous y can give the product two stores of the same
    values, out0[tile_y, tile_x] = v and out1[tile_y, tile_x] = v,
    to buffers with opposite strides. Give y its FX stride order
    before lowering y.T. Both users can then read the same buffer.

    For contiguous h = baddbmm(bias, a, b) + r, returning h.squeeze(0)
    with h.float().var(-1) can inline both adds into the reduction.
    Realizing h before its users lets the scheduler place the adds
    in the dot and the reduction read h directly.
    """
    for out in graph.output_node().all_input_nodes:
        source = _get_view_base(out)
        if (
            source is not out
            and pointwise(source)
            and isinstance(value := source.meta.get("val"), torch.Tensor)
            and value.device.type == "cuda"
            and all(isinstance(d, int) for d in (*value.shape, *value.stride()))
            and isinstance(result := out.meta.get("val"), torch.Tensor)
            and all(isinstance(d, int) for d in (*result.shape, *result.stride()))
            # Only constrain layout for a view of the whole result.
            and result.numel() == value.numel()
            and is_non_overlapping_and_dense_or_false(result)
            and (not value.is_contiguous() or len(source.users) > 1)
            and is_non_overlapping_and_dense_or_false(value)
            and reads_matmul(source)
        ):
            source.meta["inductor_realize_to_strides"] = True


def reuse_extrema(graph: torch.fx.Graph) -> bool:
    """If the maximum is already requested, the row contains a value
    other than -inf exactly when its maximum differs from -inf. This
    includes rows containing NaNs (for which a > test would be wrong).
    """
    aten = torch.ops.aten
    node = torch.fx.Node

    if not graph.find_nodes(op="call_function", target=aten.any.dim):
        return False
    # old = x.float(); x.view(-1).fill_(-inf); old.amax(1), x.ne(-inf).any(1)
    # still needs both reductions. Either the cast or comparison can
    # capture a different value before an intervening write.
    compute_mutation_region_ids(graph)

    def source(x: object, consumer: torch.fx.Node) -> torch.fx.Node | None:
        # A BF16 value reaches FP32 exactly. Look through that widening
        # without treating two differently indexed views as the same row.
        if not isinstance(x, node):
            return None
        base = _get_view_base(x)
        if base.target == torch.ops.prims.convert_element_type.default:
            if base.args[1] != torch.float32 or not same_mutation_regions(
                base, consumer
            ):
                return None
            value = base.all_input_nodes[0]
            if base is x:
                x = value
            base = value
        return (
            x
            if getattr(base.meta.get("val"), "dtype", None) == torch.bfloat16
            else None
        )

    maxima = {}
    for n in graph.find_nodes(op="call_function", target=aten.amax.default):
        if n.kwargs or len(n.args) not in (2, 3):
            continue
        x = source(n.args[0], n)
        axes = n.args[1]
        if (
            x is None
            or not x.meta["val"].ndim
            or not isinstance(axes, (tuple, list))
            or len(axes) != 1
            or not isinstance(axes[0], int)
        ):
            continue
        dim = axes[0] % x.meta["val"].ndim
        keep = len(n.args) == 3 and n.args[2]
        maxima[x, dim, keep, get_mutation_region_id(graph, n)] = n

    changed = False
    for n in graph.find_nodes(op="call_function", target=aten.any.dim):
        if n.kwargs or len(n.args) not in (2, 3):
            continue
        t, axis = n.args[:2]
        if not isinstance(t, node) or not isinstance(axis, int):
            continue
        compare = t
        if t.target in (aten.logical_not.default, aten.bitwise_not.default):
            compare = t.args[0]
            if not isinstance(compare, node) or compare.target != aten.eq.Scalar:
                continue
        elif t.target != aten.ne.Scalar:
            continue
        if (
            len(compare.args) != 2
            or compare.args[1] != -torch.inf
            or not same_mutation_regions(compare, n)
        ):
            continue
        x = source(compare.args[0], n)
        if x is None or not x.meta["val"].ndim:
            continue
        keep = len(n.args) == 3 and n.args[2]
        dim = axis % x.meta["val"].ndim
        maximum = maxima.get((x, dim, keep, get_mutation_region_id(graph, n)))
        if maximum is None:
            continue
        # A finite FP32 maximum such as -(2**128 - 2**119) can store
        # as BF16 -inf. For y.float().amax(1) and y.ne(-inf).any(1),
        # emit peak.to(torch.bfloat16).to(torch.float32) != -inf.
        # Rounding is monotone, so one cast per row suffices. A test
        # of y.float() itself still compares the FP32 value.
        if (
            maximum.meta["val"].dtype == torch.float32
            and compare.all_input_nodes[0].meta["val"].dtype == torch.bfloat16
        ):
            with graph.inserting_before(n):
                rounded = graph.call_function(
                    aten._to_copy.default, (maximum,), {"dtype": torch.bfloat16}
                )
            rounded.meta["val"] = maximum.meta["val"].to(torch.bfloat16)
            maximum = rounded
        n.target = aten.ne.Scalar
        n.args = (maximum, -torch.inf)
        changed = True
        if not t.users:
            graph.erase_node(t)
            if compare is not t and not compare.users:
                graph.erase_node(compare)
    if changed:
        # The predicate and its users can precede the maximum in FX order.
        stable_topological_sort(graph)
    return changed


def run_asserts_eagerly(graph: torch.fx.Graph) -> None:
    """Leave torch._assert_async() to the eager op.

    Decompositions check their inputs with it. binary_cross_entropy(p, y)
    checks that both are between 0 and 1, and one_hot() checks both bounds
    of the class index. Inductor would lower each check to a kernel with
    device_assert_async, which Helion does not emit, so the compile fails
    with "Unsupported: device_assert_async". Here a Helion kernel computes
    the conditions along with the loss, and the wrapper checks them:

        helion_fused_binary_cross_entropy_0(..., buf7, buf1, buf4)
        torch.ops.aten._assert_async.msg(buf1, 'all elements of input ...')
        torch.ops.aten._assert_async.msg(buf4, 'all elements of target ...')
    """
    for check in graph.find_nodes(
        op="call_function", target=torch.ops.aten._assert_async.msg
    ):
        check.meta["should_fallback"] = True


class HelionPostGradPass(CustomGraphModulePass):
    """Runs after Inductor's post-grad passes on a graph with a CUDA tensor, as
    the CUDA device's custom backend pass, after the one that was registered
    before it (`inner`). It first restores the conversions that
    explicit_casts.py kept apart (restore_conversions()). For CuTe it sets the
    stride hint on matmul epilogues. With cuda_backend "helion" before
    PyTorch 2.17 it rewrites softmax to online softmax, as Inductor does for
    Triton: torch.softmax(x, -1) is then one pass over each row for the max and
    the sum of exps (online_softmax_reduce), and one that writes
    exp(x - max) / sum, rather than three. From 2.17 on, Inductor's own
    pattern pass rewrites it, for HelionScheduling's feature ONLINE_SOFTMAX.
    A softmax over a cat is its parts' by then (HelionPostGradPrePass).
    On both versions, rewrite a guarded exponential sum after the ordinary
    softmax pass. A private dot can select one entry per row with a maximum
    alongside these statistics."""

    def __init__(self, inner: CustomGraphModulePass | None) -> None:
        self.inner = inner

    def __call__(self, gm: torch.fx.GraphModule) -> None:
        if inductor_config.cuda_backend == "helion":
            restore_conversions(gm.graph)
        if self.inner is not None:
            self.inner(gm)
        # Choosing where to store the base also changes which kernel
        # computes the epilogue. Only CuTe has been measured for this
        # tradeoff between dot tile choices and an extra matrix store.
        if (
            inductor_config.cuda_backend == "helion"
            and config.backend == "cute"
            and native_matmul_enabled()
        ):
            preserve_matmul_output_strides(gm.graph)
            if inductor_config.pattern_matcher and reuse_extrema(gm.graph):
                gm.graph.lint()
                gm.recompile()
        # As Inductor applies its replacements, under pattern_matcher.
        if (
            inductor_config.cuda_backend == "helion"
            and inductor_config.pattern_matcher
            and inductor_config.online_softmax
        ):
            changed = normalize_online_inputs(gm.graph)
            changed = bool(online_softmax_patterns().apply(gm.graph)) or changed
            if (
                config.backend == "cute"
                and native_matmul_enabled()
                and reduce_row_gather(gm.graph)
            ):
                changed = True
            if changed:
                gm.graph.lint()
                gm.recompile()
        # Last, since reduce_row_gather() adds an assert too.
        if inductor_config.cuda_backend == "helion":
            run_asserts_eagerly(gm.graph)

    def uuid(self) -> object:
        # Inductor's FX graph cache key includes both Inductor's and
        # Helion's registered config options read by __call__. None,
        # which asks to skip caching, stays None.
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
