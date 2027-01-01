"""Helion's post-grad passes for Inductor. Split cat reductions, turn an index_put
into the add that it is, take as_strided() of whole values, preserve output view layouts
for CuTe matmul epilogues, round the 16-bit values that are asked whether they are
infinite and, before PyTorch 2.17, apply the online softmax rewrite Inductor only
enables for Triton."""

from __future__ import annotations

import math
import operator
from typing import TYPE_CHECKING

import torch
from torch._inductor import config as inductor_config
from torch._inductor.custom_graph_pass import CustomGraphModulePass
from torch._inductor.custom_graph_pass import CustomGraphPass
from torch._inductor.custom_graph_pass import get_custom_graph_passes
from torch._inductor.custom_graph_pass import get_hash_for_files
from torch._inductor.fx_passes.reinplace import _get_view_base
from torch._prims_common import is_non_overlapping_and_dense_or_false
from torch.fx.passes.reinplace import _is_view_op

from .. import config
from ..lowering.softmax_division import ieee_division
from ..lowering.strided_inputs import AS_STRIDED
from ..support import ONLINE_SOFTMAX
from ..support import emulate_half_erf
from ..support import native_matmul_enabled
from ..support import reduced_precision_reductions
from ..support import staged_row_seeds
from ..support import uses_fast_math
from .cat_reductions import pointwise
from .cat_reductions import split_cat_reductions
from .explicit_casts import CONVERT
from .explicit_casts import EXPLICIT
from .explicit_casts import is_explicit
from .explicit_casts import restore_conversions
from .index_puts import index_puts_to_adds
from .index_puts import only_a_whole_sum_reads
from .online_softmax import online_softmax_patterns

if TYPE_CHECKING:
    from torch.fx.node import Argument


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

    With a search, an index_put that adds to a copy of the only row there is becomes
    an add (index_puts_to_adds()), and with CuTe one that adds to the row itself, where
    the kernel of a sum takes it (joins_its_sum()).

    Inductor's post-grad remove_noop_ops runs after it, but its joint-graph
    passes (use_joint_graph_passes, on by default) remove the no-ops before
    it; with them off, a no-op between the cat and its reductions, such as an
    alias, can stop the split."""

    def __call__(self, graph: torch.fx.Graph) -> None:
        # As Inductor applies its replacements, under pattern_matcher.
        if inductor_config.cuda_backend == "helion" and inductor_config.pattern_matcher:
            changed = split_cat_reductions(graph)
            # Without a search the add is faster in most programs, but slower in some
            # where the kernel of a reduction stores it: the kernels of y and y.sum()
            # for [1, 128, 1024] in bf16 take 50.6 us on a GB300 with Triton, against
            # 27.9 us as a scatter. And an add would not check the index, as
            # assert_indirect_indexing asks for and as aten.index_put_ does, which
            # fallback_by_default leaves it to.
            if (
                config.autotune_effort != "none"
                and not inductor_config.assert_indirect_indexing
                and not inductor_config.fallback_by_default
            ):
                changed = index_puts_to_adds(graph, in_place=joins_its_sum) or changed
            if changed:
                graph.lint()

    def uuid(self) -> object:
        # Inductor's FX graph cache key holds it, with the options of Inductor and
        # of Helion that __call__ reads.
        return get_hash_for_files((__file__,))


def joins_its_sum(put: torch.fx.Node) -> bool:
    """Whether the kernel of a sum takes `put`, an update of an input in place, as an add
    (whole_sum_updates() in choices.py)."""
    return config.backend == "cute" and only_a_whole_sum_reads(put)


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


def _viewed_value(node: torch.fx.Node) -> torch.fx.Node:
    """The value or graph input whose storage `node` views."""
    while node.args and isinstance(node.args[0], torch.fx.Node):
        # split(), chunk() and unbind() give their views by getitem.
        view = node.args[0] if node.target is operator.getitem else node
        if not _is_view_op(view.target) or not isinstance(view.args[0], torch.fx.Node):
            break
        node = view.args[0]
    return node


def take_as_strided_of_values(graph: torch.fx.Graph) -> None:
    """Take as_strided() of a computed value, not of a view of it.

        y = (x * 2)[512:].as_strided((8,), (1,), 0)

    as_strided() counts from the start of the storage, so y has elements 0 to 7
    of x * 2. Inductor stores what as_strided() is given, here the slice alone,
    in a buffer of its own, and would give y the first elements of that buffer,
    512 to 519. A slice of a graph input stays: it has no such buffer."""
    aten = torch.ops.aten
    as_strided, as_strided_copy = AS_STRIDED

    def call(
        target: torch._ops.OpOverload, *args: Argument, **kwargs: Argument
    ) -> torch.fx.Node:
        result = graph.call_function(target, args, kwargs)
        fakes = torch.fx.map_arg(args, lambda node: node.meta["val"])
        result.meta["val"] = target(*fakes, **kwargs)
        return result

    def with_bits(view: torch.fx.Node, conj: bool, neg: bool) -> torch.fx.Node:
        """`view` as a view that is or is not a conjugate and negated."""
        if view.meta["val"].is_conj() != conj:
            view = call(aten._conj.default, view)
        if view.meta["val"].is_neg() != neg:
            view = call(aten._neg_view.default, view)
        return view

    for op in AS_STRIDED:
        for node in graph.find_nodes(op="call_function", target=op):
            view, size, stride, *offsets = node.args
            assert isinstance(view, torch.fx.Node)
            offset = offsets[0] if offsets else None
            value = _viewed_value(view)
            if value.op != "call_function" or (value is view and op is as_strided):
                continue
            seen, stored = view.meta["val"], value.meta["val"]
            with graph.inserting_before(node):
                if offset is None:
                    offset = graph.materialize_symint(seen.storage_offset())
                if seen.dtype != stored.dtype:
                    # Offsets and strides count elements of the view's dtype, of
                    # which the storage may hold a part of one more.
                    size_of, step = stored.element_size(), seen.element_size()
                    whole = stored.untyped_storage().nbytes() // step * step
                    count = graph.materialize_symint(whole // size_of)
                    flat = call(as_strided, value, [count], [1], 0)
                    flat = with_bits(flat, conj=False, neg=False)
                    value = call(aten.view.dtype, flat, seen.dtype)
                result = call(as_strided, value, size, stride, offset)
                result = with_bits(result, seen.is_conj(), seen.is_neg())
                if op is as_strided_copy:
                    # Inductor gives the input of as_strided() alone eager's strides.
                    result = call(
                        aten.clone.default,
                        result,
                        memory_format=torch.contiguous_format,
                    )
            node.replace_all_uses_with(result)
            graph.erase_node(node)
            unused: Argument = view
            while isinstance(unused, torch.fx.Node) and not unused.users:
                view = unused.args[0]
                graph.erase_node(unused)
                unused = view


COMPARISONS = tuple(
    getattr(torch.ops.aten, name).Scalar
    for name in ("eq", "ne", "lt", "le", "gt", "ge")
)


# Ops whose result is infinite where a value of 16 bits is.
KEEP_INFINITY = (CONVERT, torch.ops.aten.abs.default, torch.ops.aten.neg.default)


def round_where_infinity_is_asked(graph: torch.fx.Graph) -> None:
    """An op that asks whether a 16-bit value is infinite reads it rounded, as in eager.

    A kernel computes 16-bit values in fp32 and rounds them where they are stored. For
    torch.nan_to_num(x @ w) in fp16 it would ask about the fp32 sum, say 100000,

        tmp3 = acc == float("inf")
        tmp4 = torch.where(tmp3, 65504.0, acc)
        out0[tile_y, tile_x] = tmp4.to(torch.float16)

    and store infinity, where eager gives 65504. A cast that rounds, as one that the
    program writes, goes ahead of the question:

        tmp3 = acc.to(torch.float16).to(torch.float32) == float("inf")

    In bf16 it matters from 3.396e38 to 3.403e38, which only fp32 holds."""
    for node in list(graph.nodes):
        if node.target is not torch.ops.aten.isinf.default and not (
            node.target in COMPARISONS and node.args[1] in (math.inf, -math.inf)
        ):
            continue
        asked = value = node.args[0]
        # nan_to_num and isfinite ask about y.float() and y.float().abs(). A view can
        # also read the bits as another dtype, which is another number.
        while (
            _is_view_op(value.target)
            and value.meta["val"].dtype == value.args[0].meta["val"].dtype
        ) or (
            value.target in KEEP_INFINITY
            and value.meta["val"].dtype in (torch.float32, torch.float64)
        ):
            value = value.args[0]
        dtype = value.meta["val"].dtype
        # An input is in memory, where it was rounded, and a cast of the program rounds.
        if (
            value.op == "call_function"
            and dtype in (torch.float16, torch.bfloat16)
            and not is_explicit(value)
        ):
            with graph.inserting_before(node):
                rounded = graph.call_function(CONVERT, (asked, dtype))
            rounded.meta = {"val": asked.meta["val"].to(dtype), EXPLICIT: True}
            node.replace_input_with(asked, rounded)


class HelionPostGradPass(CustomGraphModulePass):
    """Runs after Inductor's post-grad passes on a graph with a CUDA tensor, as
    the CUDA device's custom backend pass, after the one that was registered
    before it (`inner`). It first restores the conversions that
    explicit_casts.py kept apart (restore_conversions()). After the inner pass, it
    takes as_strided() of computed values rather than of views of them
    (take_as_strided_of_values()). For CuTe it sets the stride hint on matmul
    epilogues. With cuda_backend "helion" before
    PyTorch 2.17 it rewrites softmax to online softmax, as Inductor does for
    Triton: torch.softmax(x, -1) is then one pass over each row for the max and
    the sum of exps (online_softmax_reduce), and one that writes
    exp(x - max) / sum, rather than three. From 2.17 on, Inductor's own
    pattern pass rewrites it, for HelionScheduling's feature ONLINE_SOFTMAX.
    A softmax over a cat is its parts' by then (HelionPostGradPrePass). Last,
    it rounds the 16-bit values that the program asks whether they are infinite
    (round_where_infinity_is_asked())."""

    def __init__(self, inner: CustomGraphModulePass | None) -> None:
        self.inner = inner

    def __call__(self, gm: torch.fx.GraphModule) -> None:
        if inductor_config.cuda_backend == "helion":
            restore_conversions(gm.graph)
        if self.inner is not None:
            self.inner(gm)
        if inductor_config.cuda_backend == "helion":
            take_as_strided_of_values(gm.graph)
        # Choosing where to store the base also changes which kernel
        # computes the epilogue. Only CuTe has been measured for this
        # tradeoff between dot tile choices and an extra matrix store.
        if (
            inductor_config.cuda_backend == "helion"
            and config.backend == "cute"
            and native_matmul_enabled()
        ):
            preserve_matmul_output_strides(gm.graph)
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
        if inductor_config.cuda_backend == "helion":
            round_where_infinity_is_asked(gm.graph)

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
        # HELION_FAST_MATH controls the emulated half erf lowering, and whether one block
        # rounds the product of a softmax for an argmax (rounds_products()).
        half_erf = emulate_half_erf() if helion else None
        fast = uses_fast_math() if helion else None
        # Two settings decide whether CuTe runs sums over x and r in one loop.
        rows = staged_row_seeds() if helion else None
        own = get_hash_for_files((__file__,))
        return (own, inner, reductions, division, half_erf, fast, rows)
