"""Keep a single selected value alongside a row's online statistics."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

import torch
from torch._inductor import config as inductor_config
from torch._inductor.fx_passes.reinplace import _get_view_base
from torch._inductor.fx_utils import get_fake_args_kwargs
from torch._inductor.lowering import lowerings
from torch._inductor.pattern_matcher import fwd_only
from torch._inductor.utils import should_assume_input_aligned
from torch._inductor.virtualized import V
from torch._prims_common import is_non_overlapping_and_dense_or_false

from ..choices import HelionChoices
from ..choices import matmul_tile
from ..choices import reduction_fusion_pays
from .cat_reductions import pointwise
from .reduction_views import reduction_source

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

aten = torch.ops.aten
prims = torch.ops.prims

CLONE = aten.clone.default
# Marks the copy of a computed index that lowering keeps in a buffer.
STORED_INDEX = "helion_stored_index"
RESHAPES = (
    aten.view.default,
    aten._unsafe_view.default,
    aten.reshape.default,
    aten.unsqueeze.default,
    aten.squeeze.dim,
)


def _select(scores: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    # A sum of masked logits would turn a selected -0 into +0. With one
    # valid index per row, max(-inf, x) keeps its sign and propagates NaN.
    n = scores.size(-1)
    torch._assert_async(
        ((index >= 0) & (index < n)).all(), "gather index out of bounds"
    )
    # Matching the index dtype keeps the tile comparison as col == index.
    # Widening an int32 load to int64 here prevents the MMA epilogue.
    col = torch.arange(n, device=scores.device, dtype=index.dtype)
    return torch.where(col == index, scores, -torch.inf).amax(-1, keepdim=True)


def _with_value(node: torch.fx.Node) -> torch.fx.Node:
    """Compute the fake value of a new node."""
    _, args, kwargs = get_fake_args_kwargs(node)
    assert callable(node.target)
    with node.all_input_nodes[0].meta["val"].fake_mode:
        node.meta["val"] = node.target(*args, **kwargs)
    return node


def _reshape(
    graph: torch.fx.Graph, node: torch.fx.Node, shape: Sequence[int]
) -> torch.fx.Node:
    return _with_value(graph.call_function(aten.reshape.default, (node, list(shape))))


def _replay(
    graph: torch.fx.Graph,
    ops: list[torch.fx.Node],
    selected: dict[torch.fx.Node, torch.fx.Node],
    result: torch.fx.Node,
) -> torch.fx.Node:
    """Apply the operations of _row_math() to the selected scores."""
    for op in reversed(ops):
        result = _with_value(graph.node_copy(op, lambda n: selected.get(n, n)))
        selected[op] = result
    return result


def _row_math(
    scores: torch.fx.Node, dim: int
) -> tuple[torch.fx.Node, list[torch.fx.Node]]:
    """Look through math applied to the scores before one is selected.

    F.cross_entropy gathers from log_softmax:

        log_probs = (scores - peak) - torch.log(total)
        picked = log_probs.gather(1, target[:, None])

    One score per row gives the same result:

        picked = (scores.gather(1, target[:, None]) - peak) - torch.log(total)

    Return the scores and the operations, last one first.
    """
    ops = []
    while pointwise(scores) and len(scores.users) == 1:
        shape = scores.meta["val"].shape
        matrices = []
        for arg in scores.all_input_nodes:
            t = arg.meta.get("val")
            if isinstance(t, torch.Tensor) and t.shape == shape:
                matrices.append(arg)
            elif not isinstance(t, torch.Tensor) or (
                t.ndim and (t.ndim != len(shape) or t.size(dim) != 1)
            ):
                return scores, ops
        if len(matrices) != 1:
            break
        ops.append(scores)
        (scores,) = matrices
    return scores, ops


def _product(scores: torch.fx.Node) -> torch.fx.Node | None:
    """The private matmul whose rows are scores, widened to FP32."""
    if scores.meta["val"].dtype != torch.float32 or len(scores.users) != 2:
        return None
    # Only the selection and the online statistics read these scores. A
    # layer over [B, S, K] reshapes its scores before either of them.
    readers = list(scores.users)
    readers += [n for u in readers if u.target in RESHAPES for n in u.users]
    if not any(
        u.target == prims.prepare_softmax_online.default
        and u.args[1] % u.args[0].meta["val"].ndim == u.args[0].meta["val"].ndim - 1  # pyrefly: ignore
        for u in readers
    ):
        return None
    widened = False
    node = scores
    while node.target != aten.mm.default:
        if node is not scores and len(node.users) != 1:
            return None
        if node.target == prims.convert_element_type.default:
            widened = True
        elif node.target not in RESHAPES and node.target != aten.permute.default:
            return None
        (node,) = node.all_input_nodes
    x = scores.meta["val"]
    if (
        not widened
        or len(node.users) != 1
        or node.meta["val"].shape != (x.numel() // x.shape[-1], x.shape[-1])
    ):
        return None
    return node


def _private_scores(
    gather: torch.fx.Node, scores: torch.fx.Node
) -> torch.fx.Node | None:
    """The scores with a row of the product in their last axis, if the
    product's kernel should select one of them per row."""
    _, dim, index = gather.args[:3]
    assert isinstance(dim, int) and isinstance(index, torch.fx.Node)
    x, t = scores.meta["val"], index.meta["val"]
    dim %= x.ndim
    if (
        x.device.type != "cuda"
        or not all(isinstance(d, int) and d > 0 for d in (*x.shape, *t.shape))
        or t.shape != (*x.shape[:dim], 1, *x.shape[dim + 1 :])
        or t.dtype not in (torch.int32, torch.int64)
        # The scalar bound in index < n must fit the comparison dtype.
        or x.size(dim) > torch.iinfo(t.dtype).max
    ):
        return None
    # The selected axis must be the same matrix column axis as the
    # online statistics. A transposed view changes its number, not its rows.
    mapped = reduction_source(scores, dim)
    if mapped is None or mapped[1] != x.ndim - 1:
        return None
    source = scores
    while source is not mapped[0]:
        if len(source.users) != 1:
            return None
        source = source.all_input_nodes[0]
    dot = _product(source)
    if dot is None:
        return None
    left, right = dot.args
    assert isinstance(left, torch.fx.Node) and isinstance(right, torch.fx.Node)
    # An expanded input loads a[k] instead of a[row, k]. Without dense
    # loads the scheduler leaves where(col == i, x, -inf) over the entire
    # stored product, where a single gather per row would suffice.
    for node in (left, right, index):
        value = node.meta["val"]
        base = _get_view_base(node)
        if (
            not is_non_overlapping_and_dense_or_false(value)
            or value.storage_offset() != base.meta["val"].storage_offset()
            or not should_assume_input_aligned(base.meta["val"])
            or (node is not index and base.op not in ("placeholder", "get_attr"))
        ):
            return None
    a = left.meta["val"]
    m, n = dot.meta["val"].shape
    k = a.size(1)
    if not isinstance(k, int) or a.dtype not in (torch.float16, torch.bfloat16):
        return None
    tile = matmul_tile(m, n, k, a.dtype, a.device)
    if inductor_config.assert_indirect_indexing:
        # A direct gather would emit check_bounds, which Helion cannot
        # lower. Keep _select's assertion wherever the scheduler can fuse it.
        return source if reduction_fusion_pays(tile, ops=7) else None
    # Both paths compute the online statistics. Only _select runs
    # amax(where(col == index, scores, -inf)) across every column.
    # Each tile reads the index and writes three FP32 values for the
    # fold to read. Index validation adds all() and _assert_async().
    # Credit the saved reread. A dense store of the scores can
    # overlap the next tile's MMA in the separate matmul.
    pays = reduction_fusion_pays(
        tile,
        ops=4,
        added_ops=3,
        bytes_per_tile_row=t.element_size() + 2 * 3 * x.element_size(),
        launches=-2,
    )
    # The epilogue has to pay for its terms, and the kernels that fold the
    # statistics and check the targets.
    if not pays or not HelionChoices.softmax_epilogue_pays(
        m, n, k, a.dtype, a.device, kernels=2
    ):
        return None
    return source


def _stored_index(graph: torch.fx.Graph, index: torch.fx.Node) -> torch.fx.Node:
    """Give a computed index a buffer that the epilogue of the matmul reads.

    A loss usually selects column 0 for a target it ignores:

        safe = torch.where(target != -100, target, 0)
        picked = scores.gather(1, safe[:, None])

    Inlined, each tile repeats that math in INT64,

        tmp10 = in2[tile_y]
        tmp11 = tmp10 != -100
        tmp13 = torch.where(tmp11, tmp10, tmp12)
        tmp15 = tile_x.index == tmp13.reshape([tile_y, 1])

    which no matrix epilogue supports. The kernel then accumulates scalar
    products, 177x slower for a 4096x8192x1024 product. The kernel that
    checks the bounds computes the index already and can store it:

        tmp15 = tile_x.index == in2[tile_y].reshape([tile_y, 1])
    """
    source = _get_view_base(index)
    if source.target == aten.remainder.Scalar:
        # The epilogue can wrap a loaded index, as in take_along_dim.
        source = _get_view_base(source.all_input_nodes[0])
    if source.op != "call_function":
        return index
    value = index.meta["val"]
    stored = graph.call_function(CLONE, (index,))
    with value.fake_mode:
        stored.meta["val"] = value.clone()
    stored.meta[STORED_INDEX] = True
    return stored


def lowering_of_stored_index(
    replaced: Callable[..., Any] | None,
) -> Callable[..., Any]:
    """Keep the copy that _stored_index() adds out of the matmul's kernel."""

    def lowering(x: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        result = None if replaced is None else replaced(x, *args, **kwargs)
        node = V.graph.current_node
        if node is None or STORED_INDEX not in node.meta:
            return result
        if result is None:
            result = lowerings[CLONE](x, *args, **kwargs)
        result.realize()
        return result

    return lowering


def reduce_row_gather(graph: torch.fx.Graph) -> bool:
    changed = False
    for node in list(graph.find_nodes(op="call_function", target=aten.gather.default)):
        if len(node.args) < 3:
            continue
        scores, dim, index = node.args[:3]
        if not (
            isinstance(scores, torch.fx.Node)
            and isinstance(index, torch.fx.Node)
            and isinstance(dim, int)
        ):
            continue
        shape = scores.meta["val"].shape
        if len(shape) < 2 or not -len(shape) <= dim < len(shape):
            continue
        unused = [node]
        if (
            # take_along_dim expands the scores to the same shape.
            scores.target == aten.expand.default
            and len(scores.users) == 1
            and scores.all_input_nodes[0].meta["val"].shape == shape
        ):
            unused.append(scores)
            scores = scores.all_input_nodes[0]
        scores, ops = _row_math(scores, dim % len(shape))
        rows = _private_scores(node, scores)
        if rows is None:
            continue
        x = rows.meta["val"]
        with graph.inserting_before(node):
            index = _stored_index(graph, index)
            column = index
            if index.meta["val"].shape != (*x.shape[:-1], 1):
                # scores.T.gather(0, i.T) reads one column of each row, too.
                column = _reshape(graph, index, (*x.shape[:-1], 1))
        with x.fake_mode:
            replacement = fwd_only(_select, (x, column.meta["val"])).graph
        a, b = replacement.find_nodes(op="placeholder")
        # Without the check a bad index would select -inf. The post-grad pass
        # leaves it to the eager op (run_asserts_eagerly()).
        if not replacement.find_nodes(
            op="call_function", target=aten._assert_async.msg
        ):
            continue
        with graph.inserting_before(node):
            result = graph.graph_copy(replacement, {a: rows, b: column})
            assert isinstance(result, torch.fx.Node)
            if column is not index:
                result = _reshape(graph, result, index.meta["val"].shape)
            result = _replay(graph, ops, {scores: result}, result)
        node.replace_all_uses_with(result)
        unused += ops
        while scores is not rows:
            # The permutation of [B, S, V] scores to [B, V, S].
            unused.append(scores)
            scores = scores.all_input_nodes[0]
        for old in unused:
            graph.erase_node(old)
        changed = True
    return changed
