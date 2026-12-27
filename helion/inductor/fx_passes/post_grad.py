"""Helion's post-grad passes for Inductor. Split cat reductions, remove
redundant matmul padding, preserve output view layouts for CuTe matmul
epilogues and, before PyTorch 2.17, apply the online softmax rewrite
Inductor only enables for Triton."""

from __future__ import annotations

import operator

import torch
from torch._functorch.compile_utils import fx_graph_cse
from torch._inductor import config as inductor_config
from torch._inductor.choices import InductorChoices
from torch._inductor.choices import create_inductor_choices
from torch._inductor.custom_graph_pass import CustomGraphModulePass
from torch._inductor.custom_graph_pass import CustomGraphPass
from torch._inductor.custom_graph_pass import get_custom_graph_passes
from torch._inductor.custom_graph_pass import get_hash_for_files
from torch._inductor.fx_passes.reinplace import _get_view_base
from torch._inductor.fx_utils import FakeTensorUpdater
from torch._inductor.fx_utils import get_node_storage
from torch._inductor.pattern_matcher import compute_mutation_region_ids
from torch._inductor.pattern_matcher import get_mutation_region_id
from torch._inductor.virtualized import V
from torch._prims_common import is_non_overlapping_and_dense_or_false

from ..._compiler.inductor_matmul import matmul_rates
from ..._utils import next_power_of_2
from .. import config
from ..choices import PADDED_PRODUCT
from ..choices import UNPADDED
from ..choices import HelionChoices
from ..choices import matmul_tile
from ..lowering.softmax_division import ieee_division
from ..support import ONLINE_SOFTMAX
from ..support import emulate_half_erf
from ..support import native_matmul_enabled
from ..support import reduced_precision_reductions
from ..support import split_k_reduction
from .cat_reductions import needs_cat_storage
from .cat_reductions import pointwise
from .cat_reductions import split_cat_reductions
from .explicit_casts import restore_conversions
from .online_softmax import online_softmax_patterns
from .widened_products import multiply_before_widening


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
    alias, can stop the split.

    Every addmm and baddbmm in the graph is still one of the program, which
    eager rounds once, after the bias. Inductor's patterns add those of
    a @ b + r later, with the metadata of the add. Its joint-graph passes
    give the same to an addmm whose + 0 or * 1 they remove. So
    lowering_of_addmm() would round y = addmm(r, a, b) + 0 twice: 256.5 of
    the product and -256 of r would give 0 instead of 0.5. Name the target
    of the program's again."""

    def __call__(self, graph: torch.fx.Graph) -> None:
        if inductor_config.cuda_backend == "helion":
            for target in (
                torch.ops.aten.addmm.default,
                torch.ops.aten.baddbmm.default,
            ):
                for node in graph.find_nodes(op="call_function", target=target):
                    node.meta["original_aten"] = target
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


def _unpad(node: torch.fx.Node, product: torch.fx.Node) -> torch.fx.Node:
    """Drop only high-end zero padding of the last two dimensions."""
    if node.target is not torch.ops.aten.constant_pad_nd.default:
        return node
    if len(node.args) < 2:
        return node
    source, pads, *fill = node.args
    value = fill[0] if fill else node.kwargs.get("value", 0)
    if (
        isinstance(source, torch.fx.Node)
        and isinstance(pads, (list, tuple))
        and all(
            isinstance(p, int) and (p >= 0 if i in (1, 3) else p == 0)
            for i, p in enumerate(pads)
        )
        and isinstance(value, (int, float))
        and value == 0
        and get_mutation_region_id(node.graph, node)
        == get_mutation_region_id(node.graph, product)
    ):
        return source
    return node


def _trim_bias(
    bias: torch.fx.Node, product: torch.fx.Node, shape: tuple[int, ...]
) -> torch.fx.Node | None:
    """pad_mm uses cat([bias, zeros]) once per non-broadcast padded axis."""
    value = bias.meta["val"]
    # CUDA addmm with beta=0 can ignore a bias of arbitrary rank.
    if value.ndim > len(shape) or not all(isinstance(d, int) for d in value.shape):
        return None
    # Only axes broadcast by the padded add may still broadcast. Dropping
    # part of cat([x[:1], x[1:]]) must not turn its first value into all of x.
    expected = tuple(
        1 if d == 1 else n
        for d, n in zip(value.shape, shape[len(shape) - value.ndim :], strict=True)
    )
    while bias.meta["val"].shape != expected:
        if (
            bias.target is not torch.ops.aten.cat.default
            or not bias.args
            or not isinstance(bias.args[0], (tuple, list))
            or not isinstance(part := bias.args[0][0], torch.fx.Node)
            or get_mutation_region_id(bias.graph, bias)
            != get_mutation_region_id(bias.graph, product)
            or part.meta["val"].dtype != value.dtype
            or not all(isinstance(d, int) for d in part.meta["val"].shape)
        ):
            return None
        bias = part
    return bias


def _trimmed_users(
    product: torch.fx.Node, shape: tuple[int, ...]
) -> list[torch.fx.Node] | None:
    """All paths must slice back to exactly the original product."""
    pending = [product]
    exits = []
    while pending:
        node = pending.pop()
        sizes = node.meta["val"].shape
        if not all(isinstance(size, int) for size in sizes):
            return None
        if sizes == shape:
            # A user-written slice returned to the caller can expose the
            # padded storage via as_strided. Inductor's pattern matcher
            # transfers the matched product's original_aten to pad_mm's
            # replacement slice. It stands for the unpadded product, so
            # returning that product hides no storage allocated by eager.
            if node is not product and needs_cat_storage(
                node, allow_output=node.meta.get("original_aten") is product.target
            ):
                return None
            exits.append(node)
            continue
        for user in node.users:
            if user.target is not torch.ops.aten.slice.Tensor:
                return None
            start = user.args[2] if len(user.args) > 2 else user.kwargs.get("start")
            step = user.args[4] if len(user.args) > 4 else user.kwargs.get("step", 1)
            if (
                not (start is None or isinstance(start, int) and start == 0)
                or not isinstance(step, int)
                or step != 1
            ):
                return None
            pending.append(user)
    return exits


def _keep_output_strides(changed: list[torch.fx.Node], padded: torch.Tensor) -> None:
    """Keep pad_mm's row alignment when returning the product itself.

    For mm(a, pad(b))[:, :121], retain the slice's pitch for TMA stores:

        buf0 = empty_strided_cuda((125, 121), (128, 1), torch.bfloat16)

    A subsequent relu has its own output layout. For return y, y.view(-1)
    AOTAutograd needs a dense y to replay the view. Joint-graph padding
    can precede stride recording, so even the recorded "original" strides
    can include the pad. Use the updated strides for the whole alias set.
    """
    product = changed[0]
    output = product.graph.output_node()
    outputs = output.args[0]
    if isinstance(outputs, torch.fx.Node):
        outputs = output.args
    strides = output.meta.get("original_output_strides")
    if strides is None or not isinstance(outputs, (list, tuple)):
        return
    storage = get_node_storage(product)
    if storage is None:
        return
    # An internal y.view(-1) also needs dense rows for a flat read,
    # for example when returning y, y.view(-1).relu(). Only consider
    # the live readers, excluding the pad slices awaiting DCE.
    aliases = {
        n for n in (*output.all_input_nodes, *changed) if get_node_storage(n) == storage
    }
    for index in output.meta.get("user_visible_output_idxs", ()):
        node = outputs[index]
        if not isinstance(node, torch.fx.Node) or node not in aliases:
            continue
        value = node.meta["val"]
        if inductor_config.strict_output_strides or len(aliases) > 1:
            strides[index] = value.stride()
        elif padded.size(-1) != value.size(-1):
            strides[index] = padded.stride()


def _private_pad_input(node: torch.fx.Node) -> bool:
    # In (x @ w.T, pad(w).sum()), pad(w).T lets the product and
    # sum share the same copy. Check w as well as the view w.T.
    base = _get_view_base(node)
    while len(node.users) == 1:
        if node is base:
            return True
        source = node.args[0]
        assert isinstance(source, torch.fx.Node)
        node = source
    return False


def _keep_k_padding(
    product: torch.fx.Node,
    left: torch.fx.Node,
    right: torch.fx.Node,
    a: torch.fx.Node,
    b: torch.fx.Node,
    inserted: list[torch.fx.Node],
) -> tuple[torch.fx.Node, torch.fx.Node] | None:
    """Keep only the copies needed to align K-contiguous rows.

    A pair of K pads may align just one operand. Use a view of the
    aligned rows to read the other operand directly:
        pad(x, [0, 3])[:, :125] @ y
    If both copies are needed, prefer contiguous reads in each copy:
        pad(x, [0, 3]) @ pad(w, [0, 3]).T + bias
    For a K-only pad the backend can instead prefer pad(w.T) to
    align reads in the product.
    Padding M and N as well would pad a matrix bias with two cats.
    Fusing those masks into addmm can cost it the tensor-core epilogue.
    """
    x, y = left.meta["val"], right.meta["val"]
    u, v = a.meta["val"], b.meta["val"]
    if (
        len(a.users) != 1
        or len(b.users) != 1
        or (k := x.shape[-1]) != y.shape[-2]
        or k >= u.shape[-1]
        or not u.is_contiguous()
        or not v.is_contiguous()
    ):
        return None
    plan = HelionChoices.matmul_load_plan(u, v)
    if not (plan.direct_loads and plan.keep_k_loop):
        return None
    # Leave potentially shared copies for reuse_matmul_padding. Turning
    # two pads of x into separate slices in (x @ g) * (x @ u) could lose
    # both the common copy and the single K loop over it.
    if any(
        other is not pad and other.target is pad.target
        for source, pad in ((left, a), (right, b))
        for other in source.users
    ):
        return None
    # The aligned copies run along the last axis, including for bmm.
    # Cropping the other dimension leaves the same row pitch.
    # Both the old and new batch steps are multiples of that pitch.
    # Use narrow on fake CUDA tensors. Python slicing can initialize
    # CUDA even on a host that only runs the compiler.
    width = u.size(-1)
    ax = u.narrow(-2, 0, x.size(-2))
    by = v.view(*v.shape[:-2], v.size(-1), width).narrow(-2, 0, y.size(-1)).mT
    keep_a = x.stride(-1) == 1
    keep_b = y.stride(-2) == 1
    if keep_a and HelionChoices.direct_matmul_loads(ax.narrow(-1, 0, k), y):
        keep_b = False
    elif keep_b and HelionChoices.direct_matmul_loads(x, by.narrow(-2, 0, k)):
        keep_a = False
    elif (
        x.size(-2) == u.size(-2)
        and y.size(-1) == v.size(-1)
        and plan.prefer_n_major_b
        and _private_pad_input(right)
        and not (
            inductor_config.comprehensive_padding
            and width > inductor_config.padding_stride_threshold
        )
    ):
        # Both K pads are required. Keep pad(w.T) so the dot can load
        # in1[tile_r, tile_x] along N. If Inductor pads the copy's pitch
        # independently, the pitch inferred from K does not apply.
        return None
    elif not (keep_a and keep_b and HelionChoices.direct_matmul_loads(ax, by)):
        return None

    aten = torch.ops.aten
    graph = product.graph

    def pad(
        rows: torch.fx.Node, old: torch.fx.Node, *, transpose: bool
    ) -> torch.fx.Node:
        start = len(inserted)
        dims = [*range(y.ndim - 2), y.ndim - 1, y.ndim - 2]
        if transpose:
            rows = graph.call_function(aten.permute.default, (rows, dims))
            inserted.append(rows)
        rows = graph.call_function(aten.constant_pad_nd.default, (rows, [0, width - k]))
        inserted.append(rows)
        if not (keep_a and keep_b):
            rows = graph.call_function(aten.slice.Tensor, (rows, -1, 0, k))
            inserted.append(rows)
        if transpose:
            rows = graph.call_function(aten.permute.default, (rows, dims))
            inserted.append(rows)
        if "custom" in old.meta:
            for new in inserted[start:]:
                new.meta["custom"] = old.meta["custom"].copy()
        return rows

    with graph.inserting_before(product):
        if keep_a:
            left = pad(left, a, transpose=False)
        if keep_b:
            right = pad(right, b, transpose=True)
    return left, right


def _crop_padding(
    product: torch.fx.Node,
    a: torch.fx.Node,
    b: torch.fx.Node,
    shape: tuple[int, ...],
    inserted: list[torch.fx.Node],
) -> tuple[torch.fx.Node, torch.fx.Node]:
    """Read the padded copies through views of the original rows and columns."""
    graph = product.graph
    views = []
    with graph.inserting_before(product):
        for operand, dim, size in ((a, -2, shape[-2]), (b, -1, shape[-1])):
            if operand.meta["val"].size(dim) != size:
                # The copy of x.T would otherwise follow the strides of x:
                #     buf0 = empty_strided_cuda((760, 232), (1, 760), ...)
                # tcgen05 needs the contiguous rows that a product gives
                # a pad it reads directly, (232, 1).
                operand.meta["inductor_realize_to_strides"] = True
                operand = graph.call_function(
                    torch.ops.aten.slice.Tensor, (operand, dim, 0, size)
                )
                operand.meta[PADDED_PRODUCT] = True
                inserted.append(operand)
            views.append(operand)
    return views[0], views[1]


def _crop_keeps_k_loop(
    a: torch.fx.Node, b: torch.fx.Node, shape: tuple[int, ...]
) -> bool:
    """Can the backend tile K in the cropped product, if it can in the padded one?

    A dot of [104, 8] and K = 5272 runs in tiles of 64 x 8 x 64 on tcgen05.
    One of [103, 3] would load and add one element at a time.
    """
    x, y = a.meta["val"], b.meta["val"]
    # A tile is as wide as the next power of two, so 5 columns take 8.
    columns = min(y.size(-1), next_power_of_2(shape[-1]))
    cropped = x.narrow(-2, 0, shape[-2]), y.narrow(-1, 0, columns)
    return (
        HelionChoices.matmul_load_plan(*cropped).keep_k_loop
        or not HelionChoices.matmul_load_plan(x, y).keep_k_loop
    )


def _prefer_output_padding(
    product: torch.fx.Node,
    left: torch.fx.Node,
    right: torch.fx.Node,
    a: torch.fx.Node,
    b: torch.fx.Node,
    exits: list[torch.fx.Node],
) -> bool:
    """Move an M or N pad across a small product if its fringe costs less.

    For (x @ pad(w.T, [0, 3]))[:, :61], w has 61 contiguous rows of
    K elements. In pad(x @ w.T, [0, 3])[:, :61] only the last three
    columns need zeros. Charge those writes: topk reads a slice of
    a padded allocation, with a separate 40 x 3 zero fill. A fused
    reader can eliminate the fill, as for a column reduction.
    """
    # Move a single private pad. Two input pads would require filling
    # both rows and columns, potentially in separate kernels.
    if a is not left and b is not right:
        return False
    source, pad = (left, a) if a is not left else (right, b)
    x, y = left.meta["val"], right.meta["val"]
    if (
        len(pad.users) != 1
        # Even pad_mm's own slice can expose the fringe if returned.
        # In the original product inf * 0 could have written NaNs there.
        or any(needs_cat_storage(node) for node in exits)
        or x.stride(-1) != 1
        or y.stride(-2) != 1
        or not HelionChoices.direct_matmul_loads(x, y, require_k_loop=False)
        or HelionChoices.direct_matmul_loads(a.meta["val"], b.meta["val"])
    ):
        return False
    copied = source.meta["val"].nbytes + pad.meta["val"].nbytes
    fringe = product.meta["val"].nbytes - exits[0].meta["val"].nbytes
    return 0 < fringe < copied


def _drop_padded_rows(
    product: torch.fx.Node,
    left: torch.fx.Node,
    right: torch.fx.Node,
    a: torch.fx.Node,
    b: torch.fx.Node,
    exits: list[torch.fx.Node],
) -> bool:
    """Keep only the copy of w in pad(x) @ pad(w) if the rows of x can load.

    For x[4, 40] @ w[40, 809], pad_mm copies both operands:

        (pad(x, [0, 0, 0, 4]) @ pad(w, [0, 7]))[:-4][:, :-7]

    Only the rows of w need another pitch. This product has half the rows and
    one kernel less:

        (x @ pad(w, [0, 7]))[:, :-7]

    Keep the padded rows if another kernel would lose by it. Two products that
    read pad(x) or pad(w) share its copy. Two of the same padded size can share
    a loop, as in x @ w + y @ u. And in pad(tanh(x @ w)) @ u the first product
    writes the padded rows that the second reads.
    """
    x, u, v = left.meta["val"], a.meta["val"], b.meta["val"]
    if (
        a is left
        or b is right
        or x.shape[-1] != u.shape[-1]
        or len(a.users) != 1
        or len(b.users) != 1
        or any(user is not a and user.target is a.target for user in left.users)
        or any(
            node is not product
            and node.target in _MATMUL_ARITY
            and node.meta["val"].shape == product.meta["val"].shape
            for node in product.graph.nodes
        )
        or not HelionChoices.direct_matmul_loads(x, v, require_k_loop=False)
        or (
            HelionChoices.matmul_load_plan(u, v).keep_k_loop
            and not HelionChoices.matmul_load_plan(x, v).keep_k_loop
        )
        or _prefer_whole_tiles(a, b, left, b, [])
    ):
        return False
    readers, seen = [*exits], {*exits}
    while readers:
        for user in readers.pop().users:
            if user.target is a.target:
                return False
            through = pointwise(user) or _get_view_base(user) is not user
            if through and user not in seen:
                seen.add(user)
                readers.append(user)
    rows = x.shape[-2]
    pending, crops = [product], []
    while pending:
        node = pending.pop()
        if node.meta["val"].shape[-2] == rows:
            # The slice of the rows, or one of the columns after it.
            crops.append(node)
            continue
        pending.extend(node.users)
    # pad_mm slices the rows first, and marks the slice of the columns as its
    # result. Leave other orders alone.
    if any(node.args[0] is not product for node in crops):
        return False
    product.replace_input_with(a, left)
    for node in crops:
        node.replace_all_uses_with(product)
        product.graph.erase_node(node)
    return True


def _computed_k_tail(
    a: torch.fx.Node, left: torch.fx.Node, right: torch.fx.Node
) -> bool:
    return left.meta["val"].shape[-1] != a.meta["val"].shape[-1] and any(
        _get_view_base(t).op not in ("placeholder", "get_attr") for t in (left, right)
    )


_MATMUL_ARITY = {
    torch.ops.aten.mm.default: 2,
    torch.ops.aten.bmm.default: 2,
    torch.ops.aten.addmm.default: 3,
    torch.ops.aten.baddbmm.default: 3,
}


def _pad_readers(pad: torch.fx.Node) -> list[torch.fx.Node]:
    """What reads `pad`, directly or through the rows or columns that
    _crop_padding() keeps, as in addmm(r, pad(x)[:M], pad(w)[:, :N])."""
    return [
        reader
        for user in pad.users
        for reader in (
            user.users if user.target is torch.ops.aten.slice.Tensor else (user,)
        )
    ]


def _private_pad_layout(node: torch.fx.Node) -> tuple[object, ...] | None:
    # A returned pad, a view of it or a write through it can observe
    # separate storage. Only the functional products read these copies.
    if not all(user.target in _MATMUL_ARITY for user in _pad_readers(node)):
        return None
    value = node.meta["val"]
    if value.device.type != "cuda" or not all(
        isinstance(d, int) for d in (*value.shape, *value.stride())
    ):
        return None
    return value.dtype, value.shape, value.stride()


def _required_on_k(pad: torch.fx.Node, other: torch.fx.Node) -> bool:
    if (
        # Equal shapes are insufficient: pad(x.T, [1, 0]) shifts
        # the read by one column relative to pad(x, [0, 0, 0, 1]).
        _unpad(other, pad) is other
        or _private_pad_layout(other) is None
        or any(
            other.meta.get("custom", {}).get(k) != pad.meta.get("custom", {}).get(k)
            for k in ("stream", "mempool", "mempool_device")
        )
    ):
        return False
    for peer in other.users:
        if len(peer.args) < 2:
            continue
        # _crop_padding() gives the peer views like pad(x.sin())[:M].
        a, b = (
            t.args[0]
            if isinstance(t, torch.fx.Node) and t.target is torch.ops.aten.slice.Tensor
            else t
            for t in peer.args[-2:]
        )
        if (
            isinstance(a, torch.fx.Node)
            and isinstance(b, torch.fx.Node)
            and other in (a, b)
            and _computed_k_tail(a, _unpad(a, peer), _unpad(b, peer))
        ):
            return True
    return False


def _shared_pad_bytes(source: torch.fx.Node, pad: torch.fx.Node) -> int | None:
    """Extra traffic if a K tail already needs this copy, else a new launch."""
    key = _private_pad_layout(pad)
    if key is None:
        return None
    extra = None
    for user in source.users:
        if (
            user.target == pad.target
            and user.args == pad.args
            and user.kwargs == pad.kwargs
            and _required_on_k(pad, user)
            and _private_pad_layout(user) == key
        ):
            # reuse_matmul_padding gives both products the same buffer.
            return 0
        # pad(dy) and pad(dy.T) can share the read and the launch:
        # out0[i, j] = v; out1[j, i] = v. Charge the second write.
        # Require one logical reader: duplicate pads of the same
        # extent can merge, but cos(dy.T) can take a copy elsewhere.
        if (
            user.target == torch.ops.aten.permute.default
            and user.args in ((source, (1, 0)), (source, [1, 0]))
            and inductor_config.loop_ordering_after_fusion
            and user.users
            and all(
                _required_on_k(pad, other)
                and other.meta["val"].shape == pad.meta["val"].shape[::-1]
                for other in user.users
            )
            and not pointwise(_get_view_base(source))
            and not any(
                pointwise(r)
                or (_get_view_base(r) is not r and any(map(pointwise, r.users)))
                for r in source.users
            )
        ):
            extra = pad.meta["val"].nbytes
    return extra


def _prefer_whole_tiles(
    a: torch.fx.Node,
    b: torch.fx.Node,
    left: torch.fx.Node,
    right: torch.fx.Node,
    exits: list[torch.fx.Node],
) -> bool:
    """Does spreading a short grid across more SMs pay for the input copies?

    For x[127, 2048] @ w[2048, 8192], padding one row can admit a
    two-CTA tile. The same pad of x in pad(dy).T @ pad(x) is needed
    anyway if the computed dy has a K tail. Charge that copy only once.
    """
    x, y = left.meta["val"], right.meta["val"]
    if (
        x.ndim != 2
        or x.size(-1) != a.meta["val"].size(-1)
        or x.dtype not in (torch.float16, torch.bfloat16)
    ):
        return False
    split = split_k_reduction((x.dtype,)) != "none"
    before = HelionChoices.matmul_load_plan(x, y, padding_split_k=split).padding_macs
    after = HelionChoices.matmul_load_plan(
        a.meta["val"], b.meta["val"], padding_split_k=split
    ).padding_macs
    if before is None or after is None or before <= after:
        return False
    rates = matmul_rates(x.dtype, x.device)
    if rates is None:
        return False
    # Even a tiny dot occupies a launch slot. A separate copy also
    # reads the original tensor and writes the full padded tensor.
    seconds = max(rates.launch, after / rates.mma)
    for src, pad in ((left, a), (right, b)):
        if src is pad:
            continue
        extra = _shared_pad_bytes(src, pad)
        if extra is None:
            # A shared expression can already be fused into another
            # consumer of the original rows. A separate padded copy
            # could require recomputing it, beyond the cost of a copy.
            if pointwise(_get_view_base(src)) and any(
                u is not pad and u.target != torch.ops.aten.permute.default
                for u in src.users
            ):
                return False
            seconds += rates.launch
            extra = src.meta["val"].nbytes + pad.meta["val"].nbytes
        seconds += extra / rates.bandwidth
    # A cropped relu cannot run in the padded dot's loop. Charge the
    # extra round trip and, absent another producer, its own launch.
    for node in exits:
        for user in node.users:
            if pointwise(user):
                seconds += 2 * node.meta["val"].nbytes / rates.bandwidth
                if not any(
                    pointwise(_get_view_base(t))
                    for t in user.all_input_nodes
                    if t is not node
                ):
                    seconds += rates.launch
                break
    return seconds < before / rates.mma


def remove_matmul_padding(graph: torch.fx.Graph) -> bool:
    """Undo pad_mm when the backend can load the original matrices.

    For linear(x, w, b), N=1001, Inductor may benchmark ATen and choose
    addmm(cat([b, zeros(7)]), x, pad(w.T, [0, 7]))[:, :-7]. With aligned
    rows, Helion loads w directly and writes just the original columns:

        for tile_y, tile_x in hl.tile([64, 1001]):
            ...
            tmp1 = in1[tile_r, tile_x]
            acc = torch.addmm(acc, tmp0, tmp1)

    The padded graph needs a separate copy of w and masked bias loads.
    If the original K rows are unaligned, retain the copies needed for
    aligned loads of one or both operands. For a small plain product,
    move a private M or N pad to the output when that costs less.
    """
    aten = torch.ops.aten
    if not graph.find_nodes(
        op="call_function", target=aten.constant_pad_nd.default, sort=False
    ):
        return False
    # An earlier pass can move a write between pad(x) and mm. Reading x
    # directly would then see the new value. Refresh the cached regions.
    compute_mutation_region_ids(graph)
    updater = None
    for product in list(graph.nodes):
        if len(product.args) != _MATMUL_ARITY.get(product.target):
            continue
        *bias, a, b = product.args
        if not isinstance(a, torch.fx.Node) or not isinstance(b, torch.fx.Node):
            continue
        left, right = _unpad(a, product), _unpad(b, product)
        if left is a and right is b:
            continue
        x, y = left.meta["val"], right.meta["val"]
        direct = HelionChoices.direct_matmul_loads(x, y)
        if not direct and not all(
            isinstance(d, int)
            for t in (x, y, a.meta["val"], b.meta["val"])
            for d in (*t.shape, *t.stride())
        ):
            continue
        shape = (*x.shape[:-1], y.shape[-1])
        exits = _trimmed_users(product, shape)
        if not exits:
            continue
        crop = False
        if bias:
            if not isinstance(bias[0], torch.fx.Node):
                continue
            original = _trim_bias(bias[0], product, shape)
            if original is None:
                continue
            crop = original is not bias[0]
            bias = [original]
        changed = [product]
        # For ragged K we need actual masked loads. A computed operand
        # can fuse into the dot instead. Its FX strides cannot prove that
        # the producer masks the result: (s - x) * 2 may overflow even
        # if the load of x returned zero, and inf * 0 would give NaN.
        keep = _computed_k_tail(a, left, right)
        # An M-only pad of x.transpose(0, 1) can let Inductor fold
        # short batches sharing one weight into a single addmm over
        # [batch * padded_rows, n]. A returned slice would expose
        # the padded batch stride, so keep only private copies.
        if (
            not keep
            and direct
            and x.ndim == 3
            and b is right
            and y.stride(0) == 0
            and x.size(0) > 1
            and x.stride(0) != x.size(1) * x.stride(1)
        ):
            tile = matmul_tile(
                x.size(1), y.size(2), x.size(2), x.dtype, x.device, batch=x.size(0)
            )
            if (
                tile is not None
                and x.size(1) < a.meta["val"].size(1) < tile.bm
                and not any(needs_cat_storage(node) for node in exits)
            ):
                continue
        if (
            not keep
            and direct
            and (not bias or bias[0] is product.args[0])
            and _prefer_whole_tiles(a, b, left, right, exits)
        ):
            continue
        move_pad = not keep and not direct and x.size(-1) == a.meta["val"].size(-1)
        if move_pad:
            if bias or not _prefer_output_padding(product, left, right, a, b, exits):
                keep, move_pad = True, False
        elif not keep and not direct:
            pair = None
            if a is not left and b is not right:
                pair = _keep_k_padding(product, left, right, a, b, changed)
            if pair is None:
                keep = True
            else:
                left, right = pair
        if keep and not crop:
            if not bias and _drop_padded_rows(product, left, right, a, b, exits):
                if updater is None:
                    assert isinstance(graph.owning_module, torch.fx.GraphModule)
                    updater = FakeTensorUpdater(graph.owning_module)
                updater.incremental_update_from_nodes([product, *product.users])
            continue
        if keep:
            if not _crop_keeps_k_loop(a, b, shape):
                if product.meta.get("original_aten") is not product.target:
                    continue
                product.meta[PADDED_PRODUCT] = True
            left, right = _crop_padding(product, a, b, shape, changed)
        if updater is None:
            assert isinstance(graph.owning_module, torch.fx.GraphModule)
            updater = FakeTensorUpdater(graph.owning_module)
        padded = product.meta["val"]
        product.args = (*bias, left, right)
        product.meta[UNPADDED] = direct and not keep
        if move_pad:
            # Keep the slices and the materialization boundary between
            # the small dot and the computation on its cropped result.
            dm = padded.size(-2) - x.size(-2)
            dn = padded.size(-1) - y.size(-1)
            users = list(product.users)
            with graph.inserting_after(product):
                pad = graph.call_function(
                    aten.constant_pad_nd.default, (product, [0, dn, 0, dm])
                )
            if "custom" in product.meta:
                pad.meta["custom"] = product.meta["custom"].copy()
            for user in users:
                user.replace_input_with(product, pad)
            updater.incremental_update_from_nodes([product, pad])
            continue
        for exit_node in exits:
            if exit_node is not product:
                changed.extend(
                    user
                    for user in exit_node.replace_all_uses_with(product)
                    if user.op == "call_function"
                )
        # A later dot may read this result. For x = mm(a, pad(b))[:, :121]
        # the old metadata still says K=128 in pad(x) @ c, and can make
        # dropping the second pad look valid when c has 128 rows.
        updater.incremental_update_from_nodes(changed)
        _keep_output_strides(changed, padded)
    if updater is None:
        return False
    graph.eliminate_dead_code()
    return True


def reuse_matmul_padding(gm: torch.fx.GraphModule) -> None:
    """Share private copies introduced by pad_mm after the joint graph's CSE.

    For (x @ a) * (x @ b) with a padded K, two copies of x give
    out0[tile_y, tile_x] = v and out1[tile_y, tile_x] = v. With one
    buffer the scheduler sees both dots read it in the same K loop:

        tmp0 = in0[tile_y, tile_r]
        acc = torch.addmm(acc, tmp0, tmp1)
        acc1 = torch.addmm(acc1, tmp0, tmp2)
    """
    keys = {}
    for node in gm.graph.find_nodes(
        op="call_function", target=torch.ops.aten.constant_pad_nd.default
    ):
        if (key := _private_pad_layout(node)) is not None:
            keys[node] = key
    if len(keys) < 2:
        return
    # Use FX's comparison of args, kwargs, streams and mutation regions.
    # Leave other nodes distinct, in particular restored explicit casts.
    graph = fx_graph_cse(gm.graph, extra_node_key=lambda n: keys.get(n, n))
    if len(graph.nodes) < len(gm.graph.nodes):
        graph.lint()
        gm.graph = graph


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
        # Inductor follows single-result views back from each output,
        # but stops at getitem. When splitting a returned product,
        # rounding the batch stride from 15125 to 15168 at the split
        # forces a separate copy per slice to meet strict strides.
        if (
            inductor_config.strict_output_strides
            and source.target is operator.getitem
            and isinstance(view := source.args[0], torch.fx.Node)
            and isinstance(view.target, torch._ops.OpOverload)
            and view.target.is_view
            and reads_matmul(view)
        ):
            view.meta["dislike_padding"] = True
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


def use_registered_choices() -> None:
    """Compile with HelionChoices in any thread.

    Each thread has its own V.choices, and importing helion.inductor sets that
    of the importing thread. The autograd thread compiles the backward. If it
    has compiled one with cuda_backend="triton", it keeps InductorChoices, and
    the matmuls of Helion's backward stay

        extern_kernels.mm(tangents_1, permute_1, out=buf0)

    instead of helion_fused_mm_0(tangents_1, permute_1, buf0). Choices that a
    user has set in the thread remain."""
    if type(V.choices) is InductorChoices:
        choices = create_inductor_choices(inductor_config.inductor_choices_class)
        V.set_choices_handler(choices)


class HelionPostGradPass(CustomGraphModulePass):
    """Runs after Inductor's post-grad passes on a graph with a CUDA tensor, as
    the CUDA device's custom backend pass, after the one that was registered
    before it (`inner`). It first restores the conversions that
    explicit_casts.py kept apart (restore_conversions()). For CuTe it removes
    unobserved zero padding around matmuls (including pad_mm's) and sets the
    stride hint on matmul epilogues. With cuda_backend "helion" before
    PyTorch 2.17 it rewrites softmax to online softmax, as Inductor does for
    Triton: torch.softmax(x, -1) is then one pass over each row for the max and
    the sum of exps (online_softmax_reduce), and one that writes
    exp(x - max) / sum, rather than three. From 2.17 on, Inductor's own
    pattern pass rewrites it, for HelionScheduling's feature ONLINE_SOFTMAX.
    A softmax over a cat is its parts' by then (HelionPostGradPrePass)."""

    def __init__(self, inner: CustomGraphModulePass | None) -> None:
        self.inner = inner

    def __call__(self, gm: torch.fx.GraphModule) -> None:
        if inductor_config.cuda_backend == "helion":
            use_registered_choices()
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
            if (
                inductor_config.pattern_matcher
                and not inductor_config.cpp_wrapper
                and not inductor_config.fx_wrapper
            ):
                if multiply_before_widening(gm.graph):
                    gm.graph.lint()
                    gm.recompile()
                if remove_matmul_padding(gm.graph):
                    gm.graph.lint()
                    gm.recompile()
                reuse_matmul_padding(gm)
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
