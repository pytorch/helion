"""Shared FX-graph backward walkers for the cute store path.

Two related but distinct walks read the value-chain that reaches a
``store`` codegen call. Both descend through the same Helion FX-graph
shape (matmul inside a ``_for_loop`` body subgraph; outer graph
consumes the body via ``operator.getitem(_for_loop_node, idx)``), so
the inner-outputs index and the getitem-subgraph-hop logic live here:

- :func:`reach_tcgen05_matmul_anchors` is a broad reachability walk
  used by the loud-failure diagnostic and the store-codegen splice
  site. It descends through every input node (``_phi`` is
  transparent, both branches walked) so a value that depends on a
  tcgen05 matmul through *any* path is detected. Returns the set
  of matmul fx_nodes reached. Empty set means no matmul anchor.

- :func:`walk_carrier_to_tcgen05_matmul` is a narrow per-step walk
  used by the unary-chain classifier (:mod:`cute_epilogue`). It
  only follows ``_phi.args[1]`` (loop body output) and ``_new_var``
  / ``getitem`` passthroughs — the rest is rejected because the
  classifier needs to render the chain expression with a single
  carrier variable. ``_phi.args[0]`` (initial value, e.g.
  ``hl.zeros``) intentionally returns ``None``; the matmul is on
  the body branch.

The two semantics are genuinely distinct (reachability vs single
carrier rendering), so this module exposes both rather than
collapsing them. The shared infrastructure is the
``inner_outputs_by_graph_id`` index and the
``_for_loop`` getitem-hop helper.
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..device_ir import GraphInfo
    from ..inductor_lowering import CodegenState


def build_inner_outputs_index_from_graphs(
    graphs: Sequence[GraphInfo],
) -> dict[int, tuple[torch.fx.Node | None, ...]]:
    """Index graph outputs by ``graph_id`` for for-loop getitem hops."""
    inner_outputs_by_graph_id: dict[int, tuple[torch.fx.Node | None, ...]] = {}
    for graph_info in graphs:
        output_nodes = list(graph_info.graph.find_nodes(op="output"))
        if not output_nodes:
            continue
        (output_node,) = output_nodes
        outs = output_node.args[0] if output_node.args else ()
        if isinstance(outs, (list, tuple)):
            inner_outputs_by_graph_id[graph_info.graph_id] = tuple(
                n if isinstance(n, torch.fx.Node) else None for n in outs
            )
    return inner_outputs_by_graph_id


def build_inner_outputs_index(
    state: CodegenState,
) -> dict[int, tuple[torch.fx.Node | None, ...]]:
    """Index live codegen graphs by ``graph_id`` and capture each body's
    output tuple. A ``getitem(_for_loop_node, idx)`` consumer is mapped
    to the inner-graph output at index ``idx``. Inner outputs that are
    not FX nodes (constants, ``None``) are recorded as ``None`` so
    positional indexing into the tuple still works.

    Uses ``state.codegen.codegen_graphs`` (the live codegen-side graph
    list) so node identity matches the matmul fx_node that
    ``_emit_mma_pipeline`` registered. If a future codegen pass
    rewrites graphs during a single ``to_triton_code`` call, the
    registered fx_nodes would belong to the pre-rewrite copy and the
    walks would silently stop firing — today ``build_codegen_graphs``
    is the only graph-copy site and runs once per ``to_triton_code``.
    """
    return build_inner_outputs_index_from_graphs(state.codegen.codegen_graphs)


def _resolve_for_loop_getitem(
    node: torch.fx.Node,
    inner_outputs_by_graph_id: dict[int, tuple[torch.fx.Node | None, ...]],
) -> torch.fx.Node | None:
    """If ``node`` is ``operator.getitem(_for_loop_node, idx)`` (with
    ``idx`` a static ``int``), return the inner-graph output node at
    that index — i.e. the body's contribution to that loop output. Any
    other shape returns ``None``.

    The narrow shape is the only safe subgraph hop for both walks:
    descending into other inputs of the ``_for_loop`` call (begin / end /
    args list) would push the entire loop-arg tuple and re-enter all
    body outputs unconditionally, which would false-positive on
    stores that consume a different loop-output mode.
    """
    from ...language import _tracing_ops

    if node.op != "call_function" or node.target is not operator.getitem:
        return None
    base = node.args[0] if node.args else None
    idx = node.args[1] if len(node.args) > 1 else None
    if (
        not isinstance(base, torch.fx.Node)
        or not isinstance(idx, int)
        or base.op != "call_function"
        or not _tracing_ops.is_for_loop_target(base.target)
    ):
        return None
    graph_id_arg = base.args[0] if base.args else None
    if not isinstance(graph_id_arg, int):
        return None
    inner_outs = inner_outputs_by_graph_id.get(graph_id_arg, ())
    if not (0 <= idx < len(inner_outs)):
        return None
    return inner_outs[idx]


def reach_matmul_anchors(
    value_node: torch.fx.Node,
    *,
    target_fx_nodes: set[torch.fx.Node],
    inner_outputs_by_graph_id: dict[int, tuple[torch.fx.Node | None, ...]],
) -> set[torch.fx.Node]:
    """Return target matmul nodes transitively reached by ``value_node``."""
    if not target_fx_nodes:
        return set()

    from ...language import _tracing_ops

    found: set[torch.fx.Node] = set()
    visited: set[torch.fx.Node] = set()
    stack: list[torch.fx.Node] = [value_node]
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        if cur in target_fx_nodes:
            found.add(cur)
            continue
        # `getitem(_for_loop_node, idx)` is the subgraph hop into the
        # body's output[idx]. Descend only into the matching inner output.
        if cur.op == "call_function" and cur.target is operator.getitem:
            base = cur.args[0] if cur.args else None
            if (
                isinstance(base, torch.fx.Node)
                and base.op == "call_function"
                and _tracing_ops.is_for_loop_target(base.target)
            ):
                inner_out = _resolve_for_loop_getitem(cur, inner_outputs_by_graph_id)
                if inner_out is not None and inner_out not in visited:
                    stack.append(inner_out)
                continue
        for arg in cur.all_input_nodes:
            if arg not in visited:
                stack.append(arg)
    return found


def reach_tcgen05_matmul_anchors(
    state: CodegenState, value_node: torch.fx.Node
) -> set[torch.fx.Node]:
    """Return registered tcgen05 matmuls reached by ``value_node``.

    Empty means no registered tcgen05 matmul is reachable.

    The walk descends through every input node (``all_input_nodes``)
    except for the ``getitem(_for_loop, idx)`` subgraph-hop branch,
    which is special-cased to descend into the matching body output
    only — descending the loop's other inputs unconditionally would
    re-enter every body output and false-positive on stores that
    consume a different loop-output mode.

    Used by the loud-failure diagnostic backstop in
    :mod:`memory_ops` (the ``cute_state.matmul_fx_nodes`` reach
    check at the cute store-codegen entry point) and by the splice
    site to recover the unique matmul anchor for the accepted
    chain. The classifier in :mod:`cute_epilogue` uses a separate
    :func:`walk_carrier_to_tcgen05_matmul` walker because it needs
    to commit to a single carrier path.
    """
    return reach_matmul_anchors(
        value_node,
        target_fx_nodes=state.device_function.cute_state.tcgen05.matmul_fx_nodes,
        inner_outputs_by_graph_id=build_inner_outputs_index(state),
    )


def _same_leading_scalar_index(lhs: object, rhs: object) -> bool:
    """Whether two FX index entries name the same scalar leading tile begin."""
    from ...language import tile_ops

    if lhs is rhs:
        return True
    return (
        isinstance(lhs, torch.fx.Node)
        and isinstance(rhs, torch.fx.Node)
        and lhs.op == "call_function"
        and rhs.op == "call_function"
        and lhs.target is tile_ops.tile_begin
        and rhs.target is tile_ops.tile_begin
        and not lhs.kwargs
        and not rhs.kwargs
        and lhs.args == rhs.args
    )


def reads_the_only_row(node: torch.fx.Node) -> bool:
    """Whether ``node`` loads elements of the only row of a tensor, as ``bias[0, tile_n]``
    and ``bias[-1, tile_n]`` do where ``bias`` is ``(1, N)``."""
    from ...language.memory_ops import load

    if node.op != "call_function" or node.target is not load:
        return False
    tensor, index = node.args[:2]
    return (
        isinstance(tensor, torch.fx.Node)
        and isinstance(index, (list, tuple))
        and len(index) == 2
        and type(index[0]) is int
        and index[0] in (0, -1)
        and tensor.meta["val"].shape[:-1] == (1,)
    )


def aux_tensor_load_kind(
    node: torch.fx.Node,
    *,
    carrier_tile_shape: tuple[object, ...] | None,
    carrier_tile_index_nodes: tuple[torch.fx.Node, ...] | None = None,
    carrier_global_shape: tuple[object, ...] | None = None,
    broadcast_insert_axis: int | None = None,
) -> tuple[str, int | None] | None:
    """Classify ``node`` as a recognized auxiliary-tensor load kind, or
    return ``None`` when the load is not eligible for fusion.

    Returns one of:

    - ``("scalar", None)``: a rank-0 aux load (``scale[()]``) — the
      underlying tensor, the load result and the index list are all
      rank 0. The value is uniform over the output tile; the chain
      classifier turns it into a ``_RuntimeScalarExpr`` leaf (never an
      aux descriptor) rendered inline as one FP32 base-pointer read.
    - ``("exact", None)``: the canonical 2-D ``aux[tile_m, tile_n]``
      shape — the underlying tensor's rank equals the carrier rank,
      the load result shape matches the carrier tile shape, and the
      load's index list is exactly the carrier's tile-id symbol
      nodes in the same order. The splice site uses the existing
      partition_C → flat_divide → partition_D pipeline.
    - ``("broadcast", 1)``: a trailing-axis (rowvec) broadcast aux load:
      either a shared rank-1 ``bias[tile_n]`` (contiguous shape ``(N,)``,
      indexed by ``carrier_tile_index_nodes[-1]``), a per-batch rank-2
      ``b3[tile_h.begin, tile_d]`` on a slice-tiled rank-3 output store
      (shape ``(L, N)`` with stride-1 N and matching leading ``tile_begin``),
      or a per-batch rank-3 ``alibi[tile_l, 0, tile_n][:, None, :]`` on a
      rank-3 batched carrier (shape ``(L, 1, N)`` with stride-1 N and
      ``broadcast_insert_axis == 1``). Only the trailing axis is supported
      because PyTorch broadcasting aligns a rank-1 operand to the *last*
      dimension of a rank-2 LHS: ``acc + bias[tile_m]`` is either a shape
      error (BM ≠ BN) or rowvec broadcast against the trailing axis
      (BM == BN). A user wanting M-axis (column-vector) broadcasting via a
      bare rank-1 operand must write it explicitly (``bias[tile_m][:,
      None]`` / ``.unsqueeze(-1)``), which
      ``cute_epilogue._rank1_column_vector_load`` takes as the colvec
      form. See :class:`Tcgen05UnaryEpilogueChain` (``cute_epilogue.py``) for the
      splice-side broadcast-view contract.
    - ``("broadcast", 0)``: a rank-2 leading-axis broadcast aux
      load (``bias[tile_m, tile_n]`` where ``bias`` has shape
      ``(1, N)``). The underlying tensor's rank is 2 with a unit
      leading (M) axis, the load result shape equals the carrier
      tile shape, the load's two index symbols are exactly
      ``carrier_tile_index_nodes`` in order, and the trailing
      extent equals ``carrier_global_shape[1]``. This is the
      explicit ``[1, N]`` row-broadcast form: PyTorch broadcasts
      row 0 of the aux to every output row. The splice site builds
      the same stride-``(0, 1)`` 2-D view as the trailing-axis
      rowvec form (row 0 reused across M). ``bias[:, tile_n]`` and
      ``bias[0, tile_n]`` of such a tensor are the same row.
    - ``("broadcast", 2)``: a per-row column-vector broadcast aux
      load (``scale_a[tile_m, tile_n]`` where ``scale_a`` is a full
      ``(M, N)`` view with **stride 0 on the trailing (N) axis** — an
      ``unsqueeze(1).expand(M, N)`` of a per-row ``(M,)`` vector). The
      underlying tensor's rank is 2 with the carrier's global shape,
      the load result shape equals the carrier tile shape, and the
      load's two index symbols are exactly ``carrier_tile_index_nodes``
      in order. Its value depends only on ``m``, so it is uniform over
      each thread's N fragment in the T2R epilogue: the splice reads it
      as a single **scalar** per subtile (``tTR_gAux[(0,0,0,s)]``)
      rather than a vector ``.load()``, avoiding a redundant N-wide
      read. Tried before ``("exact", None)`` because a stride-0-N aux
      still has the full ``(M, N)`` underlying shape; a genuine 2-D
      residual has a non-zero trailing stride and falls through to the
      exact matcher.

    A rank-3 exact residual is accepted when its leading index is the carrier's
    leading passthrough tile. The classifier returns ``None`` for everything
    else: 3-D tensors with a different/static leading index, broadcast variants
    whose index is not the exact carrier tile-id symbol (for example,
    ``bias[tile_n + 1]``), rank mismatches, kwargs, non-default ``extra_mask`` /
    ``eviction_policy`` positions, rank-1 indexed by the carrier's
    leading-axis tile id (``bias[tile_m]`` — see above), or rank-2
    aux whose underlying shape neither equals the carrier global
    output shape nor is the ``(1, N)`` leading-broadcast form.

    Strict on ``kwargs`` (must be empty) and on the ``extra_mask``
    / ``eviction_policy`` argument positions — both must be
    ``None`` because the splice emits a plain
    ``aux_tile[indices].load()`` without forwarding either knob.

    ``carrier_tile_shape`` is the carrier's tile shape (sympy
    symbols / ints from ``meta['val'].shape``).
    ``carrier_tile_index_nodes`` is the tuple of FX symint nodes
    that index the carrier (one per tile axis) — when provided, the
    load's index list must match these node-by-node (or, for the
    broadcast kind, the single load index must equal
    ``carrier_tile_index_nodes[1]``). ``carrier_global_shape`` is
    the output tensor's full (non-tile) shape; when provided the
    broadcast classifier additionally checks that the rank-1 aux's
    extent matches the output's global size on the broadcast axis,
    closing the gap where the bias is smaller than the global axis
    but happens to be divisible by the tile extent. The exact-shape
    classifier also uses it to reject a rank-2 aux whose underlying
    shape does not equal the global output shape (e.g. a ``(1, N)``
    tensor whose per-tile load result happens to match the carrier
    tile but which broadcasts over M) so it can never be silently
    treated as a full ``[M, N]`` exact aux.
    """
    from ...language.memory_ops import load as helion_load

    if node.op != "call_function" or node.target is not helion_load:
        return None
    if node.kwargs:
        return None
    args = node.args
    if len(args) < 2:
        return None
    tensor_node = args[0]
    if not isinstance(tensor_node, torch.fx.Node):
        return None
    index_list = args[1]
    if not isinstance(index_list, (list, tuple)):
        return None
    if len(args) >= 3 and args[2] is not None:
        return None  # extra_mask present.
    if len(args) >= 4 and args[3] is not None:
        return None  # eviction_policy present.
    aux_val = node.meta.get("val")
    if aux_val is None:
        return None
    aux_shape = tuple(aux_val.shape)
    aux_tensor_val = tensor_node.meta.get("val")
    if aux_tensor_val is None:
        return None
    aux_tensor_shape = tuple(aux_tensor_val.shape)
    if len(aux_tensor_shape) == 0:
        # Rank-0 aux (``scale[()]``): a single tile-uniform element with no
        # tile geometry to match against the carrier.
        if len(aux_shape) == 0 and len(index_list) == 0:
            return ("scalar", None)
        return None

    if reads_the_only_row(node) and broadcast_insert_axis in (None, 0):
        # ``bias[0, tile_n]`` of a ``(1, N)`` tensor broadcasts over M as
        # ``bias[:, tile_n]`` does, with or without ``[None, :]``. (With ``[:, None]``
        # the elements are a column.)
        aux_shape = (1, *aux_shape)
        index_list = (slice(None, None, None), index_list[1])
        broadcast_insert_axis = None

    # Collective MMA treats every axis before the trailing matrix pair as a
    # block-size-1 passthrough. Normalize that carrier here, where auxiliary
    # load rank and index provenance are still available. A matching rank-3
    # residual must use the exact same leading tile index; shared rank-1/2
    # auxiliaries simply broadcast across the passthrough axis.
    if carrier_tile_shape is not None and len(carrier_tile_shape) > 2:
        leading_rank = len(carrier_tile_shape) - 2
        if leading_rank != 1:
            return None
        if carrier_tile_index_nodes is None or len(carrier_tile_index_nodes) != 3:
            return None
        if broadcast_insert_axis == 1:
            # Explicit ``alibi[tile_l, 0, tile_n][:, None, :]`` per-batch row
            # vector broadcast across M on a rank-3 batched matmul.
            if (
                len(aux_tensor_shape) == 3
                and len(aux_shape) == 2
                and len(index_list) == 3
                and index_list[0] is carrier_tile_index_nodes[0]
                and type(index_list[1]) is int
                and index_list[1] == 0
                and aux_tensor_shape[1] == 1
                and index_list[2] is carrier_tile_index_nodes[2]
                and aux_shape[0] == carrier_tile_shape[0]
                and aux_shape[1] == carrier_tile_shape[2]
                and aux_tensor_val.stride(2) == 1
                and (
                    carrier_global_shape is None
                    or (
                        len(carrier_global_shape) == 3
                        and aux_tensor_shape[0] == carrier_global_shape[0]
                        and aux_tensor_shape[2] == carrier_global_shape[2]
                    )
                )
            ):
                return ("broadcast", 1)
            return None
        aux_has_leading_axis = any(
            len(value) > 2 for value in (aux_shape, aux_tensor_shape, index_list)
        )
        if broadcast_insert_axis == 0 and aux_has_leading_axis:
            return None
        if aux_has_leading_axis:
            if not (
                len(aux_shape) == 3
                and len(aux_tensor_shape) == 3
                and len(index_list) == 3
                and index_list[0] is carrier_tile_index_nodes[0]
                and aux_shape[0] == carrier_tile_shape[0]
            ):
                return None
            if carrier_global_shape is not None and (
                len(carrier_global_shape) != 3
                or aux_tensor_shape[0] != carrier_global_shape[0]
            ):
                return None
            aux_shape = aux_shape[1:]
            aux_tensor_shape = aux_tensor_shape[1:]
            index_list = index_list[1:]
        carrier_tile_shape = carrier_tile_shape[1:]
        carrier_tile_index_nodes = carrier_tile_index_nodes[1:]
        if carrier_global_shape is not None:
            if len(carrier_global_shape) != 3:
                return None
            carrier_global_shape = carrier_global_shape[1:]
    elif broadcast_insert_axis is not None:
        if carrier_tile_shape is None or len(carrier_tile_shape) != 2:
            return None
        if broadcast_insert_axis == 0:
            # Explicit ``lw[tile_n][None, :]`` row-vector broadcast across M.
            return _matches_broadcast(
                aux_shape=aux_shape,
                aux_tensor_shape=aux_tensor_shape,
                aux_tensor_val=aux_tensor_val,
                index_list=index_list,
                carrier_tile_shape=carrier_tile_shape,
                carrier_tile_index_nodes=carrier_tile_index_nodes,
                carrier_global_shape=carrier_global_shape,
            )
        if broadcast_insert_axis == 1:
            # Explicit ``v[tile_m][:, None]`` column-vector broadcast across N.
            if (
                len(aux_tensor_shape) == 1
                and len(aux_shape) == 1
                and len(index_list) == 1
                and carrier_tile_index_nodes is not None
                and len(carrier_tile_index_nodes) == 2
                and index_list[0] is carrier_tile_index_nodes[0]
                and aux_shape[0] == carrier_tile_shape[0]
                and aux_tensor_val.stride(0) > 0
                and (
                    carrier_global_shape is None
                    or (
                        len(carrier_global_shape) == 2
                        and aux_tensor_shape[0] == carrier_global_shape[0]
                    )
                )
            ):
                return ("broadcast", 2)
        return None
    elif (
        carrier_tile_shape is not None
        and len(carrier_tile_shape) == 2
        and carrier_tile_index_nodes is not None
        and len(carrier_tile_index_nodes) == 3
    ):
        # Slice-tiled rank-3 output store (``out[tile_l.begin, tile_m, tile_n]``):
        # index 0 is the leading scalar batch index; [1:] are the (M, N) tile
        # axes. Recognize per-batch rowvec ``b3[tile_l.begin, tile_n]`` (2-D
        # tensor with contiguous trailing N axis) and normalize the global
        # shape to 2-D for shared rank-1/rank-2 auxiliaries (``b[tile_n]``).
        leading_idx_node = carrier_tile_index_nodes[0]
        carrier_tile_index_nodes = carrier_tile_index_nodes[1:]
        if (
            len(aux_tensor_shape) == 2
            and len(aux_shape) == 1
            and len(index_list) == 2
            and _same_leading_scalar_index(index_list[0], leading_idx_node)
            and index_list[1] is carrier_tile_index_nodes[1]
            and aux_shape[0] == carrier_tile_shape[1]
            and aux_tensor_val.stride(1) == 1
            and (
                carrier_global_shape is None
                or (
                    len(carrier_global_shape) == 3
                    and aux_tensor_shape[0] == carrier_global_shape[0]
                    and aux_tensor_shape[1] == carrier_global_shape[2]
                )
            )
        ):
            return ("broadcast", 1)
        if (
            len(aux_tensor_shape) == 3
            and len(aux_shape) == 2
            and len(index_list) == 3
            and _same_leading_scalar_index(index_list[0], leading_idx_node)
            and (
                carrier_global_shape is None
                or (
                    len(carrier_global_shape) == 3
                    and aux_tensor_shape[0] == carrier_global_shape[0]
                )
            )
        ):
            # Slice-tiled rank-3 exact aux (``aux[tile_l.begin, tile_m, tile_n]``):
            # strip the validated leading batch slice and match the trailing 2-D tile.
            aux_tensor_shape = aux_tensor_shape[1:]
            index_list = index_list[1:]
        if carrier_global_shape is not None:
            if len(carrier_global_shape) != 3:
                return None
            carrier_global_shape = carrier_global_shape[1:]

    # Defensive default when the caller cannot supply the carrier's
    # tile shape (e.g., chain entry point with unrecoverable meta).
    # Without the carrier shape we cannot disambiguate the broadcast
    # axis, so only the rank-2 exact form is accepted in this mode
    # — broadcast classification is gated on having a known carrier.
    # A unit leading axis is the ``(1, N)`` leading-broadcast form,
    # which is *not* an exact aux; reject it here so the defensive
    # path can never silently treat it as a full ``[M, N]`` tensor
    # (it falls to the loud-failure backstop instead).
    if carrier_tile_shape is None:
        if (
            len(aux_shape) == 2
            and len(aux_tensor_shape) == 2
            and aux_tensor_shape[0] != 1
        ):
            return ("exact", None)
        return None

    # The normalized collective MMA carrier is always the trailing (M, N) tile.
    if len(carrier_tile_shape) != 2:
        return None

    if _matches_stride0_scalar(
        aux_shape=aux_shape,
        aux_tensor_shape=aux_tensor_shape,
        aux_tensor_val=aux_tensor_val,
        index_list=index_list,
        carrier_tile_shape=carrier_tile_shape,
        carrier_tile_index_nodes=carrier_tile_index_nodes,
        carrier_global_shape=carrier_global_shape,
    ):
        return ("scalar", None)

    colvec = _matches_colvec_broadcast(
        aux_shape=aux_shape,
        aux_tensor_shape=aux_tensor_shape,
        aux_tensor_val=aux_tensor_val,
        index_list=index_list,
        carrier_tile_shape=carrier_tile_shape,
        carrier_tile_index_nodes=carrier_tile_index_nodes,
        carrier_global_shape=carrier_global_shape,
    )
    if colvec is not None:
        return colvec

    if _matches_exact(
        aux_shape=aux_shape,
        aux_tensor_shape=aux_tensor_shape,
        index_list=index_list,
        carrier_tile_shape=carrier_tile_shape,
        carrier_tile_index_nodes=carrier_tile_index_nodes,
        carrier_global_shape=carrier_global_shape,
    ):
        return ("exact", None)

    leading = _matches_leading_broadcast(
        aux_shape=aux_shape,
        aux_tensor_shape=aux_tensor_shape,
        aux_tensor_val=aux_tensor_val,
        index_list=index_list,
        carrier_tile_shape=carrier_tile_shape,
        carrier_tile_index_nodes=carrier_tile_index_nodes,
        carrier_global_shape=carrier_global_shape,
    )
    if leading is not None:
        return leading

    return _matches_broadcast(
        aux_shape=aux_shape,
        aux_tensor_shape=aux_tensor_shape,
        aux_tensor_val=aux_tensor_val,
        index_list=index_list,
        carrier_tile_shape=carrier_tile_shape,
        carrier_tile_index_nodes=carrier_tile_index_nodes,
        carrier_global_shape=carrier_global_shape,
    )


def _matches_stride0_scalar(
    *,
    aux_shape: tuple[object, ...],
    aux_tensor_shape: tuple[object, ...],
    aux_tensor_val: torch.Tensor,
    index_list: Sequence[object],
    carrier_tile_shape: tuple[object, ...],
    carrier_tile_index_nodes: tuple[torch.fx.Node, ...] | None,
    carrier_global_shape: tuple[object, ...] | None,
) -> bool:
    """Check whether a load reads a stride-0 broadcast of a single element
    (e.g. ``st.expand(N)[tile_n]`` or ``st.expand(M, N)[tile_m, tile_n]``).

    Every element lives at ``tensor.iterator`` (offset 0), so the load is a
    tile-uniform scalar like ``scale[()]`` and returns ``("scalar", None)``
    once its rank, index symbols, tile extents and global extents match the
    carrier (rejecting OOB or wrong-axis views).
    """
    strides = aux_tensor_val.stride()
    if (
        not strides
        or any(extent == 0 for extent in aux_tensor_val.shape)
        or not all(
            stride == 0 or extent == 1
            for stride, extent in zip(strides, aux_tensor_val.shape, strict=True)
        )
    ):
        return False
    if not any(stride == 0 for stride in strides):
        return False
    if carrier_tile_index_nodes is None or len(carrier_tile_index_nodes) != 2:
        return False
    if len(aux_tensor_shape) == 1 and len(aux_shape) == 1 and len(index_list) == 1:
        if index_list[0] is not carrier_tile_index_nodes[1]:
            return False
        if aux_shape[0] != carrier_tile_shape[1]:
            return False
        return carrier_global_shape is None or (
            len(carrier_global_shape) == 2
            and aux_tensor_shape[0] == carrier_global_shape[1]
        )
    if len(aux_tensor_shape) == 2 and len(aux_shape) == 2 and len(index_list) == 2:
        if any(
            idx is not expected
            for idx, expected in zip(index_list, carrier_tile_index_nodes, strict=True)
        ):
            return False
        if any(
            aux_dim != carrier_dim
            for aux_dim, carrier_dim in zip(aux_shape, carrier_tile_shape, strict=True)
        ):
            return False
        if carrier_global_shape is not None:
            if len(carrier_global_shape) != 2:
                return False
            if aux_tensor_shape[1] != carrier_global_shape[1]:
                return False
            if aux_tensor_shape[0] not in (1, carrier_global_shape[0]):
                return False
        return True
    return False


def _matches_broadcast(
    *,
    aux_shape: tuple[object, ...],
    aux_tensor_shape: tuple[object, ...],
    aux_tensor_val: torch.Tensor,
    index_list: Sequence[object],
    carrier_tile_shape: tuple[object, ...],
    carrier_tile_index_nodes: tuple[torch.fx.Node, ...] | None,
    carrier_global_shape: tuple[object, ...] | None,
) -> tuple[str, int] | None:
    """Check whether a load matches the rank-1 trailing-axis
    (rowvec) broadcast aux pattern, and return ``("broadcast", 1)``
    on success.

    The classifier intentionally restricts to the trailing axis
    only: a bare rank-1 operand on the RHS of a rank-2 carrier
    aligns to the last dimension under PyTorch broadcasting rules,
    so ``acc + bias[tile_m]`` is not a column-vector broadcast — it
    is a shape error (BM ≠ BN) or trailing-axis broadcast (BM == BN).
    Users wanting an explicit M-axis broadcast must write it
    explicitly: ``bias[tile_m][:, None]`` / ``.unsqueeze(-1)``
    (``cute_epilogue._column_vector_leaf_load``) or a host
    ``.unsqueeze(1).expand(m, n)`` view (``_matches_colvec_broadcast``).

    The splice site emits ``cute.make_layout((m, n),
    stride=(0, 1))`` with stride 1 hard-coded on the data axis,
    which is correct only when the underlying rank-1 tensor is
    contiguous (stride 1 on dim 0). Non-stride-1 broadcast aux
    is rejected loudly.

    When ``carrier_global_shape`` is provided, the rank-1 aux's
    extent must equal the output tensor's global size on the
    broadcast axis — not just the tile extent. The classifier
    matches the tile extent first (the ``aux[tile_n]`` user
    surface guarantees ``aux_extent == carrier_tile_shape[1]``);
    enforcing equality with ``carrier_global_shape[1]`` closes
    the gap where a smaller-than-global bias whose length happens
    to be divisible by the tile extent passes the tile check yet
    reads OOB at runtime.
    """
    # Accept both ``bias[tile_n]`` (shape ``(tile_n,)``, index ``[tile_n]``)
    # and ``bias[None, tile_n]`` (shape ``(1, tile_n)``, index ``[None, tile_n]``).
    if len(aux_tensor_shape) != 1:
        return None
    if len(aux_shape) == 1 and len(index_list) == 1:
        load_idx = index_list[0]
        aux_extent = aux_shape[0]
    elif (
        len(aux_shape) == 2
        and aux_shape[0] == 1
        and len(index_list) == 2
        and index_list[0] is None
    ):
        load_idx = index_list[1]
        aux_extent = aux_shape[1]
    else:
        return None
    if carrier_tile_index_nodes is None:
        # Broadcast classification is gated on knowing the carrier's
        # tile-id symbols so we can pin which axis the load broadcasts
        # along. Without that, the unpredicated splice could broadcast
        # the wrong axis silently — bail to the loud-failure backstop.
        return None
    if len(carrier_tile_index_nodes) != 2:
        return None
    if not isinstance(load_idx, torch.fx.Node):
        return None
    if aux_tensor_val.stride() != (1,):
        return None
    # Trailing-axis (rowvec) broadcast only — see docstring.
    axis = 1
    if load_idx is not carrier_tile_index_nodes[axis]:
        return None
    if aux_extent != carrier_tile_shape[axis]:
        return None
    if carrier_global_shape is not None:
        if len(carrier_global_shape) != 2:
            return None
        # The underlying rank-1 aux tensor's *total* length must
        # match the output's global axis size on the broadcast
        # axis. The earlier ``aux_extent == carrier_tile_shape``
        # check matches the per-load *tile* extent against the
        # carrier's tile shape; without the global-size check, an
        # aux smaller than the output axis whose length happens to
        # be divisible by the tile extent could pass classification
        # yet read OOB at runtime.
        if aux_tensor_shape[0] != carrier_global_shape[axis]:
            return None
    return ("broadcast", axis)


def _matches_leading_broadcast(
    *,
    aux_shape: tuple[object, ...],
    aux_tensor_shape: tuple[object, ...],
    aux_tensor_val: torch.Tensor,
    index_list: Sequence[object],
    carrier_tile_shape: tuple[object, ...],
    carrier_tile_index_nodes: tuple[torch.fx.Node, ...] | None,
    carrier_global_shape: tuple[object, ...] | None,
) -> tuple[str, int] | None:
    """Check whether a load matches the rank-2 leading-axis
    (column / M-axis) broadcast aux pattern, and return
    ``("broadcast", 0)`` on success.

    The accepted form is ``bias[tile_m, tile_n]`` where ``bias`` has
    shape ``(1, N)``: a unit leading axis that PyTorch broadcasts
    over every output row. Unlike the bare rank-1 trailing-axis form
    (``bias[tile_n]``), this is an *explicit* rank-2 index of an
    ``[1, N]`` tensor, so the broadcast direction is unambiguous —
    the user materialized the unit M axis themselves. The load result
    shape must equal the carrier tile shape dim-by-dim, both index
    symbols must be exactly ``carrier_tile_index_nodes`` in order,
    and the trailing extent must equal the output's global N.

    The splice site builds the same 2-D ``cute.make_layout((m, n),
    stride=(0, 1))`` view as the trailing-axis rowvec form: for a
    contiguous ``(1, N)`` tensor element ``(0, n)`` lives at offset
    ``n``, so stride ``(0, 1)`` over the ``.iterator`` makes every
    output row ``m`` read row 0. Non-contiguous-trailing aux is
    rejected loudly (the hard-coded stride 1 would otherwise be
    wrong).
    """
    if (
        len(aux_tensor_shape) != 2
        or len(aux_shape) != 2
        or len(index_list) != 2
        or len(carrier_tile_shape) != 2
    ):
        return None
    if aux_tensor_shape[0] != 1:
        return None
    if carrier_tile_index_nodes is None or len(carrier_tile_index_nodes) != 2:
        # The leading-broadcast splice is unpredicated; without the
        # carrier tile-id symbols we cannot confirm the load indexes
        # the carrier's own (m, n) tile, so bail to the loud-failure
        # backstop rather than broadcast a mismatched index silently.
        return None
    full_slice = slice(None, None, None)
    if index_list[0] == full_slice and index_list[1] is carrier_tile_index_nodes[1]:
        if aux_shape[0] != 1 or aux_shape[1] != carrier_tile_shape[1]:
            return None
    else:
        for idx, expected in zip(index_list, carrier_tile_index_nodes, strict=True):
            if idx is not expected:
                return None
        for aux_dim, carrier_dim in zip(aux_shape, carrier_tile_shape, strict=True):
            if aux_dim != carrier_dim:
                return None
    # Contiguous ``(1, N)`` so the stride-(0, 1) view's offset of
    # element (m, n) is exactly n. The trailing stride must be 1; the
    # leading stride is irrelevant (M extent is 1) but a contiguous
    # tensor reports stride (N, 1) — accept any leading stride.
    if aux_tensor_val.stride()[1] != 1:
        return None
    if carrier_global_shape is not None:
        if len(carrier_global_shape) != 2:
            return None
        # The aux's trailing extent must match the output's global N
        # so the per-tile slice never reads past the underlying row.
        if aux_tensor_shape[1] != carrier_global_shape[1]:
            return None
    return ("broadcast", 0)


def _matches_colvec_broadcast(
    *,
    aux_shape: tuple[object, ...],
    aux_tensor_shape: tuple[object, ...],
    aux_tensor_val: torch.Tensor,
    index_list: Sequence[object],
    carrier_tile_shape: tuple[object, ...],
    carrier_tile_index_nodes: tuple[torch.fx.Node, ...] | None,
    carrier_global_shape: tuple[object, ...] | None,
) -> tuple[str, int] | None:
    """Check whether a load is a per-row column-vector broadcast and
    return ``("broadcast", 2)`` on success.

    The accepted form is ``scale_a[tile_m, tile_n]`` where ``scale_a`` is a
    full ``(M, N)`` view with **stride 0 on the trailing (N) axis** — i.e. an
    ``unsqueeze(1).expand(M, N)`` of a per-row ``(M,)`` vector. Its value
    depends only on ``m``, so it is *uniform over each thread's N fragment*
    in the tcgen05 T2R epilogue. The splice therefore reads it as a single
    **scalar** per subtile (matching CUTLASS's ``sa = tTR_gSA[(0,0,0,s)]``)
    rather than a vector ``.load()``, avoiding a redundant N-wide read.

    This must be tried *before* ``_matches_exact`` (a stride-0-N aux still
    has the full ``(M, N)`` underlying shape, so the exact matcher would
    otherwise claim it and emit a vector read). A genuine 2-D residual has a
    non-zero trailing stride and falls through to ``_matches_exact``.
    """
    if (
        len(aux_tensor_shape) != 2
        or len(aux_shape) != 2
        or len(index_list) != 2
        or len(carrier_tile_shape) != 2
    ):
        return None
    if carrier_tile_index_nodes is None or len(carrier_tile_index_nodes) != 2:
        return None
    stride = aux_tensor_val.stride()
    if len(stride) != 2:
        return None
    # Form 1: ``scale_a[tile_m, :]`` over a ``(M, 1)`` tensor.
    if (
        aux_tensor_shape[1] == 1
        and index_list[0] is carrier_tile_index_nodes[0]
        and index_list[1] == slice(None)
        and aux_shape[0] == carrier_tile_shape[0]
        and aux_shape[1] == 1
        and stride[0] != 0
    ):
        if carrier_global_shape is not None and (
            len(carrier_global_shape) != 2
            or aux_tensor_shape[0] != carrier_global_shape[0]
        ):
            return None
        return ("broadcast", 2)
    # Form 2: ``scale_a[tile_m, tile_n]`` over an expanded ``(M, N)`` stride-(s0, 0) view.
    for idx, expected in zip(index_list, carrier_tile_index_nodes, strict=True):
        if idx is not expected:
            return None
    for aux_dim, carrier_dim in zip(aux_shape, carrier_tile_shape, strict=True):
        if aux_dim != carrier_dim:
            return None
    if carrier_global_shape is not None:
        if len(carrier_global_shape) != 2:
            return None
        if tuple(aux_tensor_shape) != tuple(carrier_global_shape):
            return None
    # Uniform over N (trailing stride 0) and varying over M (leading stride
    # non-zero) — the column-vector broadcast. A real (M, N) tensor has
    # trailing stride 1 and is left for the exact-shape matcher.
    if stride[1] != 0 or stride[0] == 0:
        return None
    return ("broadcast", 2)


def _matches_exact(
    *,
    aux_shape: tuple[object, ...],
    aux_tensor_shape: tuple[object, ...],
    index_list: Sequence[object],
    carrier_tile_shape: tuple[object, ...],
    carrier_tile_index_nodes: tuple[torch.fx.Node, ...] | None,
    carrier_global_shape: tuple[object, ...] | None,
) -> bool:
    """Check whether a load matches the exact-shape aux pattern:
    underlying tensor rank equals carrier rank, result shape equals
    carrier tile shape dim-by-dim, and the load's index list is
    exactly the carrier tile-id symbols (in order). When the
    classifier cannot recover the carrier tile-id symbols
    (``carrier_tile_index_nodes is None``), fall back to checking
    each entry of ``index_list`` is an FX symint node — used only
    for defensive paths that lose the tile-id walk.

    When ``carrier_global_shape`` is provided the underlying aux
    tensor's full shape must equal the global output shape
    dim-by-dim. Without this gate a ``(1, N)`` aux load whose
    per-tile result happens to match the carrier tile shape (the
    load slices ``bias[tile_m, tile_n]`` and broadcasts row 0 over
    M) would be wrongly accepted as a full ``[M, N]`` exact aux and
    the splice would ``local_tile`` past the unit M extent, reading
    OOB rows. The leading-broadcast classifier handles that ``(1,
    N)`` form separately.
    """
    rank = len(carrier_tile_shape)
    if (
        len(aux_shape) != rank
        or len(aux_tensor_shape) != rank
        or len(index_list) != rank
    ):
        return False
    for aux_dim, carrier_dim in zip(aux_shape, carrier_tile_shape, strict=True):
        if aux_dim != carrier_dim:
            return False
    if carrier_global_shape is not None:
        if len(carrier_global_shape) != rank:
            return False
        for aux_dim, global_dim in zip(
            aux_tensor_shape, carrier_global_shape, strict=True
        ):
            if aux_dim != global_dim:
                return False
    if carrier_tile_index_nodes is not None:
        if len(carrier_tile_index_nodes) != len(index_list):
            return False
        for idx, expected in zip(index_list, carrier_tile_index_nodes, strict=True):
            if idx is not expected:
                return False
    else:
        for idx in index_list:
            if not isinstance(idx, torch.fx.Node):
                return False
    return True


def walk_carrier_to_tcgen05_matmul(
    node: torch.fx.Node,
    target_fx_nodes: set[torch.fx.Node],
    inner_outputs_by_graph_id: dict[int, tuple[torch.fx.Node | None, ...]],
) -> torch.fx.Node | None:
    """Walk backward from ``node`` through identity-shape passthrough
    ops until we reach a node in ``target_fx_nodes``. Returns the
    matched matmul node, or ``None`` if a non-passthrough op is
    encountered before the matmul.

    Passthrough ops are ``_phi`` (taking ``args[1]`` — the loop body
    output, since for backward analysis ``args[0]`` is the initial
    value and never contains the matmul) and ``_new_var``, plus the
    same ``getitem(_for_loop, idx)`` subgraph hop as
    :func:`reach_tcgen05_matmul_anchors`.

    Caller passes the pre-built ``inner_outputs_by_graph_id`` so a
    classifier that walks multiple times in a single store-codegen
    call (one per chain step) does not rebuild the index.
    """
    from ...language import _tracing_ops

    visited: set[torch.fx.Node] = set()
    cur: torch.fx.Node | None = node
    while cur is not None:
        if cur in visited:
            return None
        visited.add(cur)
        if cur in target_fx_nodes:
            return cur
        if cur.op != "call_function":
            return None
        target = cur.target
        if target is _tracing_ops._phi:
            arg = cur.args[1] if len(cur.args) > 1 else None
            if not isinstance(arg, torch.fx.Node):
                return None
            cur = arg
            continue
        if target is _tracing_ops._new_var:
            arg = cur.args[0] if cur.args else None
            if not isinstance(arg, torch.fx.Node):
                return None
            cur = arg
            continue
        if target is operator.getitem:
            inner_out = _resolve_for_loop_getitem(cur, inner_outputs_by_graph_id)
            if inner_out is None:
                return None
            cur = inner_out
            continue
        return None
    return None
