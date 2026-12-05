"""Packed provenance of a complete E4M3 / E8M0 ``hl.dot_scaled`` under a batch.

``scaled_contraction`` recognizes the NVFP4 contraction from its explicit
scaled sum, because the language has no operation for it. MXFP8 has one:
``hl.dot_scaled(a, sa, "e4m3", w.T, sw, "e4m3")``. This module gives that
operation the provenance record the batched native consumer plans from
(``block_scaled_mma``), for the source form

    e = batch.begin
    g = hl.arange(groups)
    left = sa[e, atom(m.index[:, None], g[None, :])]
    right = sw[e, atom(n.index[:, None], g[None, :])]
    acc = hl.dot_scaled(a[e, m, :], left, "e4m3", w[e, n, :].T, right, "e4m3")

Both data operands are K-contiguous E4M3 rows taken over their whole K
extent, and each scale is one E8M0 byte per row and 32-element K group,
gathered by integer arithmetic on the row and group coordinates. As for
NVFP4, a recipe holds integer coordinates and metadata constants only: no
memory indirection, predicate or opaque call becomes a native address. The
planner renders the recipes and proves the layouts; nothing is decided here
beyond the shape of the operation.

The right operand may instead be read along its leading matrix axis,

    acc = hl.dot_scaled(a[e, m, :], left, "e4m3", w[e, :, n], right, "e4m3")

which contracts the rows of ``w[e]`` and keeps its columns: the input
gradient of the layer whose forward contraction is ``w[e, n, :].T``, from the
same weight bytes. Its scales are still one byte per output column ``n`` and
32-element K group (``ScaledDot.rhs_k_leading``).

The operands and their scales may also be loaded under one mask of the K
axis that keeps the K blocks in front of a device bound of the batch
(``block_scaled_k_prefix``, ``ScaledDot.k_mask``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from ...language import memory_ops
from ...language import view_ops
from ...language.matmul_ops import dot_scaled
from ..compile_environment import CompileEnvironment
from ..mxfp8 import unmask_zero_operand
from .block_scaled_config import extent_hint
from .block_scaled_k_prefix import k_prefix_block
from .block_scaled_k_prefix import same_k_prefix
from .block_scaled_provenance import IntegerRecipe
from .block_scaled_provenance import PackedOperand
from .block_scaled_provenance import _plain_load
from .block_scaled_provenance import index_dimensions
from .block_scaled_provenance import integer_recipe
from .block_scaled_provenance import packed_subscript_coordinate
from .block_scaled_window_program import match_window_program

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch.fx import Node

    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo
    from ..host_function import HostFunction

# Capability marker. Kernels outside this repository read it by module and
# name before they write a body in the form this module recognizes, and take
# another path when it is missing or is not the value they were written for
# (1). A form or operand contract that stops serving such a body needs a new
# value, not a silent change
# (test_capability_marker_keeps_its_module_name_and_value).
BLOCK_SCALED_BATCHED_DOT_ABI = 1
# The same contract for the right operand read along its leading matrix axis
# (``w[e, :, n]``, ``ScaledDot.rhs_k_leading``).
BLOCK_SCALED_LEADING_RHS_ABI = 1
# Two CTAs a tile (``cute_scaled_cluster_m=2``) for that operand and for a
# contraction-axis prefix (``block_scaled_k_prefix``), on whole tile pairs as
# for the K-contiguous form.
BLOCK_SCALED_PAIRED_FORMS_ABI = 1

# Logical K elements per E8M0 scale, and the stand-in axis of the group
# coordinate (no tile owns the K groups of a whole-K contraction).
GROUP_ELEMENTS = 32
GROUP_AXIS = -1
_SCALE_DTYPES = (torch.uint8, torch.float8_e8m0fnu)


@dataclass(frozen=True)
class ScaledDot:
    """One whole-K E4M3 contraction: ``node`` is its FP32 result.

    An operand's ``byte_indices`` holds one entry, the recipes of the data
    subscripts in front of the full K slice; ``scale_indices`` are those of
    every scale subscript, the K group as a ``range`` coordinate.
    """

    node: Node
    lhs: PackedOperand
    rhs: PackedOperand
    # The right operand is ``w[e, :, n]``: K is the leading axis of each
    # batch's matrix and the output column its contiguous one.
    rhs_k_leading: bool = False
    # Both data operands are loaded under this test of the K axis, broadcast
    # over their rows, and their scales under the same test of the scale
    # groups (``block_scaled_k_prefix``); None for plain loads.
    k_mask: Node | None = None


def _row_major(
    node: object, *, k_leading: bool = False
) -> tuple[Node, list[object], Node | None] | None:
    """An E4M3 load over the complete K axis, its other subscripts and the
    test of the K axis it is masked by (None for a plain load): K is the last
    subscript, or with ``k_leading`` the one in front of the row tile."""
    load = unmask_zero_operand(node)
    if (
        not isinstance(load, torch.fx.Node)
        or load.target is not memory_ops.load
        or len(load.args) != 4
        or load.args[3] is not None
        or load.kwargs
        or not isinstance(load.args[0], torch.fx.Node)
    ):
        return None
    tensor = load.args[0].meta.get("val")
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float8_e4m3fn:
        return None
    indices = load.args[1]
    if not isinstance(indices, (list, tuple)) or len(indices) < 2:
        return None
    position = len(indices) - (2 if k_leading else 1)
    if indices[position] != slice(None):
        return None
    test = None
    mask = load.args[2]
    if mask is not None:
        # One value per K element, broadcast over the operand's rows.
        if (
            not isinstance(mask, torch.fx.Node)
            or mask.target is not view_ops.subscript
            or len(mask.args) != 2
            or mask.kwargs
            or mask.args[1]
            != ([slice(None), None] if k_leading else [None, slice(None)])
            or not isinstance(mask.args[0], torch.fx.Node)
        ):
            return None
        test = mask.args[0]
    return load, [index for at, index in enumerate(indices) if at != position], test


def _scale_load(scale: object, k_test: Node | None) -> Node | None:
    """The gathered scale bytes of an operand: a plain load, or under the K
    test of the data the same test of the scale groups, broadcast over the
    rows."""
    if k_test is None:
        return next(
            (
                load
                for dtype in _SCALE_DTYPES
                if (load := _plain_load(scale, dtype)) is not None
            ),
            None,
        )
    if (
        not isinstance(scale, torch.fx.Node)
        or scale.target is not memory_ops.load
        or len(scale.args) != 4
        or scale.args[3] is not None
        or scale.kwargs
        or not isinstance(scale.args[0], torch.fx.Node)
    ):
        return None
    tensor = scale.args[0].meta.get("val")
    mask = scale.args[2]
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.dtype not in _SCALE_DTYPES
        or not isinstance(mask, torch.fx.Node)
        or mask.target is not view_ops.subscript
        or len(mask.args) != 2
        or mask.kwargs
        or mask.args[1] != [None, slice(None)]
        or not same_k_prefix(k_test, mask.args[0])
    ):
        return None
    return scale


def _gathered_axes(
    subscripts: Sequence[object], env: CompileEnvironment
) -> tuple[frozenset[tuple[str, int]], ...] | None:
    """The coordinates along each dimension of a tile gathered with index
    tensors, which broadcast into its shape; a scalar subscript adds no
    dimension. None where a subscript is a tile's own slice, which a gather
    does not place by broadcast."""
    axes: tuple[frozenset[tuple[str, int]], ...] = ()
    for item in subscripts:
        value = item.meta.get("val") if isinstance(item, torch.fx.Node) else item
        if isinstance(value, torch.Tensor):
            index = index_dimensions(item, env, ranges=True)
            if index is None:
                return None
            rank = max(len(axes), len(index))
            padded = [
                (frozenset(),) * (rank - len(side)) + side for side in (axes, index)
            ]
            axes = tuple(a | b for a, b in zip(*padded, strict=True))
        elif type(value) is not int:
            coordinate = packed_subscript_coordinate(item, env)
            if coordinate is None or coordinate.operation == "coordinate":
                return None
    return axes


def _operand(
    data: object, scale: object, env: CompileEnvironment, *, k_leading: bool = False
) -> tuple[PackedOperand, Node | None] | None:
    loaded = _row_major(data, k_leading=k_leading)
    if loaded is None:
        return None
    load, leading, k_test = loaded
    scale_load = _scale_load(scale, k_test)
    if scale_load is None:
        return None
    tensor = load.args[0].meta["val"]  # pyrefly: ignore [missing-attribute]
    scales = scale_load.args[0].meta["val"]  # pyrefly: ignore [missing-attribute]
    scale_subscripts = scale_load.args[1]
    scale_value = scale_load.meta.get("val")
    if (
        tensor.ndim != len(leading) + 1
        or not isinstance(scale_subscripts, (list, tuple))
        or len(scale_subscripts) != scales.ndim
        or not isinstance(scale_value, torch.Tensor)
        or scale_value.ndim != 2
    ):
        return None
    data_recipes = [integer_recipe(index, env, subscript=True) for index in leading]
    scale_recipes = [
        integer_recipe(index, env, subscript=True, ranges=True)
        for index in scale_subscripts
    ]
    if any(recipe is None for recipe in (*data_recipes, *scale_recipes)):
        return None
    row = data_recipes[-1]
    if (
        row is None
        or row.operation != "coordinate"
        or row.operands
        or not isinstance(row.value, int)
    ):
        return None
    # The recipes are formulas over the coordinates. Which axis of the scale
    # tile each coordinate counts along is a fact of the index tensors alone:
    # the operation takes the rows along the first and the groups along the
    # second.
    axes = _gathered_axes(scale_subscripts, env)
    if (
        axes is None
        or len(axes) != 2
        or not axes[0] <= {("coordinate", row.value)}
        or any(kind != "range" for kind, _ in axes[1])
    ):
        return None
    operand = PackedOperand(
        tensor=tensor,
        scale=scales,
        byte_indices=(tuple(r for r in data_recipes if r is not None),),
        scale_indices=tuple(r for r in scale_recipes if r is not None),
        row_axis=row.value,
    )
    return operand, k_test


def match_scaled_dot(graphs: Sequence[GraphInfo], ir: DeviceIR) -> ScaledDot | None:
    """The single root's only ``dot_scaled``, when it is a whole-K E4M3
    contraction of two row-major operands with gathered scale bytes."""
    if len(ir.root_ids) != 1 or len(ir.phases) != 1:
        return None
    dots = [
        node
        for info in graphs
        for node in info.graph.find_nodes(op="call_function", target=dot_scaled)
    ]
    root = graphs[ir.root_ids[0]]
    if len(dots) != 1 or dots[0].graph is not root.graph:
        return None
    dot = dots[0]
    if (
        len(dot.args) != 8
        or dot.kwargs
        or dot.args[2] != "e4m3"
        or dot.args[5] != "e4m3"
        or dot.args[6] is not None
        or dot.args[7] not in (None, torch.float32)
        or dot.meta["val"].dtype != torch.float32
    ):
        return None
    rhs = unmask_zero_operand(dot.args[3])
    if not isinstance(rhs, torch.fx.Node):
        return None
    # ``w[e, n, :].T`` reads K-contiguous rows; a plain ``w[e, :, n]`` reads
    # the same kind of matrix along its leading axis.
    transposed = rhs.target is torch.ops.aten.permute.default
    if transposed and (rhs.args[1:] != ([1, 0],) or rhs.kwargs):
        return None
    env = CompileEnvironment.current()
    lhs_operand = _operand(dot.args[0], dot.args[1], env)
    rhs_operand = _operand(
        rhs.args[0] if transposed else rhs,
        dot.args[4],
        env,
        k_leading=not transposed,
    )
    if (
        lhs_operand is None
        or rhs_operand is None
        or lhs_operand[0].row_axis == rhs_operand[0].row_axis
        # Both plain, or both under the same test of the K axis: a mask on
        # one side alone would leave the other side's blocks to be read.
        or lhs_operand[1] is not rhs_operand[1]
    ):
        return None
    return ScaledDot(
        dot,
        lhs_operand[0],
        rhs_operand[0],
        rhs_k_leading=not transposed,
        k_mask=lhs_operand[1],
    )


def group_coordinate(recipe: IntegerRecipe, groups: int) -> IntegerRecipe | None:
    """``recipe`` with every ``range(groups)`` named as the group coordinate;
    None when it counts another extent."""
    # ``integer_recipe`` gives every use of a node the one recipe object:
    # each is rewritten once, and the result shares what the source shares.
    memo: dict[int, IntegerRecipe | None] = {}

    def rewrite(part: IntegerRecipe) -> IntegerRecipe | None:
        key = id(part)
        if key in memo:
            return memo[key]
        if part.operation == "range":
            result = (
                IntegerRecipe("coordinate", value=GROUP_AXIS, bits=part.bits)
                if part.value == groups
                else None
            )
        else:
            operands = tuple(rewrite(operand) for operand in part.operands)
            result = (
                None
                if any(operand is None for operand in operands)
                else IntegerRecipe(
                    part.operation,
                    tuple(operand for operand in operands if operand is not None),
                    part.value,
                    part.bits,
                )
            )
        memo[key] = result
        return result

    return rewrite(recipe)


def expose_scaled_dot(device_ir: DeviceIR) -> bool:
    """Open the native search choice for a batched whole-K MXFP8 contraction.

    Only where a batch is offered (``block_scaled_mma.batch_offered``: the
    kernel holds no statement with an effect beside the contraction's own
    stores); any other kernel is bound as without this form. Beyond that
    only the shape of the operation is known here. Lowering still proves the
    batch index of every operand, the scale layout, the store and its bounds.
    """
    env = CompileEnvironment.current()
    spec = env.config_spec
    if (
        env.backend_name != "cute"
        or spec.cute_scaled_mma_available
        or len(device_ir.root_ids) != 1
        or len(device_ir.grid_block_ids) != 1
    ):
        return False
    match = match_scaled_dot(device_ir.graphs, device_ir)
    if match is None:
        return False
    axes = tuple(env.canonical_block_id(axis) for axis in device_ir.grid_block_ids[0])
    stores = device_ir.graphs[device_ir.root_ids[0]].graph.find_nodes(
        op="call_function", target=memory_ops.store
    )
    if len(axes) != 3 or axes[1:] != (match.lhs.row_axis, match.rhs.row_axis):
        return False
    # ``block_scaled_mma`` imports this module: the rule is imported at
    # the call.
    from .block_scaled_mma import batch_offered

    program = match_window_program(list(stores), env)
    if not batch_offered(device_ir, env, window_program=program is not None):
        return False
    block = 0
    if match.k_mask is not None:
        # The consumer's K tiles are whole 128-element scale chunks.
        parsed = k_prefix_block(match.k_mask)
        if parsed is None or parsed[0] % 128:
            return False
        block = parsed[0]
    spec.cute_scaled_mma_available = True
    spec.tcgen05.batched_scaled_offered = True
    spec.tcgen05.batched_mxfp8_available = True
    spec.tcgen05.batched_mxfp8_leading_rhs = match.rhs_k_leading
    spec.tcgen05.batched_mxfp8_k_block = block
    # A store through one index: the flat destination of rows behind a
    # device offset, which no pool of workers reads.
    spec.tcgen05.batched_mxfp8_flat_store = any(
        isinstance(store.args[1], (list, tuple)) and len(store.args[1]) == 1
        for store in stores
    )
    spec.tcgen05.gate_window = program.window if program is not None else 0
    return True


def batched_dot_row_operand(host: HostFunction) -> str | None:
    """The host name of the tensor the exposed contraction loads its row
    operand from, as the dependency analysis names the tensor of an access;
    None where the kernel is not one contraction or the tensor has no name."""
    device_ir = host.device_ir
    if len(device_ir.root_ids) != 1:
        return None
    dots = device_ir.graphs[device_ir.root_ids[0]].graph.find_nodes(
        op="call_function", target=dot_scaled
    )
    loaded = _row_major(dots[0].args[0]) if len(dots) == 1 else None
    if loaded is None:
        return None
    fake = loaded[0].args[0].meta["val"]  # pyrefly: ignore [missing-attribute]
    # An SSA copy stands for its source; an ambiguous join has no name.
    tensor = host.compiler_state.ssa_source(fake)
    origin = None if tensor is None else host.tensor_to_origin.get(tensor)
    return None if origin is None else origin.root_rw_name()


def row_operand_base_is_aligned(
    env: CompileEnvironment, host: HostFunction, name: str | None
) -> bool:
    """Whether the binding's key holds the tensor ``host`` names ``name``
    (``batched_dot_row_operand``) to a base at a 16-byte boundary: the
    pointer residue of the argument that owns it, which the key of every
    CuTe binding records for an input of a packet dtype
    (``register_persistent_vec_alignment_specializations``), so a call
    whose operand starts elsewhere is another binding. Read as a seed
    heuristic reads it, ahead of the binding's snapshot of the residues
    (``base_aligned_for_seed``). False where no such fact is at hand (an
    operand no single argument owns, an outer trace's placeholder)."""
    from .flat_gather_lane import base_aligned_for_seed

    tensors = [
        tensor
        for tensor, origin in host.tensor_to_origin.items()
        if origin.root_rw_name() == name
    ]
    return bool(tensors) and all(
        base_aligned_for_seed(env, tensor, 16) for tensor in tensors
    )


def batched_dot_shape(
    env: CompileEnvironment, device_ir: DeviceIR, *, allow_static: bool = False
) -> tuple[int, int, int, int] | None:
    """Batches, rows, columns and K of the exposed contraction, resolved from
    this binding's guarded inputs: the extents a search start may rely on.

    ``expose_scaled_dot`` proved the operation's shape while the binding was
    compiled; a heuristic runs outside that context, so only extents are
    read here. ``allow_static`` also reads the literal extents of a
    static-shape program before its binding keys the input metadata
    (``batched_projection_shape``).
    """
    spec = env.config_spec
    grid = spec.kernel_grid_fact
    exact = env.exact_input_metadata_holds()
    if (
        not spec.tcgen05.batched_mxfp8_available
        or not (exact or (allow_static and env.settings.static_shapes))
        or grid is None
        or len(spec.matmul_facts) != 1
        or len(device_ir.root_ids) != 1
    ):
        return None
    fact = spec.matmul_facts[0]
    dots = device_ir.graphs[device_ir.root_ids[0]].graph.find_nodes(
        op="call_function", target=dot_scaled
    )
    if len(dots) != 1 or fact.m_block_id is None or fact.n_block_id is None:
        return None
    loaded = _row_major(dots[0].args[0])
    if loaded is None:
        return None
    tensor = loaded[0].args[0].meta["val"]  # pyrefly: ignore [missing-attribute]
    blocks = [
        env.block_sizes[axis]
        for axis in (grid.roots[0].block_ids[0], fact.m_block_id, fact.n_block_id)
    ]
    # A bound that is a device value (``hl.tile(count_tensor)``) leaves its
    # block without a size: such a grid has no extents to resolve.
    if not all(isinstance(block.size, (int, torch.SymInt)) for block in blocks):
        return None
    batches, m, n = (extent_hint(env, block.numel, exact=exact) for block in blocks)
    k = extent_hint(env, tensor.shape[-1], exact=exact)
    if (
        batches is None
        or not 1 < batches <= 65535
        or m is None
        or m <= 1
        or n is None
        or n <= 0
        or n % 128
        or k is None
        or k <= 0
        or k % 128
    ):
        return None
    return batches, m, n, k
