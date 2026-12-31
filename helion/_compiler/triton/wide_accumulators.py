"""Add up in fp32 what a loop over K adds to an fp16 accumulator.

    acc = hl.zeros([tile_m, tile_n], dtype=torch.float16)
    for tile_k in hl.tile(k):
        acc = hl.dot(a[tile_m, tile_k], b[tile_k, tile_n], acc=acc)
    out[tile_m, tile_n] = acc

Eager adds the product up in fp32 and rounds the result once.  Triton adds it up in the
dtype of the accumulator, and an fp16 sum can overflow on the way to a result that fp16
holds.  So the loop carries the sum in fp32, and what reads it gets it rounded:

    acc = tl.full([_BLOCK_SIZE_0, _BLOCK_SIZE_1], 0.0, tl.float32)
    for offset_2 in tl.range(0, k, _BLOCK_SIZE_2):
        acc = tl.dot(..., acc=acc, out_dtype=tl.float32)
    tl.store(..., tl.cast(acc, tl.float16), ...)

This takes a kernel of just this form: its one matmul is in its one loop, over K, and
multiplies a loaded tile of each of two tensors.  The sum starts from a constant or a
loaded tile.  The program leaves the size of K's tile to the config, registers no tunable
or block size, and stores neither the factors nor the start before it loads them.  In
other forms an fp32 sum can be slower, or wrong where the fp16 one is right
(KNOWN_GAPS.md, 16-bit-sum-of-matmuls-rounded-on-the-way).
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING
from typing import cast

import torch

from ...language import _tracing_ops
from ...language import creation_ops
from ...language import matmul_ops
from ...language import memory_ops
from ...language._decorators import is_api_func
from ..compile_environment import CompileEnvironment
from ..compile_environment import FixedBlockSizeSource
from ..compile_environment import LoopSpecBlockSizeSource
from ..device_ir import ForLoopGraphInfo
from ..device_ir import _traced_expr
from ..device_ir import control_flow_calls
from ..device_ir_analysis import TENSOR_ROUTING_OPS
from ..fx_side_effects import is_impure_node
from ..host_function import HostFunction
from ..indexing_strategy import is_block_size_index
from ..loop_dependency_checker import launch_storage_ids
from ..loop_dependency_checker import memory_write_target
from ..loop_dependency_checker import target_tensor
from ..matmul_utils import matmul_operand_indices
from ..node_masking import METADATA_TARGETS
from ..node_masking import loop_carries
from ..variable_origin import GridOrigin

if TYPE_CHECKING:
    from torch.fx import Node

    from ..device_ir import DeviceIR

# The matmuls that take an accumulator, and where they have it.
_ACCUMULATORS: dict[object, int] = {
    matmul_ops.dot: 2,
    torch.ops.aten.addmm.default: 0,
    torch.ops.aten.baddbmm.default: 0,
}


def widen_accumulators(device_ir: DeviceIR) -> None:
    """Carry the sum of ``device_ir``'s loop over K in fp32, if the kernel has the form
    that this module describes."""
    graphs = device_ir.graphs
    bodies = [info for info in graphs if isinstance(info, ForLoopGraphInfo)]
    operands = matmul_operand_indices()
    matmuls = [n for info in graphs for n in info.graph.nodes if n.target in operands]
    spec = CompileEnvironment.current().config_spec
    if (
        len(graphs) != 2
        or len(bodies) != 1
        or len(matmuls) != 1
        # (The program could cut up the sum with them.)
        or spec.user_defined_tunables
        or any(size.registered_bounds is not None for size in spec.block_sizes)
    ):
        return
    (body,), (matmul,) = bodies, matmuls
    (root,) = (info.graph for info in graphs if info is not body)
    (loop,) = control_flow_calls(root)
    carries = loop_carries(loop, body.graph)
    if (
        len(carries) != 1
        or loop.args[3] != [carries[0].init]
        or matmul.target not in _ACCUMULATORS
        # (An ``out_dtype`` of fp16 asks for a product in fp16.)
        or (matmul.target is matmul_ops.dot and matmul.args[3] is not None)
    ):
        return
    (carry,) = carries
    start = carry.init
    fill = cast("Node", _copied(start))
    is_constant = fill.target is creation_ops.full and isinstance(
        fill.args[1], (int, float)
    )
    factors = [cast("Node", matmul.args[i]) for i in operands[matmul.target]]
    if (
        _copied(carry.update) is not matmul
        or _copied(matmul.args[_ACCUMULATORS[matmul.target]]) is not carry.placeholder
        or any(n.meta["val"].dtype != torch.float16 for n in (start, *factors))
        or not (is_constant or _is_loaded(start, loop))
        or not all(_is_loaded(factor, loop) for factor in factors)
        or not _is_over_all_of_k(loop, body, factors[0])
        or _has_second_readers(body, matmul)
    ):
        return
    sums = [carry.result, carry.phi]
    sums += [n for n in body.graph.nodes if _copied(n) in (carry.placeholder, matmul)]
    # (Another constant is rounded to fp16 first, as a loaded start is.)
    is_zeros = is_constant and start is fill and start.args[1] == 0
    if is_zeros and start.users.keys() == {loop, carry.phi}:
        start.update_arg(2, torch.float32)
        sums.append(start)
    else:
        wide = _converted(start, torch.float32)
        for reader in (loop, carry.phi):
            reader.replace_input_with(start, wide)
        body.node_args = [wide]
    for value in sums:
        value.meta["val"] = value.meta["val"].to(torch.float32)
    loop.meta["val"] = [carry.result.meta["val"]]
    rounded = _converted(carry.phi, torch.float16)
    carry.phi.replace_all_uses_with(rounded, lambda reader: reader is not rounded)


def _copied(value: object) -> object:
    """What ``value`` is a copy of."""
    while isinstance(value, torch.fx.Node) and value.target is _tracing_ops._new_var:
        value = value.args[0]
    return value


def _nodes_ahead(node: Node) -> list[Node]:
    return list(itertools.takewhile(lambda other: other is not node, node.graph.nodes))


def _is_loaded(value: Node, loop: Node) -> bool:
    """Whether ``value``, in the body of ``loop`` or ahead of it, is a tile of a tensor,
    as it is or transposed, that the program has not stored itself.  (The config can have
    a part in what it stores.)"""
    # (The operands of an ``hl.dot`` are masked past their tensors.)
    while value.target in (
        _tracing_ops._new_var,
        _tracing_ops._mask_to,
        torch.ops.aten.permute.default,
    ):
        value = cast("Node", value.args[0])
    if value.target is not memory_ops.load:
        return False
    tensor, index, extra_mask, _policy = value.args
    ahead = (
        _nodes_ahead(value)
        if value.graph is loop.graph
        else [*_nodes_ahead(loop), *value.graph.nodes]
    )
    return (
        # (A stack of tensors is a pair of a tensor and its pointers.)
        isinstance(tensor, torch.fx.Node)
        and extra_mask is None
        and all(
            i == slice(None)
            or is_block_size_index(i.meta["val"] if isinstance(i, torch.fx.Node) else i)
            or _is_given(i)
            for i in cast("list[object]", index)
        )
        and not any(_may_write_to(node, tensor.meta["val"]) for node in ahead)
    )


def _may_write_to(node: Node, tensor: torch.Tensor) -> bool:
    """Whether ``node`` may write to ``tensor``.  Of Helion's ops with an effect, only a
    store and an atomic say where they write: raw Triton, inline assembly or a remote copy
    can load an address and write there.  (An ATen op changes only what it is given, which
    is no tensor of the host in a loop.)"""
    if (
        not is_api_func(node.target)
        or not is_impure_node(node, impure_random=False)
        or node.target in TENSOR_ROUTING_OPS
    ):
        return False
    env = CompileEnvironment.current()
    written = target_tensor(memory_write_target(node))
    return (
        # (What a device pointer leads to is not known, and neither is what a tensor holds
        # once the host code has pointed one at another storage, or may have.)
        written is None
        or env.host_changed_tensor_storage
        or env.host_calls_opaque_code
        or not launch_storage_ids(written).isdisjoint(launch_storage_ids(tensor))
    )


def _is_given(number: object) -> bool:
    """Whether the config has no part in ``number``, as it has in the ``begin`` of a tile
    whose size it picks: it could cut up the sum with that."""
    env = CompileEnvironment.current()
    origins = HostFunction.current().expr_to_origin
    expr = _traced_expr(number)
    if expr is None:
        return False
    for symbol in expr.free_symbols - env.shape_env.var_to_sources.keys():
        origin = origins[symbol].origin if symbol in origins else None
        if not isinstance(origin, GridOrigin):
            return False
        size = env.block_sizes[origin.block_id].block_size_source
        if not isinstance(size, FixedBlockSizeSource) or not _is_given(size.value):
            return False
    return True


def _is_over_all_of_k(loop: Node, body: ForLoopGraphInfo, factor: Node) -> bool:
    """Whether ``loop`` runs over the K of ``factor``, and eager in one pass: the program
    gives its tile no size, and the config has no part in its bounds."""
    if len(body.block_ids) != 1:
        return False
    (k,) = body.block_ids
    env = CompileEnvironment.current()
    begins, ends = cast("list[list[object]]", loop.args[1:3])
    return (
        env.get_block_id(factor.meta["val"].shape[-1]) == k
        and isinstance(env.block_sizes[k].block_size_source, LoopSpecBlockSizeSource)
        and all(map(_is_given, (*begins, *ends)))
    )


def _has_second_readers(body: ForLoopGraphInfo, matmul: Node) -> bool:
    """Whether the loop reads twice what ``matmul`` reads or gives.

    If a load has a second reader, such as the mask of a prefetch, Triton can give the
    matmul the elements of another pass
    (KNOWN_GAPS.md, triton-reads-another-pass-beside-an-fp32-sum)."""
    nodes = list(body.graph.nodes)
    of_matmul = {node for node in nodes if _copied(node) is matmul}
    for node in reversed(nodes):
        if not of_matmul.isdisjoint(node.users):
            of_matmul.add(node)
    for node in of_matmul:
        readers = [
            user
            for user in node.users
            if user.target not in METADATA_TARGETS
            # (A prefetch of a tensor reads none of its elements.)
            and not (user.target is memory_ops.prefetch and user.args[0] is node)
        ]
        if isinstance(node.meta.get("val"), torch.Tensor) and len(readers) > 1:
            return True
    return False


def _converted(value: Node, dtype: torch.dtype) -> Node:
    """``value`` converted to ``dtype``, right behind it."""
    with value.graph.inserting_after(value):
        node = value.graph.call_function(
            torch.ops.prims.convert_element_type.default, (value, dtype)
        )
    node.meta = {
        key: value.meta[key] for key in ("location", "stack_trace") if key in value.meta
    }
    node.meta["val"] = value.meta["val"].to(dtype)
    return node
