"""Partition a loop-carried tensor into independent static SSA values."""

from __future__ import annotations

import dataclasses
import operator
from typing import TYPE_CHECKING
from typing import Callable
from typing import NamedTuple
from typing import cast

import torch

from ...language import _tracing_ops
from ...language import memory_ops
from ..device_ir import ForLoopGraphInfo
from ..fx_side_effects import is_impure_node

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence

    from ..compile_environment import BlockSizeInfo
    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR
    from ._fx_slicing import SlicePlan
    from ._fx_slicing import StorePlan

from ._fx_slicing import analyze_slice
from ._fx_slicing import analyze_store
from ._fx_slicing import can_slice_elementwise_step
from ._fx_slicing import concrete_int
from ._fx_slicing import copy_node_meta
from ._fx_slicing import loads_safe_to_relocate_to
from ._fx_slicing import node_tensor_val
from ._fx_slicing import replace_shape_dim


class PostLoopSlicedStore(NamedTuple):
    """A sliceable post-loop ``memory_ops.store`` fed by a split carry output."""

    source_node: torch.fx.Node
    store: StorePlan


@dataclasses.dataclass(frozen=True)
class ForLoopCarry:
    """One unambiguous input/output pairing, valid until the loop is rewritten."""

    loop: torch.fx.Node
    body: ForLoopGraphInfo
    output: torch.fx.Node
    arg_idx: int
    slot_idx: int
    initial: torch.fx.Node
    placeholder: torch.fx.Node
    update: torch.fx.Node
    getitems: tuple[torch.fx.Node, ...]
    phis: tuple[torch.fx.Node, ...]

    def replace(
        self, initials: Sequence[torch.fx.Node], updates: Sequence[torch.fx.Node]
    ) -> None:
        """Splice inputs and outputs at their respective indices and shift later results."""
        args = list(cast("Sequence[torch.fx.Node]", self.loop.args[3]))
        results = list(cast("Sequence[torch.fx.Node]", self.output.args[0]))
        assert args[self.arg_idx] is self.initial
        assert results[self.slot_idx] is self.update
        args[self.arg_idx : self.arg_idx + 1] = initials
        results[self.slot_idx : self.slot_idx + 1] = updates
        self.output.args = (results,)
        self.loop.update_arg(3, args)
        self.loop.meta["val"] = [n.meta.get("val") for n in results]
        self.body.node_args = args
        for user in list(self.loop.users):
            index = user.args[1]
            assert isinstance(index, int)
            if index > self.slot_idx:
                user.update_arg(1, index + len(updates) - 1)


@dataclasses.dataclass(frozen=True)
class ForLoopCarrySlotInterface:
    """Validated parent/body interface for splitting one 2D ``_for_loop`` carry slot."""

    carry: ForLoopCarry
    axis: int
    full_d: int
    initial: SlicePlan
    s_var: torch.fx.Node
    s_roots: frozenset[torch.fx.Node]
    sym_size_users: tuple[torch.fx.Node, ...]
    post_loop_stores: tuple[PostLoopSlicedStore, ...]


def iter_for_loops(
    device_ir: DeviceIR, graph: torch.fx.Graph
) -> Iterator[tuple[torch.fx.Node, ForLoopGraphInfo]]:
    for node in graph.nodes:
        if node.op == "call_function" and _tracing_ops.is_for_loop_target(node.target):
            body = device_ir.graphs[cast("int", node.args[0])]
            if isinstance(body, ForLoopGraphInfo):
                yield node, body


def iter_for_loop_carries(
    loop_node: torch.fx.Node, body_info: ForLoopGraphInfo
) -> list[ForLoopCarry]:
    """Pair results with inputs via phi, not position when read-only captures exist.

    Unlike masking's loop_carries, splitting requires unique initial arguments
    and updates, and can also handle direct getitems without a phi.
    """
    body_graph = body_info.graph
    if len(loop_node.args) < 4 or not isinstance(loop_node.args[3], (list, tuple)):
        return []
    input_args = list(cast("Sequence[torch.fx.Node]", loop_node.args[3]))
    placeholders = [n for n in body_graph.nodes if n.op == "placeholder"]
    output_node = next(
        (n for n in reversed(body_graph.nodes) if n.op == "output"), None
    )
    if output_node is None or len(placeholders) != len(input_args):
        return []
    if not output_node.args or not isinstance(output_node.args[0], (list, tuple)):
        return []
    ret_list = list(cast("Sequence[torch.fx.Node]", output_node.args[0]))

    getitems: dict[int, list[torch.fx.Node]] = {}
    for user in loop_node.users:
        if not (
            user.op == "call_function"
            and user.target is operator.getitem
            and len(user.args) == 2
            and isinstance(user.args[1], int)
            and 0 <= user.args[1] < len(ret_list)
        ):
            return []
        getitems.setdefault(user.args[1], []).append(user)

    result: list[ForLoopCarry] = []
    for slot_idx, ret_node in enumerate(ret_list):
        if ret_list.count(ret_node) != 1:
            continue
        items = tuple(getitems.get(slot_idx, ()))
        phis = tuple(
            phi
            for item in items
            for phi in item.users
            if phi.op == "call_function"
            and phi.target is _tracing_ops._phi
            and len(phi.args) == 2
            and phi.args[1] is item
            and isinstance(phi.args[0], torch.fx.Node)
        )
        if phis:
            inits = {cast("torch.fx.Node", phi.args[0]) for phi in phis}
            if len(inits) != 1:
                continue
            init_node = next(iter(inits))
            matching = [i for i, a in enumerate(input_args) if a is init_node]
            if len(matching) != 1:
                continue
            arg_idx = matching[0]
        elif len(input_args) == len(ret_list):
            arg_idx = slot_idx
            init_node = input_args[arg_idx]
        else:
            continue
        result.append(
            ForLoopCarry(
                loop=loop_node,
                body=body_info,
                output=output_node,
                arg_idx=arg_idx,
                slot_idx=slot_idx,
                initial=init_node,
                placeholder=placeholders[arg_idx],
                update=ret_node,
                getitems=items,
                phis=phis,
            )
        )
    return result


def analyze_for_loop_carry_slot(
    env: CompileEnvironment,
    carry: ForLoopCarry,
    axis: int,
    full_d: int,
) -> ForLoopCarrySlotInterface | None:
    """Validate the parent and body uses of a carry for a particular slice axis."""
    parent_graph = carry.loop.graph
    ph = carry.placeholder
    ph_val = node_tensor_val(ph)
    if ph_val is None or ph_val.ndim != 2:
        return None
    if concrete_int(env, ph_val.size(axis)) != full_d:
        return None
    initial = analyze_slice(env, carry.initial, axis, full_d)
    if initial is None:
        return None

    def _collect_post_loop_stores(
        root: torch.fx.Node, out_stores: list[PostLoopSlicedStore]
    ) -> bool:
        seen: set[torch.fx.Node] = {root}
        queue: list[torch.fx.Node] = [root]
        while queue:
            cur = queue.pop()
            for u in cur.users:
                if u.op != "call_function":
                    return False
                if (
                    u.target is memory_ops.store
                    and len(u.args) >= 3
                    and u.args[2] is cur
                ):
                    store = analyze_store(env, u, axis, full_d, {root})
                    if store is None or not loads_safe_to_relocate_to(
                        parent_graph, store.value.loads, u, set()
                    ):
                        return False
                    out_stores.append(PostLoopSlicedStore(root, store))
                elif can_slice_elementwise_step(env, u, axis, full_d, seen):
                    if u not in seen:
                        seen.add(u)
                        queue.append(u)
                else:
                    return False
        return True

    post_loop_stores: list[PostLoopSlicedStore] = []
    for phi in carry.phis:
        if not _collect_post_loop_stores(phi, post_loop_stores):
            return None
    for item in carry.getitems:
        if any(user not in carry.phis for user in item.users):
            if not _collect_post_loop_stores(item, post_loop_stores):
                return None

    sym_size_users: list[torch.fx.Node] = []
    new_var_node: torch.fx.Node | None = None
    other_ph_users: list[torch.fx.Node] = []
    for u in ph.users:
        if (
            u.op == "call_function"
            and u.target is torch.ops.aten.sym_size.int
            and len(u.args) == 2
            and u.args[1] == (1 - axis)
        ):
            sym_size_users.append(u)
        elif u.op == "call_function" and u.target is _tracing_ops._new_var:
            if new_var_node is not None:
                return None
            new_var_node = u
        else:
            other_ph_users.append(u)
    if new_var_node is not None and other_ph_users:
        return None

    if not loads_safe_to_relocate_to(parent_graph, initial.loads, carry.loop, set()):
        return None

    s_var = new_var_node if new_var_node is not None else ph
    return ForLoopCarrySlotInterface(
        carry=carry,
        axis=axis,
        full_d=full_d,
        initial=initial,
        s_var=s_var,
        s_roots=frozenset({ph, s_var}),
        sym_size_users=tuple(sym_size_users),
        post_loop_stores=tuple(post_loop_stores),
    )


def split_for_loop_carry_slot(
    env: CompileEnvironment,
    device_ir: DeviceIR | None,
    interface: ForLoopCarrySlotInterface,
    subtile_d: int,
    rdim: BlockSizeInfo,
    body_rewriter: Callable[
        [list[torch.fx.Node], list[torch.fx.Node]], Sequence[torch.fx.Node]
    ],
) -> None:
    """Split the validated carry into ``P = full_d // subtile_d`` carry slots.

    Creates sliced ``init`` values in ``parent_graph`` and sliced placeholders /
    ``_new_var`` wrappers in ``body_info.graph``, invokes
    ``body_rewriter(sliced_phs, sliced_svars)`` to obtain the ``P`` updated return
    nodes, and updates ``output``, ``_for_loop`` arguments & ``meta["val"]``,
    ``body_info.node_args``, ``getitem`` offsets, ``_phi`` nodes, post-loop
    stores, dead nodes, and control-flow capture bindings.
    """
    carry = interface.carry
    loop_node = carry.loop
    parent_graph = loop_node.graph
    body_graph = carry.body.graph
    ph = carry.placeholder
    ph_val = node_tensor_val(ph)
    assert ph_val is not None
    full_d = interface.full_d
    axis = interface.axis
    num_pieces = full_d // subtile_d
    sub_ph_val = replace_shape_dim(env, ph_val, axis, rdim.var)

    # 1. Parent graph: create P sliced init tensors before loop_node.
    sliced_inits: list[torch.fx.Node] = []
    with parent_graph.inserting_before(loop_node):
        for start in range(0, full_d, subtile_d):
            stop = start + subtile_d
            init_j = interface.initial.emit(env, start, stop, rdim, {}, {})
            sliced_inits.append(init_j)

    # 2. Body graph: insert P sliced placeholders + optional _new_var wrappers.
    sliced_phs: list[torch.fx.Node] = []
    sliced_svars: list[torch.fx.Node] = []
    with body_graph.inserting_before(ph):
        for piece_idx in range(num_pieces):
            ph_j = body_graph.placeholder(f"{ph.name}_sub{piece_idx}")
            ph_j.meta = copy_node_meta(ph, sub_ph_val)
            sliced_phs.append(ph_j)
    if interface.s_var is not ph:
        with body_graph.inserting_before(interface.s_var):
            for ph_j in sliced_phs:
                sv_j = body_graph.call_function(_tracing_ops._new_var, (ph_j,))
                sv_j.meta = copy_node_meta(interface.s_var, sub_ph_val)
                sliced_svars.append(sv_j)
    else:
        sliced_svars = list(sliced_phs)

    for ssu in interface.sym_size_users:
        ssu.replace_input_with(ph, sliced_phs[0])

    # 3. Delegate body consumer/producer rewriting to caller callback.
    sliced_rets = list(body_rewriter(sliced_phs, sliced_svars))
    assert len(sliced_rets) == num_pieces, (
        f"Expected {num_pieces} sliced return nodes, got {len(sliced_rets)}"
    )

    carry.replace(sliced_inits, sliced_rets)
    body_graph.eliminate_dead_code(is_impure_node=is_impure_node)
    if ph.graph is body_graph:
        assert not ph.users, (
            f"Old carry placeholder {ph} still has users: {list(ph.users)}"
        )
        body_graph.erase_node(ph)

    new_getitems: list[torch.fx.Node] = []
    new_phis: list[torch.fx.Node] = []
    anchor = loop_node
    for piece_idx in range(num_pieces):
        with parent_graph.inserting_after(anchor):
            gi = parent_graph.call_function(
                operator.getitem, (loop_node, carry.slot_idx + piece_idx)
            )
            gi.meta = copy_node_meta(loop_node, sub_ph_val)
            new_getitems.append(gi)
        with env.fake_mode:
            phi_val = sub_ph_val.new_empty(sub_ph_val.shape)
        init_j = sliced_inits[piece_idx]
        with parent_graph.inserting_after(gi):
            phi_node = parent_graph.call_function(_tracing_ops._phi, (init_j, gi))
            phi_node.meta = copy_node_meta(loop_node, phi_val)
            new_phis.append(phi_node)
        anchor = phi_node

    dead_phi_set = set(carry.phis)
    for source, store in interface.post_loop_stores:
        sources = new_phis if source in dead_phi_set else new_getitems
        with parent_graph.inserting_before(store.node):
            store.emit_pieces(
                env,
                rdim,
                (
                    (i * subtile_d, (i + 1) * subtile_d, {source: piece})
                    for i, piece in enumerate(sources)
                ),
            )
        parent_graph.erase_node(store.node)

    parent_graph.eliminate_dead_code(is_impure_node=is_impure_node)
    for dp in carry.phis:
        if dp.graph is parent_graph:
            parent_graph.erase_node(dp)
    for gi in carry.getitems:
        if gi.graph is parent_graph:
            parent_graph.erase_node(gi)
    parent_graph.eliminate_dead_code(is_impure_node=is_impure_node)
    if device_ir is not None:
        device_ir._rebind_control_flow_captures()
