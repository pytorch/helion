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
from ..fx_side_effects import is_impure_node

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ..compile_environment import BlockSizeInfo
    from ..compile_environment import CompileEnvironment
    from ..device_function import MemoryOpSlotOverride
    from ..device_ir import DeviceIR
    from ..device_ir import ForLoopGraphInfo

from ._fx_slicing import can_slice_elementwise_step
from ._fx_slicing import can_slice_node
from ._fx_slicing import can_slice_store
from ._fx_slicing import clone_sliced_node
from ._fx_slicing import collect_cloned_loads
from ._fx_slicing import concrete_int
from ._fx_slicing import copy_node_meta
from ._fx_slicing import emit_sliced_store
from ._fx_slicing import loads_safe_to_relocate_to
from ._fx_slicing import node_tensor_val
from ._fx_slicing import replace_shape_dim


class PostLoopSlicedStore(NamedTuple):
    """A sliceable post-loop ``memory_ops.store`` fed by a split carry output."""

    store_node: torch.fx.Node
    source_node: torch.fx.Node
    slice_pos: int
    start_base: int


@dataclasses.dataclass(frozen=True)
class ForLoopCarrySlotInterface:
    """Validated parent/body interface for splitting one 2D ``_for_loop`` carry slot."""

    arg_idx: int
    slot_idx: int
    axis: int
    full_d: int
    s_var: torch.fx.Node
    s_roots: frozenset[torch.fx.Node]
    sym_size_users: tuple[torch.fx.Node, ...]
    slot_getitems: tuple[torch.fx.Node, ...]
    dead_phis: tuple[torch.fx.Node, ...]
    post_loop_stores: tuple[PostLoopSlicedStore, ...]


def iter_for_loop_carry_slots(
    loop_node: torch.fx.Node,
    body_info: ForLoopGraphInfo,
) -> list[tuple[int, int, torch.fx.Node, torch.fx.Node, torch.fx.Node]]:
    """Return ``(arg_idx, slot_idx, init_node, ph, ret_node)`` for each carried
    variable of ``loop_node``.

    Handles read-only captured device inputs in ``loop_node.args[3]`` (where
    ``arg_idx != slot_idx``) by matching each output slot's post-loop
    ``_phi(init_node, getitem(loop_node, slot_idx))`` back to its unique
    ``init_node`` in ``loop_node.args[3]``, falling back to 1-to-1 positional
    pairing when ``len(placeholders) == len(ret_list)`` and no ``_phi`` exists.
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

    phi_inits: dict[int, set[torch.fx.Node]] = {}
    for user in loop_node.users:
        if (
            user.op == "call_function"
            and user.target is operator.getitem
            and len(user.args) == 2
            and isinstance(user.args[1], int)
        ):
            sidx = user.args[1]
            for guser in user.users:
                if (
                    guser.op == "call_function"
                    and guser.target is _tracing_ops._phi
                    and len(guser.args) == 2
                    and guser.args[1] is user
                    and isinstance(guser.args[0], torch.fx.Node)
                ):
                    phi_inits.setdefault(sidx, set()).add(guser.args[0])

    result: list[tuple[int, int, torch.fx.Node, torch.fx.Node, torch.fx.Node]] = []
    for slot_idx, ret_node in enumerate(ret_list):
        inits = phi_inits.get(slot_idx)
        if inits is not None:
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
        result.append((arg_idx, slot_idx, init_node, placeholders[arg_idx], ret_node))
    return result


def analyze_for_loop_carry_slot(
    env: CompileEnvironment,
    parent_graph: torch.fx.Graph,
    loop_node: torch.fx.Node,
    body_info: ForLoopGraphInfo,
    slot_idx: int,
    init_node: torch.fx.Node,
    ph: torch.fx.Node,
    ret_node: torch.fx.Node,
    axis: int,
    full_d: int,
    *,
    arg_idx: int | None = None,
) -> ForLoopCarrySlotInterface | None:
    """Validate that carry slot ``slot_idx`` can be split along ``axis`` into
    independent subtiles on both the parent ``_for_loop`` call and ``body_info``.
    """
    ph_val = node_tensor_val(ph)
    if ph_val is None or ph_val.ndim != 2:
        return None
    if concrete_int(env, ph_val.size(axis)) != full_d:
        return None
    if not can_slice_node(env, init_node, axis, full_d, set()):
        return None

    body_graph = body_info.graph
    if len(loop_node.args) < 4 or not isinstance(loop_node.args[3], (list, tuple)):
        return None
    input_args = list(cast("Sequence[torch.fx.Node]", loop_node.args[3]))
    placeholders = [n for n in body_graph.nodes if n.op == "placeholder"]
    if len(placeholders) != len(input_args):
        return None
    if arg_idx is None:
        try:
            arg_idx = placeholders.index(ph)
        except ValueError:
            return None
    if (
        arg_idx < 0
        or arg_idx >= len(input_args)
        or placeholders[arg_idx] is not ph
        or input_args[arg_idx] is not init_node
    ):
        return None

    output_node = next(
        (n for n in reversed(body_graph.nodes) if n.op == "output"), None
    )
    if output_node is None:
        return None
    ret_list = list(cast("Sequence[torch.fx.Node]", output_node.args[0]))
    if (
        slot_idx < 0
        or slot_idx >= len(ret_list)
        or ret_list[slot_idx] is not ret_node
        or ret_list.count(ret_node) != 1
    ):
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
                    sinfo = can_slice_store(env, u, axis, full_d)
                    if sinfo is None:
                        return False
                    out_stores.append(PostLoopSlicedStore(u, root, sinfo[0], sinfo[1]))
                elif can_slice_elementwise_step(env, u, axis, full_d, seen):
                    if u not in seen:
                        seen.add(u)
                        queue.append(u)
                else:
                    return False
        return True

    slot_getitems: list[torch.fx.Node] = []
    dead_phis: list[torch.fx.Node] = []
    post_loop_stores: list[PostLoopSlicedStore] = []
    for user in loop_node.users:
        if not (
            user.op == "call_function"
            and user.target is operator.getitem
            and len(user.args) == 2
            and isinstance(user.args[1], int)
        ):
            return None
        if user.args[1] != slot_idx:
            continue
        slot_getitems.append(user)
        for guser in user.users:
            if (
                guser.op == "call_function"
                and guser.target is _tracing_ops._phi
                and len(guser.args) == 2
                and guser.args[0] is init_node
                and guser.args[1] is user
            ):
                if guser.users and not _collect_post_loop_stores(
                    guser, post_loop_stores
                ):
                    return None
                dead_phis.append(guser)
            else:
                if not _collect_post_loop_stores(user, post_loop_stores):
                    return None
                break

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

    init_loads = collect_cloned_loads(env, init_node, axis, set())
    if not loads_safe_to_relocate_to(parent_graph, init_loads, loop_node, set()):
        return None
    for pstore in post_loop_stores:
        pstore_loads = collect_cloned_loads(
            env,
            cast("torch.fx.Node", pstore.store_node.args[2]),
            axis,
            {pstore.source_node},
        )
        if not loads_safe_to_relocate_to(
            parent_graph, pstore_loads, pstore.store_node, set()
        ):
            return None

    s_var = new_var_node if new_var_node is not None else ph
    return ForLoopCarrySlotInterface(
        arg_idx=arg_idx,
        slot_idx=slot_idx,
        axis=axis,
        full_d=full_d,
        s_var=s_var,
        s_roots=frozenset({ph, s_var}),
        sym_size_users=tuple(sym_size_users),
        slot_getitems=tuple(slot_getitems),
        dead_phis=tuple(dead_phis),
        post_loop_stores=tuple(post_loop_stores),
    )


def split_for_loop_carry_slot(
    env: CompileEnvironment,
    device_ir: DeviceIR | None,
    parent_graph: torch.fx.Graph,
    loop_node: torch.fx.Node,
    body_info: ForLoopGraphInfo,
    slot_idx: int,
    init_node: torch.fx.Node,
    ph: torch.fx.Node,
    interface: ForLoopCarrySlotInterface,
    subtile_d: int,
    rdim: BlockSizeInfo,
    body_rewriter: Callable[
        [list[torch.fx.Node], list[torch.fx.Node]], Sequence[torch.fx.Node]
    ],
    slot_overrides: Mapping[torch.fx.Node, tuple[MemoryOpSlotOverride, ...]]
    | None = None,
) -> None:
    """Split ``slot_idx`` of ``loop_node`` into ``P = full_d // subtile_d`` carry slots.

    Creates sliced ``init`` values in ``parent_graph`` and sliced placeholders /
    ``_new_var`` wrappers in ``body_info.graph``, invokes
    ``body_rewriter(sliced_phs, sliced_svars)`` to obtain the ``P`` updated return
    nodes, and updates ``output``, ``_for_loop`` arguments & ``meta["val"]``,
    ``body_info.node_args``, ``getitem`` offsets, ``_phi`` nodes, post-loop
    stores, dead nodes, and control-flow capture bindings.
    """
    body_graph = body_info.graph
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
            init_j = clone_sliced_node(
                env,
                parent_graph,
                init_node,
                axis,
                full_d,
                start,
                stop,
                rdim,
                {},
                {},
                slot_overrides,
            )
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

    # 4. Update body output return list, eliminate dead code, and erase old ph.
    output_node = next(n for n in reversed(body_graph.nodes) if n.op == "output")
    old_ret_list = list(cast("Sequence[torch.fx.Node]", output_node.args[0]))
    new_ret_list = [
        *old_ret_list[:slot_idx],
        *sliced_rets,
        *old_ret_list[slot_idx + 1 :],
    ]
    output_node.args = (new_ret_list,)
    body_graph.eliminate_dead_code(is_impure_node=is_impure_node)
    if ph.graph is body_graph:
        assert not ph.users, (
            f"Old carry placeholder {ph} still has users: {list(ph.users)}"
        )
        body_graph.erase_node(ph)

    # 5. Update parent _for_loop args (at interface.arg_idx), meta["val"],
    #    node_args, getitems (at slot_idx), and _phi.
    arg_idx = interface.arg_idx
    old_carry_args = list(cast("Sequence[torch.fx.Node]", loop_node.args[3]))
    new_carry_args = [
        *old_carry_args[:arg_idx],
        *sliced_inits,
        *old_carry_args[arg_idx + 1 :],
    ]
    loop_node.args = (
        loop_node.args[0],
        loop_node.args[1],
        loop_node.args[2],
        new_carry_args,
        *loop_node.args[4:],
    )
    loop_node.meta["val"] = [n.meta.get("val") for n in new_ret_list]
    body_info.node_args = list(new_carry_args)

    delta = num_pieces - 1
    for user in list(loop_node.users):
        if (
            user.op == "call_function"
            and user.target is operator.getitem
            and len(user.args) == 2
            and isinstance(user.args[1], int)
            and user.args[1] > slot_idx
        ):
            user.args = (user.args[0], user.args[1] + delta)

    new_getitems: list[torch.fx.Node] = []
    new_phis: list[torch.fx.Node] = []
    anchor = loop_node
    for piece_idx in range(num_pieces):
        with parent_graph.inserting_after(anchor):
            gi = parent_graph.call_function(
                operator.getitem, (loop_node, slot_idx + piece_idx)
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

    dead_phi_set = set(interface.dead_phis)
    for pstore in interface.post_loop_stores:
        sources = new_phis if pstore.source_node in dead_phi_set else new_getitems
        pstore_val = cast("torch.fx.Node", pstore.store_node.args[2])
        with parent_graph.inserting_before(pstore.store_node):
            for piece_idx, start in enumerate(range(0, full_d, subtile_d)):
                stop = start + subtile_d
                val_j = clone_sliced_node(
                    env,
                    parent_graph,
                    pstore_val,
                    axis,
                    full_d,
                    start,
                    stop,
                    rdim,
                    {pstore.source_node: sources[piece_idx]},
                    {},
                    slot_overrides,
                )
                emit_sliced_store(
                    parent_graph,
                    pstore.store_node,
                    pstore.slice_pos,
                    pstore.start_base,
                    start,
                    stop,
                    val_j,
                    rdim,
                    slot_overrides=slot_overrides,
                )
        parent_graph.erase_node(pstore.store_node)

    parent_graph.eliminate_dead_code(is_impure_node=is_impure_node)
    for dp in interface.dead_phis:
        if dp.graph is parent_graph:
            parent_graph.erase_node(dp)
    for gi in interface.slot_getitems:
        if gi.graph is parent_graph:
            parent_graph.erase_node(gi)
    parent_graph.eliminate_dead_code(is_impure_node=is_impure_node)
    if device_ir is not None:
        device_ir._rebind_control_flow_captures()
