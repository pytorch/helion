"""Which relaxed atomic adds can take the slots of ``cute_atomic_add_slots``
(``atomic_add_slots.py``)."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import torch

from ...language.atomic_ops import plain_relaxed_atomic_add
from ...language.memory_ops import is_tile_index_load
from ...language.memory_ops import load
from ...language.tile_ops import tile_index
from ..indexing_strategy import is_block_size_index
from .atomic_ops import cute_atomic_refusal
from .atomic_privatization import added_storages

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping

    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR

# What gives each element of a block a number of its own.
_COUNTERS = frozenset({tile_index, torch.ops.prims.iota.default})


def slotted_storages(
    env: CompileEnvironment, device_ir: DeviceIR, *, allow_unbound: bool = False
) -> frozenset[int]:
    """The storages (``id(tensor.untyped_storage())``) whose adds can take slots."""
    return with_sums(looked_up_storages(env, device_ir, allow_unbound=allow_unbound))


def with_sums(storages: Mapping[int, tuple[torch.Tensor, ...]]) -> frozenset[int]:
    """Those of ``storages`` whose elements have a type that a thread can add up."""
    return frozenset(
        storage
        for storage, views in storages.items()
        if all(_has_sums(view.dtype) for view in views)
    )


def looked_up_storages(
    env: CompileEnvironment, device_ir: DeviceIR, *, allow_unbound: bool = False
) -> dict[int, tuple[torch.Tensor, ...]]:
    """The storages that the kernel does nothing with but relaxed adds
    (``added_storages``), one of which a thread can come back to an element with
    (``LookedUp``), each with the kernel's views of it."""
    looked_up = {
        id(target.meta["val"].untyped_storage())
        for info in device_ir.graphs
        for node in info.graph.nodes
        if plain_relaxed_atomic_add(node)
        and isinstance(target := node.args[0], torch.fx.Node)
        and LookedUp.by(env, node.args[1], device_ir).again
    }
    if not looked_up:
        return {}
    added = added_storages(env, device_ir, allow_unbound=allow_unbound)
    return {
        storage: views
        for storage, views in added.items()
        if storage in looked_up and all(view.ndim > 0 for view in views)
    }


def _has_sums(dtype: torch.dtype) -> bool:
    # A sum for fp16 would end at 65504, which a few hundred rows can reach.
    return (
        dtype is not torch.float16 and cute_atomic_refusal("atomic_add", dtype) is None
    )


@dataclasses.dataclass(frozen=True)
class LookedUp:
    """Which elements the adds of a tile go to, by the blocks that it consists of::

        for rows, cols in hl.tile([x.size(0), x.size(1)]):
            hl.atomic_add(table, [ids[rows], cols], x[rows, cols])

    A thread that runs several ``rows`` can add to the same elements again. Not so in ::

            hl.atomic_add(table, [rows.index + offsets[rows], cols], x[rows, cols])

    which looks up how far each row goes from its own place."""

    # Those that have a lookup for each element: ``rows``, in both.
    blocks: frozenset[int]
    # Those that the elements are counted along: ``cols``, and below ``rows``, too.
    counted: frozenset[int]
    # Whether an add can come back to an element. (An index of no block, as that of a
    # tile of a fixed size, can be the same in the next tile.)
    again: bool

    @classmethod
    def by(
        cls, env: CompileEnvironment, index: object, device_ir: DeviceIR
    ) -> LookedUp:
        """The elements that an add at ``index`` goes to."""
        assert isinstance(index, (list, tuple))
        lookups: list[frozenset[int]] = []
        counted: set[int] = set()
        for part in index:
            value = part.meta.get("val") if isinstance(part, torch.fx.Node) else None
            if is_block_size_index(value):
                counted.update(_blocks(env, (value,)))
            elif isinstance(part, torch.fx.Node) and isinstance(value, torch.Tensor):
                loaded: list[frozenset[int]] = []
                for node in _sources(part, device_ir):
                    blocks = _blocks(env, node.meta["val"].shape)
                    if node.target in _COUNTERS:
                        counted.update(blocks)
                    elif _looks_up(node):
                        loaded.append(blocks)
                if loaded:
                    # (``ids[rows][:, None].expand(-1, 64)`` has one for each row, and so
                    # has ``ids[rows, :].amax(1)``.)
                    lookups.append(
                        _blocks(env, value.shape) & frozenset().union(*loaded)
                    )
        return cls(
            frozenset().union(*lookups),
            frozenset(counted),
            again=any(not blocks or blocks - counted for blocks in lookups),
        )


def _blocks(env: CompileEnvironment, sizes: Iterable[object]) -> frozenset[int]:
    return frozenset(
        block
        for size in sizes
        if isinstance(size, torch.SymInt)
        and (block := env.get_block_id(size)) is not None
    )


def _looks_up(node: torch.fx.Node) -> bool:
    return node.target is load and not is_tile_index_load(node)


def _sources(index: torch.fx.Node, device_ir: DeviceIR) -> Iterator[torch.fx.Node]:
    """The tensors that ``index`` is computed from, back to those that are loaded."""
    # Not at module level: the heuristics import this module while ``helion``
    # initializes.
    from ..device_ir import NodeArgsGraphInfo

    todo = [index]
    seen: set[torch.fx.Node] = set()
    while todo:
        node = todo.pop()
        if node in seen or not isinstance(node.meta.get("val"), torch.Tensor):
            continue
        seen.add(node)
        yield node
        if _looks_up(node):
            continue
        if node.target is torch.ops.aten.where.self:
            # The condition only says which one of the two it is.
            todo += [
                value for value in node.args[1:] if isinstance(value, torch.fx.Node)
            ]
            continue
        todo += node.all_input_nodes
        if node.op == "placeholder":
            todo += [
                info.placeholder_to_outer_arg(node)
                for info in device_ir.graphs
                if info.graph is node.graph and isinstance(info, NodeArgsGraphInfo)
            ]
