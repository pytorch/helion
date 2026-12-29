"""``x[m, None]`` as ``x[m][:, None]`` in a kernel with a matrix product.

A load whose subscript adds an axis has the values of the plain load behind a view.
The programs that compute a product for a whole tile look for the view: they take
``(acc * scale[m][:, None])`` as one factor for each row, and had no form for
``(acc * scale[m, None])``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch

from ...exc import BackendUnsupported
from ...exc import InvalidConfig
from ...language import _tracing_ops
from ...language import view_ops
from ...language.memory_ops import load
from ..compile_environment import CompileEnvironment
from ..indexing_strategy import is_block_size_index
from .cute_mma import _decode_cute_mma_target
from .fragment_epilogue import ends_the_bind
from .handed_on_products import as_it_runs_unsearched
from .handed_on_products import first_of_the_search
from .handed_on_products import generation_of_the_search
from .handed_on_products import seeds_can_be_read

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence

    from ...runtime.config import Config
    from ...runtime.kernel import BoundKernel
    from ..device_ir import DeviceIR

#: One of the ``CompileEnvironment.bind_facts`` of a binding whose loads keep their new
#: axes.
NEW_AXES_STAY = "cute_new_axes_stay"


def _axes_of(entry: object) -> int | None:
    """How many axes an entry of a subscript gives the loaded value (None: a tensor,
    whose axes may move ahead of the others)."""
    if isinstance(entry, slice):
        return 1
    if not isinstance(entry, torch.fx.Node):
        return 0
    value = entry.meta.get("val")
    if isinstance(value, torch.Tensor):
        return None if value.ndim else 0
    return int(is_block_size_index(value))


def _view(index: Sequence[object]) -> list[slice | None] | None:
    """The view that adds the axes of ``index``, where the others keep their order."""
    view: list[slice | None] = []
    vectors = 0
    for entry in index:
        if entry is None:
            view.append(None)
            continue
        axes = _axes_of(entry)
        if axes is None:
            # (One vector stands where its entry stands; two have one axis together.)
            axes = cast("torch.fx.Node", entry).meta["val"].ndim
            vectors += 1
            if vectors > 1:
                return None
        view += [slice(None)] * axes
    return view


# Products that ``fuse_mm_accumulation`` merges with the sum they are added to, behind
# this rewrite.
_PLAIN_PRODUCTS = (torch.ops.aten.mm.default, torch.ops.aten.bmm.default)


def _has_product(device_ir: DeviceIR) -> bool:
    # (Given the graphs and not the device IR, the decoder saves no answer on a node:
    # rewrites behind this one change what the answer depends on.)
    return any(
        node.op == "call_function"
        and (
            node.target in _PLAIN_PRODUCTS
            or _decode_cute_mma_target(node, graphs=device_ir.graphs) is not None
        )
        for info in device_ir.graphs
        for node in info.graph.nodes
    )


def _starts_at_zero(env: CompileEnvironment, device_ir: DeviceIR) -> bool:
    """Whether every root loop, and every loop that shares its block, counts its tiles
    from 0 in steps of one.  Those programs take a tile of any other root by its number,
    which leaves out where the root starts (``KNOWN_GAPS.md``,
    cute-tcgen05-gemm-misaddresses-offset-roots)."""
    return all(
        type(begin) is int and begin == 0 and type(step) is int and step == 1
        for root in device_ir.grid_block_ids
        for block_id in root
        for begin, step in env.loop_starts.get(block_id, [(None, None)])
    )


def expose_new_axes(device_ir: DeviceIR) -> dict[torch.fx.Node, torch.fx.Node]:
    """Move the new axes of every load of a kernel's tensor without an extra mask into a
    view behind it.  Returns what replaced each load.

    (``tile.index[None, :]`` is a load of a value on the device, which other passes know.
    ``scale[m, batch.begin, None]`` stays too, and what else those programs refuse the kernel
    for without the axis (``fragment_epilogue.ends_the_bind``): they leave a load that they
    do not know to loops which have a form for it.)
    """
    replaced: dict[torch.fx.Node, torch.fx.Node] = {}
    env = CompileEnvironment.current()
    if (
        NEW_AXES_STAY in env.bind_facts
        or not _has_product(device_ir)
        or not _starts_at_zero(env, device_ir)
    ):
        return replaced
    for info in device_ir.graphs:
        graph = info.graph
        for node in list(graph.nodes):
            if node.op != "call_function" or node.target is not load or node.kwargs:
                continue
            tensor, index, mask, *rest = node.args
            if (
                not isinstance(tensor, torch.fx.Node)
                or tensor.target is not _tracing_ops._host_tensor
                or mask is not None
                or not isinstance(index, (list, tuple))
                or None not in index
            ):
                continue
            view = _view(index)
            value = node.meta["val"]
            entries = [entry for entry in index if entry is not None]
            if view is None or len(view) != value.ndim:
                continue
            with graph.inserting_before(node):
                plain = graph.call_function(
                    load,
                    (tensor, entries, None, *rest),
                )
                plain.meta = {
                    **node.meta,
                    "val": value.squeeze(
                        tuple(axis for axis, kept in enumerate(view) if kept is None)
                    ),
                }
                if ends_the_bind(plain):
                    graph.erase_node(plain)
                    continue
                viewed = graph.call_function(view_ops.subscript, (plain, view))
                viewed.meta = dict(node.meta)
            node.replace_all_uses_with(viewed)
            graph.erase_node(node)
            replaced[node] = viewed
    env.config_spec.tcgen05.new_axes_moved = bool(replaced)
    return replaced


def a_given_config_is_refused(
    bound: BoundKernel[Any], args: tuple[object, ...]
) -> bool:
    """Whether ``bound``, a kernel bound to ``args`` whose new axes were moved, does not
    compile under a config that it is given (``_given_configs``).  The programs that take
    the view may have no layout for that config's tile, and the loops that take the load
    itself have one."""
    if not seeds_can_be_read(bound):
        # (One of them may be such a config.)
        return True
    with bound.rendered_on_trial(args):
        try:
            for config in _given_configs(bound):
                bound.to_code(config)
        except (BackendUnsupported, InvalidConfig):
            return True
        except Exception:
            # (No refusal: whoever runs the config sees the error.)
            return False
    return False


def _given_configs(bound: BoundKernel[Any]) -> Iterator[Config]:
    """The configs that a kernel has of its own, or else its default, and what its search
    starts with ahead of the compiler's seeds: a seed of the user, or the default under
    overrides which every config of the search has as well."""
    if configs := bound.kernel.configs:
        yield from configs
    else:
        yield as_it_runs_unsearched(bound, bound.config_spec.default_config())
    if (generation := generation_of_the_search(bound)) is not None:
        yield from first_of_the_search(bound, generation)
