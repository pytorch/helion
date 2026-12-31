"""Lower a reduction over several adjacent dims as one reduction over a
flattened view, so the dims share one reduction index, mask and loop.

``chain_reduction_dims`` decomposes ``x.sum(dim=(1, 2))`` into a chain of
single-dim reductions while tracing and tags the chain's result. Flattening
requires static_shapes so a later input cannot change the view's strides.
``merge_reduction_dims`` then rewrites the producers of each tagged chain's
input to read ``x.flatten(1, 2)`` instead of ``x`` and replaces the chain
with a single reduction. Chains it cannot rewrite stay chains of single-dim
reductions.

A backend whose ``requires_merged_reduction_dims`` is set (CuTe) lowers one
reduction with every layout it has, and two with few. For it

* the values that a chain reduces may have other readers, as in a group norm,
  ``out[a, b, :, :] = (v - v.mean((-1, -2), True)) * scale``: where all that is
  computed along the dims is a reduction over both of them, a pointwise op or a
  store, all of it takes the flattened dim (``_Merger.region``);
* a reduction that the kernel writes as such a chain, ``x.sum(-1).sum(-1)``, is
  one too (``_tag_written_chains``);
* a chain of uint8 extrema, the votes of ``any`` and ``all``, needs an owner of the
  complete tensors where it cannot be rewritten, and is refused without one
  (``Backend.defer_unmerged_reduction_chain``).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import itertools
from typing import TYPE_CHECKING
from typing import Callable
from typing import cast

import torch
from torch._prims_common import canonicalize_dims
from torch.fx import Node
from torch.fx import map_arg
from torch.fx.experimental import proxy_tensor

from .. import exc
from ..language._decorators import args_to_proxies
from ..language._decorators import is_api_func
from ..language._tracing_ops import _host_tensor
from ..language.memory_ops import load
from ..language.memory_ops import store
from .compile_environment import CompileEnvironment
from .host_function import HostFunction
from .indexing_strategy import is_block_size_index
from .loop_dependency_checker import _storage_id
from .loop_dependency_checker import _storage_ids
from .loop_dependency_checker import memory_effects
from .runtime_tensor_guards import _tensor_alias_sources
from .runtime_tensor_guards import register_tensor_alias_specializations
from .runtime_tensor_guards import runtime_tensors_have_disjoint_storage
from .runtime_tensor_guards import tensors_have_proven_disjoint_storage
from .variable_origin import FlattenOrigin

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence
    from typing import Any

    from torch._guards import Source
    from torch.fx import Graph
    from torch.fx.node import Argument

    from .device_ir import GraphInfo


_META_KEY = "helion_multi_dim_reduction"
_MERGE_OPS = {
    op.name(): op
    for op in (
        torch.ops.aten.sum.dim_IntList,
        torch.ops.aten.mean.dim,
        torch.ops.aten.amax.default,
        torch.ops.aten.amin.default,
    )
}


@dataclass(frozen=True)
class _ReductionChain:
    op: str
    dims: list[int]
    keepdim: bool
    kwargs: dict[str, Any]
    nodes: frozenset[str]
    #: Whether the kernel wrote the single-dim reductions itself.
    written: bool = False

    def source(self, result: Node) -> Node:
        """What the chain with the result ``result`` reduces."""
        source = result
        # Reduction and cast nodes have one tensor input.
        while source is result or source.name in self.nodes:
            source = cast("Node", source.args[0])
        return source

    def votes(self, source: Node) -> bool:
        """Whether it finds if any or all of the truth values ``source`` holds are set."""
        return (
            not self.written
            and source.meta["val"].dtype == torch.uint8
            and self.op
            in (torch.ops.aten.amax.default.name(), torch.ops.aten.amin.default.name())
        )


def _tensor_proxy_node(
    value: torch.Tensor | torch.fx.Proxy | proxy_tensor._ProxyTensor,
    tracer: proxy_tensor.PythonKeyTracer | proxy_tensor._GraphAppendingTracerEx,
) -> Node:
    proxy, _ = args_to_proxies(tracer, value)
    return cast("torch.fx.Proxy", proxy).node


def chain_reduction_dims(
    op: torch._ops.OpOverload, fallback: Callable[..., object] | None
) -> Callable[..., object]:
    # Lower a reduction over several dims as a chain of single-dim reductions,
    # innermost (highest) dim first so the lower dim numbers stay valid
    # without keepdim.
    def decomp(
        x: torch.Tensor,
        dim: list[int] | None = None,
        keepdim: bool = False,
        **kwargs: object,
    ) -> object:
        dims = set(canonicalize_dims(x.ndim, dim)) if dim else set()
        if not dim or len(dims) != len(dim) or len(dims) < 2:
            if fallback is None:
                return NotImplemented
            return fallback(x, dim, keepdim, **kwargs)
        merge_kwargs = dict(kwargs)
        source = x
        mode = proxy_tensor.get_proxy_mode()
        source_node = None
        previous_tail: Node | None = None
        # Plain make_fx lifts captured constants in the single-axis ops;
        # Helion's tracing patch can create their proxies during this lookup.
        if (
            mode is not None
            and (slot := proxy_tensor.get_proxy_slot(source, mode.tracer, default=None))
            is not None
        ):
            source_node = _tensor_proxy_node(slot, mode.tracer)
            previous_tail = next(reversed(source_node.graph.nodes))
        # Like eager, cast the input to a low-precision dtype= first, then
        # accumulate in fp32 across every reduced dim and round once.
        out_dtype = cast("torch.dtype", kwargs.get("dtype") or x.dtype)
        upcast = op in (
            torch.ops.aten.sum.dim_IntList,
            torch.ops.aten.mean.dim,
        ) and out_dtype in (torch.float16, torch.bfloat16)
        bool_extrema = source.dtype == torch.bool and op in (
            torch.ops.aten.amax.default,
            torch.ops.aten.amin.default,
        )
        # Bool extrema otherwise decompose to any/all, which not every
        # backend lowers. Integer min/max has the same truth table.
        if bool_extrema:
            x = x.to(torch.uint8)
        elif upcast:
            x = x.to(out_dtype)
            kwargs["dtype"] = torch.float32
        for d in sorted(dims, reverse=True):
            if bool_extrema:
                # Uint8 extrema over a literal unit axis only change rank.
                # Avoid a redundant reduction whose block can alias another axis.
                extent = x.size(d)
                if isinstance(extent, int) and extent == 1:
                    if not keepdim:
                        x = x.squeeze(d)
                    continue
            x = op(x, [d], keepdim, **kwargs)
        result = x.to(out_dtype) if upcast or bool_extrema else x
        # Literal unit axes need no layout rewrite; Inductor folds their reductions.
        if all(isinstance(size := source.size(d), int) and size == 1 for d in dims):
            return result
        # Boolean extrema keep their integer chain: merging the original bool
        # operation would recreate unsupported any/all lowering.
        if mode is not None and source_node is not None and not bool_extrema:
            node = _tensor_proxy_node(result, mode.tracer)
            if source_node.graph is not node.graph:
                return result
            # Follow only tensor producers of this result. Lazy scalar/host
            # proxies and unrelated nodes appended while tracing are not part
            # of the reduction chain.
            created_nodes: set[Node] = set()
            for created in reversed(node.graph.nodes):
                if created is previous_tail:
                    break
                created_nodes.add(created)
            chain_nodes: set[str] = set()
            pending = [node]
            while pending:
                created = pending.pop()
                if (
                    created not in created_nodes
                    or created.name in chain_nodes
                    or created.target is _host_tensor
                    or not isinstance(created.meta.get("val"), torch.Tensor)
                ):
                    continue
                chain_nodes.add(created.name)
                pending.extend(created.all_input_nodes)
            node.meta[_META_KEY] = _ReductionChain(
                op=op.name(),
                dims=sorted(dims),
                keepdim=keepdim,
                kwargs=merge_kwargs,
                nodes=frozenset(chain_nodes),
            )
        return result

    return decomp


def _single_dim_reduction(node: Node) -> tuple[int, bool, dict[str, Any]] | None:
    """The dim, the ``keepdim`` and the other keywords of a reduction over one dim that
    can be merged with another."""
    if node.target not in _MERGE_OPS.values():
        return None
    kwargs = {**node.kwargs}
    source, dims, *rest = [*node.args, kwargs.pop("dim", None)][:3]
    keepdim = kwargs.pop("keepdim", rest[0] if rest and rest[0] is not None else False)
    if (
        not isinstance(source, Node)
        or not isinstance(dims, (list, tuple))
        or len(dims) != 1
        or not isinstance(dims[0], int)
        or not (rank := source.meta["val"].ndim)
    ):
        return None
    return dims[0] % rank, bool(keepdim), kwargs


def _tag_written_chains(graph: Graph) -> None:
    """Tag the last of several reductions of one kind that stand one behind the other,
    as ``chain_reduction_dims`` tags its own.

    (Not of means: the sum of all elements can overflow where a mean of means does
    not.)"""
    chains: dict[Node, _ReductionChain] = {}
    tags = [node.meta[_META_KEY] for node in graph.nodes if _META_KEY in node.meta]
    # (The result of such a chain can be a cast behind its reductions.)
    tagged = {name for tag in tags for name in tag.nodes}
    for node in graph.nodes:
        if (
            node.name in tagged
            or node.target is torch.ops.aten.mean.dim
            or (own := _single_dim_reduction(node)) is None
        ):
            continue
        dim, keepdim, kwargs = own
        source = cast("Node", node.args[0])
        inner = chains.get(source)
        dims = [dim]
        nodes = {node.name}
        if (
            inner is not None
            and len(source.users) == 1
            and inner.op == node.target.name()
            and inner.keepdim == keepdim
            # (A sum in a type of its own rounds the inner one differently.)
            and source.meta["val"].dtype == node.meta["val"].dtype
        ):
            if not keepdim:
                rank = source.meta["val"].ndim + len(inner.dims)
                dim = [d for d in range(rank) if d not in inner.dims][dim]
            if dim not in inner.dims:
                del chains[source]
                dims = [*inner.dims, dim]
                nodes |= inner.nodes
                kwargs = inner.kwargs
        chains[node] = _ReductionChain(
            op=node.target.name(),
            dims=sorted(dims),
            keepdim=keepdim,
            kwargs=kwargs,
            nodes=frozenset(nodes),
            written=True,
        )
    for node, chain in chains.items():
        if len(chain.dims) > 1:
            node.meta[_META_KEY] = chain


def merge_reduction_dims(graphs: Sequence[GraphInfo]) -> set[int]:
    """Merge the dims of each tagged reduction chain in ``graphs`` that allows
    it; returns the block ids of the rdims the merged dims had."""
    env = CompileEnvironment.current()
    # Without static_shapes kernels aren't specialized on strides, so a later
    # input's flatten() might copy.
    enabled = env.backend.merges_reduction_dims and env.settings.static_shapes

    def require_chain_support(detail: str) -> None:
        if env.backend.requires_merged_reduction_dims:
            raise env.backend.unsupported(detail)

    replaced: set[int] = set()
    excluded: dict[int, torch.Tensor | None] | None = None
    # How many nodes read or write each storage.
    accesses: Counter[int] = Counter()
    # Shared across graphs, so each flattened view is one kernel argument
    flat_views: dict[tuple[int, int, int], torch.Tensor] = {}
    # a replaced chain's result -> its replacement, which later chains reduce
    replacements: dict[Node, Node] = {}
    for graph_info in graphs:
        graph = graph_info.graph
        if enabled and env.backend.requires_merged_reduction_dims:
            _tag_written_chains(graph)
        tagged_nodes = [node for node in graph.nodes if _META_KEY in node.meta]
        if not tagged_nodes:
            continue
        if not enabled:
            require_chain_support(
                "multi-dimensional reductions require static_shapes=True "
                "and adjacent dimensions that can be flattened without copying"
            )
            for node in tagged_nodes:
                node.meta.pop(_META_KEY)
            continue
        flat_nodes: dict[tuple[Node, int, int], Node] = {}
        chains = {
            node: cast("_ReductionChain", node.meta.pop(_META_KEY))
            for node in tagged_nodes
        }
        for node in tagged_nodes:
            if node not in chains:
                continue  # merged with an earlier one
            tag = chains[node]
            source = tag.source(node)
            dims = tag.dims
            if any(b != a + 1 for a, b in itertools.pairwise(dims)):
                if tag.votes(source):
                    require_chain_support(
                        "multi-dimensional reductions over non-adjacent dimensions"
                    )
                continue
            if excluded is None:
                # Leave store and atomic targets unmerged: a merged load reads
                # them in a different layout than they are written, and CuTe
                # may promote an atomic target's dtype after merging, which
                # its flattened view would miss.
                excluded_ids: set[int] = set()
                for info in graphs:
                    for n in info.graph.nodes:
                        # A raw snippet or a distributed op may write any
                        # tensor it is given (``memory_effects``).
                        for target, kind, _reach in memory_effects(n):
                            storages = _storage_ids(graphs, info.graph_id, target)
                            accesses.update(storages)
                            if kind != "read":
                                excluded_ids.update(storages)
                excluded = dict.fromkeys(excluded_ids)
                if excluded:
                    remaining = len(excluded)
                    for n in itertools.chain.from_iterable(
                        info.graph.nodes for info in graphs
                    ):
                        value = n.meta.get("val")
                        if (
                            isinstance(value, torch.Tensor)
                            and (storage_id := _storage_id(value)) in excluded
                            and excluded[storage_id] is None
                        ):
                            excluded[storage_id] = value
                            remaining -= 1
                            if not remaining:
                                break
            merger = _Merger(source, dims, flat_views, flat_nodes, excluded)
            if (chain := merger.chain(source, node, tag.nodes)) is None:
                if (
                    env.backend.requires_merged_reduction_dims
                    and (region := merger.region(source, chains, accesses))
                    # (Votes alone have a lowering of their own, or are refused.)
                    and not region.votes_alone()
                ):
                    replacements.update(region.flatten())
                    replaced.update(merger.block_ids())
                    for result in region.chains:
                        del chains[result]
                elif (
                    not tag.written
                    and not env.backend.defer_unmerged_reduction_chain(
                        node, source, tuple(dims)
                    )
                    and tag.votes(source)
                ):
                    require_chain_support(
                        "multi-dimensional reduction cannot be flattened without "
                        "changing its layout or merging a writable tensor; "
                        "use the Triton backend for chained reductions"
                    )
                continue
            replacements[node] = merger.reduce(node, tag)
            replaced.update(merger.block_ids())
            merger.erase(chain)
            del chains[node]
    if replacements:
        from .device_ir import NodeArgsGraphInfo

        # Captured arguments are stored separately from FX uses.
        for graph_info in graphs:
            if isinstance(graph_info, NodeArgsGraphInfo):
                graph_info.node_args = [
                    replacements.get(arg, arg) for arg in graph_info.node_args
                ]
    return replaced


def _new_node(
    graph: Graph,
    target: Callable[..., object],
    args: tuple[Argument, ...],
    kwargs: dict[str, Argument],
    meta: dict[str, object],
) -> Node:
    """Insert ``target(*args, **kwargs)`` at the current insert point, with
    ``meta`` copied and its fake value recomputed."""
    node = graph.call_function(target, args, kwargs)
    vals, kwvals = map_arg((args, kwargs), lambda a: a.meta["val"])
    # A cloned load already has its device IR indices. Preparing it as
    # a user call a second time would reinterpret a tile (now a block
    # symbol) as an explicit scalar tile.block_size subscript.
    if target is load:
        assert is_api_func(target) and target._fake_fn is not None
        value = target._fake_fn(*vals, **kwvals)
    else:
        value = target(*vals, **kwvals)
    node.meta = {**_source_meta(meta), "val": value}
    if isinstance(target, torch._ops.OpOverload):
        node.meta["original_aten"] = target
    return node


def _source_meta(meta: dict[str, object]) -> dict[str, object]:
    """The parts of ``meta`` that describe where a node came from."""
    return {k: meta[k] for k in ("location", "stack_trace", "seq_nr") if k in meta}


@dataclass
class _Region:
    """Values along the merged dims that all take the flattened one: the ``chains`` that
    reduce them (by their results, in the order of the graph), the nodes of each, and the
    stores of ``merger``."""

    merger: _Merger
    chains: dict[Node, _ReductionChain]
    nodes: dict[Node, set[Node]]

    def votes_alone(self) -> bool:
        return all(tag.votes(tag.source(result)) for result, tag in self.chains.items())

    def flatten(self) -> dict[Node, Node]:
        """Rewrite the region; returns the replacement of each chain's result."""
        merger = self.merger
        replacements = {
            result: merger.reduce(result, tag) for result, tag in self.chains.items()
        }
        for node in sorted(merger.flat_stores):
            merger.store(node)
        merger.erase(set().union(*self.nodes.values()))
        return replacements


class _Merger:
    """Rewrites the producers of a reduction's input over the merged dims.

    The merged dims are counted from the right so they line up across
    broadcasting.  A producer covering them either has their full extents
    (a load with ``:`` slices, or a pointwise op of such producers), or size
    1 in each (a broadcast operand, squeezed to one size-1 dim).
    """

    def __init__(
        self,
        source: Node,
        dims: list[int],
        flat_views: dict[tuple[int, int, int], torch.Tensor],
        flat_nodes: dict[tuple[Node, int, int], Node],
        excluded_storages: dict[int, torch.Tensor | None],
    ) -> None:
        val = source.meta["val"]
        self.env = CompileEnvironment.current()
        self.offsets = [d - val.ndim for d in dims]
        self.sizes = [val.size(d) for d in dims]
        self.kinds: dict[Node, str | None] = {}
        self.flat_loads: dict[Node, tuple[int, int]] = {}
        self.flat_stores: dict[Node, tuple[int, int]] = {}
        #: The host tensors of the stores that were replaced.
        self.stored_hosts: set[Node] = set()
        self.flat_views = flat_views
        # (host tensor node, merged dims) -> its flattened view's node
        self.flat_nodes = flat_nodes
        self.excluded_storages = excluded_storages
        self.needs_alias_guard = False
        self._alias_sources: tuple[Source, ...] | None = None
        self.cloned: dict[Node, Node] = {}

    def kind(self, node: Node) -> str | None:
        """'merge', 'squeeze' or 'keep' (the dims are left of ``node``'s
        shape), or None if the dims can't be merged."""
        if node not in self.kinds:
            self.kinds[node] = self._kind(node)
        return self.kinds[node]

    def _kind(self, node: Node) -> str | None:
        val = node.meta.get("val")
        if not isinstance(val, torch.Tensor):
            return "keep"
        positions = [val.ndim + o for o in self.offsets]
        if all(p < 0 for p in positions):
            return "keep"
        if any(p < 0 for p in positions):
            return None
        sizes = [val.size(p) for p in positions]
        if all(self.env.known_equal(s, 1) for s in sizes):
            return "squeeze"
        if not all(map(self.env.known_equal, sizes, self.sizes)):
            return None
        if (flat := self._flat_load(node)) is not None:
            self.flat_loads[node] = flat
            return "merge"
        if (
            isinstance(node.target, torch._ops.OpOverload)
            and torch.Tag.pointwise in node.target.tags
            # cloning an in-place op would leave the original live
            and not node.target._schema.is_mutable
            and all(self.kind(a) is not None for a in node.all_input_nodes)
        ):
            return "merge"
        return None

    def _chain_nodes(self, result: Node, chain_nodes: frozenset[str]) -> set[Node]:
        chain: set[Node] = set()
        stack = [result]
        while stack:
            n = stack.pop()
            if (n is result or n.name in chain_nodes) and n not in chain:
                chain.add(n)
                stack.extend(n.all_input_nodes)
        return chain

    def chain(
        self, source: Node, result: Node, chain_nodes: frozenset[str]
    ) -> set[Node] | None:
        """Prove the mergeable producers and terminal chain have no outside users."""
        if self.kind(source) != "merge":
            return None
        chain = self._chain_nodes(result, chain_nodes)
        if all(
            user in chain or self.kinds.get(user) == "merge"
            for node, kind in self.kinds.items()
            if kind == "merge"
            for user in node.users
        ):
            return chain
        return None

    def _flat_load(self, node: Node) -> tuple[int, int] | None:
        """For ``load(x, [..., :, :, ...])`` whose ``:`` slices are the merged
        dims of a host tensor ``x`` that can flatten them into a view, the
        positions of the first slice in the index and in ``x``.  How each
        index kind maps to dims follows ``SubscriptIndexing.compute_shape``."""
        if node.target is not load or node.args[2:3] not in ((), (None,)):
            return None  # not a load, or one with an extra_mask
        host = node.args[0]
        if not (isinstance(host, torch.fx.Node) and host.target is _host_tensor):
            return None
        tensor = host.meta["val"]
        if _storage_id(tensor) in self.excluded_storages:
            return None

        def disjoint_inputs(left: torch.Tensor, right: torch.Tensor) -> bool:
            if self._alias_sources is None:
                # Classification is read-only; cloning starts after the whole chain proof.
                self._alias_sources = _tensor_alias_sources(self.env)
            if not runtime_tensors_have_disjoint_storage(
                self.env, left, right, self._alias_sources
            ):
                return False
            self.needs_alias_guard = True
            return True

        for written in self.excluded_storages.values():
            if written is None or not tensors_have_proven_disjoint_storage(
                self.env, tensor, written, runtime_proof=disjoint_inputs
            ):
                return None
        return self._flat_slices(
            tensor,
            cast("list[Argument]", node.args[1]),
            node.meta["val"].ndim + self.offsets[0],
        )

    def _flat_slices(
        self, tensor: torch.Tensor, index: list[Argument], first: int
    ) -> tuple[int, int] | None:
        """The positions in ``index`` and in ``tensor`` of the ``:`` slices that are
        the merged dims, of which ``first`` is the first among those of the indexed
        shape."""
        merged = range(first, first + len(self.offsets))
        out_dim = tensor_dim = 0
        slices: list[tuple[int, int]] = []
        for i, k in enumerate(index):
            if isinstance(k, torch.fx.Node):
                k = k.meta["val"]
                if isinstance(k, torch.Tensor):
                    return None  # tensor indices may add or broadcast dims
            if isinstance(k, (int, torch.SymInt)) and not is_block_size_index(k):
                tensor_dim += 1  # a scalar index drops its dim
                continue
            if out_dim in merged:
                if (
                    not isinstance(k, slice)
                    or (k.start is not None and not self.env.known_equal(k.start, 0))
                    or (k.step is not None and not self.env.known_equal(k.step, 1))
                    or (
                        k.stop is not None
                        and not self.env.known_equal(k.stop, tensor.size(tensor_dim))
                    )
                ):
                    return None
                slices.append((i, tensor_dim))
            elif not (k is None or isinstance(k, (slice, torch.SymInt))):
                return None
            out_dim += 1
            tensor_dim += k is not None
        tensor_dims = [d for _, d in slices]
        if len(slices) != len(merged) or any(
            b != a + 1 for a, b in itertools.pairwise(tensor_dims)
        ):
            return None
        # A unit axis can have any stride without affecting a flattening view.
        strided_dims = [
            d for d in tensor_dims if not self.env.known_equal(tensor.size(d), 1)
        ]
        if any(
            not self.env.known_equal(
                tensor.stride(a), tensor.stride(b) * tensor.size(b)
            )
            for a, b in itertools.pairwise(strided_dims)
        ):
            return None
        return slices[0]

    def _flat_store(self, node: Node, accesses: Mapping[int, int]) -> int | None:
        """The place in the index of the merged dims of ``store(out, [..., :, :,
        ...], value)``, where nothing else reads or writes ``out``."""
        if node.target is not store or any(a is not None for a in node.args[3:]):
            return None
        host = node.args[0]
        index = cast("list[Argument]", node.args[1])
        if not (isinstance(host, torch.fx.Node) and host.target is _host_tensor):
            return None
        tensor = host.meta["val"]
        if accesses.get(cast("int", _storage_id(tensor))) != 1:
            return None
        rank = 0
        for k in index:
            value = k.meta["val"] if isinstance(k, torch.fx.Node) else k
            rank += not isinstance(value, (int, torch.SymInt)) or is_block_size_index(
                value
            )
        flat = self._flat_slices(tensor, [*index], rank + self.offsets[0])
        # (A value with a size of 1 along a slice is stored in each of its places.)
        if flat is None or not all(
            self.env.known_equal(tensor.size(flat[1] + i), self._extent(size))
            for i, size in enumerate(self.sizes)
        ):
            return None
        self.flat_stores[node] = flat
        return flat[0]

    def region(
        self,
        source: Node,
        chains: Mapping[Node, _ReductionChain],
        accesses: Mapping[int, int],
    ) -> _Region | None:
        """Prove that everything along the merged dims can use the flattened one, where
        other nodes than ``source``'s chain read them too: ``chains`` (by their
        results) over the same dims, pointwise ops, and stores.
        ``accesses`` counts the nodes that read or write each storage."""
        if self.kind(source) != "merge":
            return None
        inside: dict[Node, set[Node]] = {}
        seen: set[Node] = set()
        while left := [
            n for n, k in self.kinds.items() if k == "merge" and n not in seen
        ]:
            for node in left:
                seen.add(node)
                reductions = {
                    result: tag
                    for result, tag in chains.items()
                    if tag.source(result) is node
                    and [d - node.meta["val"].ndim for d in tag.dims] == self.offsets
                }
                for user in node.users:
                    result = next(
                        (
                            r
                            for r, t in reductions.items()
                            if user is r or user.name in t.nodes
                        ),
                        None,
                    )
                    if result is not None:
                        inside[result] = self._chain_nodes(
                            result, reductions[result].nodes
                        )
                    elif (
                        self._flat_store(user, accesses) is None
                        and self.kind(user) != "merge"
                    ):
                        return None
        return _Region(
            self, {result: chains[result] for result in sorted(inside)}, inside
        )

    def reduce(self, node: Node, tag: _ReductionChain) -> Node:
        """Replace the chain with the result ``node`` by one reduction of the merged
        dims of its source."""
        if self.needs_alias_guard:
            register_tensor_alias_specializations(self.env)
        graph = node.graph
        merged = self.clone(tag.source(node))
        first, *others = tag.dims
        with graph.inserting_before(node.next):
            result = _new_node(
                # Emit the single-axis ATen op directly: decomposing it
                # again would recreate the chain being replaced.
                graph,
                _MERGE_OPS[tag.op],
                (merged, [first], tag.keepdim),
                tag.kwargs,
                node.meta,
            )
            for d in others if tag.keepdim else ():
                result = _new_node(
                    graph,
                    torch.ops.aten.unsqueeze.default,
                    (result, d),
                    {},
                    node.meta,
                )
        node.replace_all_uses_with(result)
        if node in self.kinds:
            # (Other values along the merged dims read it with a size of 1 in each.)
            self.kinds[result] = self.kinds[node]
        return result

    def store(self, node: Node) -> None:
        """Replace the store ``node`` of merged dims by one of the flattened dim."""
        host, index, value, *rest = cast("tuple[Node, ...]", node.args)
        index_pos, tensor_dim = self.flat_stores[node]
        self.stored_hosts.add(host)
        flat = self._flat_host(host, tensor_dim)
        entries = [*cast("list[Argument]", index)]
        entries[index_pos : index_pos + len(self.offsets)] = [slice(None)]
        merged = self.clone(value)
        with node.graph.inserting_before(node):
            stored = node.graph.call_function(store, (flat, entries, merged, *rest))
            stored.meta = {**node.meta}
        node.graph.erase_node(node)

    def erase(self, chain: set[Node]) -> None:
        """Erase a replaced ``chain``, and the producers and the host tensors that
        nothing else uses."""
        hosts = {cast("Node", n.args[0]) for n in self.flat_loads} | self.stored_hosts
        dead = chain | {n for n, k in self.kinds.items() if k == "merge"} | hosts
        # FX nodes compare by their topological position in the graph.
        for dead_node in sorted(dead, reverse=True):
            if not dead_node.users:
                dead_node.graph.erase_node(dead_node)

    def block_ids(self) -> set[int]:
        """The rdims that the merged dims had."""
        return {b for s in self.sizes if (b := self.env.get_block_id(s)) is not None}

    def _extent(self, size: int | torch.SymInt) -> int | torch.SymInt:
        """``size``, or the extent of the rdim it is the block size of."""
        block_id = self.env.get_block_id(size)
        if block_id is not None and (info := self.env.block_sizes[block_id]).reduction:
            return cast("int | torch.SymInt", info.size)
        return size

    def clone(self, node: Node) -> Node:
        """``node`` with the merged dims flattened into one."""
        if node in self.cloned:
            return self.cloned[node]
        kind = self.kinds[node]
        if kind == "keep":
            return node
        result = node
        first = node.meta["val"].ndim + self.offsets[0]
        with node.graph.inserting_before(node.next):
            if kind == "squeeze":
                for p in reversed(range(first + 1, first + len(self.offsets))):
                    result = _new_node(
                        node.graph,
                        torch.ops.aten.squeeze.dim,
                        (result, p),
                        {},
                        node.meta,
                    )
            elif node in self.flat_loads:
                result = self._clone_load(node, *self.flat_loads[node])
            else:
                result = _new_node(
                    node.graph,
                    cast("Callable[..., object]", node.target),
                    map_arg(node.args, self.clone),
                    map_arg(node.kwargs, self.clone),
                    node.meta,
                )
        self.cloned[node] = result
        return result

    def _flat_host(self, host: Node, tensor_dim: int) -> Node:
        """The node of ``host``'s view whose merged dims, from ``tensor_dim`` on, are
        one."""
        end = tensor_dim + len(self.offsets) - 1
        key = (id(host.meta["val"]), tensor_dim, end)
        if (tensor := self.flat_views.get(key)) is None:
            tensor = host.meta["val"].flatten(tensor_dim, end)
            tensor_to_origin = HostFunction.current().tensor_to_origin
            tensor_to_origin[tensor] = FlattenOrigin(
                tensor_to_origin[host.meta["val"]], tensor_dim, end
            )
            self.flat_views[key] = tensor
        if (flat := self.flat_nodes.get((host, tensor_dim, end))) is None:
            origin = HostFunction.current().tensor_to_origin[tensor]
            # right after the host tensor, so before every load of it
            with host.graph.inserting_before(host.next):
                flat = host.graph.call_function(
                    _host_tensor,
                    (origin.host_str(),),
                    name=origin.suggest_var_name(),
                )
                flat.meta = {**_source_meta(host.meta), "val": tensor}
            self.flat_nodes[host, tensor_dim, end] = flat
        return flat

    def _clone_load(self, node: Node, index_pos: int, tensor_dim: int) -> Node:
        """``load(x.flatten(...), [..., :, ...])``, inserted after ``node``."""
        flat = self._flat_host(cast("Node", node.args[0]), tensor_dim)
        tensor = flat.meta["val"]
        index = [*cast("list[Argument]", node.args[1])]
        # Each accepted slice spans its whole original axis, including 0:n.
        index[index_pos] = slice(None)
        del index[index_pos + 1 : index_pos + len(self.offsets)]
        result = _new_node(
            node.graph, load, (flat, index, *node.args[2:]), {}, node.meta
        )
        # compute_shape (via load) must agree with how _flat_load mapped dims
        expected = [*node.meta["val"].shape]
        first = len(expected) + self.offsets[0]
        expected[first : first + len(self.offsets)] = [tensor.size(tensor_dim)]
        actual = [*result.meta["val"].shape]
        if len(actual) != len(expected) or not all(
            map(
                self.env.known_equal,
                map(self._extent, actual),
                map(self._extent, expected),
            )
        ):
            raise exc.InternalError(
                RuntimeError(f"merged load shape {actual}, expected {expected}")
            )
        return result
