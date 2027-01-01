"""Share a Pallas output ref between host views of one allocation."""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
from dataclasses import field
from itertools import starmap
from typing import TYPE_CHECKING

import torch

from ...runtime.pallas.jax_export import _PARTITION_OPS
from ...runtime.pallas.jax_export import _JaxExportTensor
from ..ast_extension import ExtendedAST
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..device_function import DeviceFunction
from ..device_function import PallasMemorySpace
from ..device_function import TensorArg
from ..host_function import HostFunction
from ..type_info import CallableType
from ..type_info import ClassType
from ..type_info import DictType
from ..type_info import SequenceType
from ..type_info import TensorAttributeType
from ..type_info import TensorType
from ..variable_origin import NameOrigin
from .codegen import _pallas_shift
from .internal_scratch import _tensor_storage
from .memory_access import MEMORY_ACCESS_META
from .memory_access import MemoryAccessKind
from .plan_tiling import DimensionTiling

if TYPE_CHECKING:
    from collections.abc import Callable

    import jax
    import sympy

    from ..device_ir import GraphInfo
    from ..type_info import TypeInfo


@dataclass
class SharedOutput:
    base: TensorArg
    views: list[torch.Tensor]
    same_layout: bool
    window: list[torch.Tensor]


def shared_outputs(fn: DeviceFunction) -> dict[int, SharedOutput]:
    return fn.backend_codegen_state.setdefault("pallas_shared_outputs", {})


@dataclass
class HostViews:
    """Shared by all root launches of this binding."""

    owners: dict[int, torch.Tensor] = field(default_factory=dict)
    partitions: list[set[int]] = field(default_factory=list)
    runtime_reshapes: dict[int, int] = field(default_factory=dict)
    writable_reshape: bool = False
    tile_bounds: dict[tuple[int, sympy.Expr], str] = field(default_factory=dict)
    # Partial grid extents that can prevent flattening.
    grid_windows: dict[int, list[int | torch.SymInt]] = field(default_factory=dict)

    @staticmethod
    def current() -> HostViews:
        state = CompileEnvironment.current().backend_state
        assert isinstance(state, HostViews)
        return state


_RESHAPE_OPS = (
    torch.reshape,
    torch.flatten,
    torch.Tensor.reshape,
    torch.Tensor.reshape_as,
    torch.Tensor.flatten,
    torch.Tensor.contiguous,
)


def _view_input(
    node: ast.Call, operations: tuple[Callable[..., object], ...]
) -> torch.Tensor | None:
    """Follow the traced callable, including imports and bound methods."""
    assert isinstance(node.func, ExtendedAST)
    func = node.func._type_info
    if isinstance(func, TensorAttributeType):
        if any(func.attr() == op.__name__ for op in operations):
            return func.tensor.fake_value
    elif isinstance(func, CallableType) and any(func.value is op for op in operations):
        source = (
            node.args[0]
            if node.args
            else next((kw.value for kw in node.keywords if kw.arg == "input"), None)
        )
        if isinstance(source, ExtendedAST) and isinstance(
            source._type_info, TensorType
        ):
            return source._type_info.fake_value
    return None


def _record_reshapes(host: HostFunction, views: HostViews) -> bool:
    """Whether a host reshape can affect writeback to another operand."""
    from ...language.atomic_ops import ATOMIC_OPS
    from ...language.memory_ops import load
    from ...language.memory_ops import store

    env = CompileEnvironment.current()
    candidates: list[set[int]] = []
    for statement in host.body:
        if isinstance(statement, ast.For):
            break
        for node in ast.walk(statement):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node, ExtendedAST)
                and isinstance(node._type_info, TensorType)
                and (source := _view_input(node, _RESHAPE_OPS)) is not None
            ):
                continue
            result = node._type_info.fake_value
            parent = id(source.untyped_storage())
            storage = id(result.untyped_storage())
            if storage != parent and env.tensor_has_runtime_layout(result):
                # For an indirect call, type propagation gives a potential
                # view fresh fake storage. Test the actual alias at launch.
                views.runtime_reshapes[storage] = parent
            # A chain such as x.contiguous().reshape(...) can involve
            # several intermediate copies before either operand is used.
            candidates.append(
                {parent, storage}
                | {
                    id(child._type_info.fake_value.untyped_storage())
                    for child in ast.walk(node)
                    if isinstance(child, ExtendedAST)
                    and isinstance(child._type_info, TensorType)
                }
            )
    if not candidates:
        return False
    operands: dict[int, set[int]] = {}
    written = set()
    for graph in host.device_ir.graphs:
        for node in graph.graph.nodes:
            if (
                node.op == "call_function"
                and (node.target in (load, store) or node.target in ATOMIC_OPS)
                and (storage := _tensor_storage(node.args[0])) is not None
            ):
                arg = node.args[0]
                assert isinstance(arg, torch.fx.Node)
                operands.setdefault(storage, set()).add(id(arg.meta["val"]))
                if node.target is not load:
                    written.add(storage)
    return any(
        not written.isdisjoint(group)
        and sum(len(operands.get(storage, ())) for storage in group) > 1
        for group in candidates
    )


def _expanded(tensor: torch.Tensor) -> bool:
    # expand sets the stride of each broadcast axis to a literal zero.
    return any(
        isinstance(step, int)
        and step == 0
        and not CompileEnvironment.current().known_equal(size, 1)
        for size, step in zip(tensor.shape, tensor.stride(), strict=True)
    )


def record_host_views(host: HostFunction) -> None:
    """Give an allocation a stable host name before splitting root grids.

    tensor_to_origin only holds names live at the grid. If the name of
    the allocation has gone, its first remaining view need not cover any
    of its siblings. Capture the original object at its assignment.
    """
    views = HostViews.current()
    if (
        not CompileEnvironment.current().settings.static_shapes
        or host.compiler_state.selected_results
    ):
        views.writable_reshape = _record_reshapes(host, views)
    live = Counter(id(t.untyped_storage()) for t in host.tensor_to_origin)
    candidates = {key for key, count in live.items() if count > 1}
    candidates.update(
        id(t.untyped_storage()) for t in host.tensor_to_origin if _expanded(t)
    )
    candidates.update(views.runtime_reshapes.values())
    if not candidates:
        return
    bases = views.owners
    body = []

    def remember(tensor: torch.Tensor, name: str) -> None:
        storage = id(tensor.untyped_storage())
        if storage not in candidates:
            return
        candidates.remove(storage)
        bases[storage] = tensor
        if tensor in host.tensor_to_origin:
            return
        saved = f"_view_base_{len(bases)}"
        code = host.fn.__code__
        while (
            saved in host.binding_counts
            or saved in code.co_names
            or saved in code.co_freevars
        ):
            saved += "_"
        body.append(statement_from_string(f"{saved} = {name}"))
        host.tensor_to_origin[tensor] = NameOrigin(saved, host)

    def remember_binding(name: str, value: TypeInfo | None) -> None:
        if isinstance(value, TensorType):
            remember(value.fake_value, name)
        elif isinstance(value, SequenceType) and value.contents_exact:
            # Capture the leaf now. Saving the list itself would still
            # lose the allocation on a later buffers[i] = other.
            for i, item in enumerate(value.element_types):
                remember_binding(f"{name}[{i}]", item)
        elif isinstance(value, ClassType) and value.contents_exact:
            for field, item in value.element_types.items():
                remember_binding(f"{name}.{field}", item)
        elif type(value) is DictType and value.contents_exact:
            for key, item in value.element_types.items():
                remember_binding(f"{name}[{key!r}]", item)

    def remember_assignment(target: ast.expr, value: TypeInfo | None) -> None:
        if isinstance(target, ast.Name):
            remember_binding(target.id, value)
        elif (
            isinstance(target, (ast.Tuple, ast.List))
            and isinstance(value, (SequenceType, ClassType))
            and value.contents_exact
        ):
            # Use the typed fields, including when a call returned the
            # tuple. A starred target consumes the fields between its
            # fixed prefix and suffix.
            items = value.unpack()
            pos = 0
            for field in target.elts:
                if isinstance(field, ast.Starred):
                    end = pos + len(items) - len(target.elts) + 1
                    remember_assignment(
                        field.value, SequenceType(value.origin, items[pos:end])
                    )
                    pos = end
                else:
                    remember_assignment(field, items[pos])
                    pos += 1

    for name, param in host.params.arguments.items():
        if isinstance(param, torch.Tensor):
            remember(param, name)
    for statement in host.body:
        body.append(statement)
        if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
            continue
        value = statement.value
        if isinstance(value, ExtendedAST):
            # Separate outputs of one partition stay disjoint across
            # dynamic shapes and strides if the allocation itself does.
            if (
                isinstance(value, ast.Call)
                and isinstance(value._type_info, SequenceType)
                and value._type_info.contents_exact
                and (source := _view_input(value, _PARTITION_OPS)) is not None
                and CompileEnvironment.current().allocation_is_non_overlapping(source)
            ):
                views.partitions.append(
                    {
                        id(item.fake_value)
                        for item in value._type_info.element_types
                        if isinstance(item, TensorType)
                    }
                )
            targets = (
                statement.targets
                if isinstance(statement, ast.Assign)
                else [statement.target]
            )
            for target in targets:
                remember_assignment(target, value._type_info)
    if len(body) != len(host.body):
        host.body = body


def _same_layout(base: torch.Tensor, other: torch.Tensor) -> bool:
    env = CompileEnvironment.current()
    return (
        base.element_size() == other.element_size()
        and base.ndim == other.ndim
        and env.known_equal(base.storage_offset(), other.storage_offset())
        and all(
            starmap(
                env.known_equal,
                zip(
                    (*base.shape, *base.stride()),
                    (*other.shape, *other.stride()),
                    strict=True,
                ),
            )
        )
    )


def _byte_span(tensor: torch.Tensor) -> tuple[int, int]:
    start = int(tensor.storage_offset()) * tensor.element_size()
    last = sum(
        (size - 1) * stride
        for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
    )
    return start, start + (last + 1) * tensor.element_size()


def _shared_window(*views: torch.Tensor) -> torch.Tensor:
    """Cover just the live views, including gaps between their elements."""
    # An allocation can end with a partial word of its widest view.
    word = min(views, key=torch.Tensor.element_size)
    width = word.element_size()
    spans = [_byte_span(t) for t in views if t.numel()]
    start = min((lo for lo, _ in spans), default=0) // width
    end = max((hi for _, hi in spans), default=0) // width
    if isinstance(word, _JaxExportTensor):
        return word._storage_window(start, end)
    return word.as_strided((end - start,), (1,), start)


def plan_shared_outputs(graphs: list[GraphInfo]) -> list[torch.Tensor]:
    """Share host allocations and return the written operands for grid ordering.

    Separate outputs would each carry the initial values of the other
    view's untouched lanes. The last writeback would lose earlier stores.
    """
    fn = DeviceFunction.current()
    host = HostFunction.current()
    groups: dict[int, dict[int, torch.Tensor]] = {}
    written: set[int] = set()
    outputs: dict[int, torch.Tensor] = {}
    for graph in graphs:
        for node in graph.graph.nodes:
            access = node.meta.get(MEMORY_ACCESS_META)
            if access is None or access.tensor not in host.tensor_to_origin:
                continue
            tensor = access.tensor
            storage = id(tensor.untyped_storage())
            groups.setdefault(storage, {})[id(tensor)] = tensor
            if access.kind is not MemoryAccessKind.LOAD:
                written.add(storage)
                outputs[id(tensor)] = tensor

    host_views = HostViews.current()
    for key, parent in host_views.runtime_reshapes.items():
        if parent in groups and key in groups and len(groups[key]) == 1:
            groups[parent].update(groups.pop(key))
            if key in written:
                written.add(parent)

    env = CompileEnvironment.current()
    for storage, operands in groups.items():
        if storage not in written:
            continue
        if len(operands) == 1:
            # Even a single expanded view cannot be copied back as a
            # whole tensor. A write to one row must reach its owner.
            (only,) = operands.values()
            if not _expanded(only):
                continue
        # Distinct caller arguments can happen to share storage at bind
        # time. Only coalesce views of one input or a local allocation.
        inputs = [t for t in env.input_sources if id(t.untyped_storage()) == storage]
        if len(inputs) > 1:
            continue
        # A surviving alias of the original allocation may have been
        # registered after a sibling that covers only part of it.
        base = inputs[0] if inputs else host_views.owners.get(storage)
        if base is None:
            base = next(
                t for t in host.tensor_to_origin if id(t.untyped_storage()) == storage
            )
        if inputs and len(operands) == 1 and id(base) in operands:
            continue
        # A local allocation may have no name of its own. Neither half
        # of full_like(...).chunk(2) covers the other. Keep disjoint
        # halves tiled and otherwise share one ref spanning the live views.
        window: list[torch.Tensor] = []
        if not inputs and (
            _expanded(base)
            or not env.known_equal(base.storage_offset(), 0)
            or not env.known_equal(
                base.numel() * base.element_size(), base.untyped_storage().nbytes()
            )
        ):
            if any(part.issuperset(operands) for part in host_views.partitions):
                continue
            # Only rank and dtype are needed for an untiled ref. At launch
            # compute the bounds from the real strides and storage offsets.
            window = [
                t for t in operands.values() if id(t.untyped_storage()) == storage
            ]
            word = min(window, key=torch.Tensor.element_size)
            base = word.as_strided(
                (word.untyped_storage().nbytes() // word.element_size(),), (1,), 0
            )
            name = fn._host_var("view_window")
            owner = TensorArg(name, base, name)
            fn.arguments.append(owner)
        else:
            owner = fn.tensor_arg(base)
        views = [t for t in operands.values() if t is not base]
        same = not window and all(
            id(view.untyped_storage()) == storage and _same_layout(base, view)
            for view in views
        )
        tilings = fn.pallas_tensor_dim_tilings
        if same:
            # Preserve compatible BlockSpecs. On an axis with different
            # windows, each access must supply its own absolute offset.
            dims = []
            for axes in zip(*(tilings[key] for key in operands), strict=True):
                bids = sorted({bid for axis in axes for bid in axis.block_ids})
                dims.append(
                    DimensionTiling(
                        all(a == axes[0] for a in axes) and axes[0].can_tile,
                        bids,
                        clamp_block=any(a.clamp_block for a in axes),
                    )
                )
            for t in (base, *views):
                tilings[id(t)] = dims
        else:
            for key in operands:
                for axis in tilings[key]:
                    axis.can_tile = False
            tilings.setdefault(id(base), [DimensionTiling(False) for _ in base.shape])
        if not same or any(
            fn.pallas_memory_space.get(k) != PallasMemorySpace.SMEM for k in operands
        ):
            fn.pallas_memory_space[id(base)] = PallasMemorySpace.VMEM
        else:
            fn.pallas_memory_space[id(base)] = PallasMemorySpace.SMEM
        shared_outputs(fn)[storage] = SharedOutput(owner, views, same, window)
    return list(outputs.values())


def _view_layout(fn: DeviceFunction, base: TensorArg, view: TensorArg) -> str:
    """Pass the actual host metadata as static arguments of the JAX trace."""
    source, target = base.host_str(), view.host_str()
    layout = fn.new_var(f"{view.name}_layout")
    fn.constexpr_arg(
        layout,
        f"(tuple({source}.shape), {source}.stride(), tuple({target}.shape), "
        f"{target}.stride(), {target}.storage_offset() * {view.fake_value.element_size()} "
        f"- {source}.storage_offset() * {base.fake_value.element_size()})",
    )
    return layout


def bind_shared_outputs(fn: DeviceFunction) -> None:
    """Bind each view to the current contents of the base, including
    writes from earlier statements, branches and grid iterations.
    """
    aliases: set[str] = set()
    conditional: dict[str, TensorArg] = {}
    env = CompileEnvironment.current()
    for group in shared_outputs(fn).values():
        base = group.base
        if group.window:
            helper = (
                HostFunction.current()
                .import_from_module(globals(), "_shared_window")
                .host_str()
            )
            operands = ", ".join(fn.tensor_arg(t).host_str() for t in group.window)
            fn.codegen.host_statements.append(
                statement_from_string(f"{base.host_str()} = {helper}({operands})")
            )
        for tensor in group.views:
            view = fn.tensor_arg(tensor)
            pads = fn.pallas_pad_info.get(id(tensor), {})
            args = ""
            if group.same_layout:
                target = fn.pallas_pad_info.setdefault(id(base.fake_value), {})
                for dim, blocks in pads.items():
                    current = target.setdefault(dim, {})
                    for bid, extra in blocks.items():
                        current[bid] = max(current.get(bid, 0), extra)
            else:
                windows = [
                    (dim, size, extra)
                    for dim, blocks in pads.items()
                    for bid, extra in blocks.items()
                    if isinstance(size := fn.resolved_block_size(bid), int)
                ]
                args = f", {_view_layout(fn, base, view)}, {tuple(windows)!r}"
            expr = base.name
            if args or tensor.dtype != base.fake_value.dtype:
                expr = (
                    f"_PallasView({expr}, {env.backend.dtype_str(tensor.dtype)}{args})"
                )
            if tensor.untyped_storage() is base.fake_value.untyped_storage():
                aliases.add(view.name)
            else:
                # Resolve an indirect reshape at the host call. On a
                # copy, keep its own ref. On a view, write through the
                # owner only and never donate its storage a second time.
                flag = fn._host_var("is_view")
                source, target_name = base.host_str(), view.host_str()
                fn.codegen.host_statements.append(
                    statement_from_string(
                        f"{flag} = {source}.untyped_storage() is {target_name}.untyped_storage()"
                    )
                )
                fn.constexpr_arg(flag)
                # Keep the launch signature fixed with a single unused
                # word. Tensor size expressions still refer to the view.
                dummy = f"{target_name}.new_empty({(1,) * tensor.ndim!r})"
                conditional[view.name] = TensorArg(
                    view.name, tensor, f"({dummy} if {flag} else {target_name})"
                )
                expr = f"{expr} if {flag} else {view.name}"
                fn.pallas_memory_space[id(tensor)] = PallasMemorySpace.VMEM
            fn.preamble.append(statement_from_string(f"{view.name} = {expr}"))
    # Keep the tensor-to-name lookup for the read/write analysis.
    # Only definite aliases can drop their parameters altogether.
    if aliases or conditional:
        fn.arguments = [
            conditional.get(arg.name, arg)
            for arg in fn.arguments
            if arg.name not in aliases
        ]


class _PallasView:
    """A live view of a Pallas output ref during JAX tracing.

    Ref.bitcast regroups the second-minor dimension on TPU and the CPU
    interpreter only accepts indexing transforms. Instead reinterpret
    values at the point of each access. A same-layout view still loads
    and stores just the selected block.
    """

    def __init__(
        self,
        ref: jax.ref.Ref,
        dtype: jax.typing.DTypeLike,
        layout: tuple[
            tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...], int
        ]
        | None = None,
        windows: tuple[tuple[int, int, int], ...] = (),
    ) -> None:
        import jax.numpy as jnp

        self.ref = ref
        self.dtype = jnp.dtype(dtype)
        # Index in units of the smaller word. Only the selected region
        # is guaranteed to contain a whole number of view elements.
        self.word = min((ref.dtype, self.dtype), key=lambda dtype: dtype.itemsize)
        self.shape = ref.shape
        self.layout = layout
        if layout is not None:
            shape, _, sizes, _, _ = layout
            self.base_slice = tuple(slice(size) for size in shape)
            self.view_slice = tuple(slice(size) for size in sizes)
            padded = list(sizes)
            for dim, width, extra in windows:
                # Match the launcher's _pallas_ds_padding even when the
                # owner is nonempty. A zero-length view still transfers
                # one full window at offset zero.
                size = padded[dim]
                padded[dim] += (-size) % width + extra if size else width
            self.shape = tuple(padded)
            self.pads = tuple((0, p - n) for p, n in zip(padded, sizes, strict=True))

    @staticmethod
    def store_scalar(
        ref: jax.ref.Ref | _PallasView,
        index: tuple[int | jax.Array, ...],
        extent: int,
        value: object,
    ) -> None:
        """A vector alias can move a scalar-only owner from SMEM to VMEM.

        Mosaic requires a vector store there. Merge one lane of the
        selected row, counting negative indices before any padding.
        A strided view already writes a vector through its inverse map.
        """
        import jax.numpy as jnp

        if isinstance(ref, _PallasView) and ref.layout is not None:
            ref[index] = value
            return
        row = (*index[:-1], slice(None))
        old = ref[row]
        lane = index[-1]
        lane = jnp.where(lane < 0, lane + extent, lane)
        ref[row] = jnp.where(
            jnp.arange(old.size) == lane, jnp.asarray(value, dtype=old.dtype), old
        )

    @staticmethod
    def _words(value: jax.Array, dtype: jax.typing.DTypeLike) -> jax.Array:
        """Regroup contiguous words on the axis Mosaic bitcasts."""
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp

        value = value.reshape(-1)
        if value.dtype.itemsize == jnp.dtype(dtype).itemsize:
            return value.view(dtype)
        # TensorCore can change bitwidth only on the second-minor axis.
        return pltpu.bitcast(value[:, None], dtype).reshape(-1)

    def _positions(
        self, window: tuple[list[int | jax.Array], list[int]] | None = None
    ) -> slice | jax.Array:
        """Gather from the owner into the view or back into the owner.

        Both layouts are in units of the smaller word. The reverse map
        has holes (-1) for words outside the view, which keep their value.
        """
        import math

        from jax import lax
        import jax.numpy as jnp

        assert self.layout is not None
        base, strides, shape, steps, offset = self.layout
        origin = offset // self.word.itemsize
        owner_ratio = self.ref.dtype.itemsize // self.word.itemsize
        ratio = self.dtype.itemsize // self.word.itemsize
        if owner_ratio != 1:
            base = (*base, owner_ratio)
            strides = (*(step * owner_ratio for step in strides), 1)
        if ratio != 1:
            shape = (*shape, ratio)
            steps = (*(step * ratio for step in steps), 1)
        if all(
            n == 1 or stride == math.prod(dims[d + 1 :])
            for dims, layout in ((base, strides), (shape, steps))
            for d, (n, stride) in enumerate(zip(dims, layout, strict=True))
        ):
            return slice(origin, origin + math.prod(shape))
        if window is not None:
            base, strides, shape, steps = shape, steps, base, strides
            origin = -origin
        addresses = jnp.full((math.prod(shape),), origin, dtype=jnp.int32)
        for dim, (size, stride) in enumerate(zip(shape, steps, strict=True)):
            if size > 1:
                axis = [1] * len(shape)
                axis[dim] = size
                addresses += jnp.broadcast_to(
                    jnp.arange(size, dtype=jnp.int32).reshape(axis) * stride, shape
                ).reshape(-1)

        # In a dense or simply sliced layout, smaller strides span less
        # than the next stride. For interleaved axes a quotient can be
        # too large. Try each possible carry and require an exact match.
        axes = sorted(
            (
                (stride, size, math.prod(base[dim + 1 :]), dim)
                for dim, (size, stride) in enumerate(zip(base, strides, strict=True))
                if size > 1 and stride
            ),
            reverse=True,
        )

        # The same word may have multiple coordinates in the view. On
        # writeback choose a coordinate in this assignment's window. In
        # particular, an expanded axis contributes no address bits but
        # still selects a row of the updated value.
        fixed: int | jax.Array = 0
        if window is not None:
            starts = window[0]
            for dim, (size, stride) in enumerate(zip(base, strides, strict=True)):
                if size > 1 and not stride:
                    fixed += starts[dim] * math.prod(base[dim + 1 :])
        spans = [
            sum((n - 1) * s for s, n, _, _ in axes[i + 1 :]) for i in range(len(axes))
        ]
        interleaved = any(
            span >= axis[0] for span, axis in zip(spans, axes, strict=True)
        )

        def invert(i: int, remaining: jax.Array) -> jax.Array:
            if i == len(axes):
                return jnp.where(remaining == 0, fixed, -1)
            step, size, weight, dim = axes[i]
            span = spans[i]
            quotient = remaining // step
            trials = min(size, span // step + 1)
            if trials == size:
                # A small, interleaved dimension may sit inside a very
                # long one. Walk at most its own number of coordinates.
                quotient = jnp.minimum(quotient, size - 1)

            def candidate(
                carry: int | jax.Array, fallback: int | jax.Array
            ) -> jax.Array:
                coordinate = quotient - carry
                rest = invert(i + 1, remaining - coordinate * step)
                valid = (coordinate >= 0) & (coordinate < size) & (rest >= 0)
                if interleaved and window is not None and dim < len(window[0]):
                    start, width = window[0][dim], window[1][dim]
                    if width < size:
                        valid &= (coordinate >= start) & (coordinate < start + width)
                return jnp.where(valid, coordinate * weight + rest, fallback)

            if span < step:
                return candidate(0, -1)
            return lax.fori_loop(0, trials, candidate, jnp.full_like(remaining, -1))

        return invert(0, addresses)

    def _read(self) -> tuple[jax.Array, jax.Array]:
        import jax.numpy as jnp

        assert self.layout is not None
        data = self._words(self.ref[self.base_slice], self.word)
        positions = self._positions()
        words = (
            data[positions]
            if isinstance(positions, slice)
            else jnp.take_along_axis(data, positions, axis=0)
        )
        view = self._words(words, self.dtype).reshape(self.layout[2])
        return data, jnp.pad(view, self.pads)

    def _window(
        self, index: object
    ) -> tuple[list[int | jax.Array], list[int], list[int]]:
        """Normalize the ref's rectangular index without slicing a JAX array."""
        from jax.experimental import pallas as pl
        import jax.numpy as jnp

        starts: list[int | jax.Array] = [0] * len(self.shape)
        sizes = list(self.shape)
        scalars = []
        parts = index if isinstance(index, tuple) else (index,)
        dim = 0
        for part in parts:
            if part is Ellipsis:
                dim += len(self.shape) + 1 - len(parts)
                continue
            if isinstance(part, slice):
                start, stop, step = part.indices(self.shape[dim])
                assert step == 1
                starts[dim], sizes[dim] = start, stop - start
            elif isinstance(part, pl.Slice):
                starts[dim], sizes[dim] = part.start, part.size
            else:
                assert self.layout is not None
                extent = self.layout[2][dim]
                starts[dim] = (
                    part % extent
                    if isinstance(part, int)
                    else jnp.asarray(part, dtype=jnp.int32) % extent
                )
                sizes[dim] = 1
                scalars.append(dim)
            dim += 1
        return starts, sizes, scalars

    def __getitem__(self, index: object) -> jax.Array:
        if self.layout is None:
            return self.ref[index].view(self.dtype)
        starts, sizes, scalars = self._window(index)
        if 0 in self.layout[2]:
            # There are no words to gather. Mosaic cannot materialize
            # a zero-sized vector and then pad it.
            import jax.numpy as jnp

            return jnp.zeros(sizes, self.dtype).squeeze(tuple(scalars))
        view = self._read()[1]
        slices = []
        for axis, (start, width) in enumerate(zip(starts, sizes, strict=True)):
            if not isinstance(start, int):
                view = _pallas_shift(view, -start, axis)
                start = 0
            slices.append(slice(start, start + width))
        return view[tuple(slices)].squeeze(tuple(scalars))

    def __setitem__(self, index: object, value: object) -> None:
        import jax.numpy as jnp

        value = jnp.asarray(value, dtype=self.dtype)
        if self.layout is None:
            self.ref[index] = value.view(self.ref.dtype)
            return
        if 0 in self.layout[2]:
            return
        data, view = self._read()
        starts, sizes, scalars = self._window(index)
        value = jnp.expand_dims(value, tuple(scalars))
        # A dynamic ref window is legal in Mosaic, a dynamic array slice
        # is not. Expand and align just the update, then select its lanes.
        value = jnp.pad(
            value,
            tuple((0, n - width) for n, width in zip(self.shape, sizes, strict=True)),
        )
        mask = True
        for axis, (start, width, n) in enumerate(
            zip(starts, sizes, self.shape, strict=True)
        ):
            if width == n:
                continue
            shape = [1] * len(self.shape)
            shape[axis] = n
            lanes = jnp.arange(n, dtype=jnp.int32).reshape(shape) - start
            mask = mask & (lanes >= 0) & (lanes < width)
            value = _pallas_shift(value, start, axis)
        updated = jnp.where(mask, value, view)[self.view_slice]
        words = self._words(updated, self.word)
        positions = self._positions((starts, sizes))
        if isinstance(positions, slice):
            # Mosaic vectors cannot have a zero-sized dimension.
            pieces = [words]
            if positions.start:
                pieces.insert(0, data[: positions.start])
            if positions.stop < data.size:
                pieces.append(data[positions.stop :])
            data = jnp.concatenate(pieces)
        else:
            replacement = jnp.take_along_axis(words, jnp.maximum(positions, 0), axis=0)
            data = jnp.where(positions >= 0, replacement, data)
        self.ref[self.base_slice] = self._words(data, self.ref.dtype).reshape(
            self.layout[0]
        )
