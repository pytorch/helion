from __future__ import annotations

import builtins
import copy
import dataclasses
import functools
import importlib
import marshal
import math
import sys
import types
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch
from torch.autograd.graph import increment_version
from torch.utils._pytree import SUPPORTED_NODES
from torch.utils._pytree import GetAttrKey
from torch.utils._pytree import tree_flatten
from torch.utils._pytree import tree_unflatten

from helion._compiler.tensor_utils import exact_tensor
from helion._dist_utils import _clone_symm_mem_tensor
from helion._dist_utils import get_signal_pad_ptrs_dev
from helion._dist_utils import is_symm_mem_tensor
from helion._storage import has_storage_bytes
from helion._storage import overlapping_storages

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence
    from collections.abc import Set as AbstractSet

    from _typeshed import DataclassInstance
    from torch.utils._pytree import TreeSpec


@dataclasses.dataclass(frozen=True)
class PortableFunction:
    """A Python function serialized by code for the benchmark subprocess.

    Standard pickling refuses lambdas and closures (``matmul``'s ``epilogue``
    default, an ``addmm`` epilogue capturing the bias), which used to force the
    whole autotune to benchmark in-process -- and an in-process cuda-graph
    benchmark leaves the process in a state where every later CUDA graph of
    the kernel runs its kernel nodes ~0.35 us slower (see
    ``LocalBenchmarkProvider.setup``).  The worker rebuilds a real function
    from the marshalled code object (a reference would not do: a local
    function has none, and the generated host code reads
    ``epilogue.__closure__[i].cell_contents`` from a real function object),
    with the same cell sharing and order, defaults and keyword defaults.
    Function and private cell records preserve sharing across the whole payload;
    the parent and worker must use matching Helion builds. Globals are not
    shipped: the rebuilt function uses its defining registered module's
    namespace. An optional ``globals_module`` records that namespace when it
    differs from the public ``__module__`` metadata, as with ``functools.wraps``.
    Legacy seven-field records default to their existing module. Unregistered
    globals dictionaries keep the in-process fallback. Trusted parent-to-worker
    data, like the rest of the arguments file.
    """

    module: str
    qualname: str
    name: str
    code: bytes
    defaults: tuple[object, ...] | None
    kwdefaults: dict[str, object] | None
    closure: tuple[object, ...] | None
    globals_module: str | None = None


class _NotPortable(Exception):
    pass


@dataclasses.dataclass(frozen=True, eq=False)
class _PortableCell:
    """One closure cell in a trusted worker payload; pickle retains sharing."""

    contents: object


class _PortableTree:
    """Map callback-containing paths using one snapshot of each input node."""

    def __init__(
        self,
        args: Sequence[object],
        callback_type: type[types.FunctionType | PortableFunction],
    ) -> None:
        self.callback_type = callback_type
        self.graph = _InputCloneGraph(
            include_functions=callback_type is types.FunctionType
        )
        self.copy_ids = self.graph.copy_ids(
            args, lambda value: isinstance(value, callback_type)
        )
        self.trees: dict[int, tuple[object, object]] = {}
        self.records: dict[int, object] = {}

    def map(self, value: object, map_callback: Callable[[object], object]) -> object:
        def map_leaf(leaf: object) -> object:
            if isinstance(leaf, self.callback_type):
                return map_callback(leaf)
            if dataclasses.is_dataclass(leaf) and not isinstance(leaf, type):
                if id(leaf) in self.records:
                    return self.records[id(leaf)]
                return _copy_dataclass_fields(
                    leaf,
                    lambda field: self.map(field, map_callback),
                    self.records,
                    self.graph.record_fields(leaf),
                )
            return leaf

        return _map_input_tree(
            value, map_leaf, self.trees, self.graph.flatten, self.copy_ids
        )

    def is_recursive(self, fn: types.FunctionType) -> bool:
        # Mutable container shells can hide a callback cycle from the active
        # function stack. Check the captured graph before publishing its record;
        # cached flatten results also cover container-first argument order.
        return any(
            id(operand) in self.graph.copy_ids(operand, lambda value: value is fn)
            for operand in self.graph.function_operands(fn)
        )


def _portable_value(
    value: object,
    cells: dict[int, tuple[types.CellType, _PortableCell]],
    functions: dict[int, tuple[types.FunctionType, PortableFunction]],
    tree: _PortableTree,
) -> object:
    return tree.map(
        value,
        lambda leaf: _portable_function(
            cast("types.FunctionType", leaf), cells, functions, tree
        ),
    )


def _function_globals_module(fn: types.FunctionType) -> str | None:
    if not isinstance(fn.__module__, str):
        raise _NotPortable("function module metadata is not a module name")
    module = sys.modules.get(fn.__module__)
    if isinstance(module, types.ModuleType) and fn.__globals__ is vars(module):
        return None
    # Prefer the defining module's name, but prove the namespace by identity:
    # an exec-created dictionary can claim any __name__ without being registered.
    name = fn.__globals__.get("__name__")
    if isinstance(name, str):
        module = sys.modules.get(name)
        if isinstance(module, types.ModuleType) and fn.__globals__ is vars(module):
            return name
    for name, module in sys.modules.copy().items():
        if isinstance(module, types.ModuleType) and fn.__globals__ is vars(module):
            return name
    raise _NotPortable("globals are not a registered module namespace")


def _portable_function(
    fn: types.FunctionType,
    cells: dict[int, tuple[types.CellType, _PortableCell]],
    functions: dict[int, tuple[types.FunctionType, PortableFunction]],
    tree: _PortableTree,
) -> PortableFunction:
    if id(fn) in functions:
        return functions[id(fn)][1]
    if tree.is_recursive(fn):
        raise _NotPortable("recursive closure")
    globals_module = _function_globals_module(fn)
    try:
        code = marshal.dumps(fn.__code__)
    except ValueError as error:
        raise _NotPortable(str(error)) from error
    closure: tuple[object, ...] | None = None
    if fn.__closure__:
        values = []
        for cell in fn.__closure__:
            if id(cell) not in cells:
                try:
                    contents = cell.cell_contents
                except ValueError as error:  # an empty cell
                    raise _NotPortable("empty closure cell") from error
                cells[id(cell)] = (
                    cell,
                    _PortableCell(_portable_value(contents, cells, functions, tree)),
                )
            values.append(cells[id(cell)][1])
        closure = tuple(values)
    defaults = cast(
        "tuple[object, ...] | None",
        _portable_value(fn.__defaults__, cells, functions, tree),
    )
    kwdefaults = cast(
        "dict[str, object] | None",
        _portable_value(fn.__kwdefaults__, cells, functions, tree),
    )
    portable = PortableFunction(
        module=fn.__module__,
        qualname=fn.__qualname__,
        name=fn.__name__,
        code=code,
        defaults=defaults,
        kwdefaults=kwdefaults,
        closure=closure,
        globals_module=globals_module,
    )
    # Retain each source object as well as its replacement: identity memo keys
    # must remain valid throughout serialization of the complete argument graph.
    functions[id(fn)] = fn, portable
    return portable


def make_portable_args(args: Sequence[object]) -> Sequence[object] | None:
    """``args`` with every function leaf (and the functions in their closures
    and defaults) replaced by its :class:`PortableFunction`, or None when
    there is no function leaf or one cannot be serialized by code."""
    try:
        return _make_portable_args(args)
    except _NotPortable:
        return None


def _make_portable_args(args: Sequence[object]) -> Sequence[object] | None:
    """Return None only for no callbacks; reject unsupported callback graphs."""
    tree = _PortableTree(args, types.FunctionType)
    cells: dict[int, tuple[types.CellType, _PortableCell]] = {}
    functions: dict[int, tuple[types.FunctionType, PortableFunction]] = {}
    portable = _portable_value(args, cells, functions, tree)
    return cast("Sequence[object]", portable) if functions else None


def _resolve_value(
    value: object,
    cells: dict[int, tuple[_PortableCell, types.CellType]],
    functions: dict[int, tuple[PortableFunction, types.FunctionType]],
    tree: _PortableTree,
) -> object:
    return tree.map(
        value,
        lambda leaf: _rebuild_function(
            cast("PortableFunction", leaf), cells, functions, tree
        ),
    )


def _resolve_cell(
    value: object,
    cells: dict[int, tuple[_PortableCell, types.CellType]],
    functions: dict[int, tuple[PortableFunction, types.FunctionType]],
    tree: _PortableTree,
) -> types.CellType:
    if not isinstance(value, _PortableCell):
        # Earlier payloads stored values directly and carried no cell identity.
        return types.CellType(_resolve_value(value, cells, functions, tree))
    if id(value) not in cells:
        cell = types.CellType()
        cells[id(value)] = value, cell
        cell.cell_contents = _resolve_value(value.contents, cells, functions, tree)
    return cells[id(value)][1]


def _rebuild_function(
    portable: PortableFunction,
    cells: dict[int, tuple[_PortableCell, types.CellType]],
    functions: dict[int, tuple[PortableFunction, types.FunctionType]],
    tree: _PortableTree,
) -> types.FunctionType:
    if id(portable) in functions:
        return functions[id(portable)][1]
    code = marshal.loads(portable.code)
    try:
        function_globals = importlib.import_module(
            portable.globals_module or portable.module
        ).__dict__
    except Exception:
        function_globals = {"__builtins__": builtins, "__name__": portable.module}
    closure = (
        tuple(
            _resolve_cell(value, cells, functions, tree) for value in portable.closure
        )
        if portable.closure is not None
        else None
    )
    defaults = cast(
        "tuple[object, ...] | None",
        _resolve_value(portable.defaults, cells, functions, tree),
    )
    fn = types.FunctionType(code, function_globals, portable.name, defaults, closure)
    fn.__qualname__ = portable.qualname
    fn.__module__ = portable.module
    fn.__kwdefaults__ = cast(
        "dict[str, object] | None",
        _resolve_value(portable.kwdefaults, cells, functions, tree),
    )
    functions[id(portable)] = portable, fn
    return fn


def resolve_portable_args(args: Sequence[object]) -> Sequence[object]:
    """Rebuild the functions :func:`make_portable_args` serialized by code."""
    tree = _PortableTree(args, PortableFunction)
    cells: dict[int, tuple[_PortableCell, types.CellType]] = {}
    functions: dict[int, tuple[PortableFunction, types.FunctionType]] = {}
    return cast("Sequence[object]", _resolve_value(args, cells, functions, tree))


@functools.cache
def load_trusted_kernel_args(path: str) -> Sequence[object]:
    # Cached so re-spawning configs don't re-read the same args off disk.
    # This file is a trusted temporary artifact written by the parent
    # autotuner process. Kernel args can include user Python objects such as
    # callable epilogues, which PyTorch's weights-only loader rejects, and
    # functions the parent serialized by code (``PortableFunction``), rebuilt
    # once here so every job sees the same function objects.
    return resolve_portable_args(
        cast("Sequence[object]", torch.load(path, weights_only=False))
    )


@functools.cache
def load_private_kernel_args(path: str, slot: int) -> Sequence[object]:
    """Return a private copy of the trusted args for finalist ``slot``.

    Every slot owns distinct tensor storage, and the copies stay alive until
    :func:`release_private_kernel_args`, so finalists timed back to back read
    different addresses: one candidate's L2-resident input cannot become a
    hit for the next one. Tensor aliasing inside the arguments is preserved.
    """
    return _clone_tensor_leaves(load_trusted_kernel_args(path))


def release_private_kernel_args() -> None:
    """Drop every finalist's private argument copies (run in the worker once
    the final selection ends, so later phases get the device memory back)."""
    load_private_kernel_args.cache_clear()
    torch.cuda.empty_cache()


_EMPTY_CLOSURE_CELL = object()


def _function_operand_values(
    fn: types.FunctionType,
) -> tuple[list[object], tuple[object, ...], dict[str, object]]:
    """Read populated operands without losing the positions of empty cells."""
    cells = []
    for cell in fn.__closure__ or ():
        try:
            cells.append(cell.cell_contents)
        except ValueError:
            cells.append(_EMPTY_CLOSURE_CELL)
    return (
        cells,
        fn.__defaults__ if fn.__defaults__ is not None else (),
        fn.__kwdefaults__ if fn.__kwdefaults__ is not None else {},
    )


def _nodes_with_paths(
    tree: object,
    path: tuple[object, ...] = (),
    within: frozenset[int] = frozenset(),
    graph: _InputCloneGraph | None = None,
) -> Iterator[tuple[tuple[object, ...], object, bool]]:
    """Each node of a pytree with its path and whether it is a leaf, the leaves in the
    order of ``tree_flatten``. A path has the key of a dict, the name of a field, or a
    position where a node's type is registered without keys. So it is the same for a
    dict whose entries come in another order. (``within``: the nodes around it, one of
    which can be here again. ``graph``: what has read the tree, for the same children.)"""
    if id(tree) in within:
        return
    graph = _InputCloneGraph() if graph is None else graph
    children, spec = graph.flatten(tree)
    yield path, tree, spec.is_leaf()
    if spec.is_leaf():
        return
    keys: Sequence[object] = range(len(children))
    registered = SUPPORTED_NODES.get(type(tree))
    if registered is None:
        # (A namedtuple. As PyTorch names its fields, which a record's are not.)
        keys = [GetAttrKey(name) for name in cast("Any", tree)._fields]
    elif registered.flatten_with_keys_fn is not None:
        keys = [key for key, _ in registered.flatten_with_keys_fn(tree)[0]]
    for key, child in zip(keys, children, strict=True):
        yield from _nodes_with_paths(child, (*path, key), within | {id(tree)}, graph)


def _leaf_paths(tree: object) -> list[tuple[object, ...]]:
    return [path for path, _node, is_leaf in _nodes_with_paths(tree) if is_leaf]


def path_order(path: tuple[object, ...]) -> tuple[tuple[str, str], ...]:
    """A key to sort paths by, and to name them to other processes."""
    return tuple((type(key).__name__, repr(key)) for key in path)


def operands_with_paths(
    tree: object,
    path: tuple[object, ...] = (),
    within: frozenset[int] = frozenset(),
    graph: _InputCloneGraph | None = None,
) -> Iterator[tuple[tuple[object, ...], object]]:
    """Each place of ``tree`` that holds a tensor, a number or another value, also inside
    the records and the functions that ``_input_tree_leaves`` looks into, with its path:
    the name of a record's field, and of a variable or of a parameter that a function
    holds. (The other parameters as for ``_nodes_with_paths``.)"""
    graph = _InputCloneGraph(include_functions=True) if graph is None else graph
    for at, node, is_leaf in _nodes_with_paths(tree, path, within, graph):
        held: Iterable[tuple[str, object]]
        if not is_leaf:
            continue
        if isinstance(node, types.FunctionType):
            cells, defaults, kwdefaults = graph.function_operands(node)
            names = [*node.__code__.co_freevars, "defaults", "kwdefaults"]
            held = zip(names, [*cells, defaults, kwdefaults], strict=True)
        elif dataclasses.is_dataclass(node) and not isinstance(node, type):
            held = graph.record_fields(node)
        else:
            yield at, node
            continue
        for name, value in held:
            inside = within | {id(node)}
            yield from operands_with_paths(value, (*at, name), inside, graph)


def symmetric_tensors(
    args: Sequence[object],
    process_group_name: str | None,
    indices: AbstractSet[int] | None = None,
    graph: _InputCloneGraph | None = None,
) -> list[tuple[tuple[object, ...], torch.Tensor]]:
    """The places of the flattened ``args`` at ``indices`` (of all for None) that hold a
    tensor in symmetric memory, with their paths and in the order of these. The copy of
    such a tensor is a collective, and another rank may have the entries of a dict in
    another order."""
    graph = _InputCloneGraph(include_functions=True) if graph is None else graph
    leaves = [node for node in _nodes_with_paths(args, graph=graph) if node[2]]
    places = [
        (at, operand)
        for index, (path, leaf, _is_leaf) in enumerate(leaves)
        if indices is None or index in indices
        for at, operand in operands_with_paths(leaf, path, graph=graph)
        if isinstance(operand, torch.Tensor)
    ]
    # (Sorted first: ``is_symm_mem_tensor`` is a collective in an older PyTorch.)
    places.sort(key=lambda place: path_order(place[0]))
    return [
        (path, tensor)
        for path, tensor in places
        if is_symm_mem_tensor(tensor, process_group_name)
    ]


def _input_tree_leaves(
    tree: object, *, graph: _InputCloneGraph | None = None
) -> Iterator[object]:
    """Pytree leaves, expanding record fields and callback tensor operands.

    Registered pytree nodes retain their own flattening contract. Opaque records
    and functions expose the same fields, closure cells and defaults as cloning.
    """
    graph = _InputCloneGraph() if graph is None else graph
    return _walk_input_leaves(tree, graph, set(), set())


def _walk_input_leaves(
    value: object,
    graph: _InputCloneGraph,
    seen_operands: set[int],
    active_nodes: set[int],
) -> Iterator[object]:
    # A recursive closure would retain the graph and all its tensors
    # until cyclic collection, even after exhausting the iterator.
    if id(value) in active_nodes:
        return
    children, spec = graph.flatten(value)
    if not spec.is_leaf():
        active_nodes.add(id(value))
        for child in children:
            yield from _walk_input_leaves(child, graph, seen_operands, active_nodes)
        active_nodes.remove(id(value))
    elif isinstance(value, (types.FunctionType, PortableFunction)):
        # Transport preserves function identity, so shared callback graphs
        # are traversed once per function in either representation.
        if id(value) in seen_operands:
            return
        seen_operands.add(id(value))
        if isinstance(value, types.FunctionType):
            cells, defaults, kwdefaults = graph.function_operands(value)
        else:
            cells = value.closure or ()
            defaults = value.defaults or ()
            kwdefaults = value.kwdefaults or {}
        for operand in (*cells, defaults, kwdefaults):
            yield from _walk_input_leaves(operand, graph, seen_operands, active_nodes)
    elif isinstance(value, _PortableCell):
        # Native callbacks expose contents directly; the transport wrapper
        # must not deduplicate them. Keep the same active-path cycle guard.
        active_nodes.add(id(value))
        yield from _walk_input_leaves(
            value.contents, graph, seen_operands, active_nodes
        )
        active_nodes.remove(id(value))
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        if id(value) not in seen_operands:
            seen_operands.add(id(value))
            for _, field in graph.record_fields(value):
                yield from _walk_input_leaves(field, graph, seen_operands, active_nodes)
    else:
        yield value


def _copy_dataclass_fields(
    record: DataclassInstance,
    map_field: Callable[[object], object],
    memo: dict[int, object],
    fields: Sequence[tuple[str, object]],
) -> object:
    result = object.__new__(type(record))
    memo[id(record)] = result
    # These are runtime records, so retain nonfield metadata as well as
    # declared fields. Read slot descriptors directly to avoid user hooks.
    if hasattr(record, "__dict__"):
        vars(result).update(vars(record))
    for cls in type(record).__mro__:
        for descriptor in vars(cls).values():
            if isinstance(descriptor, types.MemberDescriptorType):
                try:
                    value = descriptor.__get__(record, type(record))
                except AttributeError:  # An uninitialized nonfield slot.
                    continue
                descriptor.__set__(result, value)
    for name, value in fields:
        object.__setattr__(result, name, map_field(value))
    return result


def _flatten_input_node(tree: object) -> tuple[list[object], TreeSpec]:
    """Flatten one level so repeated containers remain observable."""
    root = True

    def is_child(value: object) -> bool:
        nonlocal root
        if root:
            root = False
            return False
        return True

    return tree_flatten(tree, is_leaf=is_child)


class _InputCloneGraph:
    """Snapshot each input node once and find paths to replaced leaves.

    Keep original objects and the first registered flatten result alive. A
    tensor-free cycle remains the original graph; a cycle reaching a replaced
    tensor is copied in its entirety, without invoking equality or copy hooks.
    """

    def __init__(self, *, include_functions: bool = False) -> None:
        self.include_functions = include_functions
        self.nodes: dict[int, tuple[object, list[object], TreeSpec]] = {}
        self.records: dict[int, tuple[tuple[str, object], ...]] = {}
        self.functions: dict[
            int, tuple[list[object], tuple[object, ...], dict[str, object]]
        ] = {}
        self.cells: dict[int, tuple[types.CellType, object]] = {}

    def clear(self) -> None:
        """Let go of every value the graph read."""
        for read in (self.nodes, self.records, self.functions, self.cells):
            read.clear()

    def flatten(self, value: object) -> tuple[list[object], TreeSpec]:
        if id(value) not in self.nodes:
            children, spec = _flatten_input_node(value)
            self.nodes[id(value)] = (value, children, spec)
        _, children, spec = self.nodes[id(value)]
        return children, spec

    def record_fields(self, value: DataclassInstance) -> tuple[tuple[str, object], ...]:
        if id(value) not in self.records:
            self.records[id(value)] = tuple(
                (field.name, getattr(value, field.name))
                for field in dataclasses.fields(value)
            )
        return self.records[id(value)]

    def function_operands(
        self, fn: types.FunctionType
    ) -> tuple[list[object], tuple[object, ...], dict[str, object]]:
        if id(fn) not in self.functions:
            cells, defaults, kwdefaults = _function_operand_values(fn)
            for index, (cell, value) in enumerate(
                zip(fn.__closure__ or (), cells, strict=True)
            ):
                # A cell shared by several callbacks has one snapshot, even
                # when its current value is an interned scalar or an empty cell.
                cells[index] = self.cells.setdefault(id(cell), (cell, value))[1]
            self.functions[id(fn)] = cells, defaults, kwdefaults
        return self.functions[id(fn)]

    def copy_ids(
        self, tree: object, replace_leaf: Callable[[object], bool]
    ) -> set[int]:
        parents: dict[int, set[int]] = {}
        visited: set[int] = set()
        changed: set[int] = set()
        pending = [tree]
        while pending:
            value = pending.pop()
            key = id(value)
            if key in visited:
                continue
            visited.add(key)
            children, spec = self.flatten(value)
            if spec.is_leaf():
                if replace_leaf(value):
                    changed.add(key)
                if isinstance(value, types.FunctionType) and self.include_functions:
                    _, defaults, kwdefaults = self.function_operands(value)
                    closure = value.__closure__ or ()
                    children = [*closure, defaults, kwdefaults]
                    # Rebuilding a function gives every closure cell a private
                    # copy. Include all owners of those exact cells, including
                    # callbacks that hold no replaced tensor themselves.
                    parents.setdefault(key, set()).update(id(cell) for cell in closure)
                elif isinstance(value, types.CellType) and key in self.cells:
                    contents = self.cells[key][1]
                    children = [] if contents is _EMPTY_CLOSURE_CELL else [contents]
                elif dataclasses.is_dataclass(value) and not isinstance(value, type):
                    children = [field for _, field in self.record_fields(value)]
            for child in children:
                parents.setdefault(id(child), set()).add(key)
                pending.append(child)
        work = list(changed)
        while work:
            for parent in parents.get(work.pop(), ()):
                if parent not in changed:
                    changed.add(parent)
                    work.append(parent)
        return changed


def _map_input_tree(
    tree: object,
    map_leaf: Callable[[object], object],
    memo: dict[int, tuple[object, object]],
    flatten_node: Callable[
        [object], tuple[list[object], TreeSpec]
    ] = _flatten_input_node,
    copy_ids: set[int] | None = None,
) -> object:
    """Rebuild each pytree node once, retaining the registered node contract.

    Retain each original in the memo too: a custom flatten function can produce
    temporary children whose Python ids must not be reused during traversal.
    """
    if copy_ids is not None and id(tree) not in copy_ids:
        return tree
    if id(tree) in memo:
        return memo[id(tree)][1]
    children, spec = flatten_node(tree)
    if spec.is_leaf():
        result = map_leaf(tree)
        memo[id(tree)] = (tree, result)
        return result

    if type(tree) is list:
        items: list[object] = []
        memo[id(tree)] = (tree, items)
        items.extend(
            _map_input_tree(child, map_leaf, memo, flatten_node, copy_ids)
            for child in children
        )
        return items
    if type(tree) is dict:
        values: dict[object, object] = {}
        memo[id(tree)] = (tree, values)
        values.update(
            zip(
                tree,
                (
                    _map_input_tree(child, map_leaf, memo, flatten_node, copy_ids)
                    for child in children
                ),
                strict=True,
            )
        )
        return values
    mapped = [
        _map_input_tree(child, map_leaf, memo, flatten_node, copy_ids)
        for child in children
    ]
    # An immutable node may have been reached again through a mutable
    # child. Reuse the node completed by that traversal.
    if id(tree) in memo:
        return memo[id(tree)][1]
    result = tree_unflatten(mapped, spec)
    memo[id(tree)] = (tree, result)
    return result


def _copy_function_operands(
    fn: types.FunctionType,
    map_operand: Callable[[object], object],
    memo: dict[int, object],
    cell_copies: dict[int, types.CellType],
    operands: tuple[list[object], tuple[object, ...], dict[str, object]],
) -> types.FunctionType:
    cells, defaults, kwdefaults = operands
    closure = (
        tuple(
            cell_copies.setdefault(id(cell), types.CellType())
            for cell in fn.__closure__
        )
        if fn.__closure__ is not None
        else None
    )
    rebuilt = types.FunctionType(
        fn.__code__, fn.__globals__, fn.__name__, None, closure
    )
    # Publish the shell before mapping operands: functions can participate
    # in the same cyclic record/container graph as their captured tensors.
    memo[id(fn)] = rebuilt
    for cell, value in zip(closure or (), cells, strict=True):
        if value is not _EMPTY_CLOSURE_CELL:
            cell.cell_contents = map_operand(value)
    if fn.__defaults__ is not None:
        rebuilt.__defaults__ = cast("tuple[object, ...]", map_operand(defaults))
    rebuilt.__qualname__ = fn.__qualname__
    rebuilt.__module__ = fn.__module__
    if fn.__kwdefaults__ is not None:
        rebuilt.__kwdefaults__ = cast("dict[str, object]", map_operand(kwdefaults))
    return rebuilt


def _storage_union(
    group: list[tuple[int, torch.UntypedStorage]],
    *,
    residue: int | None = None,
) -> tuple[torch.UntypedStorage, int]:
    """One private byte buffer for a connected set of storage ranges."""
    _, first = group[0]
    size = max(offset + storage.nbytes() for offset, storage in group)
    if first.device.type == "mps":
        # All the wrappers name one Metal buffer.
        return max(group, key=lambda pair: pair[1].nbytes())[1].clone(), 0
    # A byte view can start before a more strictly aligned tensor.
    # Preserve the group's alignment even for unaligned DLPack bases.
    alignment = 256
    backing = torch.empty(size + alignment, dtype=torch.uint8, device=first.device)
    address = first.data_ptr() if residue is None else residue
    pad = (address - backing.data_ptr()) % alignment
    copied = 0
    for offset, storage in group:
        end = offset + storage.nbytes()
        if end > copied:
            source = torch.empty(0, dtype=torch.uint8, device=first.device).set_(
                storage, copied - offset, (end - copied,), (1,)
            )
            backing[pad + copied : pad + end].copy_(source)
            copied = end
    return backing.untyped_storage(), pad


def _copy_overlapping_storages(
    group: list[tuple[int, torch.UntypedStorage]],
    *,
    residue: int | None = None,
) -> dict[torch.UntypedStorage, torch.UntypedStorage]:
    """Storage slices keep the offsets and lengths used by _clone_restore_pairs.
    MPS wrappers share a handle and use the full buffer.
    """
    backing, pad = _storage_union(group, residue=residue)
    if backing.device.type == "mps":
        return {storage: backing for _, storage in group}
    clones: dict[torch.UntypedStorage, torch.UntypedStorage] = {}
    for offset, storage in group:
        start = pad + offset
        clones[storage] = backing[start : start + storage.nbytes()]
    return clones


def _on_storage(leaf: torch.Tensor, storage: torch.UntypedStorage) -> torch.Tensor:
    view = torch.empty(0, dtype=leaf.dtype, device=leaf.device)
    view.set_(storage, leaf.storage_offset(), leaf.size(), leaf.stride())
    if leaf.is_conj():
        view = view.conj()
    if leaf.is_neg():
        view = torch._neg_view(view)
    return view


def _clone_tensor_leaves(args: Sequence[object]) -> Sequence[object]:
    """``args`` with every tensor leaf on private storage, aliasing preserved."""
    storages: set[torch.UntypedStorage] = set()
    storage_clones: dict[torch.UntypedStorage, torch.UntypedStorage] = {}

    def select(leaf: object) -> bool:
        # The first walk of _map_leaves sees every operand before the
        # second one makes any copies. Keep one flattening of each holder.
        if not isinstance(leaf, torch.Tensor):
            return False
        if not storage_clones and has_storage_bytes(leaf):
            storages.add(leaf.untyped_storage())
        return True

    def clone_tensor(leaf: torch.Tensor) -> torch.Tensor:
        if leaf._is_zerotensor():
            return leaf.detach().clone()
        if not storage_clones:
            for group in overlapping_storages(storages):
                storage_clones.update(_copy_overlapping_storages(group))
        storage = leaf.untyped_storage()
        clone = storage_clones.get(storage)
        if clone is None:
            clone = storage.clone()
            storage_clones[storage] = clone
        return _on_storage(leaf, clone)

    try:
        return _map_leaves(args, select, clone_tensor)
    finally:
        storages.clear()
        storage_clones.clear()  # (_map_leaves leaves clone_tensor in a cycle)


def _map_tensor_leaves(
    args: Sequence[object], map_tensor: Callable[[torch.Tensor], torch.Tensor]
) -> Sequence[object]:
    """``args`` with ``map_tensor`` of every tensor leaf."""
    return _map_leaves(args, lambda leaf: isinstance(leaf, torch.Tensor), map_tensor)


def _map_leaves(
    args: Sequence[object],
    is_mapped: Callable[[object], bool],
    map_leaf: Callable[[Any], object],
) -> Sequence[object]:
    """``args`` with ``map_leaf`` of every leaf that ``is_mapped`` picks.

    Tensors a function argument captures (an ``addmm`` epilogue's bias) or
    takes as defaults are operands of the kernel too, so a function leaf is
    rebuilt with its closure cells, defaults and keyword defaults mapped the
    same way. Functions outside the mapped leaves and shared-cell components
    keep their identity. Unregistered dataclasses expose their stored fields
    just as they do to the frontend.
    Nonfield instance state stays shallow, and no initialization/copy hook runs.
    """
    object_clones: dict[int, object] = {}
    tree_clones: dict[int, tuple[object, object]] = {}
    cell_clones: dict[int, types.CellType] = {}
    graph = _InputCloneGraph(include_functions=True)
    copy_ids = graph.copy_ids(args, is_mapped)

    def clone_tree(tree: object) -> object:
        return _map_input_tree(tree, clone_leaf, tree_clones, graph.flatten, copy_ids)

    def clone_leaf(leaf: object) -> object:
        if id(leaf) in object_clones:
            return object_clones[id(leaf)]
        if is_mapped(leaf):
            result = map_leaf(leaf)
            object_clones[id(leaf)] = result
            return result
        if isinstance(leaf, types.FunctionType):
            return _copy_function_operands(
                leaf,
                clone_tree,
                object_clones,
                cell_clones,
                graph.function_operands(leaf),
            )
        if dataclasses.is_dataclass(leaf) and not isinstance(leaf, type):
            return _copy_dataclass_fields(
                leaf, clone_tree, object_clones, graph.record_fields(leaf)
            )
        return leaf

    try:
        return cast("Sequence[object]", clone_tree(args))
    finally:
        # The mutually recursive helpers keep these tables alive until
        # cyclic collection. Release their tensor references immediately.
        graph.clear()
        for copies in (object_clones, tree_clones, cell_clones):
            copies.clear()


class ArgsSnapshot:
    """The memory behind the flattened ``args`` at ``indices``, for runs of the kernel
    that are not the caller's. They get ``self.args``: tensor objects of their own on
    the same memory. So what the host code does to a tensor's layout (``hits.t_()``) or
    its autograd history does not reach the caller's. ``restore`` puts back the values,
    of which this keeps a copy in host memory. It also moves the version counter of a
    tensor that an in-place op of the host code wrote: with ``as_strided`` that can be
    memory beside the elements, which is not put back, and a pending backward pass that
    saved the tensor raises then. (A store of the device code moves no counter, as in any
    call of the kernel.)"""

    def __init__(self, args: Sequence[object], indices: AbstractSet[int]) -> None:
        aliases: list[tuple[torch.Tensor, torch.Tensor]] = []

        def alias(tensor: torch.Tensor) -> torch.Tensor:
            own = _alias(tensor)
            aliases.append((tensor, own))
            return own

        self.args = _map_tensor_leaves(args, alias)
        self._aliases = [*aliases]
        aliases.clear()  # (_map_tensor_leaves() leaves ``alias`` in a cycle.)
        leaves = tree_flatten(args)[0]
        tensors = {
            id(tensor): tensor
            for index in sorted(indices)
            for tensor in _input_tree_leaves(leaves[index])
            if isinstance(tensor, torch.Tensor)
            and tensor.layout is torch.strided
            and not tensor.is_nested
            and tensor.numel() > 0
        }
        self._kept = []
        for tensor in tensors.values():
            values = tensor.data
            if values.dtype == torch.float4_e2m1fn_x2:
                # (PyTorch cannot index packed fp4.)
                values = values.view(torch.uint8)
            memory, places = _places(values)
            kept = memory[places].to("cpu", copy=True)
            self._kept.append((tensor, memory, places, kept))

    def restore(self) -> None:
        """Restore each tensor, and raise the first error of those that cannot be."""

        def as_bytes(tensor: torch.Tensor) -> torch.Tensor:
            tensor = tensor.resolve_conj().resolve_neg().contiguous()
            return tensor.reshape(-1).view(torch.uint8)

        # (In inference mode an inference tensor has no counter to read.)
        written = [
            tensor
            for tensor, own in self._aliases
            if not own.is_inference() and own._version > 0
        ]
        errors = []
        # (An inference tensor cannot be written outside of this mode.)
        with torch.inference_mode():
            for tensor, memory, places, kept in self._kept:
                try:
                    # Only what changed is written: the memory may be read-only.
                    if torch.equal(as_bytes(memory[places].cpu()), as_bytes(kept)):
                        continue
                    if places is Ellipsis:
                        # (If it has no gaps, without a copy on its device.)
                        memory.copy_(kept)
                    else:
                        memory[places] = kept.to(memory.device)
                except Exception as error:
                    errors.append(error)
                    written.append(tensor)
        for tensor in written:
            increment_version(tensor)
        if errors:
            raise errors[0]


def _alias(tensor: torch.Tensor) -> torch.Tensor:
    """Another tensor object on the memory of ``tensor``, with a version counter and an
    autograd history of its own. Host code that asks for ``requires_grad`` or
    ``is_leaf`` gets the same answer. (Not for a nested tensor, which no kernel takes.
    And the alias of a view is no view.)"""
    own = tensor.data
    if tensor.requires_grad and not tensor.is_nested:
        with torch.inference_mode(False), torch.enable_grad():
            leaf = own.new_empty(0).requires_grad_()
            result = leaf if tensor.is_leaf else leaf * 1
        result.data = own
        own = result
    if exact_tensor(tensor):
        # A cache key reads the dims that torch.compile was told to keep static.
        vars(own).update(vars(tensor))
    return own


def _places(tensor: torch.Tensor) -> tuple[torch.Tensor, Any]:
    """A view of the memory of ``tensor`` and an index into it that takes the places of
    the elements, and nothing between them. That is never more than the memory they
    span: an expanded tensor and the windows of an unfold have many elements in one
    place."""
    dims = [
        (stride, size)
        for stride, size in zip(tensor.stride(), tensor.size(), strict=True)
        if size > 1 and stride > 0
    ]
    step = math.gcd(*(stride for stride, _ in dims)) or 1
    dims = [(stride // step, size) for stride, size in dims]
    span = 1 + sum(stride * (size - 1) for stride, size in dims)
    if math.prod(size for _, size in dims) <= span:
        sizes, strides = [n for _, n in dims], [stride * step for stride, _ in dims]
        return tensor.as_strided(sizes, strides), ...
    taken = torch.zeros(span, dtype=torch.bool)
    taken[0] = True
    for stride, size in dims:
        # The places so far, `size` times, each `stride` further on.
        copies = 1
        while copies < size:
            more = min(copies, size - copies)
            taken[more * stride :] |= taken[: -more * stride].clone()
            copies += more
    memory = tensor.as_strided([span], [step])
    # (The windows of an unfold mostly leave no gap.)
    return memory, ... if taken.all() else taken.nonzero()[:, 0].to(tensor.device)


def _clone_mps_storage_group(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
    """Clone one backing allocation and reconstruct its plain strided views."""
    storage = tensors[0].untyped_storage().clone()
    return [
        torch.empty(0, dtype=tensor.dtype, device=tensor.device).set_(
            storage, tensor.storage_offset(), tensor.size(), tensor.stride()
        )
        for tensor in tensors
    ]


def _plain_mps_tensor(tensor: torch.Tensor) -> bool:
    # Don't bypass subclass clone/deepcopy hooks or reconstruct special tensor
    # state from bytes alone. The whole storage group must use the same path.
    if not (
        exact_tensor(tensor)
        and tensor.device.type == "mps"
        and not tensor.is_nested
        and not tensor.is_quantized
        and not tensor.is_conj()
        and not tensor.is_neg()
        and not tensor._is_zerotensor()
    ):
        return False
    # Some PyTorch builds remove named tensors entirely. When present, don't
    # discard their names by rebuilding a view from storage.
    return all(name is None for name in getattr(tensor, "names", ()))


def signal_pad_places(
    args: Sequence[object], process_group_name: str | None
) -> frozenset[tuple[object, ...]]:
    """The places of ``args`` that hold a number which points to the signal pads of a
    tensor among them (``signal_pad_ptrs_dev``), by their paths."""
    if process_group_name is None:
        return frozenset()
    pads = {
        get_signal_pad_ptrs_dev(tensor, process_group_name)
        for _path, tensor in symmetric_tensors(args, process_group_name)
    }
    return frozenset(
        path
        for path, value in operands_with_paths(args)
        if type(value) is int and value in pads
    )


def without_signal_pads(
    args: Sequence[object], places: AbstractSet[tuple[object, ...]]
) -> Sequence[object]:
    """``args`` without the numbers at ``places`` (``signal_pad_places``). Each copy of
    the arguments has signal pads of its own, also where a run puts another tensor in the
    place of the one that they belong to."""
    if not places:
        return args
    pads = {
        value
        for path, value in operands_with_paths(args)
        if type(value) is int and path in places
    }
    return _map_leaves(
        args, lambda leaf: type(leaf) is int and leaf in pads, lambda leaf: None
    )


def _storage_bytes(tensor: torch.Tensor) -> torch.Tensor:
    """A byte view of the whole storage of ``tensor``."""
    storage = tensor.untyped_storage()
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        storage, 0, (storage.nbytes(),), (1,)
    )


def _clone_restore_pairs(
    clones: Sequence[object], originals: Sequence[object]
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """``(target, source)`` tensors whose ``target.copy_(source)`` puts the
    values of ``originals`` back into ``clones`` (``_clone_args`` of them),
    at the clones' addresses: one pair per cloned storage.

    Where the clone kept the whole storage of its original (an alias group,
    a lone view's layout), the pair is byte views of the two storages: a
    view of the group may overlap itself (an expanded alias), which a copy
    into it would refuse, and the bytes restore every view of the storage
    at once. That takes storages that hold the same bytes for the same
    values: as large as each other, with the tensor at the same offset and
    strides in both, and read the same way. An original that PyTorch reads
    negated or conjugated (its neg or conj bit; the storage holds the
    untransformed bytes) is cloned into a storage of its own that holds the
    values, without the bit, unless the grouped copy kept it. Such
    a value copy, and a compact clone of one
    contiguous tensor, is restored through detached views of the two
    tensors, which copy values. No target is a leaf that requires grad, so
    the copies run in any grad mode.
    """
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    seen: set[int] = set()
    for clone, original in zip(
        _input_tree_leaves(clones), _input_tree_leaves(originals), strict=True
    ):
        if (
            not isinstance(clone, torch.Tensor)
            or not isinstance(original, torch.Tensor)
            or clone is original
        ):
            continue
        if clone.layout is not torch.strided:
            pairs.append((clone.detach(), original.detach()))
            continue
        key = clone.untyped_storage()._cdata
        if key in seen:
            continue
        seen.add(key)
        same_bytes = (
            clone.is_neg() == original.is_neg()
            and clone.is_conj() == original.is_conj()
            and clone.untyped_storage().nbytes() == original.untyped_storage().nbytes()
            and clone.storage_offset() == original.storage_offset()
            and clone.stride() == original.stride()
        )
        if same_bytes:
            pairs.append((_storage_bytes(clone), _storage_bytes(original)))
        else:
            pairs.append((clone.detach(), original.detach()))
    return pairs


def _compact_clone(tensor: torch.Tensor) -> torch.Tensor:
    """A copy of a contiguous ``tensor`` without the rest of its storage, as far from a
    multiple of 32 bytes as ``tensor`` is, with the bytes from there in its storage.

    A kernel is compiled for that distance, and for a multiple of 16 bytes ahead of
    ``tensor`` in its storage. One that loads rows of ``x = buf[1:64001].view(64, 1000)``
    by TMA starts there, and refuses ``x.clone()``, the start of a storage of its own."""
    if (
        tensor.layout is not torch.strided
        or tensor.is_quantized
        # (the address of a tensor on MPS or XLA is none)
        or tensor.device.type not in ("cpu", "cuda", "xpu")
    ):
        return tensor.clone()
    # (CuTe compiles vector loads of up to 32 bytes for a known address.)
    distance = tensor.data_ptr() % 32
    first, rest = divmod(distance, tensor.element_size())
    if distance == 0 or rest:
        return tensor.clone()
    storage = tensor.new_empty(first + tensor.numel()).untyped_storage()
    compact = tensor.new_empty(0).set_(storage, first, tensor.shape, tensor.stride())
    return compact.copy_(tensor)


def _clone_args(
    args: Sequence[object],
    process_group_name: str | None,
    idx_to_clone: Sequence[int] | None = None,
    *,
    preserve_storage: bool = False,
    in_ordinary_memory: bool = False,
    before_rendezvous: Callable[[], None] | None = None,
) -> Sequence[object]:
    """Clone selected tensor leaves while preserving their alias topology.

    If a selected ordinary tensor shares storage with another tensor argument,
    clone that whole argument alias group.  This keeps view offsets, strides,
    mixed-dtype storage aliases, and duplicate references intact while still
    isolating the cloned group from both the caller and other candidates.
    ``preserve_storage`` also retains the full storage and offset of a lone
    contiguous view, as required when replaying a standalone kernel's layout.
    Indices remain positions in the ordinary pytree flattening: an unregistered
    dataclass or function occupies one slot, which selects its stored fields
    or populated closure/default operands. Functions outside replaced storage
    and shared-cell paths retain their identity.
    The copy of a tensor in symmetric memory is in such memory too, and a
    collective. ``in_ordinary_memory``: every copy is an ordinary one, of which the
    other ranks need not know.
    """

    clone_indices = None if idx_to_clone is None else set(idx_to_clone)

    def _should_clone(idx: int) -> bool:
        return clone_indices is None or outer_indices[idx] in clone_indices

    args_flat: list[object] = []
    outer_indices: list[int] = []
    graph = _InputCloneGraph(include_functions=True)
    next_outer_index = 0
    active_nodes: set[int] = set()

    def collect(
        value: object,
        outer_index: int | None = None,
        seen_operands: set[int] | None = None,
    ) -> None:
        nonlocal next_outer_index
        if id(value) in active_nodes:
            return
        children, spec = graph.flatten(value)
        if not spec.is_leaf():
            active_nodes.add(id(value))
            for child in children:
                collect(child, outer_index, seen_operands)
            active_nodes.remove(id(value))
            return
        if outer_index is None:
            outer_index = next_outer_index
            next_outer_index += 1
            seen_operands = set()
        assert seen_operands is not None
        if isinstance(value, types.FunctionType):
            if id(value) not in seen_operands:
                seen_operands.add(id(value))
                cells, defaults, kwdefaults = graph.function_operands(value)
                for operand in (*cells, defaults, kwdefaults):
                    collect(operand, outer_index, seen_operands)
        elif dataclasses.is_dataclass(value) and not isinstance(value, type):
            if id(value) not in seen_operands:
                seen_operands.add(id(value))
                for _, field in graph.record_fields(value):
                    collect(field, outer_index, seen_operands)
        else:
            args_flat.append(value)
            outer_indices.append(outer_index)

    collect(args)
    tensor_replacements: dict[int, torch.Tensor] = {}
    signal_pad_replacements: dict[int, int] = {}
    if not in_ordinary_memory and any(
        _should_clone(i)
        and isinstance(arg, torch.Tensor)
        and is_symm_mem_tensor(arg, process_group_name)
        for i, arg in enumerate(args_flat)
    ):
        for _path, arg in symmetric_tensors(
            args, process_group_name, clone_indices, graph
        ):
            arg_id = id(arg)
            if arg_id not in tensor_replacements:
                new_arg = _clone_symm_mem_tensor(
                    arg, process_group_name, before_rendezvous=before_rendezvous
                )
                signal_pad_replacements[
                    get_signal_pad_ptrs_dev(arg, process_group_name)
                ] = get_signal_pad_ptrs_dev(new_arg, process_group_name)
                tensor_replacements[arg_id] = new_arg

    def _storage_id(tensor: torch.Tensor) -> int | None:
        if tensor.layout is not torch.strided:
            return None
        try:
            return tensor.untyped_storage()._cdata
        except RuntimeError:
            return None

    # Select entire storage groups. A second wrapper over any of their
    # bytes (DLPack, frombuffer) can extend the group transitively.
    selected: set[tuple[str, int]] = set()
    seen_tensor_ids: set[int] = set()
    storage_groups: dict[tuple[str, int], list[torch.Tensor]] = {}
    for i, arg in enumerate(args_flat):
        if not isinstance(arg, torch.Tensor) or id(arg) in tensor_replacements:
            continue
        storage_id = _storage_id(arg)
        key = ("storage", storage_id) if storage_id is not None else ("tensor", id(arg))
        if _should_clone(i):
            selected.add(key)
        if id(arg) not in seen_tensor_ids:
            seen_tensor_ids.add(id(arg))
            storage_groups.setdefault(key, []).append(arg)

    if selected and len(storage_groups) > 1:
        ordinary = [
            tensors[0].untyped_storage()
            for (kind, _), tensors in storage_groups.items()
            if kind == "storage" and has_storage_bytes(tensors[0])
        ]
        for group in overlapping_storages(ordinary):
            if not any(("storage", storage._cdata) in selected for _, storage in group):
                continue
            copies = _copy_overlapping_storages(group)
            # Tensor.__deepcopy__ consults the torch sub-memo for its
            # storage. A derived tensor can share a wrapper with a plain
            # tensor and still needs the derived type's copy hooks.
            memo: dict[Any, Any] = {"torch": {s._cdata: t for s, t in copies.items()}}
            for storage, clone in copies.items():
                for tensor in storage_groups.pop(("storage", storage._cdata)):
                    if (
                        exact_tensor(tensor)
                        and not tensor.is_quantized
                        and not tensor.is_nested
                    ):
                        private = _on_storage(tensor, clone)
                    elif (
                        type(tensor).__deepcopy__ is torch.Tensor.__deepcopy__
                        and type(tensor).new_empty is torch.Tensor.new_empty
                        and not torch._C._dispatch_keys(tensor).has(
                            torch._C.DispatchKey.Python
                        )
                        and not tensor.is_quantized
                        and not tensor.is_nested
                    ):
                        # A plain subclass inherits new_empty, which can
                        # return a base Tensor and defeat Tensor.__deepcopy__.
                        private = _on_storage(tensor, clone).as_subclass(type(tensor))
                    else:
                        private = copy.deepcopy(tensor.detach(), memo)
                    tensor_replacements[id(tensor)] = private.requires_grad_(
                        tensor.requires_grad
                    )

    for key, tensors in storage_groups.items():
        if key not in selected:
            continue
        kind, _ = key
        first = tensors[0]
        if not preserve_storage and len(tensors) == 1 and first.is_contiguous():
            # Keep the compact clone for a contiguous singleton, including
            # slices of a larger allocation.
            clones = [_compact_clone(first.detach())]
        elif kind == "storage" and all(map(_plain_mps_tensor, tensors)):
            # MPS Tensor.__deepcopy__ clones views independently, which can
            # repack strides and split aliases. Copy the storage once instead.
            clones = _clone_mps_storage_group(tensors)
        else:
            # Deepcopy aliased detached tensors together: where PyTorch copies
            # their storage, its memo preserves cross-view aliases, offsets,
            # strides, mixed dtypes and a lone non-contiguous layout.
            clones = copy.deepcopy([tensor.detach() for tensor in tensors])
        for tensor, clone in zip(tensors, clones, strict=True):
            clone.requires_grad_(tensor.requires_grad)
            tensor_replacements[id(tensor)] = clone

    object_copies: dict[int, object] = {}
    cell_copies: dict[int, types.CellType] = {}
    tree_copies: dict[int, tuple[object, object]] = {}
    copy_ids = graph.copy_ids(
        args,
        lambda value: (
            id(value) in tensor_replacements
            or (isinstance(value, int) and value in signal_pad_replacements)
        ),
    )

    def replace_leaf(arg: object) -> object:
        if isinstance(arg, torch.Tensor) and id(arg) in tensor_replacements:
            return tensor_replacements[id(arg)]
        if isinstance(arg, int) and arg in signal_pad_replacements:
            return signal_pad_replacements[arg]
        if isinstance(arg, types.FunctionType):
            if id(arg) not in object_copies:
                _copy_function_operands(
                    arg,
                    replace_tree,
                    object_copies,
                    cell_copies,
                    graph.function_operands(arg),
                )
            return object_copies[id(arg)]
        if dataclasses.is_dataclass(arg) and not isinstance(arg, type):
            if id(arg) not in object_copies:
                _copy_dataclass_fields(
                    arg, replace_tree, object_copies, graph.record_fields(arg)
                )
            return object_copies[id(arg)]
        return arg

    def replace_tree(value: object) -> object:
        return _map_input_tree(
            value, replace_leaf, tree_copies, graph.flatten, copy_ids
        )

    try:
        return cast("Sequence[object]", replace_tree(args))
    finally:
        # collect calls itself, and replace_leaf and replace_tree each other:
        # cycles through their closure cells that only the collector frees.
        # Empty what those cells hold of the source and of the clones, so
        # that both die with the caller's references to them.
        graph.clear()
        args_flat.clear()
        for copies in (tensor_replacements, object_copies, cell_copies, tree_copies):
            copies.clear()
