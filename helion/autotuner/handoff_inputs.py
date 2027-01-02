"""Replay handoff inputs without their original Python classes or allocations."""

from __future__ import annotations

import dataclasses
import functools
import types
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple
from typing import cast

import torch
from torch.utils._pytree import is_namedtuple
from torch.utils._pytree import tree_flatten
from torch.utils._pytree import tree_map

from .._storage import overlapping_storages
from .benchmark_provider import _clone_args
from .kernel_args import _copy_overlapping_storages
from .kernel_args import _InputCloneGraph
from .kernel_args import _on_storage
from .tensor_serialization import save_tensor_tree

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence
    from pathlib import Path


@dataclasses.dataclass
class _NamedTupleInput:
    name: str
    fields: tuple[str, ...]
    values: tuple[object, ...]


@dataclasses.dataclass
class _SavedInputs:
    value: object
    storage_residues: tuple[int, ...]


@functools.cache
def _namedtuple_type(name: str, fields: tuple[str, ...]) -> type[tuple[object, ...]]:
    # Inputs and references need the same reconstructed pytree node type.
    factory = cast("Callable[..., type[tuple[object, ...]]]", NamedTuple)
    return factory(name, [(field, object) for field in fields])


def _storage_residues(value: object) -> tuple[int, ...]:
    # CUDA allocations guarantee 256-byte alignment; preserve pointer facts up
    # to that boundary, including DLPack views whose storage base is unaligned.
    return tuple(
        item.untyped_storage().data_ptr() % 256
        for item in tree_flatten(value)[0]
        if isinstance(item, torch.Tensor)
    )


def _restore_alignment(value: object, residues: tuple[int, ...]) -> object:
    tensors = [
        item for item in tree_flatten(value)[0] if isinstance(item, torch.Tensor)
    ]
    wanted = {
        tensor.untyped_storage(): residue
        for tensor, residue in zip(tensors, residues, strict=True)
    }
    storages: dict[torch.UntypedStorage, torch.UntypedStorage] = {}
    for group in overlapping_storages(wanted):
        _, first = group[0]
        if first.data_ptr() % 256 != wanted[first]:
            storages.update(_copy_overlapping_storages(group, residue=wanted[first]))
    replacements: dict[int, torch.Tensor] = {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        residue = wanted[storage]
        if storage.data_ptr() % 256 == residue or id(tensor) in replacements:
            continue
        if storage not in storages:
            storages.update(_copy_overlapping_storages([(0, storage)], residue=residue))
        replacement = _on_storage(tensor, storages[storage])
        replacement.requires_grad_(tensor.requires_grad)
        replacements[id(tensor)] = replacement
    return tree_map(lambda item: replacements.get(id(item), item), value)


def _clone_inputs(args: Sequence[object]) -> Sequence[object]:
    return cast(
        "Sequence[object]",
        _restore_alignment(
            _clone_args(args, None, preserve_storage=True), _storage_residues(args)
        ),
    )


def _require_callback_free_inputs(value: object) -> None:
    # Reuse the supported argument graph, including declared record fields.
    # Handoff replay cannot restore callback captures with tensor alignment.
    graph = _InputCloneGraph()
    if graph.copy_ids(value, lambda item: isinstance(item, types.FunctionType)):
        raise TypeError(
            "Standalone handoff inputs do not support Python callbacks; "
            "pass their tensor and scalar operands explicitly."
        )


def _save_inputs(value: object, path: str | Path) -> None:
    _require_callback_free_inputs(value)

    def encode(item: object) -> object:
        if is_namedtuple(item):
            item = cast("Any", item)
            return _NamedTupleInput(
                type(item).__name__,
                item._fields,
                tree_map(encode, tuple(item), is_leaf=is_namedtuple),
            )
        return item

    save_tensor_tree(
        _SavedInputs(
            tree_map(encode, value, is_leaf=is_namedtuple), _storage_residues(value)
        ),
        path,
    )


def _load_inputs(path: str | Path) -> object:
    saved = torch.load(path, weights_only=False)
    _require_callback_free_inputs(
        saved.value if isinstance(saved, _SavedInputs) else saved
    )
    if not isinstance(saved, _SavedInputs):
        return saved  # Older bundles stored the argument tree directly.

    def decode(item: object) -> object:
        if isinstance(item, _NamedTupleInput):
            return _namedtuple_type(item.name, item.fields)(
                *tree_map(decode, item.values)
            )
        return item

    return _restore_alignment(tree_map(decode, saved.value), saved.storage_residues)
