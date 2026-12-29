from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.affine_vector_io import _Vectorizer
from helion._compiler.cute.autotune.search_surface import _CUTE_STORE_TIER_MIN_LANES
from helion._compiler.cute.lane_invariant_division import uniform_load_predicates
from helion._compiler.cute.lane_memory_order import MemoryFacts
from helion._compiler.runtime_tensor_guards import (
    _TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY,
)
from helion._testing import cute_affine_vector_model as _model
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.cute_affine_vector_model import SOURCE as _SOURCE
from helion._testing.cute_affine_vector_model import execute as _execute
from helion._testing.cute_affine_vector_model import rewrite as _rewrite
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_codegen import tcgen05_target
from helion.autotuner.benchmarking import _make_cudagraph_replay
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing_extensions import Self

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

add_2d = import_example("aot_compile_example").add_2d


def _prefix_source(prefix: str) -> str:
    source = _SOURCE.replace(
        "address = cutlass.Int32(start) + indices_1", "address = indices_1"
    )
    for name in ("src", "out"):
        source = source.replace(f"{name}.iterator + ", f"{name}.iterator + {prefix} + ")
    return source


@pytest.mark.parametrize("length", [0, 1, 3, 4, 5, 15, 16, 17, 32])
@pytest.mark.parametrize("row", range(3))
@pytest.mark.parametrize(
    "prefix",
    [
        "cutlass.Int32(start) * cutlass.Int32(16)",
        "cutlass.Int32(start) * cutlass.Int32(8) + cutlass.Int32(start) * cutlass.Int32(8)",
    ],
)
def test_row_and_batch_prefixes_preserve_values_and_tails(
    length: int, row: int, prefix: str
) -> None:
    source = _prefix_source(prefix)
    transformed, changed = _rewrite(source)
    assert changed == 1
    expected, before = _execute(ast.parse(source), row, length)
    actual, after = _execute(transformed, row, length)
    assert actual == expected
    assert before["scalar_loads"] == before["scalar_stores"] == length
    assert after["vector_loads"] == after["vector_stores"] == length // 4
    assert after["scalar_loads"] == after["scalar_stores"] == length % 4


@pytest.mark.parametrize(
    "prefix",
    [
        "cutlass.Int32(start * 4)",
        "cutlass.Int64(start) * cutlass.Int64(16)",
        "cutlass.Int32(vec_lane_1) * cutlass.Int32(16)",
        "cutlass.Int32(2)",
    ],
)
def test_unproved_or_lane_varying_prefix_keeps_original_ast(prefix: str) -> None:
    source = _prefix_source(prefix)
    transformed, changed = _rewrite(source)
    assert changed == 0
    assert ast.dump(transformed, include_attributes=False) == ast.dump(
        ast.parse(source), include_attributes=False
    )


def test_float_before_prefix_cast_is_not_assumed_divisible() -> None:
    source = _prefix_source("cutlass.Int32(start * 4)")
    transformed, changed = _rewrite(source)
    expected, _before = _execute(ast.parse(source), 1.25, 16)
    actual, after = _execute(transformed, 1.25, 16)
    assert changed == 0
    assert actual == expected
    assert after["vector_loads"] == 0


@pytest.mark.parametrize("start", [0, 1, 2, 3, 4, 8])
def test_dynamic_prefix_alignment_uses_scalar_fallback(start: int) -> None:
    source = _prefix_source("cutlass.Int32(start)")
    transformed, changed = _rewrite(source)
    expected, _before = _execute(ast.parse(source), start, 16)
    actual, after = _execute(transformed, start, 16)
    assert changed == 1
    assert actual == expected
    assert after["vector_loads"] == (4 if start % 4 == 0 else 0)


def test_a_prefix_proven_as_written_is_proven_under_merged_flat_packets() -> None:
    """``cute_merged_flat_packets`` reads a prefix by the enclosing scope's
    definitions where the prefix as written is not proven an integer (a flat
    tile's outer coordinate).  A prefix that is one as written, a cast of a
    name, stays one whatever the name is bound to: the loop takes the
    packets it takes without the knob."""
    source = _prefix_source("cutlass.Int32(row)").replace(
        "    for tile_offset_1", "    row = start * 4\n    for tile_offset_1", 1
    )
    assert "row = start * 4" in source
    plain, changed = _rewrite(source)
    merged, changed_merged = _rewrite(source, merged_flat=True)
    assert changed == changed_merged == 1
    assert ast.dump(plain) == ast.dump(merged)


_STORE_THEN_LOAD = """
def kernel(src, out, start, length):
    acc = cutlass.Float32(0)
    for tile_offset_1 in range(0, cutlass.Int32(length), 16):
        for lane_1 in range(4):
            lane_base_1 = cutlass.Int32(tile_offset_1) + cutlass.Int32(lane_1) * 4
            for vec_lane_1 in cutlass.range_constexpr(4):
                indices_1 = lane_base_1 + cutlass.Int32(vec_lane_1)
                mask_1 = indices_1 < cutlass.Int32(length)
                if mask_1:
                    (out.iterator + PREFIX + cutlass.Int32(indices_1) * cutlass.Int32(out.layout.stride[0])).store(cutlass.Float32(1.0))
                value = (src.iterator + PREFIX + cutlass.Int32(indices_1) * cutlass.Int32(src.layout.stride[0])).load() if mask_1 else cutlass.Float32(0)
                acc = acc + value
    out.total = acc
"""


def _sum_behind_the_stores(tree: ast.Module, start: int, length: int) -> float:
    """Run ``_STORE_THEN_LOAD`` with ``src`` and ``out`` on ONE zero-filled
    buffer: the sum of what each lane loads behind its own store of 1.0."""
    stats = dict.fromkeys(
        ("scalar_loads", "scalar_stores", "vector_loads", "vector_stores"), 0
    )
    shared = [0.0] * 80
    src, out = (
        _model.Tensor(
            iterator=_model.Pointer(shared, stats),
            layout=SimpleNamespace(stride=(1,)),
        )
        for _ in range(2)
    )
    namespace: dict[str, object] = {
        "cutlass": SimpleNamespace(
            Int32=int,
            Float32=_model.Float32,
            Uint32=_model.Uint32,
            Boolean=bool,
            range_constexpr=range,
        ),
        "cute": SimpleNamespace(arch=SimpleNamespace(load=_model.vector_load)),
        "ir": SimpleNamespace(
            VectorType=SimpleNamespace(get=lambda shape, dtype: (shape, dtype))
        ),
        "_cute_store_u32_vec": _model.vector_store,
    }
    _model.Uint32.mlir_type = "i32"
    exec(
        compile(ast.fix_missing_locations(tree), "<store-then-load>", "exec"), namespace
    )
    namespace["kernel"](src, out, start, length)  # type: ignore[operator]
    return float(out.total)


def test_merged_flat_packets_move_no_load_ahead_of_a_store_without_the_proof() -> None:
    """A loop that stores and then loads, lane by lane, reads what it
    stored where the two tensors share storage.  The vectorizer takes its
    tensors for disjoint by the binding's key; ``cute_merged_flat_packets``,
    whose prefix rule makes packets of a loop that ran by element, is held
    to the pairs proven for every call of the code
    (``MemoryFacts.proven_apart``), as ``cute_realign_packet_loads`` is: a
    loop without that proof is the one the config generates without the
    knob."""
    source = _STORE_THEN_LOAD.replace("PREFIX", "cutlass.Int32(start * 4)")
    tensors = frozenset({"src", "out"})
    unproven = MemoryFacts(tensors=tensors, disjoint=(), written=frozenset({"out"}))
    proven = MemoryFacts(
        tensors=tensors,
        disjoint={frozenset(("src", "out"))},
        written=frozenset({"out"}),
    )
    integers = frozenset({"start"})
    assert _sum_behind_the_stores(ast.parse(source), 0, 4) == 4.0
    plain, changed = _rewrite(source, integer_parameters=integers, memory=proven)
    assert changed == 0
    kept, changed = _rewrite(
        source, integer_parameters=integers, memory=unproven, merged_flat=True
    )
    assert changed == 0 and ast.dump(kept) == ast.dump(plain)
    assert _sum_behind_the_stores(kept, 0, 4) == 4.0
    packed, changed = _rewrite(
        source, integer_parameters=integers, memory=proven, merged_flat=True
    )
    assert changed == 1
    # (the packets' order, right for tensors that are apart)
    assert _sum_behind_the_stores(packed, 0, 4) == 0.0


@pytest.mark.parametrize("length", [4, 16])
def test_store_tiers_narrow_no_load_ahead_of_a_store_without_the_proof(
    length: int,
) -> None:
    """Rows two elements off the packet fail the whole packet's guard.  The
    fragment ran the element loop there, also under
    ``cute_store_packet_tiers`` while only the stores had tiers; with a
    narrower load it loads every lane ahead of its stores.  So the loads of
    a loop that stores take their tiers only where the storage is proven
    apart for every call, and never in code that an unversioned AOT bundle
    may hold: the other loops keep the whole packet and its guard."""
    source = _STORE_THEN_LOAD.replace("PREFIX", "cutlass.Int32(start)")
    tensors = frozenset({"src", "out"})
    unproven = MemoryFacts(tensors=tensors, disjoint=(), written=frozenset({"out"}))
    proven = MemoryFacts(
        tensors=tensors,
        disjoint={frozenset(("src", "out"))},
        written=frozenset({"out"}),
    )
    assert _sum_behind_the_stores(ast.parse(source), 2, length) == length
    kept, changed = _rewrite(source, memory=unproven, store_tiers=True)
    assert changed == 1
    assert _sum_behind_the_stores(kept, 2, length) == length
    held, changed = _rewrite(
        source, memory=proven, store_tiers=True, unversioned_aot=True
    )
    assert changed == 1 and ast.dump(held) == ast.dump(kept)
    narrowed, changed = _rewrite(source, memory=proven, store_tiers=True)
    assert changed == 1 and ast.dump(narrowed) != ast.dump(kept)
    # (the packets' order, right for tensors that are apart)
    assert _sum_behind_the_stores(narrowed, 2, length) == 0.0


def _vector_loop(tree: ast.Module) -> ast.For:
    (loop,) = (
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "vec_lane_1"
    )
    return loop


@pytest.mark.parametrize("proven", [False, True])
@pytest.mark.parametrize("joins", [False, True])
def test_a_copy_that_joined_coordinates_needs_the_proof_to_load_ahead_of_a_store(
    proven: bool, joins: bool
) -> None:
    """The copy of a loop that is tried where the loop declines takes
    packets by the binding's key where it only divides the lane quotients,
    as before ``cute_merged_flat_packets``.  A copy whose coordinates that
    knob joined gives a loop that loads and stores the packets' order only
    where its storage is proven apart for every call."""
    tree = ast.parse(_STORE_THEN_LOAD.replace("PREFIX", "cutlass.Int32(start * 4)"))
    copy = _vector_loop(
        ast.parse(
            _STORE_THEN_LOAD.replace(
                "PREFIX", "cutlass.Int32(start) * cutlass.Int32(4)"
            )
        )
    )
    tensors = frozenset({"src", "out"})
    transformed, changed = _rewrite(
        tree,
        memory=MemoryFacts(
            tensors=tensors,
            disjoint={frozenset(tensors)} if proven else (),
            written=frozenset({"out"}),
        ),
        merged_flat=joins,
        divided={id(_vector_loop(tree)): copy},
        joined={id(copy): None} if joins else None,
    )
    assert changed == (0 if joins and not proven else 1)
    assert _sum_behind_the_stores(transformed, 0, 4) == (4.0 if changed == 0 else 0.0)


# Eight lanes whose address the proof divides with or without the knob
# (``offsets % 8``) beside a bound that only the knob rewrites, as a
# coordinate of the flat offset (``offsets // 5 < 8``).
_DIVIDED_AND_JOINED = """
def kernel(src, out, start, length):
    for lane_1 in range(1):
        for vec_lane_1 in cutlass.range_constexpr(8):
            offsets = cutlass.Int32(0) + cutlass.Int32(vec_lane_1)
            index = offsets % 8
            inside = offsets // 5 < 8
            value = (src.iterator + cutlass.Int32(index) * cutlass.Int32(src.layout.stride[0])).load()
            (out.iterator + cutlass.Int32(index) * cutlass.Int32(out.layout.stride[0])).store(cutlass.Float32(value if inside else cutlass.Float32(0)))
"""


@pytest.mark.parametrize("proven", [False, True])
def test_a_refused_joined_copy_leaves_the_loop_its_divided_copy(proven: bool) -> None:
    """With ``cute_merged_flat_packets`` the one copy of a loop holds what
    the proof divides without the knob and the coordinates the knob joins.
    Where the loop loads and stores without the storage proof that copy is
    refused, and the loop takes the copy that only divides: the packets it
    takes without the knob, not the element loop."""
    tensors = frozenset({"src", "out"})

    def rewritten(knob: bool) -> tuple[ast.Module, int]:
        tree = ast.parse(_DIVIDED_AND_JOINED)
        function = tree.body[0]
        assert isinstance(function, ast.FunctionDef)
        joined: dict[int, ast.For | None] = {}
        copies = uniform_load_predicates(
            function.body,
            constexpr_values={},
            merged_flat_strides={("src", 0): 1, ("out", 0): 1} if knob else None,
            joined=joined,
        )
        (copy,) = copies.values()
        assert ("inside = cutlass.Int32(0) < 40" in ast.unparse(copy)) == knob
        assert list(joined) == ([id(copy)] if knob else [])
        return _rewrite(
            tree,
            memory=MemoryFacts(
                tensors=tensors,
                disjoint={frozenset(tensors)} if proven else (),
                written=frozenset({"out"}),
            ),
            merged_flat=knob,
            divided=copies,
            joined=joined,
        )

    plain, changed = rewritten(False)
    assert changed == 1
    merged, changed = rewritten(True)
    assert changed == 1
    assert (ast.dump(merged) == ast.dump(plain)) == (not proven)
    assert ("cutlass.Int32(0) < 40" in ast.unparse(merged)) == proven
    for tree in (plain, merged):
        values, stats = _execute(tree, 0, 8)
        assert values[:8] == [float(lane) for lane in range(8)]
        assert stats["vector_loads"] == stats["vector_stores"] == 2
        assert stats["scalar_loads"] == stats["scalar_stores"] == 0


def _store_prefix_source(prefix: str) -> str:
    """Four fp32 lanes loaded from aligned rows and stored ``prefix``
    elements into the output: only the store's alignment is in question."""
    return _SOURCE.replace(
        "address = cutlass.Int32(start) + indices_1", "address = indices_1"
    ).replace("out.iterator + ", f"out.iterator + {prefix} + ")


@pytest.mark.parametrize("length", [5, 16])
@pytest.mark.parametrize("start", [0, 1, 2, 3])
def test_store_tiers_halve_the_packet_where_a_row_fails_the_guard(
    start: int, length: int
) -> None:
    """``cute_store_packet_tiers``: a fragment whose store prefix is no
    multiple of the four-lane packet stores two two-lane packets where it is
    even, from the same four-lane load, and scalars only where it is odd."""
    source = _store_prefix_source("cutlass.Int32(start)")
    transformed, changed = _rewrite(source, store_tiers=True)
    assert changed == 1
    text = ast.unparse(transformed)
    assert "cutlass.Int32(start) % 4 == 0" in text
    assert "cutlass.Int32(start) % 2 == 0" in text
    expected, _before = _execute(ast.parse(source), start, length)
    actual, after = _execute(transformed, start, length)
    assert actual == expected
    full, tail = divmod(length, 4)
    if start % 2:
        assert after["vector_loads"] == after["vector_stores"] == 0
        assert after["scalar_stores"] == length
    else:
        assert after["vector_loads"] == full
        assert after["vector_stores"] == full * (1 if start % 4 == 0 else 2)
        assert after["scalar_stores"] == tail


def test_without_store_tiers_a_misaligned_row_stores_scalars() -> None:
    """The knob off is the old emitter: one guard, the scalar loop behind."""
    source = _store_prefix_source("cutlass.Int32(start)")
    transformed, changed = _rewrite(source)
    assert changed == 1
    assert "% 2 == 0" not in ast.unparse(transformed)
    expected, _before = _execute(ast.parse(source), 2, 16)
    actual, after = _execute(transformed, 2, 16)
    assert actual == expected
    assert after["vector_stores"] == 0 and after["scalar_stores"] == 16


def test_store_tiers_end_at_the_first_tier_that_needs_no_guard() -> None:
    """A prefix proven even: the two-lane tier is unguarded and ends the
    chain, so no scalar loop is left for a complete fragment's stores."""
    source = _store_prefix_source("cutlass.Int32(start) * cutlass.Int32(2)")
    transformed, changed = _rewrite(source, store_tiers=True)
    assert changed == 1
    text = ast.unparse(transformed)
    assert "% 4 == 0" in text and "% 2 == 0" not in text
    for start in (1, 2):
        expected, _before = _execute(ast.parse(source), start, 16)
        actual, after = _execute(transformed, start, 16)
        assert actual == expected
        assert after["scalar_stores"] == 0
        assert after["vector_stores"] == (8 if start % 2 else 4)


class _WrappingInt(int):
    """A signed integer that wraps at 32 (six bits), standing in for the
    DSL's Int32 at a size the pointer model's 80 elements can show."""

    LIMIT = 32

    def __new__(cls, value: float) -> Self:
        return super().__new__(
            cls, (int(value) + cls.LIMIT) % (2 * cls.LIMIT) - cls.LIMIT
        )

    def __add__(self, other: int) -> Self:
        return type(self)(int(self) + int(other))

    __radd__ = __add__

    def __mul__(self, other: int) -> Self:
        return type(self)(int(self) * int(other))

    __rmul__ = __mul__


class _Int32(_WrappingInt):
    """The DSL's Int32 itself: it wraps at ``2**31``."""

    LIMIT = 2**31


@pytest.mark.parametrize("store_tiers", [False, True])
def test_store_tiers_keep_the_scalar_addresses_where_the_offset_wraps(
    store_tiers: bool,
) -> None:
    """Four lanes stored at the integer offsets 30, 31, -32 and -31: the
    offset wraps inside the fragment.  The whole packet's guard (a multiple
    of four) rules that out, the two-lane tier's does not, so its second
    packet takes the offset the scalar code computes for lane 2 instead of
    stepping the pointer two elements past the first packet."""
    source = _SOURCE.replace(
        "(src.iterator + cutlass.Int32(address)",
        "(src.iterator + cutlass.Int32(indices_1)",
    ).replace("out.iterator + ", "out.iterator + 40 + ")
    transformed, changed = _rewrite(source, store_tiers=store_tiers)
    assert changed == 1
    expected, before = _execute(ast.parse(source), 30, 4, int32=_WrappingInt)
    assert [index for index, value in enumerate(expected) if value != -123.0] == [
        8,
        9,
        70,
        71,
    ]
    actual, after = _execute(transformed, 30, 4, int32=_WrappingInt)
    assert actual == expected
    assert after["vector_stores"] == (2 if store_tiers else 0)
    assert after["scalar_stores"] == (0 if store_tiers else 4)


@pytest.mark.parametrize("length", [5, 16])
@pytest.mark.parametrize("start", [0, 1, 2, 3])
def test_store_tiers_halve_the_packets_of_a_load_whose_row_fails_the_guard(
    start: int, length: int
) -> None:
    """A load and a store ``start`` elements into their rows: a fragment
    whose prefix is no multiple of the four-lane packet loads and stores two
    two-lane packets where it is even, and elements only where it is odd."""
    source = _prefix_source("cutlass.Int32(start)")
    transformed, changed = _rewrite(source, store_tiers=True)
    assert changed == 1
    expected, _before = _execute(ast.parse(source), start, length)
    actual, after = _execute(transformed, start, length)
    assert actual == expected
    full, tail = divmod(length, 4)
    if start % 2:
        assert after["vector_loads"] == after["vector_stores"] == 0
        assert after["scalar_loads"] == after["scalar_stores"] == length
    else:
        packets = full * (1 if start % 4 == 0 else 2)
        assert after["vector_loads"] == after["vector_stores"] == packets
        assert after["scalar_loads"] == after["scalar_stores"] == tail


@pytest.mark.parametrize("start", [0, 1, 2, 3])
def test_store_tiers_narrow_a_load_beside_a_store_that_stays_whole(start: int) -> None:
    """Only the load is ``start`` elements into its row: its packets halve
    where that is even, and the store, whose alignment no guard checks,
    keeps its four-lane packet in every arm."""
    source = _SOURCE.replace(
        "address = cutlass.Int32(start) + indices_1", "address = indices_1"
    ).replace("src.iterator + ", "src.iterator + cutlass.Int32(start) + ")
    transformed, changed = _rewrite(source, store_tiers=True)
    assert changed == 1
    expected, _before = _execute(ast.parse(source), start, 16)
    actual, after = _execute(transformed, start, 16)
    assert actual == expected
    if start % 2:
        assert after["vector_loads"] == after["vector_stores"] == 0
    else:
        assert after["vector_loads"] == (4 if start % 4 == 0 else 8)
        assert after["vector_stores"] == 4
        assert after["scalar_loads"] == after["scalar_stores"] == 0


@pytest.mark.parametrize("store_tiers", [False, True])
def test_store_tiers_keep_a_loads_scalar_addresses_where_the_offset_wraps(
    store_tiers: bool,
) -> None:
    """Four lanes loaded at the integer offsets 30, 31, -32 and -31: the
    two-lane tier's second packet takes the offset the scalar code computes
    for lane 2, as a store's does, instead of a pointer step from the first
    packet."""
    source = _SOURCE.replace(
        "(out.iterator + cutlass.Int32(address)",
        "(out.iterator + cutlass.Int32(indices_1)",
    ).replace("src.iterator + ", "src.iterator + 40 + ")
    transformed, changed = _rewrite(source, store_tiers=store_tiers)
    assert changed == 1
    expected, _before = _execute(ast.parse(source), 30, 4, int32=_WrappingInt)
    # src holds its own indices: elements 70, 71, 8 and 9.
    assert expected[:4] == [value * 1.25 + 2 for value in (70, 71, 8, 9)]
    actual, after = _execute(transformed, 30, 4, int32=_WrappingInt)
    assert actual == expected
    assert after["vector_loads"] == (2 if store_tiers else 0)
    assert after["scalar_loads"] == (0 if store_tiers else 4)


# Two stores into one tensor from one lane loop, the second ``__APART__``
# elements past the first as the offsets are written.
_TWO_STORE_SOURCE = """
def kernel(src, out, start, length):
    for vec_lane_1 in cutlass.range_constexpr(4):
        offset = cutlass.Int32(start) + cutlass.Int32(vec_lane_1)
        shifted = offset + __APART__
        (out.iterator + offset).store(cutlass.Float32(10))
        (out.iterator + shifted).store(cutlass.Float32(20))
"""


@pytest.mark.parametrize("store_tiers", [False, True])
@pytest.mark.parametrize("start", [0, 2])
def test_store_tiers_keep_the_order_of_stores_that_meet_after_a_wrap(
    start: int, store_tiers: bool
) -> None:
    """Two stores into one tensor whose offsets differ by ``2**32 + 2`` as
    written and by two elements as Int32 offsets: lanes 2 and 3 of the first
    store write the elements lanes 0 and 1 of the second wrote, so the
    scalar order decides what they hold.  The whole packet's guard keeps
    such a pair apart (both stores a multiple of four lanes in, they write
    the same elements or are whole packets apart).  A narrower tier aligns
    each store to its own two-lane packet only and would flush the first
    store's packets ahead of the second's: it is declined, and the fragment
    keeps the scalar loop."""
    source = _TWO_STORE_SOURCE.replace(
        "__APART__", "cutlass.Int32(1073741824) * cutlass.Int32(4) + cutlass.Int32(2)"
    )
    transformed, changed = _rewrite(source, store_tiers=store_tiers)
    assert changed == 1
    assert "% 2 == 0" not in ast.unparse(transformed)
    expected, _before = _execute(ast.parse(source), start, 4, int32=_Int32)
    assert expected[start : start + 6] == [10.0, 10.0, 10.0, 10.0, 20.0, 20.0]
    actual, after = _execute(transformed, start, 4, int32=_Int32)
    assert actual == expected
    assert after["vector_stores"] == 0 and after["scalar_stores"] == 8


def test_store_tiers_narrow_two_stores_that_stay_apart() -> None:
    """The same loop with the stores eight elements apart: a fragment two
    elements off the packet stores both in two-lane packets."""
    source = _TWO_STORE_SOURCE.replace("__APART__", "cutlass.Int32(8)")
    transformed, changed = _rewrite(source, store_tiers=True)
    assert changed == 1
    expected, _before = _execute(ast.parse(source), 2, 4, int32=_Int32)
    actual, after = _execute(transformed, 2, 4, int32=_Int32)
    assert actual == expected
    assert after["vector_stores"] == 4 and after["scalar_stores"] == 0


@pytest.mark.parametrize(
    ("width", "packet", "tiers"),
    [
        # bf16: sixteen-byte packets of eight lanes.
        (8, 8, [(8, 8), (4, 4), (2, 2)]),
        (16, 8, [(16, 8), (8, 8), (4, 4), (2, 2)]),
        # fp32: four lanes.
        (4, 4, [(4, 4), (2, 2)]),
        (8, 4, [(8, 4), (4, 4), (2, 2)]),
        # Two lanes are the narrowest packet: no tier below them.
        (2, 2, [(2, 2)]),
    ],
)
def test_store_tier_chain(
    width: int, packet: int, tiers: list[tuple[int, int]]
) -> None:
    assert _Vectorizer._tiers(width, packet) == tiers
    # What the config normalization reads: a narrower tier exists exactly
    # from ``_CUTE_STORE_TIER_MIN_LANES`` lanes on.
    assert (len(tiers) > 1) == (width >= _CUTE_STORE_TIER_MIN_LANES)


def test_dynamic_prefix_guard_follows_original_masks() -> None:
    source = _prefix_source("cutlass.Int32(8 // cutlass.Int32(start))").replace(
        "indices_1 < cutlass.Int32(length)",
        "indices_1 < cutlass.Int32(length) and start != 0",
    )
    # The fast arm's guard would check the prefix's alignment beside the
    # mask, and the device computes every term of a dynamic ``and`` (this
    # module's ``_execute`` runs the guard as Python, whose ``and`` stops at
    # a false mask): the prefix would divide at a ``start`` of zero.  A
    # masked access whose pointer divides by anything but a positive
    # literal keeps the element loop, where the mask is in front of it.
    transformed, changed = _rewrite(source)
    assert changed == 0
    assert ast.dump(transformed) == ast.dump(ast.parse(source))
    # A literal divisor is defined for every value: the loop moves in
    # packets, and the guard follows the masks.
    literal = source.replace("8 // cutlass.Int32(start)", "8 // cutlass.Int32(2)")
    assert literal != source
    transformed, changed = _rewrite(literal)
    expected, _before = _execute(ast.parse(literal), 0, 16)
    actual, after = _execute(transformed, 0, 16)
    assert changed == 1
    assert actual == expected
    assert not any(after.values())


def test_inactive_prefix_float_conversion_is_not_speculated() -> None:
    source = _prefix_source("cutlass.Int32(start) * cutlass.Int32(16)").replace(
        "indices_1 < cutlass.Int32(length)",
        "indices_1 < cutlass.Int32(length) and start == start",
    )
    transformed, changed = _rewrite(source)
    expected, _before = _execute(ast.parse(source), float("nan"), 16)
    actual, after = _execute(transformed, float("nan"), 16)
    assert changed == 1
    assert actual == expected
    assert not any(after.values())


@pytest.mark.parametrize("prefix", ["cutlass.Int32(4)", "cutlass.Int32(2147483644)"])
def test_prefix_pointer_additions_are_not_reassociated_to_int32(prefix: str) -> None:
    source = _prefix_source(prefix).replace(
        "address = indices_1", f"address = indices_1 - {prefix}"
    )
    transformed, changed = _rewrite(source)
    expected, _before = _execute(ast.parse(source), 0, 16)
    actual, after = _execute(transformed, 0, 16)
    assert changed == 1
    assert actual == expected
    assert after["vector_loads"] == 4
    for node in ast.walk(transformed):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "load"
            and node.args
        ):
            pointer = node.args[0]
            assert isinstance(pointer, ast.BinOp)
            assert isinstance(pointer.left, ast.BinOp)
            assert isinstance(pointer.left.left, ast.Attribute)
            assert pointer.left.left.attr == "iterator"


@pytest.mark.parametrize("shape", [(256, 256), (1024, 1024), (4096, 4096)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@skipUnlessBackends(["cute"])
def test_original_dynamic_aot_add_uses_vector_memory(
    shape: tuple[int, int], dtype: torch.dtype
) -> None:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with (
            tcgen05_target(),
            mock_cuda_unavailable(),
            patch("torch.cuda._lazy_init", side_effect=AssertionError("GPU forbidden")),
        ):
            kernel = helion.kernel(
                add_2d.fn, backend="cute", static_shapes=False, autotune_effort="none"
            )
            bound = kernel._bind_isolated(
                (
                    torch.empty(shape, dtype=dtype),
                    torch.empty(shape, dtype=dtype),
                )
            )
            width = 4 if dtype is torch.float32 else 8
            code = bound.to_code(
                helion.Config(
                    block_sizes=[1, 4096],
                    num_threads=[0, 256],
                    cute_vector_widths=[1, width],
                    cute_lane_layouts=["blocked", "blocked"],
                    cute_cluster_n=1,
                )
            )
            assert "cute.arch.load(" in code
            assert f"ir.VectorType.get([{width}]" in code
            assert "_cute_store_u" in code
    finally:
        torch.set_num_threads(previous)


def _add_into_2d(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for row, column in hl.tile(x.shape):
        out[row, column] = x[row, column] + y[row, column]
    return out


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@skipUnlessBackends(["cute"])
def test_external_output_registers_alias_facts_for_vector_memory(
    dtype: torch.dtype,
) -> None:
    """A store into an ``out`` argument proves disjointness only through the
    cache-specialized alias matrix, which grid kernels register on demand."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with (
            tcgen05_target(),
            mock_cuda_unavailable(),
            patch("torch.cuda._lazy_init", side_effect=AssertionError("GPU forbidden")),
        ):
            kernel = helion.kernel(
                _add_into_2d,
                backend="cute",
                static_shapes=False,
                autotune_effort="none",
            )
            x = torch.empty((256, 256), dtype=dtype)
            # Keep every argument alive: the disjointness proof replays their
            # current storage spans while generating code.
            args = (x, torch.empty_like(x), torch.empty_like(x))
            bound = kernel._bind_isolated(args)
            assert _TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY in (
                bound.env.runtime_input_specializations
            )
            width = 4 if dtype is torch.float32 else 8
            code = bound.to_code(
                helion.Config(
                    block_sizes=[1, 4096],
                    num_threads=[0, 256],
                    cute_vector_widths=[1, width],
                    cute_lane_layouts=["blocked", "blocked"],
                    cute_cluster_n=1,
                )
            )
            assert f"ir.VectorType.get([{width}]" in code
            assert "_cute_store_u" in code
    finally:
        torch.set_num_threads(previous)


# Generated pointer-prefix memory I/O, including guarded and aliased layouts.
#
# This file is kept outside the frozen compiler and can be promoted unchanged to
# the production test suite after the component's GPU validation.


CUDA_DEVICE = "cuda"


DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
LAYOUTS = (
    "aligned",
    "padded",
    "odd_tail",
    "misaligned_rows",
    "unaligned_base",
    "inner_stride_2",
    "alias_x",
    "alias_y",
    "aligned_return",
)
SCALAR_LAYOUTS = {"unaligned_base", "inner_stride_2", "alias_x", "alias_y"}
ORIGINAL_SHAPES = ((256, 256), (1024, 1024), (4096, 4096))


def add_into_2d(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for row, column in hl.tile(x.shape):
        out[row, column] = x[row, column] + y[row, column]
    return out


def add_into_3d(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for batch, row, column in hl.tile(x.shape):
        out[batch, row, column] = x[batch, row, column] + y[batch, row, column]
    return out


def pinned_config(rank: int, dtype: torch.dtype) -> helion.Config:
    width = 4 if dtype is torch.float32 else 8
    return helion.Config(
        block_sizes=[*([1] * (rank - 1)), 4096],
        num_threads=[*([0] * (rank - 1)), 256],
        cute_vector_widths=[*([1] * (rank - 1)), width],
        cute_lane_layouts=["blocked"] * rank,
        cute_cluster_n=1,
    )


def make_kernel(rank: int, dtype: torch.dtype) -> helion.Kernel:
    return helion.kernel(
        add_into_2d if rank == 2 else add_into_3d,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        configs=[pinned_config(rank, dtype)],
    )


@dataclass
class Buffers:
    arguments: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    backings: list[torch.Tensor]
    output_owner: int

    def mutate(self, seed: int) -> None:
        for index, storage in enumerate(self.backings):
            values = torch.arange(storage.numel(), device=storage.device)
            storage.copy_(((values * 17 + seed * 29 + index * 31) % 251 - 125) / 16)
        for index, tensor in enumerate(self.arguments[:2]):
            values = torch.arange(tensor.numel(), device=tensor.device)
            tensor.copy_(
                (((values * (31 + index * 6) + seed * 47) % 1031 - 515) / 13)
                .to(tensor.dtype)
                .reshape(tensor.shape)
            )
        # Include signed zero and cancellation without relying on NaN payloads.
        left, right, _out = self.arguments
        prefix = (0,) * (left.ndim - 1)
        left[(*prefix, 0)] = -0.0
        right[(*prefix, 0)] = -0.0
        left[(*prefix, 1)] = 1.0
        right[(*prefix, 1)] = -1.0

    def expected_backings(self) -> list[torch.Tensor]:
        result = [storage.clone() for storage in self.backings]
        left, right, out = self.arguments
        destination = result[self.output_owner].as_strided(
            out.shape, out.stride(), out.storage_offset()
        )
        destination.copy_(left + right)
        return result


def make_buffers(rank: int, dtype: torch.dtype, layout: str, device: str) -> Buffers:
    columns = (
        259
        if layout in {"odd_tail", "misaligned_rows", "unaligned_base", "inner_stride_2"}
        else 256
    )
    shape = (5, columns) if rank == 2 else (3, 5, columns)
    offset = 1 if layout == "unaligned_base" else 0
    inner_stride = 2 if layout == "inner_stride_2" else 1
    backings = []
    arguments = []
    for index in range(3):
        if layout in {"aligned", "aligned_return", "alias_x", "alias_y"}:
            row_stride = columns
        elif layout == "misaligned_rows":
            row_stride = columns + 2 + index * 8
        else:
            row_stride = ((columns * inner_stride + 7) // 8 + 2 + index) * 8
        strides = (row_stride, inner_stride)
        if rank == 3:
            batch_stride = 5 * row_stride + (
                0
                if layout in {"aligned", "aligned_return", "alias_x", "alias_y"}
                else 16 * (index + 1)
            )
            strides = (batch_stride, *strides)
        size = (
            offset
            + sum(
                (dim - 1) * stride for dim, stride in zip(shape, strides, strict=True)
            )
            + 1
        )
        storage = torch.empty(size + 17, dtype=dtype, device=device)
        backings.append(storage)
        arguments.append(storage.as_strided(shape, strides, offset))
    owner = 2
    if layout in {"alias_x", "alias_y"}:
        owner = 0 if layout == "alias_x" else 1
        arguments[2] = arguments[owner]
        backings.pop()
    result = Buffers((arguments[0], arguments[1], arguments[2]), backings, owner)
    result.mutate(0)
    return result


def memory_contract(source: str, dtype: torch.dtype, layout: str) -> dict[str, object]:
    width = 4 if dtype is torch.float32 else 8
    wide_load = f"ir.VectorType.get([{width}]" in source
    wide_store = "_cute_store_u" in source
    expected_wide = layout not in SCALAR_LAYOUTS
    assert wide_load is expected_wide, (layout, width, "load", source)
    assert wide_store is expected_wide, (layout, width, "store", source)
    if layout in {"odd_tail", "misaligned_rows"}:
        assert ").load()" in source and ").store(" in source
    if layout == "misaligned_rows":
        assert f"% {width} == 0" in source
    return {
        "layout": layout,
        "wide_load": wide_load,
        "wide_store": wide_store,
        "width": width,
        "scalar_required": not expected_wide,
    }


def tensor_metadata(tensor: torch.Tensor) -> dict[str, object]:
    return {
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "storage_offset": tensor.storage_offset(),
        "dtype": str(tensor.dtype),
        "base_alignment": next(
            alignment
            for alignment in (16, 8, 4, 2, 1)
            if tensor.data_ptr() % alignment == 0
        ),
    }


def _check_call(function: Callable[[], object], buffers: Buffers) -> None:
    expected = buffers.expected_backings()
    actual = function()
    assert isinstance(actual, torch.Tensor)
    assert actual.data_ptr() == buffers.arguments[2].data_ptr()
    for observed, reference in zip(buffers.backings, expected, strict=True):
        # Includes every padding byte, guard byte, and unmodified input byte.
        assert torch.equal(observed.view(torch.uint8), reference.view(torch.uint8))


def _check_source() -> None:
    expected = os.environ.get("HELION_POINTER_PREFIX_SOURCE_ROOT")
    if expected is not None:
        assert (
            Path(helion.__file__).resolve()
            == (Path(expected) / "helion/__init__.py").resolve()
        )


def _save_case(
    name: str,
    bound: BoundKernel,
    config: helion.Config,
    source: str,
    record: dict[str, object],
) -> None:
    destination = os.environ.get("HELION_POINTER_PREFIX_ARTIFACT_DIR")
    if destination is None:
        return
    directory = Path(destination) / name
    directory.mkdir(parents=True, exist_ok=False)
    actual_path = bound.get_cached_path(config)
    assert actual_path is not None
    actual_source = Path(actual_path).read_text()
    assert actual_source == source
    (directory / "generated.py").write_text(actual_source)
    record.update(
        actual_module_path=actual_path,
        generated_sha256=hashlib.sha256(actual_source.encode()).hexdigest(),
        config=bound._normalized_config_copy(config).config,
        status="pass",
    )
    (directory / "result.json").write_text(json.dumps(record, indent=2) + "\n")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype_name", DTYPES)
@pytest.mark.parametrize("rank", [2, 3], ids=["2d", "3d"])
def test_pointer_prefix_add_into_cuda(rank: int, dtype_name: str) -> None:
    _check_source()
    dtype = DTYPES[dtype_name]
    kernel = make_kernel(rank, dtype)
    config = pinned_config(rank, dtype)
    retained: list[Buffers] = []
    for ordinal, layout in enumerate(LAYOUTS):
        buffers = make_buffers(rank, dtype, layout, "cuda")
        # Keep the original specialization's input metadata available for
        # repeated source inspection when the aligned layout is revisited.
        retained.append(buffers)
        bound = kernel.bind(buffers.arguments)
        source = bound.to_code(config)
        contract = memory_contract(source, dtype, layout)
        bound.set_config(config)

        def run(buffers: Buffers = buffers) -> torch.Tensor:
            return kernel(*buffers.arguments)

        _check_call(run, buffers)
        replay = _make_cudagraph_replay(run)
        for iteration in range(3):
            buffers.mutate(ordinal * 10 + iteration + 1)
            _check_call(replay, buffers)
        fresh = make_buffers(rank, dtype, layout, "cuda")
        fresh.mutate(71 + ordinal)
        assert fresh.arguments[0].data_ptr() != buffers.arguments[0].data_ptr()
        _check_call(lambda fresh=fresh: kernel(*fresh.arguments), fresh)
        _save_case(
            f"{rank}d-{dtype_name}-{layout}",
            bound,
            config,
            source,
            {
                **contract,
                "arguments": [tensor_metadata(tensor) for tensor in buffers.arguments],
                "eager_exact": True,
                "mutated_graph_replays_exact": 3,
                "fresh_pointer_exact": True,
                "all_backing_bytes_exact": True,
                "static_shapes": False,
            },
        )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_original_aot_add_dynamic_cuda() -> None:
    _check_source()
    dtype = torch.bfloat16
    kernel = helion.kernel(
        add_2d.fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        configs=[pinned_config(2, dtype)],
    )
    config = pinned_config(2, dtype)
    retained = []
    for shape in ORIGINAL_SHAPES:
        arguments = tuple(
            torch.empty(shape, device=CUDA_DEVICE, dtype=dtype) for _ in range(2)
        )
        retained.append(arguments)
        for tensor in arguments:
            tensor.normal_()
        bound = kernel.bind(arguments)
        source = bound.to_code(config)
        contract = memory_contract(source, dtype, "aligned")
        bound.set_config(config)

        def run(arguments: tuple[torch.Tensor, ...] = arguments) -> torch.Tensor:
            return kernel(*arguments)

        assert torch.equal(
            run().view(torch.uint8), (arguments[0] + arguments[1]).view(torch.uint8)
        )
        replay = _make_cudagraph_replay(run)
        for _iteration in range(3):
            for tensor in arguments:
                tensor.normal_()
            expected = arguments[0] + arguments[1]
            assert torch.equal(replay().view(torch.uint8), expected.view(torch.uint8))
        fresh = tuple(tensor.clone() for tensor in arguments)
        assert torch.equal(
            kernel(*fresh).view(torch.uint8), (fresh[0] + fresh[1]).view(torch.uint8)
        )
        _save_case(
            f"original-aot-add-{shape[0]}-bf16",
            bound,
            config,
            source,
            {
                **contract,
                "arguments": [tensor_metadata(tensor) for tensor in arguments],
                "eager_exact": True,
                "mutated_graph_replays_exact": 3,
                "fresh_pointer_exact": True,
                "static_shapes": False,
            },
        )
