"""The ``cute_masked_packets`` knob: a mask that is one value for all the
lanes of a packet decides that packet's load or store by itself.

The affine lane vectorizer (``affine_vector_io``) moves a fragment in packets
inside one arm whose guard is the conjunction of every mask of the loop, and
element by element otherwise.  A row that one ``extra_mask`` turns off (a
row past the live count, a store only some launches need, a row without an
address) then costs the element loop, and takes every other access of the
row with it.  Under the knob the terms of a mask that read no lane stay with
their access: a load they turn off is a predicated packet of zeros, a store
they turn off is skipped, the address checks of an access count only where
it is on, and a fragment whose stores are all off runs nothing.  The knob is
off by default, so a saved config renders the code it was tuned with; a
search has it as a field where the kernel has a masked access through a
device pointer, and the seeds of such a kernel name it on the row tiles of a
launch whose rows may be off.  The GPU numerics are at the end of the module.
"""

from __future__ import annotations

import ast
import itertools
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.affine_vector_io import _disjunction
from helion._compiler.cute.affine_vector_io import _plain_address
from helion._compiler.cute.affine_vector_io import _Vectorizer
from helion._compiler.cute.cache_policy_loads import CachePolicy
from helion._compiler.cute.state import UnevenTile
from helion._compiler.cute.target_facts import TargetFacts
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing.cute_affine_vector_model import Float32
from helion._testing.cute_affine_vector_model import Pointer
from helion._testing.cute_affine_vector_model import Tensor
from helion._testing.cute_affine_vector_model import Uint32
from helion._testing.cute_affine_vector_model import execute
from helion._testing.cute_affine_vector_model import predicated_vector_load
from helion._testing.cute_affine_vector_model import rewrite
from helion._testing.cute_affine_vector_model import vector_load
from helion._testing.cute_affine_vector_model import vector_store
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

# Source checks, in the CPU lane: CUDA hidden and native compilation
# forbidden.  The GPU numerics at the end of the module are marked ``cuda``.
pytestmark = [pytest.mark.cpu_only, pytest.mark.cpu_render(TargetFacts())]

_KNOB = "cute_masked_packets"

# -- the vectorizer, on a pointer model ------------------------------------

# One memory of fp32 elements holds the output tensor and what the device
# addresses point at.  A fragment of four lanes is one 16-byte packet, one of
# eight is two.  ``live``, ``valid`` and ``extra`` are the masks that read no
# lane (a row's predicates); ``mask_1`` is the tile's bound.
_DEVICE = (
    "cute.make_ptr(cutlass.Float32, cutlass.Int64({address}), cute.AddressSpace.gmem)"
    " + cutlass.Int32(indices_1) * cutlass.Int32(1)"
)
_OUT = "out.iterator + cutlass.Int32(indices_1) * cutlass.Int32(out.layout.stride[0])"
_HEAD = """
def kernel(out, source, target, length, live, valid, extra):
    for tile_offset_1 in range(0, 16, 16):
        for lane_1 in range(16 // {lanes}):
            lane_base_1 = cutlass.Int32(tile_offset_1) + cutlass.Int32(lane_1) * {lanes}
            for vec_lane_1 in cutlass.range_constexpr({lanes}):
                indices_1 = lane_base_1 + cutlass.Int32(vec_lane_1)
                mask_1 = indices_1 < cutlass.Int32(length)
"""


def _load(pointer: str, mask: str, name: str = "value") -> str:
    return (
        f"                {name} = ({pointer}).load() if {mask} and mask_1"
        " else cutlass.Float32(0)\n"
    )


def _store(pointer: str, mask: str, value: str) -> str:
    return (
        f"                if {mask} and mask_1:\n"
        f"                    ({pointer}).store(cutlass.Float32({value}))\n"
    )


# A row gathered through its address: rows past the live count are not
# written, a live row without an address is written as zeros.
_GATHER = (
    _HEAD.format(lanes=4)
    + _load(_DEVICE.format(address="source"), "valid")
    + _store(_OUT, "live", "value * 2 + 1")
)
# A row scattered to its address, where it has one.
_SCATTER = (
    _HEAD.format(lanes=4)
    + _load(_OUT, "valid")
    + _store(_DEVICE.format(address="target"), "valid", "value * 2 + 1")
)


# One load and two stores, the second one needed by some launches only.
def _two_stores(lanes: int) -> str:
    return (
        _HEAD.format(lanes=lanes)
        + _load(_DEVICE.format(address="source"), "live")
        + _store(_OUT, "live", "value * 2 + 1")
        + _store(_DEVICE.format(address="target"), "extra", "value + 3")
    )


_TWO_STORES, _TWO_STORES8 = _two_stores(4), _two_stores(8)
# Each kernel with the row masks it reads.
_KERNELS = {
    "gather": (_GATHER, ("live", "valid")),
    "scatter": (_SCATTER, ("valid",)),
    "two stores": (_TWO_STORES, ("live", "extra")),
}
# The parameters of ``kernel`` that hold integers, as the device function's
# integer arguments do: the two addresses and the length.
_INTEGERS = frozenset({"source", "target", "length"})

_OUT_AT = 128
# Elements the two device addresses point at: whole packets away from
# everything else a kernel touches.
_SOURCE, _TARGET = 16, 224
_STATS = (
    "scalar_loads",
    "scalar_stores",
    "vector_loads",
    "vector_stores",
    "predicated_off",
)


def _run(
    tree: ast.Module,
    length: int,
    *,
    live: Any = True,
    valid: Any = True,
    extra: Any = True,
    source: int = 4 * _SOURCE,
    target: int = 4 * _TARGET,
) -> tuple[list[float], dict[str, int]]:
    """Run ``kernel`` with ``out`` at element ``_OUT_AT`` of the memory and
    the device addresses ``source`` and ``target`` (bytes; an address that
    is no element of the memory fails where it is dereferenced)."""
    stats = dict.fromkeys(_STATS, 0)
    memory = [float(value) for value in range(320)]
    out = Tensor(
        iterator=Pointer(memory, stats, _OUT_AT), layout=SimpleNamespace(stride=(1,))
    )

    def make_ptr(dtype: type, address: int, space: str) -> Pointer:
        assert dtype is Float32 and space == "gmem"
        return _Address(memory, stats, address)

    namespace: dict[str, Any] = {
        "cutlass": SimpleNamespace(
            Int32=int,
            Int64=int,
            Float32=Float32,
            Uint32=Uint32,
            Boolean=bool,
            range_constexpr=range,
        ),
        "cute": SimpleNamespace(
            arch=SimpleNamespace(load=vector_load),
            make_ptr=make_ptr,
            AddressSpace=SimpleNamespace(gmem="gmem"),
        ),
        "ir": SimpleNamespace(
            VectorType=SimpleNamespace(get=lambda shape, dtype: (shape, dtype))
        ),
        "_cute_store_u32_vec": vector_store,
        "_cute_load_v16b_if": predicated_vector_load,
    }
    Uint32.mlir_type = "i32"
    exec(compile(tree, "<masked-packet-check>", "exec"), namespace)
    namespace["kernel"](out, source, target, length, live, valid, extra)
    return memory, stats


class _Address(Pointer):
    """A device address in bytes: any value until it is dereferenced."""

    def __init__(self, values: list[float], stats: dict[str, int], address: int):
        super().__init__(values, stats, 0)
        self.address = address

    def __add__(self, offset: int) -> Pointer:
        address = self.address + 4 * int(offset)
        if address % 4:
            return _Address(self.values, self.stats, address)
        return Pointer(self.values, self.stats, address // 4)

    def toint(self) -> int:
        return self.address

    def load(self) -> Float32:
        raise AssertionError("an element at an address off its element")

    def store(self, value: float) -> None:
        raise AssertionError("an element at an address off its element")


def _packets(source_text: str, **knobs: Any) -> ast.Module:
    knobs.setdefault("integer_parameters", _INTEGERS)
    tree, changed = rewrite(
        source_text, device_pointers=True, masked_packets=True, **knobs
    )
    assert changed == 1
    return tree


def _arms(tree: ast.AST) -> list[ast.If]:
    """The statements that choose between packets and elements: an ``if``
    whose body sets up a packet."""
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and any(
            isinstance(statement, ast.Assign)
            and isinstance(statement.targets[0], ast.Name)
            and statement.targets[0].id.startswith("_helion_affine_")
            for statement in node.body
        )
    ]


def _wrapper(tree: ast.AST) -> ast.If | None:
    """The test the whole lane loop runs under, if it has one."""
    (arm, *_narrower) = _arms(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and node.body == [arm] and not node.orelse:
            return node
    return None


@pytest.mark.parametrize("kernel", list(_KERNELS))
def test_the_knob_decides_what_a_lane_independent_mask_conditions(kernel: str) -> None:
    source_text, masks = _KERNELS[kernel]
    plain, _ = rewrite(source_text, device_pointers=True, integer_parameters=_INTEGERS)
    # Off: every mask of the loop is a term of the one guard of its packets,
    # and nothing stands around that choice.
    (arm,) = _arms(plain)
    guard = ast.unparse(arm.test)
    assert all(name in guard for name in masks)
    assert _wrapper(plain) is None
    assert "_cute_load_v16b_if" not in ast.unparse(plain)
    # On: the loop runs where a store is on, and a mask is a term of the
    # choice only in front of the address check of its own access.
    masked = _packets(source_text)
    (arm,) = _arms(masked)
    guard = ast.unparse(arm.test)
    for name in masks:
        assert name not in guard.replace(f"not {name} or", "")
    wrapper = _wrapper(masked)
    assert wrapper is not None
    stores = {"gather": "live", "scatter": "valid", "two stores": "live or extra"}
    assert ast.unparse(wrapper.test) == stores[kernel]


# Each kernel at every value of the row masks it reads, which interact (the
# accesses that are on decide what the arm has to prove and whether the loop
# runs at all), at four lengths: no fragment, a tail alone, fragments with a
# tail and the whole tile, since a tail runs the element loop under the same
# masks.  One rewritten tree a kernel; 40 runs in all.
@pytest.mark.parametrize("kernel", list(_KERNELS))
def test_masked_packets_write_what_the_elements_write(kernel: str) -> None:
    source_text, names = _KERNELS[kernel]
    original, tree = ast.parse(source_text), _packets(source_text)
    for values in itertools.product([False, True], repeat=len(names)):
        masks = dict(zip(names, values, strict=True))
        for length in (0, 3, 10, 16):
            expected, before = _run(original, length, **masks)
            actual, after = _run(tree, length, **masks)
            assert actual == expected, (masks, length)
            # Every element the lanes load or store moves in a packet, the
            # tail aside, and nothing else moves: a launch that stores
            # nothing loads nothing either.
            full, tail = divmod(length, 4)
            for kind in ("loads", "stores"):
                moved = before[f"scalar_{kind}"] if before["scalar_stores"] else 0
                packets, elements = divmod(moved, length) if length else (0, 0)
                assert elements == 0
                assert after[f"vector_{kind}"] == packets * full, (masks, length)
                assert after[f"scalar_{kind}"] == packets * tail, (masks, length)


def test_a_row_without_a_store_runs_nothing() -> None:
    # Off, a dead row is the element loop over all its lanes; on, it is one
    # test a fragment.
    for kernel, masks in (
        (_GATHER, {"live": False}),
        (_SCATTER, {"valid": False}),
        (_TWO_STORES, {"live": False, "extra": False}),
    ):
        expected, _ = _run(ast.parse(kernel), 16, **masks)
        memory, stats = _run(_packets(kernel), 16, **masks)
        assert memory == expected
        assert stats == dict.fromkeys(_STATS, 0)


def test_a_load_a_mask_turns_off_is_a_predicated_packet_of_zeros() -> None:
    # A live row without an address: its packets are stored, as zeros (the
    # values ``2 * 0 + 1``), and its load touches no memory wherever the
    # address points (here: off every element and every packet).
    memory, stats = _run(_packets(_GATHER), 16, valid=False, source=6)
    assert memory[_OUT_AT : _OUT_AT + 16] == [1.0] * 16
    assert stats["vector_stores"] == 4 and stats["predicated_off"] == 4
    assert stats["vector_loads"] == stats["scalar_loads"] == 0
    # The select against the zero the packet holds is gone from the lanes.
    (arm,) = _arms(_packets(_GATHER))
    packets = ast.unparse(ast.Module(body=arm.body, type_ignores=[]))
    assert "_cute_load_v16b_if(" in packets and " if " not in packets


def _loads(tree: ast.AST, name: str) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == name
    ]


# A hint of the tensor's packets with the keyword fragment of its plain load
# and the argument of its predicated one.
@pytest.mark.parametrize(
    ("policy", "keyword", "argument"),
    [
        ("first", "level1_eviction_priority='evict_first'", "'evict_first'"),
        ("last", "level1_eviction_priority='evict_last'", "'evict_last'"),
        ("streaming", "cop='cs'", "'cs'"),
    ],
)
def test_a_hinted_packet_names_its_hint_in_the_form_of_its_load(
    policy: str, keyword: str, argument: str
) -> None:
    hints = {"out": CachePolicy.tunable(policy)}
    vector = "ir.VectorType.get([4], cutlass.Uint32.mlir_type)"
    # The scatter's load is on wherever its one store is, so its packet has
    # no predicate: the plain load, which takes the hint by keyword and no
    # third argument.
    (arm,) = _arms(_packets(_SCATTER, packet_policies=hints))
    assert not _loads(arm, "_cute_load_v16b_if")
    (plain,) = _loads(arm, "cute.arch.load")
    assert len(plain.args) == 2 and ast.unparse(plain.args[1]) == vector
    assert [ast.unparse(node) for node in plain.keywords] == [keyword]
    (bare,) = _loads(_arms(_packets(_SCATTER))[0], "cute.arch.load")
    assert len(bare.args) == 2 and not bare.keywords
    # A load under another mask than the store's keeps its predicate, and
    # the predicated helper takes the hint as its last argument.
    other = (
        _HEAD.format(lanes=4)
        + _load(_OUT, "valid")
        + _store(_DEVICE.format(address="target"), "live", "value * 2 + 1")
    )
    (arm,) = _arms(_packets(other, packet_policies=hints))
    assert not _loads(arm, "cute.arch.load")
    (masked,) = _loads(arm, "_cute_load_v16b_if")
    assert [ast.unparse(node) for node in masked.args[2:]] == [vector, argument]
    assert not masked.keywords


# A loop over two tensors of the model (``src``, ``out``) whose masks read
# no lane, so its arm has no guard of its own.
_PLAIN_HEAD = """
def kernel(src, out, live, extra, bad):
    for tile_offset_1 in range(0, 16, 16):
        for lane_1 in range(16 // 4):
            lane_base_1 = cutlass.Int32(tile_offset_1) + cutlass.Int32(lane_1) * 4
            for vec_lane_1 in cutlass.range_constexpr(4):
                indices_1 = lane_base_1 + cutlass.Int32(vec_lane_1)
"""
_SRC = "src.iterator + cutlass.Int32({index}) * cutlass.Int32(src.layout.stride[0])"
_PLAIN_OUT = (
    "out.iterator + cutlass.Int32({index}) * cutlass.Int32(out.layout.stride[0])"
)


def _plain_store(mask: str, index: str, value: str) -> str:
    return (
        f"                if {mask}:\n"
        f"                    ({_PLAIN_OUT.format(index=index)})"
        f".store(cutlass.Float32({value}))\n"
    )


def _ifs_around(tree: ast.AST, inner: ast.AST) -> list[str]:
    """The tests of the ``if`` statements ``inner`` sits in."""
    return [
        ast.unparse(node.test)
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and any(child is inner for child in ast.walk(node))
    ]


def test_a_loop_that_appends_to_a_store_list_is_not_skipped() -> None:
    # A lane-packet store's values are appended in the loop and flushed after
    # it: the loop leaves them behind, so it does not go under the one
    # store's condition, and the store's flush alone does.
    source = (
        _PLAIN_HEAD
        + f"                value = ({_SRC.format(index='indices_1')}).load()\n"
        + "                _tile_store_vals_1_0.append(value)\n"
        + _plain_store("live", "indices_1", "value * 2 + 1")
    )
    tree = _packets(source)
    (append,) = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("0.append")
    ]
    assert _ifs_around(tree, append) == []
    (flush,) = _loads(tree, "_cute_store_u32_vec")
    assert _ifs_around(tree, flush) == ["live"]
    # Without the list the loop is skipped where the store is off.
    skipped = _packets(
        source.replace("                _tile_store_vals_1_0.append(value)\n", ""),
    )
    (flush,) = _loads(skipped, "_cute_store_u32_vec")
    (loop,) = [
        node
        for node in ast.walk(skipped)
        if isinstance(node, ast.For) and "vec_lane_1" in ast.unparse(node.target)
    ]
    assert _ifs_around(skipped, flush) == _ifs_around(skipped, loop) == ["live"]


def test_a_store_of_a_load_that_stays_scalar_keeps_its_mask_on_the_fragment() -> None:
    # One address for every lane: the load has no packet and stays a scalar
    # load in the arm, which evaluates a store's value on every lane.  The
    # store that holds it keeps its mask in the arm's guard, so the load runs
    # only where the element loop ran it; the other store keeps its condition.
    source = (
        _PLAIN_HEAD
        + _plain_store("live", "indices_1", "3")
        + _plain_store(
            "extra", "indices_1 + 32", f"({_SRC.format(index='bad')}).load()"
        )
    )
    tree = _packets(source, integer_parameters=frozenset({"bad"}))
    (arm,) = _arms(tree)
    assert ast.unparse(arm.test) == "extra"
    scalar = [
        node
        for node in ast.walk(ast.Module(body=arm.body, type_ignores=[]))
        if isinstance(node, ast.Call) and ast.unparse(node.func).endswith(").load")
    ]
    assert len(scalar) == 1
    flushes = _loads(arm, "_cute_store_u32_vec")
    assert sorted(_ifs_around(arm, flush) for flush in flushes) == [
        ["extra"],
        ["extra", "live"],
    ]
    # A value without a load: both stores take their own condition.
    both = _packets(
        _PLAIN_HEAD
        + _plain_store("live", "indices_1", "3")
        + _plain_store("extra", "indices_1 + 32", "bad"),
        integer_parameters=frozenset({"bad"}),
    )
    (around,) = _arms(both)
    assert ast.unparse(around.test) == "live or extra"


def test_a_store_of_a_load_without_a_packet_keeps_its_mask_in_an_uneven_tile() -> None:
    # A load of every other element has no packet.  In a tile that the lanes do not
    # divide it stays an element load beside the packets of the stores, and where
    # ``extra`` is off it may be out of bounds.
    source = (
        _PLAIN_HEAD
        + _plain_store("live", "indices_1", "3")
        + _plain_store(
            "extra", "indices_1 + 32", f"({_SRC.format(index='2 * indices_1')}).load()"
        )
    )
    tree = _packets(source, uneven_tiles={"vec_lane_1": UnevenTile()})
    (arm,) = _arms(tree)
    assert ast.unparse(arm.test) == "extra"
    flushes = _loads(arm, "_cute_store_u32_vec")
    assert sorted(_ifs_around(arm, flush) for flush in flushes) == [
        ["extra"],
        ["extra", "live"],
    ]


def test_the_test_around_a_fragment_nests_its_conditions_to_the_right() -> None:
    # One operand beside the rest, however many conditions the stores have:
    # the preprocessor repeats the left operand of every term a flat ``or``
    # adds.  The nested form evaluates the same terms in the same order.
    names = [ast.Name(id=name, ctx=ast.Load()) for name in "abcde"]
    assert ast.unparse(_disjunction(names[:1])) == "a"
    assert ast.unparse(_disjunction([*names[:2], names[0]])) == "a or b"
    nested = _disjunction(names)
    assert ast.unparse(nested) == "a or (b or (c or (d or e)))"
    assert all(
        len(node.values) == 2
        for node in ast.walk(nested)
        if isinstance(node, ast.BoolOp)
    )
    flat = compile(
        ast.Expression(ast.parse("a or b or c or d or e").body[0].value), "", "eval"
    )
    code = compile(ast.fix_missing_locations(ast.Expression(nested)), "", "eval")
    for values in itertools.product((False, True), repeat=5):
        scope = dict(zip("abcde", values, strict=True))
        assert eval(code, scope) is eval(flat, scope)


def test_a_store_a_mask_turns_off_is_skipped_and_the_others_keep_their_packets() -> (
    None
):
    # The launch that does not need the second store: off, every row is the
    # element loop; on, the first store still moves in packets.
    plain, _ = rewrite(_TWO_STORES, device_pointers=True)
    _memory, slow = _run(plain, 16, extra=False)
    assert slow["vector_stores"] == 0 and slow["scalar_stores"] == 16
    memory, fast = _run(_packets(_TWO_STORES), 16, extra=False)
    assert fast["vector_loads"] == fast["vector_stores"] == 4
    assert fast["scalar_loads"] == fast["scalar_stores"] == 0
    assert memory[_TARGET : _TARGET + 16] == [float(i) for i in range(224, 240)]


@pytest.mark.parametrize("skew", [1, 2, 3])
def test_the_address_of_an_access_is_checked_only_where_it_is_on(skew: int) -> None:
    # An address off the packet boundary sends the fragment to the element
    # loop, as without the knob, unless its mask turns the access off: then
    # the address is not looked at.
    off_boundary = 4 * (_TARGET + skew)
    expected, _ = _run(ast.parse(_TWO_STORES), 16, target=off_boundary)
    memory, stats = _run(_packets(_TWO_STORES), 16, target=off_boundary)
    assert memory == expected
    assert stats["vector_stores"] == 0 and stats["scalar_stores"] == 32
    expected, _ = _run(ast.parse(_TWO_STORES), 16, target=off_boundary, extra=False)
    memory, stats = _run(_packets(_TWO_STORES), 16, target=off_boundary, extra=False)
    assert memory == expected
    assert stats["vector_stores"] == 4 and stats["scalar_stores"] == 0


def test_two_fragments_are_checked_apart_only_where_both_are_on() -> None:
    # Fragments of two packets: the second store starts on the second packet
    # of the first one's fragment, aligned to its own packets, and the lanes
    # would overwrite each other's elements in turn.  No packets while both
    # stores are on; the first store's packets where the second is off.
    onto_out = 4 * (_OUT_AT + 4)
    tree = _packets(_TWO_STORES8)
    assert ".toint()" in ast.unparse(tree)
    expected, _ = _run(ast.parse(_TWO_STORES8), 16, target=onto_out)
    memory, stats = _run(tree, 16, target=onto_out)
    assert memory == expected
    assert stats["vector_stores"] == 0 and stats["scalar_stores"] == 32
    expected, _ = _run(ast.parse(_TWO_STORES8), 16, target=onto_out, extra=False)
    memory, stats = _run(tree, 16, target=onto_out, extra=False)
    assert memory == expected
    assert stats["vector_stores"] == 4 and stats["scalar_stores"] == 0
    # Apart, both stores take their packets.
    memory, stats = _run(tree, 16)
    assert stats["vector_stores"] == 8 and stats["scalar_stores"] == 0


# A loop that leaves a value behind: ``total`` counts the lanes of every
# fragment, live or not, and is stored after the loops.
_CARRIED = (
    """
def kernel(out, source, target, length, live, valid, extra):
    total = 0
    for tile_offset_1 in range(0, 16, 16):
        for lane_1 in range(16 // 4):
            lane_base_1 = cutlass.Int32(tile_offset_1) + cutlass.Int32(lane_1) * 4
            for vec_lane_1 in cutlass.range_constexpr(4):
                indices_1 = lane_base_1 + cutlass.Int32(vec_lane_1)
                mask_1 = indices_1 < cutlass.Int32(length)
                total = total + 1
"""
    + _load(_DEVICE.format(address="source"), "live")
    + _store(_OUT, "live", "value * 2 + 1")
    + "    (out.iterator + 20).store(cutlass.Float32(total))\n"
)


@pytest.mark.parametrize("live", [False, True])
def test_a_loop_that_leaves_a_value_behind_is_not_skipped(live: bool) -> None:
    expected, _ = _run(ast.parse(_CARRIED), 16, live=live)
    tree = _packets(_CARRIED)
    memory, stats = _run(tree, 16, live=live)
    assert memory == expected and memory[_OUT_AT + 20] == 16.0
    # The store keeps its own test instead, and the packets their arm.
    assert stats["vector_stores"] == (4 if live else 0)
    assert stats["scalar_stores"] == 1


def test_a_carried_value_under_two_names_is_not_skipped() -> None:
    # Until the kernel's final rename a carried value has a name on each
    # side of its update (``total_1 = total + 1``, one rename group).  By its
    # raw names the update is a temporary; the loop may not be skipped.
    group = {"total_1": "total"}
    source_text = _CARRIED.replace("total = total + 1", "total_1 = total + 1")

    def merged(tree: ast.AST) -> ast.Module:
        tree = ast.parse(ast.unparse(tree))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                node.id = group.get(node.id, node.id)
        return tree

    tree = _packets(source_text, renames=group)
    assert _wrapper(tree) is None
    for live in (False, True):
        expected, _ = _run(merged(ast.parse(source_text)), 16, live=live)
        memory, stats = _run(merged(tree), 16, live=live)
        assert memory == expected and memory[_OUT_AT + 20] == 16.0
        assert stats["vector_stores"] == (4 if live else 0)
    # Without the group the two names are two variables, and one of them a
    # temporary of the loop.
    assert _wrapper(_packets(source_text)) is not None


def test_a_mask_on_a_carried_value_under_another_name_keeps_the_element_loop() -> None:
    # The store's mask reads ``total``, the variable the loop updates under
    # its other name (``total_1 = total + 1``): the mask is another value
    # for each lane, and no test before the loop or after it stands for all
    # of them, with the knob or without it.
    group = {"total_1": "total"}
    source_text = _CARRIED.replace("total = total + 1", "total_1 = total + 1")
    assert source_text.count("if live and mask_1:") == 1
    source_text = source_text.replace("if live and mask_1:", "if total > 1 and mask_1:")
    for knobs in ({}, {"masked_packets": True}):
        _tree, changed = rewrite(
            source_text,
            device_pointers=True,
            integer_parameters=_INTEGERS,
            renames=group,
            **knobs,
        )
        assert changed == 0
    # Without the group ``total`` is a variable the loop does not write, and
    # the mask the store's own condition.
    wrapper = _wrapper(_packets(source_text))
    assert wrapper is not None and ast.unparse(wrapper.test) == "total > 1"


# The lane loop inside a loop over ``row``, an Int32 of the scope, with a
# second store whose value converts ``row``.
_ROW_SCOPE = """
def kernel(out, source, target, length, live, valid, extra):
    for tile_offset_1 in range(0, 16, 16):
        for lane_1 in range(16 // 4):
            lane_base_1 = cutlass.Int32(tile_offset_1) + cutlass.Int32(lane_1) * 4
            for row in range(1):
                for vec_lane_1 in cutlass.range_constexpr(4):
                    indices_1 = lane_base_1 + cutlass.Int32(vec_lane_1)
                    mask_1 = indices_1 < cutlass.Int32(length)
                    value = ({source}).load() if live and mask_1 else cutlass.Float32(0)
                    if live and mask_1:
                        ({out}).store(cutlass.Float32(value * 2 + 1))
                    if valid and mask_1:
                        ({target}).store(cutlass.Float32(cutlass.Int32(row) + 3))
""".format(
    source=_DEVICE.format(address="source"),
    out=_OUT,
    target=_DEVICE.format(address="target"),
)


def test_a_fact_of_the_scope_holds_for_a_name_only_until_the_loop_binds_it() -> None:
    # ``row`` is an integer by the loop around the lanes, and the second
    # store, which converts it, takes its own condition ...
    wrapper = _wrapper(_packets(_ROW_SCOPE))
    assert wrapper is not None and "valid" in ast.unparse(wrapper.test)
    # ... until the lane loop binds the name to something else: the fact is
    # no evidence for what it holds then, and the store keeps its mask in
    # the arm's guard.  A float that is no number is converted only where
    # the body converts it.
    assert _ROW_SCOPE.count("                    value = ") == 1
    source_text = _ROW_SCOPE.replace(
        "                    value = ",
        "                    row = extra\n                    value = ",
    )
    tree = _packets(source_text)
    (arm,) = _arms(tree)
    assert "valid" in ast.unparse(arm.test)
    for valid, start in ((False, float("nan")), (True, 2.0)):
        expected, _ = _run(ast.parse(source_text), 16, valid=valid, extra=start)
        memory, _ = _run(tree, 16, valid=valid, extra=start)
        assert memory == expected


# A load at an address the scope around the lane loop computes: ``base``.
def _base_scope(definition: str) -> str:
    head = _HEAD.format(lanes=4)
    assert head.count("            for vec_lane_1 in") == 1
    return (
        head.replace(
            "            for vec_lane_1 in",
            f"            base = {definition}\n            for vec_lane_1 in",
        )
        + _load(_DEVICE.format(address="base"), "live")
        + _store(_OUT, "live", "value * 2 + 1")
        + _store(_DEVICE.format(address="target"), "extra", "value + 3")
    )


def test_a_definition_of_the_scope_holds_until_the_loop_binds_what_it_reads() -> None:
    # ``base`` holds an integer by its definition, which reads an integer
    # parameter: the load converts it whatever its mask says and takes the
    # predicated packet.
    source_text = _base_scope("source * 1")
    tree = _packets(source_text)
    assert "_cute_load_v16b_if" in ast.unparse(tree)
    for live in (False, True):
        expected, _ = _run(ast.parse(source_text), 16, live=live)
        memory, _ = _run(tree, 16, live=live)
        assert memory == expected
    # A definition says what its name holds only as long as the names it
    # reads hold what they held.  Here ``base`` was computed from a float,
    # and the lane loop then binds that name to an integer: read with the
    # loop's binding the definition would make ``base`` an integer, and the
    # arm would convert a float that is no number where the body converts
    # nothing.  The load keeps its mask in the arm's guard.
    source_text = _base_scope("extra * 2")
    assert source_text.count("                indices_1 = ") == 1
    source_text = source_text.replace(
        "                indices_1 = ",
        "                extra = cutlass.Int32(32)\n                indices_1 = ",
    )
    tree = _packets(source_text)
    (arm,) = _arms(tree)
    assert isinstance(arm.test, ast.Name)
    flag = arm.test.id
    assert any(
        isinstance(node, ast.If)
        and "live" in ast.unparse(node.test)
        and any(
            isinstance(statement, ast.Assign)
            and ast.unparse(statement.targets[0]) == flag
            and "base" in ast.unparse(statement.value)
            for statement in node.body
        )
        for node in ast.walk(tree)
    )
    assert "_cute_load_v16b_if" not in ast.unparse(tree)
    for live, start in ((False, float("nan")), (True, 32.0)):
        expected, _ = _run(ast.parse(source_text), 16, live=live, extra=start)
        memory, _ = _run(tree, 16, live=live, extra=start)
        assert memory == expected


# A store whose row mask stands behind the tile's bound and divides by the
# length the bound compares with.
_QUOTIENT = (
    _HEAD.format(lanes=4)
    + _load(_DEVICE.format(address="source"), "live")
    + "                if mask_1 and target // length > 0:\n"
    + f"                    ({_OUT}).store(cutlass.Float32(value * 2 + 1))\n"
)


def test_a_term_that_is_not_defined_for_any_values_stays_behind_the_others() -> None:
    # A term another one may guard is no own condition, and no term of the
    # arm's guard either.  A mask of several terms of which one divides
    # keeps the loop's element accesses, with the knob as without it: the
    # element loop computes what the source computes.  (Here that is the
    # division on every lane: the body's own test is a flat dynamic
    # ``and``, which computes both operands.  The rule protects a division
    # where the source nests its conditions.)
    for knob in (False, True):
        tree, changed = rewrite(
            _QUOTIENT,
            device_pointers=True,
            masked_packets=knob,
            integer_parameters=_INTEGERS,
        )
        assert changed == 0
        assert ast.dump(tree) == ast.dump(ast.parse(_QUOTIENT))
    # The same mask without the quotient is the store's own condition.
    plain = _QUOTIENT.replace("target // length > 0", "target * length > 0")
    assert plain != _QUOTIENT
    wrapper = _wrapper(_packets(plain))
    assert wrapper is not None and "target * length" in ast.unparse(wrapper.test)


# A store whose value holds a load of its own, beside a store that is on.
_NESTED = (
    _HEAD.format(lanes=4)
    + "                if live and mask_1:\n"
    + f"                    ({_OUT}).store(cutlass.Float32(7))\n"
    + "                if extra and mask_1:\n"
    + f"                    ({_DEVICE.format(address='target')}).store("
    + f"cutlass.Float32(({_DEVICE.format(address='source')}).load() + 3))\n"
)


def test_a_load_inside_a_stores_value_takes_its_packet() -> None:
    # The load is a site like any other: left a scalar load inside the value
    # the store appends, it would run on every lane of the arm, also where
    # its store is off and the body read nothing (here: at an address off
    # every element).
    tree = _packets(_NESTED)
    assert ").load()" not in ast.unparse(_arms(tree)[0].body)
    for masks in (
        {},
        {"extra": False},
        {"extra": False, "source": 6},
        {"live": False},
        {"live": False, "extra": False, "source": 6},
    ):
        expected, _ = _run(ast.parse(_NESTED), 16, **masks)
        memory, stats = _run(tree, 16, **masks)
        assert memory == expected, masks
        assert stats["scalar_loads"] == stats["scalar_stores"] == 0, masks
    _memory, stats = _run(tree, 16, extra=False, source=6)
    assert stats["vector_stores"] == 4 and stats["predicated_off"] == 4
    # ... and without the knob, where the arm proves every mask: the packet
    # the arm loads for the site is the one its lanes read.
    plain, _ = rewrite(_NESTED, device_pointers=True)
    expected, _ = _run(ast.parse(_NESTED), 16)
    memory, stats = _run(plain, 16)
    assert memory == expected
    assert stats["scalar_loads"] == 0 and stats["vector_loads"] == 4


def test_a_float_converted_in_an_address_keeps_its_mask_on_the_fragment() -> None:
    # ``extra`` is a float here, and the load's mask is what keeps its
    # conversion from a NaN or an infinity.  A predicated packet would
    # compute the address whatever the mask: the load takes none, and its
    # mask guards the statement that computes the packet requirements.
    source_text = (
        _HEAD.format(lanes=4)
        + "                value = (out.iterator + (cutlass.Int32(extra)"
        " + cutlass.Int32(indices_1))).load() if extra == extra and extra < 100"
        " and extra > -100 and mask_1 else cutlass.Float32(0)\n"
        + _store(_DEVICE.format(address="target"), "live", "value * 2 + 1")
    )
    tree = _packets(source_text)
    assert "_cute_load_v16b_if" not in ast.unparse(tree)
    for start in (float("nan"), float("inf"), -float("inf"), 0.0):
        expected, _ = _run(ast.parse(source_text), 16, extra=start)
        memory, stats = _run(tree, 16, extra=start)
        assert memory == expected
        assert stats["vector_stores"] == (4 if start == 0 else 0)
    # The same address of an integer is plain, and the load predicated.
    assert "_cute_load_v16b_if" in ast.unparse(
        _packets(source_text, integer_parameters=_INTEGERS | {"extra"})
    )


def test_a_store_whose_value_converts_a_float_keeps_its_mask_on_the_fragment() -> None:
    # The same for the value a store appends for its flush: the arm of a
    # store with its own condition evaluates it on every lane.
    source_text = (
        _HEAD.format(lanes=4)
        + _load(_DEVICE.format(address="source"), "live")
        + _store(_OUT, "live", "value * 2 + 1")
        + "                if extra == extra and mask_1:\n"
        + f"                    ({_DEVICE.format(address='target')}).store("
        "cutlass.Float32(cutlass.Int32(extra) + 3))\n"
    )
    tree = _packets(source_text)
    (arm,) = _arms(tree)
    assert "extra == extra" in ast.unparse(arm.test)
    for start in (float("nan"), 2.0):
        expected, _ = _run(ast.parse(source_text), 16, extra=start)
        memory, _ = _run(tree, 16, extra=start)
        assert memory == expected


def test_a_lane_term_behind_its_guard_keeps_the_mask_whole() -> None:
    # ``valid`` is a count here: ``valid != 0`` reads no lane and guards the
    # quotient in the term that does.  Neither an own condition nor the
    # arm's guard keeps the quotient behind it (a dynamic ``and`` computes
    # every operand), so the loop keeps its element accesses, with the knob
    # as without it, and computes what the source computes (this source's
    # own flat ``and`` divides at a count of zero as well; the rule
    # protects a division where the source nests its conditions).
    def source_text(divisor: str) -> str:
        return (
            _HEAD.format(lanes=4)
            + f"                value = ({_DEVICE.format(address='source')}).load()"
            f" if valid != 0 and indices_1 // {divisor} < 16 and mask_1"
            " else cutlass.Float32(0)\n" + _store(_OUT, "live", "value * 2 + 1")
        )

    for knob in (False, True):
        tree, changed = rewrite(
            source_text("valid"),
            device_pointers=True,
            masked_packets=knob,
            integer_parameters=_INTEGERS,
        )
        assert changed == 0
        assert ast.dump(tree) == ast.dump(ast.parse(source_text("valid")))
    # A quotient by a literal is defined for every value: the terms that
    # read the lane stay in the arm's guard, behind the one that does not,
    # and the store beside the load keeps its own condition.
    tree = _packets(source_text("4"))
    (arm,) = _arms(tree)
    guard = ast.unparse(arm.test)
    assert guard.index("valid != 0") < guard.index("// 4")
    assert "_cute_load_v16b_if" not in ast.unparse(tree)
    for count in (0, 1):
        expected, _ = _run(ast.parse(source_text("4")), 16, valid=count)
        memory, stats = _run(tree, 16, valid=count)
        assert memory == expected
        assert stats["vector_loads"] == (4 if count else 0)
    wrapper = _wrapper(tree)
    assert wrapper is not None and ast.unparse(wrapper.test) == "live"


def test_the_narrower_store_tiers_sit_under_the_same_test() -> None:
    # A store through an address eight bytes off the packet takes packets
    # of half the lanes (``cute_store_packet_tiers``): the chain of tiers is
    # one statement under the store's condition, and a row that is off runs
    # none of it.
    tree = _packets(_SCATTER, store_tiers=True)
    assert len(_arms(tree)) > 1
    wrapper = _wrapper(tree)
    assert wrapper is not None and ast.unparse(wrapper.test) == "valid"
    half_packet = 4 * (_TARGET + 2)
    expected, _ = _run(ast.parse(_SCATTER), 16, target=half_packet)
    memory, stats = _run(tree, 16, target=half_packet)
    assert memory == expected
    assert stats["vector_stores"] == 8 and stats["scalar_stores"] == 0
    expected, _ = _run(ast.parse(_SCATTER), 16, target=half_packet, valid=False)
    memory, stats = _run(tree, 16, target=half_packet, valid=False)
    assert memory == expected
    assert stats == dict.fromkeys(_STATS, 0)


def test_fp16_lanes_keep_their_mask_on_the_fragment() -> None:
    # The assembler misreads a predicated packet's fp16 lanes without a
    # select: such a load's mask stays a term of the arm's guard; a store
    # beside it still takes its own.  (The other load without a predicated
    # packet, one narrower than four bytes, is no lane loop of today's
    # packet dtypes: two lanes of two bytes are the narrowest.)
    source_text = _GATHER.replace("cutlass.Float32", "cutlass.Float16")
    function = ast.parse(source_text).body[0]
    assert isinstance(function, ast.FunctionDef)
    rewriter = _Vectorizer(
        function.body,
        tensor_ranks={"out": 1},
        strides={("out", 0): 1},
        alignments={"out": 16},
        dtypes={"out": "cutlass.Float16"},
        disjoint=set(),
        constexpr={},
        integer_parameters=_INTEGERS,
        device_pointers=True,
        masked_packets=True,
    )
    text = ast.unparse(
        ast.fix_missing_locations(
            ast.Module(body=rewriter.body(function.body), type_ignores=[])
        )
    )
    assert rewriter.changed == 1
    assert "_if(" not in text and "cute.arch.load(" in text
    tree = ast.parse(text)
    (arm,) = _arms(tree)
    guard = ast.unparse(arm.test)
    assert "valid" in guard and "not valid" not in guard
    wrapper = _wrapper(tree)
    assert wrapper is not None and ast.unparse(wrapper.test) == "live"


@pytest.mark.parametrize(
    "address,plain",
    [
        # A row of a device pointer, and of a tensor through its strides.
        (_DEVICE.format(address="source"), True),
        (
            "x.iterator + cutlass.Int32(row) * cutlass.Int32(x.layout.stride[0]) + cutlass.Int32(lane) * cutlass.Int32(x.layout.stride[1])",
            True,
        ),
        # A quotient, a remainder and a converted call: values the mask may
        # be what makes defined.
        ("x.iterator + cutlass.Int32(row // count) * cutlass.Int32(4)", False),
        ("x.iterator + cutlass.Int32(row % count)", False),
        ("x.iterator + cutlass.Int32(cute.math.floor(scale * row))", False),
        # A conversion of a name nothing shows to hold an integer, alone and
        # inside a sum: of a float, it may be of a NaN the mask keeps out.
        ("x.iterator + cutlass.Int32(scale)", False),
        ("x.iterator + cutlass.Int32(row + scale) * cutlass.Int32(4)", False),
        (_DEVICE.format(address="scale"), False),
    ],
)
def test_a_predicated_packet_needs_an_address_defined_without_its_mask(
    address: str, plain: bool
) -> None:
    # The predicated packet computes its address where the predicate is
    # false too; a load whose address is more than sums and products of
    # integers keeps its mask in front of the arm, where the address is
    # computed behind it.
    integers = {"row", "lane", "count", "source", "indices_1"}
    assert (
        _plain_address(ast.parse(address, mode="eval").body, integers.__contains__)
        is plain
    )


def test_a_store_at_an_address_its_mask_defines_takes_no_condition() -> None:
    # The arm checks a store's address (its alignment, its distance from the
    # other accesses) whatever the store's own condition is: both operands
    # of ``not condition or check`` are evaluated, as every operand of the
    # arm's ``and`` is.  A masked store whose address divides therefore has
    # no packet at all: neither a condition of its own nor a term of the
    # arm's guard keeps the quotient behind the mask, and the loop keeps
    # its element accesses, with the knob as without it.  The rendered
    # code is read, since the model's ``and`` and ``or`` skip what the
    # device evaluates.
    def kernel(address: str) -> str:
        return (
            _HEAD.format(lanes=4)
            + _load(_DEVICE.format(address="source"), "live")
            + _store(_OUT, "live", "value * 2 + 1")
            + _store(_DEVICE.format(address=address), "extra", "value + 3")
        )

    for knob in (False, True):
        tree, changed = rewrite(
            kernel("target // length"),
            device_pointers=True,
            masked_packets=knob,
            integer_parameters=_INTEGERS,
        )
        assert changed == 0
        assert ast.dump(tree) == ast.dump(ast.parse(kernel("target // length")))

    def operands(test: ast.expr) -> list[str]:
        if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
            return [text for value in test.values for text in operands(value)]
        return [ast.unparse(test)]

    # A plain address: the store takes its condition, and its check is the
    # one the condition turns on.
    (arm,) = _arms(_packets(kernel("target")))
    plain = operands(arm.test)
    assert "extra" not in plain
    assert any(term.startswith("not extra or ") for term in plain)


# form -> (the accesses of a lane loop, whether a device pointer is among
# them, the operation that a mask of the access guards, that mask)
# A load of a tensor at an offset that converts ``extra``, a float as far as
# the scope shows, under a mask that keeps a NaN out.
_CONVERTED_OFFSET = (
    _HEAD.format(lanes=4).replace("def kernel(out, ", "def kernel(src, out, ")
    + "                value = (src.iterator + (cutlass.Int32(extra)"
    " + cutlass.Int32(indices_1))).load() if extra == extra and mask_1"
    " else cutlass.Float32(0)\n" + _store(_OUT, "live", "value")
)


# The guard is the same pass's with the knob off and on.
@pytest.mark.parametrize("knob", [False, True], ids=["off", "on"])
def test_the_packet_alignment_check_runs_under_the_address_mask(knob: bool) -> None:
    tree, changed = rewrite(
        _CONVERTED_OFFSET,
        masked_packets=knob,
        integer_parameters=_INTEGERS,
    )
    assert changed == 1
    # CuTe evaluates a dynamic Boolean conjunction eagerly. The statement
    # guarding the alignment check must establish the mask before the cast.
    (protected,) = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and "extra == extra" in ast.unparse(node.test)
        and any(
            "cutlass.Int32(extra)" in ast.unparse(stmt) and "% 4" in ast.unparse(stmt)
            for stmt in node.body
        )
    ]
    assert "cutlass.Int32(extra)" not in ast.unparse(protected.test)
    assert _arms(tree)


def test_a_trace_time_float_and_a_nested_conversion_keep_the_scalar_guard() -> None:
    constexpr = _CONVERTED_OFFSET.replace(
        "valid, extra):", "valid, extra: cutlass.Constexpr):"
    )
    nested = _CONVERTED_OFFSET.replace(
        " if extra == extra and mask_1 else cutlass.Float32(0)",
        " if cutlass.Int32(extra) >= 0 else cutlass.Float32(0)) if extra == extra and mask_1 else cutlass.Float32(0)",
    ).replace("value = (src.iterator", "value = ((src.iterator")
    for source in (constexpr, nested):
        tree, changed = rewrite(source, integer_parameters=_INTEGERS)
        assert changed == 0
        assert ast.dump(tree) == ast.dump(ast.parse(source))


def test_python_address_values_and_short_circuits_keep_the_element_loop() -> None:
    source = _CONVERTED_OFFSET
    local_nan = source.replace(
        "    for tile_offset_1", '    extra = float("nan")\n    for tile_offset_1', 1
    )
    ordered_mask = (
        source.replace("cutlass.Int32(extra) + ", "")
        .replace(
            "extra == extra and mask_1",
            "extra == extra and cutlass.Int32(extra) >= 0 and mask_1",
        )
        .replace("valid, extra):", "valid, extra: cutlass.Constexpr):")
    )
    wide = source.replace("cutlass.Int32(extra)", "cutlass.Int32(1 << 64)")
    for text in (local_nan, ordered_mask, wide):
        tree, changed = rewrite(text, integer_parameters=_INTEGERS)
        assert not changed, text
        assert ast.dump(tree) == ast.dump(ast.parse(text))


def test_generated_write_drops_a_formals_runtime_cast_proof() -> None:
    source = _CONVERTED_OFFSET.replace(
        "extra == extra and mask_1", "extra == 0 and mask_1"
    )
    tree = ast.parse(source)
    function = tree.body[0]
    assert isinstance(function, ast.FunctionDef)
    assign = ast.parse("extra = 1 << 64").body[0]
    assert isinstance(assign, ast.Assign)
    (target,) = assign.targets
    assert isinstance(target, ast.Name)
    target.ctx = ast.Load()
    function.body.insert(0, assign)
    original = ast.dump(tree)
    lowered, changed = rewrite(tree, integer_parameters=_INTEGERS)
    assert not changed
    assert ast.dump(lowered) == original


def test_implicit_mask_operands_and_renamed_induction_values_stay_lazy() -> None:
    for carried in (False, True):
        function = ast.parse(
            _CONVERTED_OFFSET.replace(
                "cutlass.Int32(extra)",
                "cutlass.Int32(carried)" if carried else "cutlass.Int32(0)",
            ).replace(
                "extra == extra and mask_1",
                "carried == 0 and mask_1"
                if carried
                else "j == 0 and cutlass.Int32(0) <= (j << 64) and mask_1",
            )
        ).body[0]
        assert isinstance(function, ast.FunctionDef)
        loop = ast.parse("for j in cutlass.range_constexpr(2): pass").body[0]
        assert isinstance(loop, ast.For)
        loop.body = list(function.body)
        function.body = [loop]
        if carried:
            function.body.insert(0, ast.parse("carried = 0").body[0])
            loop.body.append(ast.parse("next_carried = 1 << 64").body[0])
        source = ast.unparse(function)
        tree, changed = rewrite(
            source,
            integer_parameters=_INTEGERS,
            renames={"next_carried": "carried"} if carried else {},
        )
        assert changed == 0, source
        assert ast.dump(tree) == ast.dump(ast.parse(source))


def test_implicit_pointer_offsets_must_fit_when_cute_traces_the_guard() -> None:
    function = ast.parse(
        _CONVERTED_OFFSET.replace(
            "src.iterator + (cutlass.Int32(extra) + cutlass.Int32(indices_1))",
            "src.iterator + (cutlass.Int32(0) + j * 1073741824 * 1073741824 * 16)"
            " + cutlass.Int32(indices_1)",
        ).replace("extra == extra and mask_1", "j == 0 and mask_1")
    ).body[0]
    assert isinstance(function, ast.FunctionDef)
    loop = ast.parse("for j in cutlass.range_constexpr(2): pass").body[0]
    assert isinstance(loop, ast.For)
    loop.body, function.body = function.body, [loop]
    source = ast.unparse(function)
    assert "j * 1073741824" in source
    tree, changed = rewrite(source, integer_parameters=_INTEGERS)
    assert changed == 0 and ast.dump(tree) == ast.dump(ast.parse(source))
    safe = source.replace("1073741824", "16")
    assert rewrite(safe, integer_parameters=_INTEGERS)[1] == 1


def test_later_comparison_reads_its_held_value_and_accepts_float_literals() -> None:
    source = _CONVERTED_OFFSET.replace("cutlass.Int32(extra) + ", "").replace(
        "extra == extra and mask_1", "live and extra < 1e20 and mask_1"
    )
    for expr in ("extra", "extra * 0.5", "-(extra * 0.5)", "(extra + 0.5) * 4"):
        predicate = source.replace("extra < 1e20", f"{expr} < 1e20")
        assert rewrite(predicate, integer_parameters=_INTEGERS)[1] == 1
    unsafe = source.replace(
        "extra < 1e20", "extra * (0.5 + cutlass.Int32(1 << 64)) < 1e20"
    )
    assert rewrite(unsafe, integer_parameters=_INTEGERS)[1] == 0
    held = source.replace(
        "    for tile_offset_1",
        "    index = (src.iterator + 0).load() if predicate() else cutlass.Int32(0)\n"
        "    for tile_offset_1",
        1,
    ).replace("extra < 1e20", "index >= 0")
    assert rewrite(held, integer_parameters=_INTEGERS)[1] == 1


def test_later_comparison_cannot_negate_a_possible_device_boolean() -> None:
    source = _CONVERTED_OFFSET.replace("cutlass.Int32(extra) + ", "").replace(
        "extra == extra and mask_1", "j == 0 and -v == 0 and mask_1"
    )
    function = ast.parse(source).body[0]
    assert isinstance(function, ast.FunctionDef)
    loop = ast.parse(
        "for j in cutlass.range_constexpr(2): v = 0 if j == 0 else live"
    ).body[0]
    assert isinstance(loop, ast.For)
    loop.body.extend(function.body)
    function.body = [loop]
    source = ast.unparse(function)
    tree, changed = rewrite(source, integer_parameters=_INTEGERS)
    assert not changed and ast.dump(tree) == ast.dump(ast.parse(source))


def test_predicated_loads_with_different_masks_guard_a_converted_offset() -> None:
    source = (
        _HEAD.format(lanes=4).replace(
            "def kernel(out, source, target, length, live, valid, extra):",
            "def kernel(src, out, start, length, extra, valid):",
        )
        + "                first = (src.iterator + (4 * cutlass.Int32(extra) + cutlass.Int32(indices_1))).load() if extra == extra else cutlass.Float32(0)\n"
        + "                second = (src.iterator + cutlass.Int32(indices_1)).load() if valid else cutlass.Float32(0)\n"
        + _store(_OUT, "True", "first + second")
    )
    tree, changed = rewrite(source, integer_parameters=frozenset({"length", "start"}))
    assert changed == 1
    predicated = [
        ast.unparse(call)
        for call in ast.walk(tree)
        if isinstance(call, ast.Call) and ast.unparse(call.func) == "_cute_load_v16b_if"
    ]
    assert predicated and all("cutlass.Int32(extra)" not in call for call in predicated)
    for extra in (float("nan"), 0.0):
        args = (extra, True)
        expected, _ = execute(ast.parse(source), 0, 16, extra_args=args)
        actual, _ = execute(
            tree,
            0,
            16,
            extra_args=args,
            extra_globals={"_cute_load_v16b_if": predicated_vector_load},
        )
        assert actual == expected


@pytest.mark.parametrize(
    ("definition", "conditioned"),
    [
        # An offset loaded as a 64-bit integer element, by each load that
        # names its element's type, added to an integer parameter.
        ("_cute_scalar_policy_load(table.iterator, cutlass.Int64, 'streaming')", True),
        ("_cute_element_policy_load(table.iterator, cutlass.Int32, 'last')", True),
        ("cute.arch.load(table.iterator, cutlass.Uint16)", True),
        # An element of a float type.
        ("cute.arch.load(table.iterator, cutlass.Float32)", False),
    ],
)
def test_a_store_at_a_loaded_integer_offset_takes_its_condition(
    definition: str, conditioned: bool
) -> None:
    # A device address built from an offset that a kernel loads from a table
    # of integers (an arena's row): the loaded element is an integer whatever
    # the table holds, so the address is sums and products of integers,
    # defined where the store's mask is false, and the store takes its own
    # condition. An element of another type gives no such evidence: its
    # conversion may be of a NaN, and the mask stays in the arm's guard.
    # (A quotient in the address itself stays declined, the test above.)
    head = _HEAD.format(lanes=4)
    assert head.count("            for vec_lane_1 in") == 1
    source_text = (
        head.replace(
            "            for vec_lane_1 in",
            f"            offset = {definition}\n"
            "            base = target + offset * 2\n"
            "            for vec_lane_1 in",
        )
        + _load(_DEVICE.format(address="source"), "live")
        + _store(_OUT, "live", "value * 2 + 1")
        + _store(_DEVICE.format(address="base"), "extra", "value + 3")
    )
    (arm,) = _arms(_packets(source_text))
    text = ast.unparse(arm.test)
    assert ("not extra or " in text) is conditioned
    wrapper = _wrapper(_packets(source_text))
    assert (wrapper is not None) is conditioned
    if conditioned:
        assert ast.unparse(wrapper.test) == "live or extra"


def test_a_load_at_a_loaded_integer_offset_keeps_its_mask_in_the_guard() -> None:
    # The evidence of a loaded integer element is a store address's alone:
    # a load at such an address takes no predicated packet, where the same
    # load at a product of an integer parameter takes one
    # (test_a_definition_of_the_scope_holds_until_the_loop_binds_what_it_reads).
    loaded = _base_scope("target + cute.arch.load(table.iterator, cutlass.Int64)")
    assert "_cute_load_v16b_if" not in ast.unparse(_packets(loaded))
    assert "_cute_load_v16b_if" in ast.unparse(_packets(_base_scope("source * 1")))


def test_a_name_holds_an_integer_on_evidence() -> None:
    # The evidence behind a conversion in an address: the lane, a fact of the
    # scope, or a definition that makes an integer, by its own names in turn.
    # A kernel's addresses come from such definitions (``v_2`` below is what
    # ``hl.stacktensor_like`` is given in ``_gather_rows``).
    definitions = {
        name: ast.parse(text, mode="eval").body
        for name, text in {
            "load": "(ptrs.iterator + cutlass.Int32(row)).load() if live else cutlass.Int64(0)",
            "v_2": "cutlass.Int64(load)",
            "base": "row * 8 + v_2",
            "ratio": "scale * 0.5",
            "truncated": "cutlass.Int32(ratio)",
            "loop": "loop + 1",
        }.items()
    }
    vectorizer = _Vectorizer(
        [],
        strides={},
        alignments={},
        dtypes={},
        disjoint=set(),
        constexpr={},
        integer_tensors=frozenset({"ptrs"}),
    )

    def integer(name: str) -> bool:
        return vectorizer.integer_valued(name, "lane", definitions, {"row"})

    # A load of an integer tensor, its conversion, arithmetic on integers,
    # and a conversion's result whatever it converts ...
    assert all(integer(name) for name in ("lane", "row", "load", "v_2", "base"))
    assert integer("truncated")
    # ... but not a float, a name without a definition, or one that is
    # defined by itself.
    assert not any(integer(name) for name in ("scale", "ratio", "live", "loop"))


# -- kernels ------------------------------------------------------------------


# Lanes move in packets through a device pointer in a kernel bound with
# static shapes and ``index_dtype=torch.int32``
# (test_the_knob_is_no_field_without_static_shapes,
# test_the_search_leaves_the_knob_off_under_64_bit_indices): the module's
# kernels name both, whatever HELION_INDEX_DTYPE says.
_SETTINGS: dict[str, Any] = {
    "backend": "cute",
    "static_shapes": True,
    "autotune_effort": "none",
    "index_dtype": torch.int32,
}


@helion.kernel(**_SETTINGS)
def _gather_rows(
    dense: torch.Tensor, template: torch.Tensor, ptrs: torch.Tensor, count: torch.Tensor
) -> None:
    # A row a tile through the address the table holds for it; a row past the
    # count is not written, a live row without an address is zeros.
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < count[0]
        addr = hl.load(ptrs, [row], extra_mask=live)
        peer = hl.stacktensor_like(template, addr.to(torch.uint64))
        value = hl.load(peer, [d], extra_mask=live & (addr != 0))
        hl.store(dense, [row, d], value, extra_mask=live)


@helion.kernel(**_SETTINGS)
def _gather_rows_named(
    dense: torch.Tensor, template: torch.Tensor, ptrs: torch.Tensor, count: torch.Tensor
) -> None:
    # ``_gather_rows`` with every load naming its eviction policy: a search
    # of it has no eviction hint to tune.
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < hl.load(count, [0], eviction_policy="")
        addr = hl.load(ptrs, [row], extra_mask=live, eviction_policy="")
        peer = hl.stacktensor_like(template, addr.to(torch.uint64))
        value = hl.load(peer, [d], extra_mask=live & (addr != 0), eviction_policy="")
        hl.store(dense, [row, d], value, extra_mask=live)


@helion.kernel(**_SETTINGS)
def _copy_and_mirror(
    x: torch.Tensor,
    out: torch.Tensor,
    mirror: torch.Tensor,
    count: torch.Tensor,
    wanted: torch.Tensor,
) -> None:
    # Two stores of a row, the second for the launches that want it.
    for r, d in hl.tile([x.size(0), x.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < count[0]
        value = hl.load(x, [row, d], extra_mask=live)
        hl.store(out, [row, d], value, extra_mask=live)
        hl.store(mirror, [row, d], value, extra_mask=live & (wanted[0] != 0))


@helion.kernel(**(_SETTINGS | {"index_dtype": None}))
def _gather_rows_beside(
    dense: torch.Tensor,
    template: torch.Tensor,
    ptrs: torch.Tensor,
    count: torch.Tensor,
    beside: torch.Tensor,
) -> None:
    # ``_gather_rows`` with its index type left automatic and an argument it
    # does not read: the shape of ``beside`` alone decides the index type a
    # binding resolves.
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < count[0]
        addr = hl.load(ptrs, [row], extra_mask=live)
        peer = hl.stacktensor_like(template, addr.to(torch.uint64))
        value = hl.load(peer, [d], extra_mask=live & (addr != 0))
        hl.store(dense, [row, d], value, extra_mask=live)


_ROWS, _WIDTH = 24, 512
_TILES = {
    "block_sizes": [1024],
    "num_threads": [64],
    "cute_vector_widths": [1, 8],
    "cute_lane_layouts": ["blocked", "strided"],
    "cute_pointer_packets": True,
}


def _gather_args(
    device: torch.device | None = None, width: int = _WIDTH
) -> tuple[torch.Tensor, ...]:
    dense = torch.zeros(_ROWS, width, dtype=torch.bfloat16, device=device)
    ptrs = torch.zeros(_ROWS, dtype=torch.int64, device=device)
    count = torch.full([1], _ROWS, dtype=torch.int32, device=device)
    return (dense, dense[0], ptrs, count)


def _mirror_args(device: torch.device | None = None) -> tuple[torch.Tensor, ...]:
    x = torch.zeros(_ROWS, _WIDTH, dtype=torch.bfloat16, device=device)
    count = torch.full([1], _ROWS, dtype=torch.int32, device=device)
    wanted = torch.zeros(1, dtype=torch.int32, device=device)
    return (x, torch.zeros_like(x), torch.zeros_like(x), count, wanted)


def _code(kernel: Any, args: tuple[torch.Tensor, ...], **extra: object) -> str:
    bound = cpu_bind(kernel, args)
    return bound.to_code(
        bound.config_spec.normalized_config(helion.Config.from_dict(_TILES | extra))
    )


def test_a_gathered_row_takes_its_masks_per_access() -> None:
    plain = _code(_gather_rows, _gather_args())
    assert "_cute_load_v16b_if(" not in plain and plain.count("cute.arch.load(") == 1
    assert _code(_gather_rows, _gather_args(), **{_KNOB: False}) == plain
    masked = _code(_gather_rows, _gather_args(), **{_KNOB: True})
    # The row's packet is predicated on its address, its store on nothing
    # the loop's own test does not hold, and the element arm is unchanged.
    assert masked.count("_cute_load_v16b_if(") == 1
    assert "cute.arch.load(" not in masked
    assert masked.count("_cute_store_u16_vec(") == plain.count("_cute_store_u16_vec(")
    assert masked.count(").store(") == plain.count(").store(")
    assert "from helion._compiler.cute.masked_packet_load import" in masked


def test_an_unversioned_aot_bundle_gets_no_masked_packet_helper() -> None:
    # A standalone export of an AOT bundle without versions takes a fixed
    # set of Helion imports, and the predicated load's helper module is not
    # among them. In a binding whose code such a bundle may hold the knob
    # therefore moves nothing: the code is the one without it, with no
    # import of ``masked_packet_load``.
    bound = cpu_bind(_gather_rows, _gather_args())
    spec = bound.config_spec
    masked = spec.normalized_config(helion.Config.from_dict(_TILES | {_KNOB: True}))
    plain = spec.normalized_config(helion.Config.from_dict(_TILES))
    helper = "helion._compiler.cute.masked_packet_load"
    assert helper in bound.to_code(masked)
    spec.unversioned_aot_owner = True
    assert spec.unversioned_aot_code
    code = bound.to_code(masked)
    assert helper not in code and "_cute_load_v16b_if(" not in code
    assert code == bound.to_code(plain)
    # Nor does a stage of that kernel get it, a binding of its own that is
    # rendered while the kernel's environment waits: its config spec does
    # not carry the flag, the kernel's does, and its code is part of the
    # kernel's.
    stage = cpu_bind(_gather_rows, _gather_args())
    assert not stage.config_spec.unversioned_aot_code
    with bound.env, bound.env.suspend():
        assert stage.to_code(masked) == code
    assert helper in stage.to_code(masked)


def test_a_store_some_launches_need_leaves_the_other_its_packets() -> None:
    plain = _code(_copy_and_mirror, _mirror_args())
    masked = _code(_copy_and_mirror, _mirror_args(), **{_KNOB: True})
    assert plain.count("_cute_store_u16_vec(") == masked.count("_cute_store_u16_vec(")
    stores = [
        line.strip()
        for line, following in zip(
            masked.splitlines(), masked.splitlines()[1:], strict=False
        )
        if following.strip().startswith("_cute_store_u16_vec(")
    ]
    # Each flush is under the test of its own store.
    assert len(stores) == 2 and all(line.startswith("if ") for line in stores)
    assert len(set(stores)) == 2


def test_the_knob_is_searched_for_a_masked_access_through_a_device_pointer() -> None:
    bound = cpu_bind(_gather_rows, _gather_args())
    spec = bound.config_spec
    assert spec.cute_masked_packet_sites
    base = spec.default_config().config
    with pytest.raises(exc.InvalidConfig, match=f"{_KNOB} must be a boolean"):
        spec.normalize(helion.Config.from_dict(base | {_KNOB: 1}))
    for value in (False, True):
        normalized = spec.normalized_config(
            helion.Config.from_dict(base | {_KNOB: value})
        )
        assert normalized.config[_KNOB] is value
    # Off in the default and in a config that does not name it; a search
    # draws both values.
    assert base.get(_KNOB, False) is False
    unnamed = {key: value for key, value in base.items() if key != _KNOB}
    assert not spec.normalized_config(helion.Config.from_dict(unnamed)).config.get(
        _KNOB, False
    )
    assert _KNOB in spec._flat_fields()
    plain = spec.create_config_generation()
    assert plain.unflatten(plain.default_flat()).config[_KNOB] is False
    assert {plain.random_config().config[_KNOB] for _ in range(64)} == {False, True}
    # A kernel that states it (``autotune_config_overrides``) keeps it on
    # every candidate of its search.
    candidates = spec.create_config_generation(overrides={_KNOB: True})
    drawn = [candidates.unflatten(candidates.default_flat())]
    drawn += [candidates.random_config() for _ in range(16)]
    assert all(config.config[_KNOB] is True for config in drawn)

    # Masks on the kernel's own tensors alone: no field, and a config names it.
    other = cpu_bind(_copy_and_mirror, _mirror_args()).config_spec
    assert not other.cute_masked_packet_sites
    assert _KNOB not in other._flat_fields()
    base = other.default_config().config
    assert _KNOB not in base
    assert _KNOB not in other.normalized_config(helion.Config.from_dict(base)).config
    plain = other.create_config_generation()
    assert all(_KNOB not in plain.random_config().config for _ in range(8))
    named = other.normalized_config(helion.Config.from_dict(base | {_KNOB: True}))
    assert named.config[_KNOB] is True


def test_the_knob_is_no_field_without_static_shapes() -> None:
    # Lanes move in packets through a device pointer only in a kernel with
    # static shapes, a setting of the kernel that every binding of it has.
    # The same function bound without them has no masked packet through one
    # to search: no site, no field and no seed that names the knob.  A
    # config names it all the same.
    kernel = helion.kernel(_gather_rows.fn, **(_SETTINGS | {"static_shapes": False}))
    spec = cpu_bind(kernel, _gather_args()).config_spec
    assert not spec.cute_pointer_packet_sites
    assert not spec.cute_masked_packet_sites
    assert _KNOB not in spec._flat_fields()
    assert not any(_KNOB in seed.config for seed in spec.compiler_seed_configs)
    base = spec.default_config().config
    assert _KNOB not in base
    named = spec.normalized_config(helion.Config.from_dict(base | {_KNOB: True}))
    assert named.config[_KNOB] is True


def test_the_search_leaves_the_knob_off_under_64_bit_indices() -> None:
    # Under 64-bit indices no lane moves in packets through a device
    # pointer, and the knob is a field of the search all the same: the flat
    # layout does not follow the index type
    # (test_two_index_types_of_one_gather_have_one_flat_layout).  The search
    # leaves the field at its default there: whatever a candidate's flat
    # values say, the config decoded from them has the knob off, and no seed
    # names it.
    kernel = helion.kernel(
        _gather_rows.fn, **(_SETTINGS | {"index_dtype": torch.int64})
    )
    args = _gather_args()
    bound = cpu_bind(kernel, args)
    spec = bound.config_spec
    assert spec.cute_masked_packet_sites and not spec.cute_pointer_packet_sites
    assert spec.cute_pointer_packet_itemsize == 0
    assert _KNOB in spec._flat_fields()
    assert not any(_KNOB in seed.config for seed in spec.compiler_seed_configs)
    base = spec.default_config().config
    assert base[_KNOB] is False
    named = helion.Config.from_dict(base | {_KNOB: True})
    generation = spec.create_config_generation()
    assert generation.unflatten(generation.flatten(named)).config[_KNOB] is False
    assert {generation.random_config().config[_KNOB] for _ in range(64)} == {False}
    # A config that names the knob keeps it, as does a kernel that states
    # it (``autotune_config_overrides``) on every candidate of its search.
    assert spec.normalized_config(named).config[_KNOB] is True
    stated = spec.create_config_generation(overrides={_KNOB: True})
    assert stated.unflatten(stated.default_flat()).config[_KNOB] is True
    # The gathered row moves element by element there, on the module's tile
    # with vector lanes too, so the knob has no packet of it to condition:
    # one text with either value.
    assert _code(kernel, args, **{_KNOB: True}) == _code(kernel, args)


def test_two_index_types_of_one_gather_have_one_flat_layout() -> None:
    # A kernel that leaves its index type automatic takes it from the shapes
    # it is bound with, and ``autotune_multi`` refuses bindings whose flat
    # layouts differ (``ConfigSpec.structural_fingerprint``).  One gather
    # bound with an argument that no 32-bit index holds has the layout of
    # the same gather bound with 32-bit indices, the knob among its fields;
    # the seeds name the knob for the 32-bit binding alone.
    bounds = [
        cpu_bind(_gather_rows_beside, (*_gather_args(), torch.zeros(0, columns)))
        for columns in (1, 2**31)
    ]
    assert [bound.env.index_dtype for bound in bounds] == [torch.int32, torch.int64]
    narrow, wide = (bound.config_spec for bound in bounds)
    assert narrow.cute_pointer_packet_sites and not wide.cute_pointer_packet_sites
    assert narrow.cute_masked_packet_sites and wide.cute_masked_packet_sites
    assert _KNOB in narrow._flat_fields() and _KNOB in wide._flat_fields()
    assert narrow.structural_fingerprint() == wide.structural_fingerprint()
    assert any(_KNOB in seed.config for seed in narrow.compiler_seed_configs)
    assert not any(_KNOB in seed.config for seed in wide.compiler_seed_configs)


def test_seeds_name_the_knob_on_the_row_tiles_of_a_masked_gather() -> None:
    """Three seeds of a kernel with a masked access through a device pointer
    carry the knob: the plain primary tile with its bounds proven, that tile
    on half its threads, and on a warp a row with as many rows a CTA as
    divide the row count (24 rows: eight). The lanes are strided where a
    thread has several packets of the 512-column row. Every other seed
    leaves the knob off, and a kernel whose masks sit on its own tensors has
    no such seed."""
    bound = cpu_bind(_gather_rows, _gather_args())
    spec = bound.config_spec
    seeds = spec.compiler_seed_configs
    masked = [seed for seed in seeds if seed.config.get(_KNOB) is True]
    assert len(masked) == 3 and len(seeds) > 3
    primary, half, rows = masked
    shared = {
        "block_sizes": [512],
        "cute_vector_widths": [1, 8],
        "cute_proven_bounds": True,
        _KNOB: True,
    }
    several = {"num_threads": [32], "cute_lane_layouts": ["blocked", "strided"]}
    assert primary.config == shared | {"num_threads": [64]}
    assert half.config == shared | several
    assert rows.config == shared | several | {"cute_tiles_per_block": 8}
    # The search's candidates of both keep the knob and take the packets
    # through the device pointer.
    generation = spec.create_config_generation()
    for seed in masked:
        candidate = generation.unflatten(generation.flatten(seed))
        assert candidate.config[_KNOB] is True
        assert candidate.config["cute_pointer_packets"] is True
        assert "_cute_load_v16b_if(" in bound.to_code(candidate)
    other = cpu_bind(_copy_and_mirror, _mirror_args()).config_spec
    assert not any(_KNOB in seed.config for seed in other.compiler_seed_configs)


def test_one_packet_tiles_are_seeded_with_the_knob_with_or_without_hints() -> None:
    # Rows of 4,096 columns have one-packet tiles of a row (1,024 columns on
    # 128 threads, 2,048 on 256).  Each is seeded with the knob, without
    # eviction hints: where the kernel's loads take hints the seed drops
    # them, and where every load names its policy the tile has none to drop.
    packets = (
        {"block_sizes": [1024], "num_threads": [128]},
        {"block_sizes": [2048], "num_threads": [256]},
    )
    for kernel, slots in ((_gather_rows, True), (_gather_rows_named, False)):
        spec = cpu_bind(kernel, _gather_args(width=4096)).config_spec
        assert (spec.load_eviction_policies.length > 0) is slots
        masked = [
            seed.config
            for seed in spec.compiler_seed_configs
            if seed.config.get(_KNOB) is True
        ]
        assert len(masked) == 5
        assert not any("load_eviction_policies" in config for config in masked)
        for packet in packets:
            assert [
                all(config[key] == value for key, value in packet.items())
                for config in masked
            ].count(True) == 1


# -- GPU numerics --------------------------------------------------------------


@pytest.mark.cuda
@skipIfNotCUDA()
def test_masked_packets_gather_what_the_elements_gather() -> None:
    # Rows through a table with live rows, rows past the count, rows without
    # an address and rows two bytes off a packet: bit for bit the same.
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    peers = torch.randn(_ROWS + 4, _WIDTH + 8, device=DEVICE, generator=generator)
    peers = peers.to(torch.bfloat16)
    index = torch.arange(_ROWS, device=DEVICE)
    first = index * (_WIDTH + 8) + (index % 5 == 2).to(torch.int64)
    ptrs = peers.data_ptr() + 2 * first
    ptrs = torch.where(index % 7 == 3, torch.zeros_like(ptrs), ptrs)
    count = torch.full([1], _ROWS - 5, dtype=torch.int32, device=DEVICE)
    template = torch.zeros(_WIDTH, dtype=torch.bfloat16, device=DEVICE)
    columns = first[:, None] + torch.arange(_WIDTH, device=DEVICE)[None, :]
    expected = peers.view(-1)[columns].clone()
    expected[index % 7 == 3] = 0
    expected[_ROWS - 5 :] = -7.0
    dense = torch.full((_ROWS, _WIDTH), -7.0, dtype=torch.bfloat16, device=DEVICE)
    bound = _gather_rows.bind((dense, template, ptrs, count))
    spec = bound.config_spec
    configs = [
        spec.normalized_config(helion.Config.from_dict(_TILES | {_KNOB: knob}))
        for knob in (False, True)
    ]
    # ... and through the candidates a search makes of the seeds that name
    # the knob: the primary tile, half its threads, and a warp a row with
    # several rows a CTA.
    generation = spec.create_config_generation()
    seeds = [seed for seed in spec.compiler_seed_configs if seed.config.get(_KNOB)]
    assert len(seeds) == 3 and "cute_tiles_per_block" in seeds[2].config
    configs += [generation.unflatten(generation.flatten(seed)) for seed in seeds]
    for config in configs:
        dense.fill_(-7.0)
        bound.compile_config(config)(dense, template, ptrs, count)
        torch.cuda.synchronize()
        assert torch.equal(dense.view(torch.int16), expected.view(torch.int16))


@pytest.mark.cuda
@skipIfNotCUDA()
def test_masked_packets_skip_the_store_a_launch_does_not_want() -> None:
    generator = torch.Generator(device=DEVICE).manual_seed(1)
    x = torch.randn(_ROWS, _WIDTH, device=DEVICE, generator=generator)
    x = x.to(torch.bfloat16)
    count = torch.full([1], _ROWS - 3, dtype=torch.int32, device=DEVICE)
    expected = x.clone()
    expected[_ROWS - 3 :] = -7.0
    untouched = torch.full_like(x, -7.0)
    # One compiled config; the flag is one value of a launch, so each of its
    # two states is a launch.
    for want in (0, 1):
        wanted = torch.full([1], want, dtype=torch.int32, device=DEVICE)
        out, mirror = torch.full_like(x, -7.0), torch.full_like(x, -7.0)
        args = (x, out, mirror, count, wanted)
        bound = _copy_and_mirror.bind(args)
        config = bound.config_spec.normalized_config(
            helion.Config.from_dict(_TILES | {_KNOB: True})
        )
        bound.compile_config(config)(*args)
        torch.cuda.synchronize()
        assert torch.equal(out, expected)
        assert torch.equal(mirror, expected if want else untouched)


def test_packet_offset_must_be_integral_for_each_conditional_payload() -> None:
    rewriter = _Vectorizer(
        ast.parse(
            "for j in cutlass.range_constexpr(2):\n    off = 0 if j == 0 else extra"
        ).body,
        strides={},
        alignments={},
        dtypes={"src": "cutlass.Float32"},
        disjoint=set(),
        constexpr={},
        parameter_names=frozenset({"src", "extra"}),
    )
    pointer = ast.parse("src.iterator + off", mode="eval").body
    assert not rewriter._pointer_offsets_fit(pointer, {}, "lane")


@pytest.mark.parametrize("written", ["start", "carried"])
def test_packet_alignment_invalidates_rebound_constexprs(written: str) -> None:
    rewriter = _Vectorizer(
        ast.parse(f"for j in cutlass.range_constexpr(2):\n    {written} = 1").body,
        strides={},
        alignments={},
        dtypes={},
        disjoint=set(),
        constexpr={"start": 0, "stable": 4},
        renames={"carried": "start"} if written == "carried" else {},
    )
    for name, expected in (("stable", True), ("start", False)):
        offset = ast.parse(name, mode="eval").body
        assert rewriter.prefix_divisible(offset, 4, {}, frozenset()) == expected
