"""The ``cute_pointer_packets`` knob: packet loads and stores through the
device addresses of a stack tensor (``hl.stacktensor_like``).

A stack tensor is addressed through a pointer the kernel reads on the device,
so nothing about it is known at compile time and its lanes were single
elements at every ``cute_vector_widths``.  Under the knob the affine lane
vectorizer (``affine_vector_io``) takes them as packets inside a fast arm
whose guard checks, for the fragment at hand, what a tensor has a proof for:
the address is a multiple of the packet's bytes, and every store is apart
from every other access it has no disjointness proof with (unless both move
one packet of the same size, loaded before it is stored: then the first
check decides the second).  A fragment that fails a guard runs the scalar
loop.  The knob is off by default, so a saved
config renders the code it was tuned with; the search sets it on the configs
it decodes (``open_pointer_packets``).  The GPU numerics are at the end of
the module.
"""

from __future__ import annotations

import ast
import enum
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.autotune.search_surface import open_pointer_packets
from helion._compiler.cute.boolean_guards import reassociate_boolean_guards
from helion._compiler.cute.cache_policy_loads import MASKED_PACKET_LOAD_HELPERS
from helion._compiler.cute.target_facts import GB300
from helion._compiler.cute.target_facts import TargetFacts
from helion._testing import DEVICE
from helion._testing import patch_target_facts
from helion._testing import skipIfNotCUDA
from helion._testing.cute_affine_vector_model import Float32
from helion._testing.cute_affine_vector_model import Pointer
from helion._testing.cute_affine_vector_model import Tensor
from helion._testing.cute_affine_vector_model import Uint32
from helion._testing.cute_affine_vector_model import realigned_vector_load
from helion._testing.cute_affine_vector_model import rewrite
from helion._testing.cute_affine_vector_model import vector_load
from helion._testing.cute_affine_vector_model import vector_store
from helion._testing.cute_codegen import cpu_bind
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

# Source checks, in the CPU lane: CUDA hidden and native compilation
# forbidden.  The GPU numerics at the end of the module are marked ``cuda``.
pytestmark = [pytest.mark.cpu_only, pytest.mark.cpu_render(TargetFacts())]

_KNOB = "cute_pointer_packets"

# -- the vectorizer, on a pointer model ------------------------------------

# One memory of fp32 elements holds the output tensor and what the device
# addresses point at, so an address can be anywhere relative to the output.
# A fragment of eight lanes is two 16-byte packets (two accesses aligned to
# their packets can still overlap by half a fragment); one of four lanes is
# one packet.
_DEVICE = (
    "cute.make_ptr(cutlass.Float32, cutlass.Int64({address}), cute.AddressSpace.gmem)"
)
_HEAD = """
def kernel(out, source, target, length):
    for tile_offset_1 in range(0, cutlass.Int32(length), 16):
        for lane_1 in range(16 // {lanes}):
            lane_base_1 = cutlass.Int32(tile_offset_1) + cutlass.Int32(lane_1) * {lanes}
            for vec_lane_1 in cutlass.range_constexpr({lanes}):
                indices_1 = lane_base_1 + cutlass.Int32(vec_lane_1)
                mask_1 = indices_1 < cutlass.Int32(length)
"""
_OUT = "out.iterator + cutlass.Int32(indices_1) * cutlass.Int32(out.layout.stride[0])"
_SRC = "src.iterator + cutlass.Int32(indices_1) * cutlass.Int32(src.layout.stride[0])"
_LOAD = "                value = ({}).load() if mask_1 else cutlass.Float32(0)\n"
_STORE = (
    "                if mask_1:\n                    ({}).store(cutlass.Float32({}))\n"
)


# An address computed from another device pointer: one element past it.
_NEARBY = (
    "(cute.make_ptr({dtype}, cutlass.Int64(source), cute.AddressSpace.gmem) + 1)"
    ".toint()"
)


def _device(address: str) -> str:
    return f"{_DEVICE.format(address=address)} + cutlass.Int32(indices_1) * cutlass.Int32(1)"


def _copy(load: str, store: str, lanes: int = 8) -> str:
    return (
        _HEAD.format(lanes=lanes)
        + _LOAD.format(load)
        + _STORE.format(store, "value * 2 + 1")
    )


# ``out[i] = 2 * source[i] + 1``, ``target[i] = 2 * out[i] + 1`` and
# ``target[i] = 2 * source[i] + 1``, by fragments of two packets and of one.
_GATHER, _GATHER4 = (_copy(_device("source"), _OUT, lanes) for lanes in (8, 4))
_SCATTER, _SCATTER4 = (_copy(_OUT, _device("target"), lanes) for lanes in (8, 4))
_MOVE, _MOVE4 = (_copy(_device("source"), _device("target"), lanes) for lanes in (8, 4))
# ``target[i] = i``, then ``out[i] = source[i]``: a store before the load.
_STORE_THEN_LOAD4 = (
    _HEAD.format(lanes=4)
    + _STORE.format(_device("target"), "indices_1")
    + _LOAD.format(_device("source"))
    + _STORE.format(_OUT, "value")
)

_OUT_AT = 128
# ``src``: a second tensor in the same memory, a global of the kernel's text,
# which the model proves apart from ``out`` (``rewrite``'s one disjoint pair).
_SRC_AT = 288


def _run(
    tree: ast.Module, source: int, target: int, length: int
) -> tuple[list[float], dict[str, int]]:
    """Run ``kernel`` with ``out`` at element ``_OUT_AT`` of the memory,
    ``src`` at element ``_SRC_AT`` and the two device addresses at elements
    ``source`` and ``target``."""
    stats = dict.fromkeys(
        ("scalar_loads", "scalar_stores", "vector_loads", "vector_stores"), 0
    )
    memory = [float(value) for value in range(320)]
    out = Tensor(
        iterator=Pointer(memory, stats, _OUT_AT), layout=SimpleNamespace(stride=(1,))
    )
    src = Tensor(
        iterator=Pointer(memory, stats, _SRC_AT), layout=SimpleNamespace(stride=(1,))
    )

    def make_ptr(dtype: type, address: int, space: str) -> Pointer:
        assert dtype is Float32 and space == "gmem" and address % 4 == 0
        return Pointer(memory, stats, address // 4)

    def masked_load(
        pointer: Pointer, predicate: bool, vector_type: tuple[list[int], object]
    ) -> list[Uint32]:
        # A packet loaded under a mask of its own: zeros, and no read, where
        # the mask fails.  No loop with a device pointer takes one; a loop
        # that did would fail here on what it evaluates, not on a name.
        if predicate:
            return vector_load(pointer, vector_type)
        return [Float32(0).bitcast(Uint32)] * vector_type[0][0]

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
        MASKED_PACKET_LOAD_HELPERS[16]: masked_load,
        "_cute_realigned_packet_load": realigned_vector_load,
        "src": src,
    }
    Uint32.mlir_type = "i32"
    exec(compile(tree, "<pointer-packet-check>", "exec"), namespace)
    namespace["kernel"](out, 4 * source, 4 * target, length)
    return memory, stats


def _packets(source_text: str) -> ast.Module:
    tree, changed = rewrite(source_text, device_pointers=True)
    assert changed == 1
    return tree


@pytest.mark.parametrize("kernel", [_GATHER, _SCATTER, _MOVE, _STORE_THEN_LOAD4])
def test_the_knob_decides_whether_a_device_pointer_is_a_packet(kernel: str) -> None:
    tree, changed = rewrite(kernel)
    assert changed == 0
    assert ast.dump(tree) == ast.dump(ast.fix_missing_locations(ast.parse(kernel)))
    text = ast.unparse(_packets(kernel))
    assert "cute.arch.load(" in text and "_cute_store_u32_vec(" in text


# Elements of the memory the device addresses point at.  Whole packets (a
# multiple of four elements) away from everything else the kernel touches.
_APART = (16, 224)


# Each kernel has its own device operand (the load, the store, both); the
# lengths are no fragment, a tail alone, one fragment, fragments with a tail
# and whole tiles.
@pytest.mark.parametrize("length", [0, 5, 8, 37, 48])
@pytest.mark.parametrize("kernel", [_GATHER, _SCATTER, _MOVE])
def test_aligned_fragments_apart_move_in_packets(kernel: str, length: int) -> None:
    expected, before = _run(ast.parse(kernel), *_APART, length)
    actual, after = _run(_packets(kernel), *_APART, length)
    assert actual == expected
    assert before["scalar_loads"] == before["scalar_stores"] == length
    full, tail = divmod(length, 8)
    assert after["vector_loads"] == after["vector_stores"] == 2 * full
    assert after["scalar_loads"] == after["scalar_stores"] == tail


# Every device operand of every kernel, at each offset inside a packet.
@pytest.mark.parametrize("skew", [1, 2, 3])
@pytest.mark.parametrize(
    "kernel,operand",
    [(_GATHER, 0), (_SCATTER, 1), (_MOVE, 0), (_MOVE, 1), (_MOVE4, 0), (_MOVE4, 1)],
)
def test_an_address_off_the_packet_boundary_stays_scalar(
    kernel: str, operand: int, skew: int
) -> None:
    # The address is not a multiple of the packet's 16 bytes: the model's
    # packet load and store assert their own boundary, so the fast arm must
    # not be taken.
    addresses = list(_APART)
    addresses[operand] += skew
    expected, _before = _run(ast.parse(kernel), *addresses, 40)
    actual, after = _run(_packets(kernel), *addresses, 40)
    assert actual == expected
    assert after["vector_loads"] == after["vector_stores"] == 0


def test_the_address_is_checked_in_bytes_before_any_packet() -> None:
    text = ast.unparse(_packets(_MOVE))
    guard = text[text.index("if ") : text.index("_helion_affine_load")]
    # Two 16-byte packets per fragment: both addresses to 16 bytes.
    assert "cutlass.Int64(source) % 16 == 0" in guard
    assert "cutlass.Int64(target) % 16 == 0" in guard


def _pair(kernel: str, distance: int) -> tuple[int, int]:
    """The device addresses that put the kernel's load ``distance`` elements
    from its store."""
    if kernel in (_GATHER, _GATHER4):
        return (_OUT_AT + distance, _APART[1])
    if kernel in (_SCATTER, _SCATTER4):
        return (_APART[0], _OUT_AT - distance)
    return (64 + distance, 64)


# The store's fragment is 32 bytes; the load is ``distance`` elements from
# it: every packet-aligned distance up to a fragment and a half on either
# side, for each kind of pair (device load and tensor store, tensor load and
# device store, two device pointers).
@pytest.mark.parametrize(
    "distance,packets",
    [
        (-12, True),
        (-8, True),
        (-4, False),
        (0, False),
        (4, False),
        (8, True),
        (12, True),
    ],
)
@pytest.mark.parametrize("kernel", [_GATHER, _SCATTER, _MOVE])
def test_a_store_that_meets_the_other_fragment_stays_scalar(
    kernel: str, distance: int, packets: bool
) -> None:
    # Both accesses are aligned to their packets.  Half a fragment apart, the
    # scalar loop's second half reads what its first half wrote (or writes
    # what it has yet to read); packets load the whole fragment first.
    addresses = _pair(kernel, distance)
    length = 8
    expected, _before = _run(ast.parse(kernel), *addresses, length)
    actual, after = _run(_packets(kernel), *addresses, length)
    assert actual == expected
    assert after["vector_loads"] == after["vector_stores"] == (2 if packets else 0)
    if not packets:
        assert after["scalar_loads"] == after["scalar_stores"] == length


def test_overlap_is_checked_per_pair_without_a_proof() -> None:
    # Two device pointers and no tensor: one pair to check.  The guards are
    # pure, so the conjunction nests to the right (a flat one is expanded
    # exponentially by the DSL's preprocessor).
    tree = _packets(_MOVE)
    text = ast.unparse(tree)
    assert text.count(".toint()") == 4
    assert all(
        len(node.values) == 2 for node in ast.walk(tree) if isinstance(node, ast.BoolOp)
    )


# A fragment that is one packet on its own boundary is the other access's
# bytes or apart from them, and a load before the store of the same bytes
# reads what the lanes read: no distance to check, at any distance.
@pytest.mark.parametrize("distance", [-8, -4, 0, 4, 8])
@pytest.mark.parametrize("kernel", [_GATHER4, _SCATTER4, _MOVE4])
def test_whole_packets_loaded_before_their_store_need_no_overlap_check(
    kernel: str, distance: int
) -> None:
    tree = _packets(kernel)
    assert ".toint()" not in ast.unparse(tree)
    addresses = _pair(kernel, distance)
    length = 16
    expected, _before = _run(ast.parse(kernel), *addresses, length)
    actual, after = _run(tree, *addresses, length)
    assert actual == expected
    assert after["vector_loads"] == after["vector_stores"] == 4
    assert after["scalar_loads"] == after["scalar_stores"] == 0


@pytest.mark.parametrize("distance,packets", [(-4, True), (0, False), (4, True)])
def test_a_store_before_the_load_of_its_bytes_keeps_the_check(
    distance: int, packets: bool
) -> None:
    # The lanes read back what they stored; a packet loaded before the
    # stores would not.  The later store to ``out`` needs no check.
    tree = _packets(_STORE_THEN_LOAD4)
    assert ast.unparse(tree).count(".toint()") == 4
    addresses = (64 + distance, 64)
    length = 16
    expected, _before = _run(ast.parse(_STORE_THEN_LOAD4), *addresses, length)
    actual, after = _run(tree, *addresses, length)
    assert actual == expected
    if distance == 0:
        # ``out`` holds the indices just stored, not the old memory.
        assert expected[_OUT_AT : _OUT_AT + length] == [float(i) for i in range(length)]
    assert after["vector_loads"] == (4 if packets else 0)
    assert after["vector_stores"] == (8 if packets else 0)


# ``target[i] = 2 * src[i + skew] + 1`` by fragments of one packet: the load
# starts ``skew`` elements past a boundary of ``src``, whose 32 elements end
# the memory.
_SRC_EXTENT = 32


def _skewed_copy4(skew: int, store: str) -> str:
    load = (
        f"src.iterator + cutlass.Int32(indices_1 + {skew})"
        " * cutlass.Int32(src.layout.stride[0])"
    )
    return _copy(load, store, 4)


def test_a_loop_that_stores_through_a_device_pointer_takes_no_realigned_load() -> None:
    # ``cute_realign_packet_loads`` gives a fragment off the packet boundary
    # the packets' order (every load ahead of the stores) where it ran the
    # element loop, whose lanes load what earlier lanes of the warp stored.
    # A loop gets that order only where every tensor it stores through is
    # proven apart from every other tensor of the kernel, and a device
    # pointer names no tensor: the loop is the one the knob leaves alone.
    kernel = _skewed_copy4(1, _device("target"))
    plain, _changed = rewrite(kernel, device_pointers=True)
    tree, _changed = rewrite(kernel, device_pointers=True, extents={"src": _SRC_EXTENT})
    assert "_cute_realigned_packet_load(" not in ast.unparse(tree)
    assert ast.unparse(tree) == ast.unparse(plain)
    # The accepted twin: the same load stored through ``out``, which the
    # model proves apart from ``src``, the kernel's other tensor.
    twin = _skewed_copy4(1, _OUT)
    tree, changed = rewrite(twin, extents={"src": _SRC_EXTENT})
    assert changed == 1
    assert "_cute_realigned_packet_load(" in ast.unparse(tree)
    expected, _before = _run(ast.parse(twin), *_APART, 4)
    actual, after = _run(tree, *_APART, 4)
    assert actual == expected
    assert after["vector_stores"] == 1
    # Not with a tensor in the kernel that nothing proves apart from
    # ``out``, though no statement of the loop names it.
    plain, _changed = rewrite(twin)
    tree, _changed = rewrite(
        twin, extents={"src": _SRC_EXTENT}, other_tensors=frozenset({"other"})
    )
    assert ast.unparse(tree) == ast.unparse(plain)


def test_two_accesses_through_one_device_pointer_stay_scalar() -> None:
    # The fragments are one and the same: nothing a run-time check could
    # separate, as for a tensor updated in place.
    source = _copy(_device("source"), _device("source"))
    tree, changed = rewrite(source, device_pointers=True)
    assert changed == 0
    assert ast.dump(tree) == ast.dump(ast.fix_missing_locations(ast.parse(source)))


# One address for every lane of a fragment (a per-channel operand's): the
# element at the fragment's first index.  Such a load keeps its place in the
# loop, so it has no packet.
_ONE_ADDRESS = (
    "{0}.iterator + cutlass.Int32(lane_base_1) * cutlass.Int32({0}.layout.stride[0])"
)


def test_a_load_of_one_address_beside_an_unproven_store_stays_scalar() -> None:
    # ``target[i] = 2 * out[first index] + 1``: nothing proves the store
    # through the device pointer apart from the element every lane reads,
    # and the fast arm compares the bytes of packets, of which this load
    # has none.
    source = _copy(_ONE_ADDRESS.format("out"), _device("target"))
    tree, changed = rewrite(source, device_pointers=True)
    assert changed == 0
    assert ast.dump(tree) == ast.dump(ast.fix_missing_locations(ast.parse(source)))


# A value read through a device pointer inside another pointer.
_READ = f"({_DEVICE.format(address='target')} + 0).load()"
_INDEXED = "src.iterator + cutlass.Int32({}) * cutlass.Int32(src.layout.stride[0])"


@pytest.mark.parametrize(
    "pointer",
    [
        # An element of ``src``, which is proven apart from ``out``;
        _ONE_ADDRESS.format("src"),
        # one picked by a value read inside the pointer, alone or under a
        # cast, or by a call;
        _INDEXED.format(f"int({_READ} == 128)"),
        _INDEXED.format(f"cutlass.Int32({_READ} == 128)"),
        _INDEXED.format("pick(lane_base_1)"),
        # and an element of ``out`` where ``target`` is no zero, at a
        # pointer that names ``src`` alone.
        "(src.iterator if target == 0 else alias) + 0",
    ],
    ids=["proven-apart", "read", "read-under-a-cast", "call", "another-tensor"],
)
def test_a_load_of_one_address_keeps_a_loop_with_a_device_pointer_scalar(
    pointer: str,
) -> None:
    # ``out[i] = source[i] * scale``, the scale one element for every lane.
    # In a loop of tensors such a load stays in the loop beside the packets,
    # kept apart from the stores by a proof about the tensor its pointer
    # names.  That is no proof beside an address read on the device, or of
    # what else the pointer reads: with ``target`` at the first element of
    # ``out`` the first lane's store changes the scale of the later lanes
    # in three of these loops, and stores that move after the loop would
    # not.  A loop with a device pointer keeps its element accesses.
    source = (
        _HEAD.format(lanes=8).replace("):\n", "):\n    alias = out.iterator\n", 1)
        + _LOAD.format(_device("source"))
        + f"                scale = ({pointer}).load()"
        + " if mask_1 else cutlass.Float32(0)\n"
        + _STORE.format(_OUT, "value * scale")
    )
    tree, changed = rewrite(source, device_pointers=True)
    assert changed == 0
    assert ast.dump(tree) == ast.dump(ast.fix_missing_locations(ast.parse(source)))


@pytest.mark.parametrize("dtype", ["cutlass.Uint32", "cutlass.Int32"])
def test_a_load_of_one_address_through_a_device_pointer_stays_scalar(
    dtype: str,
) -> None:
    # ``total += word + src[i]`` where ``source`` is no zero: one word for
    # every lane, read through a device pointer, under a mask that is one
    # value for the loop, and no store.  Left in the loop beside the
    # packets, the load would pass by the checks of a device pointer's
    # packets: with the mask decided for all lanes, both arms would drop
    # the select of an unsigned word, and the kernel would read the word
    # as a signed one.  The loop stays as it is, whatever the word's type.
    word = _DEVICE.format(address="source").replace("cutlass.Float32", dtype)
    source = (
        _HEAD.format(lanes=8).replace("):\n", "):\n    total = cutlass.Int64(0)\n", 1)
        + f"                word = ({word} + cutlass.Int32(lane_base_1)"
        + f" * cutlass.Int32(1)).load() if source != 0 else {dtype}(0)\n"
        + f"                value = ({_SRC}).load()"
        + " if source != 0 else cutlass.Float32(0)\n"
        + "                total = total + cutlass.Int64(word) + cutlass.Int64(value)\n"
    )
    tree, changed = rewrite(source, device_pointers=True)
    assert changed == 0
    assert ast.dump(tree) == ast.dump(ast.fix_missing_locations(ast.parse(source)))


def test_a_loop_without_a_device_pointer_is_packed_as_without_the_knob() -> None:
    # The rule above is that of a loop with a device pointer.
    # ``out[i] = src[i] * src[k]`` has none: with the knob on it is packed
    # as with the knob off, also where the pointer of ``src[k]`` holds a
    # call that is no cast (the remainder call the printer writes for an
    # index's ``%``).
    source = (
        _HEAD.format(lanes=8)
        + _LOAD.format(_SRC)
        + "                scale = (src.iterator"
        + " + cutlass.Int32(_cute_python_mod(lane_base_1, 8))"
        + " * cutlass.Int32(src.layout.stride[0])).load()"
        + " if mask_1 else cutlass.Float32(0)\n"
        + _STORE.format(_OUT, "value * scale")
    )
    (off, changed_off), (on, changed_on) = (
        rewrite(source, device_pointers=knob) for knob in (False, True)
    )
    assert changed_off == changed_on == 1
    assert ast.dump(on) == ast.dump(off)


# Two loads under masks that differ, each one value for a fragment, whose
# sum is stored: ``source[i]`` where ``target`` is no zero and ``src[i]``
# where it is, the device address divided by ``target``; and ``source[i]``
# where ``target`` is zero and an element of ``src`` where it is not, the
# element's index divided by ``target``.
_DIVIDED_ADDRESS = (
    f"                first = ({_device('source // target')}).load()"
    " if target != 0 else cutlass.Float32(0)\n"
    f"                second = ({_SRC}).load()"
    " if target == 0 else cutlass.Float32(0)\n"
)
_DIVIDED_INDEX = (
    f"                first = ({_device('source')}).load()"
    " if target == 0 else cutlass.Float32(0)\n"
    "                second = (src.iterator"
    " + cutlass.Int32(indices_1 + 8 * (1 // cutlass.Int32(target)))).load()"
    " if target != 0 else cutlass.Float32(0)\n"
)


# ... and the same with the quotient in front of the lane's offset, in the
# prefix of the tensor's pointer.
_DIVIDED_PREFIX = (
    f"                first = ({_device('source')}).load()"
    " if target == 0 else cutlass.Float32(0)\n"
    "                second = ((src.iterator"
    " + cutlass.Int32(8 * (1 // cutlass.Int32(target))))"
    " + cutlass.Int32(indices_1)).load()"
    " if target != 0 else cutlass.Float32(0)\n"
)


@pytest.mark.parametrize(
    "loads",
    [_DIVIDED_ADDRESS, _DIVIDED_INDEX, _DIVIDED_PREFIX],
    ids=["address", "index", "prefix"],
)
def test_a_pointer_that_divides_under_its_mask_keeps_the_element_loop(
    loads: str,
) -> None:
    # Each of these loops has a pointer that is a value only where its mask
    # holds: at a ``target`` of zero it divides by zero.  In a loop with a
    # device pointer every mask is a term of the fast arm's guard, beside
    # the checks of the addresses, the prefixes and the offsets, and the
    # guard is a dynamic ``and``: the device evaluates every term, so a
    # mask in front of a check keeps nothing from dividing (the Python
    # ``and`` of this module's model would skip it, which is why the
    # rendered code is read here and nothing is run).  Such a loop keeps
    # its element accesses, which divide under their masks.
    kernel = _HEAD.format(lanes=8) + loads + _STORE.format(_OUT, "first + second")
    tree, changed = rewrite(kernel, device_pointers=True)
    assert changed == 0
    assert ast.dump(tree) == ast.dump(ast.parse(kernel))
    # The same loads without the division move in packets, each mask a
    # term of the arm's guard.
    plain = loads.replace("source // target", "source").replace(
        "8 * (1 // cutlass.Int32(target))", "8"
    )
    assert plain != loads and "//" not in plain
    kernel = _HEAD.format(lanes=8) + plain + _STORE.format(_OUT, "first + second")
    tree = _packets(kernel)
    arms = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and "target != 0" in ast.unparse(node.test)
    ]
    assert arms and all("target == 0" in ast.unparse(arm.test) for arm in arms)


# A load under two nested conditions, which the pass folds into one mask of
# two terms: the inner one divides by what the outer one tests.
_GUARDED_MASK = (
    f"                value = (({_device('source')}).load()"
    " if 32 // cutlass.Int32(target) > 1 else cutlass.Float32(0))"
    " if target != 0 else cutlass.Float32(0)\n"
)


def test_a_mask_that_guards_its_own_division_keeps_the_element_loop() -> None:
    # The element loop divides where ``target`` is no zero; a guard of the
    # fast arm would hold both terms of the mask in a dynamic ``and`` and
    # divide at a ``target`` of zero as well.
    kernel = _HEAD.format(lanes=8) + _GUARDED_MASK + _STORE.format(_OUT, "value")
    tree, changed = rewrite(kernel, device_pointers=True)
    assert changed == 0
    assert ast.dump(tree) == ast.dump(ast.parse(kernel))
    # Two terms without a division, and a division by a literal, are terms
    # of the arm's guard.
    for divisor in ("cutlass.Int32(4)", "8"):
        plain = kernel.replace("cutlass.Int32(target) > 1", f"{divisor} > 1")
        assert plain != kernel
        text = ast.unparse(_packets(plain))
        guard = text[text.index("if ") : text.index("_helion_affine_load")]
        assert f"32 // {divisor} > 1" in guard and "target != 0" in guard
    # A literal that its conversion narrows to zero, or that is zero, is no
    # such divisor.
    for divisor in ("cutlass.Int32(4294967296)", "cutlass.Int32(0)", "0"):
        narrowed = kernel.replace("cutlass.Int32(target) > 1", f"{divisor} > 1")
        assert narrowed != kernel
        assert rewrite(narrowed, device_pointers=True)[1] == 0


# ``out[i] = source[i]`` where ``i`` is no multiple of three: a mask that
# differs between the lanes of a fragment, of Python's remainder.
_REMAINDER_MASK = (
    f"                value = ({_device('source')}).load()"
    " if _cute_python_mod(indices_1, 3) != 0 else cutlass.Float32(0)\n"
)


def test_a_guard_of_remainders_by_lane_is_no_flat_conjunction() -> None:
    # A loop with a device pointer takes no packet under a mask of its own:
    # a mask that varies with the lane is one term a lane of the arm's
    # guard, sixteen here beside the checks of the address.  The DSL
    # copies the left side of a flat ``and`` four times a term, so the
    # terms are nested to the right, as they are for ``%``.
    kernel = _HEAD.format(lanes=16) + _REMAINDER_MASK + _STORE.format(_OUT, "value")
    tree = _packets(kernel)
    guards = [
        node.test
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and "_cute_python_mod" in ast.unparse(node.test)
    ]
    assert len(guards) == 1
    (guard,) = guards
    assert ast.unparse(guard).count("_cute_python_mod(") == 16
    conjunctions = [
        node
        for node in ast.walk(guard)
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And)
    ]
    assert conjunctions and all(len(node.values) == 2 for node in conjunctions)


_OR_MASKS = (
    "(_cute_python_mod(indices_1, 3) != 0) | (indices_1 == 0)",
    "~(_cute_python_mod(indices_1, 3) == 0)",
    # The disjunction is a uniform term beside a varying lane predicate.
    "((target == 0) | (target == 1)) and (_cute_python_mod(indices_1, 3) != 0)",
)


@pytest.mark.parametrize("mask", _OR_MASKS, ids=["or", "invert", "uniform-or"])
def test_a_lane_mask_spelled_with_or_keeps_the_element_loop_of_a_device_loop(
    mask: str,
) -> None:
    # The device-pointer lowering keeps its scalar fallback for these masks.
    kernel = (
        _HEAD.format(lanes=16)
        + _REMAINDER_MASK.replace("_cute_python_mod(indices_1, 3) != 0", mask)
        + _STORE.format(_OUT, "value")
    )
    assert mask in kernel
    tree, changed = rewrite(kernel, device_pointers=True)
    assert changed == 0
    assert ast.dump(tree) == ast.dump(ast.parse(kernel))


@pytest.mark.parametrize("mask", _OR_MASKS[:2], ids=["or", "invert"])
def test_boolean_lane_masks_have_a_bounded_conjunction(mask: str) -> None:
    # The DSL frontend duplicates the left side at every Boolean rewrite.
    kernel = (
        _HEAD.format(lanes=16)
        + _LOAD.format(_SRC).replace("if mask_1", f"if {mask}")
        + _STORE.format(_OUT, "value")
    )
    assert mask in kernel
    for device_pointers in (False, True):
        tree, changed = rewrite(kernel, device_pointers=device_pointers)
        assert changed == 1
        (guard,) = [
            node.test
            for node in ast.walk(tree)
            if isinstance(node, ast.If) and "_cute_python_mod" in ast.unparse(node.test)
        ]
        assert ast.unparse(guard).count("_cute_python_mod(") == 16
        conjunctions = [
            node
            for node in ast.walk(guard)
            if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And)
        ]
        assert conjunctions and all(len(node.values) == 2 for node in conjunctions)


def test_a_numeric_bitwise_lane_mask_keeps_the_scalar_loop() -> None:
    mask = "(indices_1 | target)"
    kernel = (
        _HEAD.format(lanes=16)
        + _LOAD.format(_SRC).replace("if mask_1", f"if {mask}")
        + _STORE.format(_OUT, "value")
    )
    tree, changed = rewrite(kernel)
    assert changed == 0
    assert ast.dump(tree) == ast.dump(ast.parse(kernel))


def test_a_divisor_of_a_rename_group_is_no_constant() -> None:
    # ``d`` is bound to a literal in front of the tile loop, which makes
    # ``source // d`` a division that is defined for every value, and the
    # masked load a packet.  Where ``d_next``, which the tile loop binds at
    # the end of each of its passes, is one variable with ``d`` after the
    # pass (a rename group), the second pass divides by what the first one
    # stored: the literal is not the divisor, and the loop keeps its
    # element accesses.
    head = _HEAD.format(lanes=8)
    assert head.count("    for tile_offset_1 in ") == 1
    kernel = (
        head.replace(
            "    for tile_offset_1 in ",
            "    d = cutlass.Int32(4)\n    for tile_offset_1 in ",
        )
        + f"                value = ({_device('source // d')}).load()"
        " if d != 0 else cutlass.Float32(0)\n"
        + _STORE.format(_OUT, "value")
        + "        d_next = cutlass.Int32(target)\n"
    )
    assert rewrite(kernel, device_pointers=True)[1] == 1
    tree, changed = rewrite(kernel, device_pointers=True, renames={"d_next": "d"})
    assert changed == 0
    assert ast.dump(tree) == ast.dump(ast.parse(kernel))


def test_an_address_of_a_rename_group_the_loop_writes_stays_scalar() -> None:
    # ``target_next`` and ``target`` become one variable after the pass
    # (a rename group): the element loop would then move the address
    # between its lanes, and the address check, which reads the names as
    # they are before, would see no write.
    kernel = _SCATTER + "                target_next = target + 16\n"
    assert rewrite(kernel, device_pointers=True)[1] == 1
    tree, changed = rewrite(
        kernel, device_pointers=True, renames={"target_next": "target"}
    )
    assert changed == 0
    assert ast.dump(tree) == ast.dump(ast.parse(kernel))
    # A group the address does not read changes nothing.
    assert (
        rewrite(kernel, device_pointers=True, renames={"target_next": "other"})[1] == 1
    )
    # The same for a mask: ``length_next`` and ``length``, which the tile's
    # bound reads, are one variable after the pass, so the element loop
    # would see the bound move between its lanes.
    kernel = _GATHER4 + "                length_next = 0\n"
    assert rewrite(kernel, device_pointers=True)[1] == 1
    tree, changed = rewrite(
        kernel, device_pointers=True, renames={"length_next": "length"}
    )
    assert changed == 0
    assert ast.dump(tree) == ast.dump(ast.parse(kernel))


# A four-lane fragment is one 16-byte packet, or two of 8 bytes at the
# narrower store tier.
@pytest.mark.parametrize("skew,packets_a_fragment", [(0, 1), (2, 2), (1, 0), (3, 0)])
@pytest.mark.parametrize("length", [4, 37])
def test_a_store_to_an_address_takes_the_narrower_tier_its_address_allows(
    skew: int, packets_a_fragment: int, length: int
) -> None:
    # ``cute_store_packet_tiers`` beside the knob: no tier proves a device
    # address, so every arm guards it at its own packet width.  An address
    # on a 16-byte boundary stores whole packets; one on an 8-byte boundary
    # alone fails the first arm's guard and stores packets of two elements
    # (the model's store asserts the boundary of what it is handed); any
    # other runs the element loop.
    tree, changed = rewrite(_SCATTER4, store_tiers=True, device_pointers=True)
    assert changed == 1
    text = ast.unparse(tree)
    assert "cutlass.Int64(target) % 16 == 0" in text
    assert "cutlass.Int64(target) % 8 == 0" in text
    target = _APART[1] + skew
    expected, _before = _run(ast.parse(_SCATTER4), _APART[0], target, length)
    actual, after = _run(tree, _APART[0], target, length)
    assert actual == expected
    full, tail = divmod(length, 4)
    assert after["vector_stores"] == packets_a_fragment * full
    assert after["scalar_stores"] == (tail if packets_a_fragment else length)


def test_a_load_overlapping_only_the_second_narrow_store_packet_stays_scalar() -> None:
    # The model passes source and target in bytes. Use its spare source
    # argument as a runtime displacement of two FP32 elements.
    store = _device("target").replace(
        "cutlass.Int32(indices_1)",
        "(cutlass.Int32(source // 4) + cutlass.Int32(indices_1))",
    )
    source = _copy(_OUT, store, lanes=4)
    tree, changed = rewrite(
        source,
        store_tiers=True,
        device_pointers=True,
        integer_parameters=frozenset(("source", "target", "length")),
    )
    assert changed == 1
    for target, packets in ((_OUT_AT - 8, 2), (_OUT_AT - 4, 0)):
        # The second destination is [126,130). Its first 8-byte packet is
        # disjoint from the load at [128,132), but its second one overlaps.
        expected, _ = _run(ast.parse(source), 2, target, 4)
        actual, stats = _run(tree, 2, target, 4)
        assert actual == expected
        assert stats["vector_stores"] == packets
        assert stats["scalar_stores"] == (0 if packets else 4)


@pytest.mark.parametrize(
    "address",
    [
        "vec_lane_1",  # one address per lane
        "indices_1",
        "value",  # written by the loop
    ],
)
def test_an_address_the_loop_changes_stays_scalar(address: str) -> None:
    source = _copy(_device(address), _OUT)
    _tree, changed = rewrite(source, device_pointers=True)
    assert changed == 0


@pytest.mark.parametrize(
    "address",
    [
        "peek(source)",  # a call that is no cast
        "(table.iterator + cutlass.Int32(0)).load()",  # a memory read
        # ... of a tensor the pass has facts for: the access is no access of
        # that tensor, whose alignment says nothing about the address.
        "source + (src.iterator + cutlass.Int32(0)).load()",
        # The address of a pointer whose element type, which scales the
        # offset, is a call.
        _NEARBY.format(dtype="choose_dtype()"),
    ],
    ids=["call", "read", "read-of-a-known-tensor", "pointer-of-a-called-type"],
)
@pytest.mark.parametrize(
    "store", [_OUT, _device("target")], ids=["into-a-tensor", "to-an-address"]
)
def test_an_address_that_is_no_pure_value_stays_scalar(
    address: str, store: str
) -> None:
    # The guard of the fast arm and the arm itself each evaluate the address.
    source = _copy(_device(address), store)
    for device_pointers in (False, True):
        tree, changed = rewrite(source, device_pointers=device_pointers)
        assert changed == 0
        assert ast.dump(tree) == ast.dump(ast.fix_missing_locations(ast.parse(source)))


def test_the_address_of_a_typed_pointer_is_a_value() -> None:
    # Pointer arithmetic on a pointer whose element type is a type name
    # reads no memory: such an address is a value like any other.
    source = _copy(_device(_NEARBY.format(dtype="cutlass.Float32")), _OUT)
    _tree, changed = rewrite(source, device_pointers=True)
    assert changed == 1
    overwide = source.replace("cutlass.Int64(source)", "cutlass.Int64(1 << 64)")
    tree, changed = rewrite(overwide, device_pointers=True)
    assert changed == 0
    assert ast.dump(tree) == ast.dump(ast.parse(overwide))


def test_the_guard_pass_nests_the_guards_of_device_pointers_only() -> None:
    # The guard pass nests a flat conjunction of pure Boolean scalars, which
    # keeps the DSL's rewrite of ``and`` linear in the terms.  An overlap
    # guard (the distance of two fragments, one of them at a device pointer)
    # and the address of a device pointer are such scalars.  The address of
    # a tensor's iterator is none, on its own or in the distance of two
    # tensors, as before the device pointers: a guard that holds one, like
    # the alignment check of a vector epilogue, keeps its flat form.
    def outer_terms(guard: str) -> int:
        (statement,) = reassociate_boolean_guards(
            ast.parse(f"if {guard}:\n    pass").body
        )
        assert isinstance(statement, ast.If)
        assert isinstance(statement.test, ast.BoolOp)
        return len(statement.test.values)

    distance = f"(({_device('source')}).toint() - ({_OUT}).toint())"
    overlap = f"({distance} >= 32 or {distance} <= -32)"
    live = "lane_base_1 < 8"
    assert outer_terms(f"{live} and cutlass.Int64(source) % 16 == 0 and {overlap}") == 2
    nearby = _NEARBY.format(dtype="cutlass.Float32")
    assert outer_terms(f"{live} and {nearby} % 16 == 0 and {overlap}") == 2
    of_tensor = "out.iterator.toint() % 16 == 0"
    assert outer_terms(f"{live} and {of_tensor} and {overlap}") == 3
    assert outer_terms(f"{of_tensor} and stride_0 == 80 and stride_1 == 1") == 3
    # Two device pointers, and a tensor at either side of a device pointer.
    between = f"(({_device('source')}).toint() - ({_device('other')}).toint())"
    assert outer_terms(f"{live} and stride_0 == 80 and {between} >= 32") == 2
    reversed_distance = f"(({_OUT}).toint() - ({_device('source')}).toint())"
    assert outer_terms(f"{live} and stride_0 == 80 and {reversed_distance} >= 32") == 2
    # The distance of two tensors is not the device pointers' to nest.
    tensors = "(a.iterator.toint() - b.iterator.toint())"
    assert outer_terms(f"{live} and stride_0 == 80 and {tensors} >= 16") == 3
    offset_tensors = f"(({_OUT}).toint() - (b.iterator + cutlass.Int32(8)).toint())"
    assert outer_terms(f"{live} and stride_0 == 80 and {offset_tensors} >= 16") == 3


# -- generated code ----------------------------------------------------------


# The packets are for a kernel bound with ``index_dtype=torch.int32``
# (test_the_knob_changes_nothing_under_64_bit_indices): the module's kernels
# name that index type, whatever HELION_INDEX_DTYPE says.
_KERNEL: dict[str, Any] = {
    "backend": "cute",
    "autotune_effort": "none",
    "index_dtype": torch.int32,
}


@helion.kernel(static_shapes=True, **_KERNEL)
def _peer_rows(
    dense: torch.Tensor,
    template: torch.Tensor,
    ptrs: torch.Tensor,
    count: torch.Tensor,
    write_peer: hl.constexpr,
) -> None:
    # Rows of ``dense`` gathered from, or scattered to, the addresses in
    # ``ptrs``.  A row past ``count`` is left alone; a live row with a null
    # address is not scattered, and gathers zeros.
    for r, d in hl.tile([dense.size(0), dense.size(1)]):
        live = r.index < count[0]
        addr = hl.load(ptrs, [r], extra_mask=live)
        valid = live & (addr != 0)
        peer = hl.stacktensor_like(template, addr.to(torch.uint64))
        if write_peer:
            hl.store(peer, [d], dense[r, d], extra_mask=valid[:, None])
        else:
            value = hl.load(peer, [d], extra_mask=valid[:, None])
            hl.store(dense, [r, d], value, extra_mask=live[:, None])


@helion.kernel(static_shapes=True, **_KERNEL)
def _add_rows(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    for r, d in hl.tile([x.size(0), x.size(1)]):
        out[r, d] = x[r, d] + y[r, d]


@helion.kernel(static_shapes=True, **_KERNEL)
def _row_tiles(
    dense: torch.Tensor, template: torch.Tensor, ptrs: torch.Tensor, count: torch.Tensor
) -> None:
    # A row a tile, gathered through the address the table holds for it.
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < count[0]
        addr = hl.load(ptrs, [row], extra_mask=live)
        peer = hl.stacktensor_like(template, addr.to(torch.uint64))
        value = hl.load(peer, [d], extra_mask=live & (addr != 0))
        hl.store(dense, [row, d], value, extra_mask=live)


@helion.kernel(static_shapes=True, **_KERNEL)
def _relay_rows(
    template: torch.Tensor,
    sources: torch.Tensor,
    targets: torch.Tensor,
    count: torch.Tensor,
) -> None:
    # A row a tile from one device address to another: no tensor of the
    # kernel holds an element of the rows it moves.
    for r, d in hl.tile([sources.size(0), template.size(0)], block_size=[1, None]):
        row = r.begin
        live = row < count[0]
        source = hl.load(sources, [row], extra_mask=live)
        target = hl.load(targets, [row], extra_mask=live)
        valid = live & (source != 0) & (target != 0)
        value = hl.load(
            hl.stacktensor_like(template, source.to(torch.uint64)),
            [d],
            extra_mask=valid,
        )
        hl.store(
            hl.stacktensor_like(template, target.to(torch.uint64)),
            [d],
            value,
            extra_mask=valid,
        )


@helion.kernel(static_shapes=True, **_KERNEL)
def _own_rows(x: torch.Tensor, out: torch.Tensor) -> None:
    # A row a tile of the kernel's own tensors.
    for r, d in hl.tile([x.size(0), x.size(1)], block_size=[1, None]):
        row = r.begin
        out[row, d] = x[row, d] + x[row, d]


@helion.kernel(static_shapes=True, **_KERNEL)
def _every_row(dense: torch.Tensor, template: torch.Tensor, ptrs: torch.Tensor) -> None:
    # Every row has an address: no access through it is masked.
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        peer = hl.stacktensor_like(template, ptrs[row].to(torch.uint64))
        dense[row, d] = hl.load(peer, [d])


_ROWS, _WIDTH = 8, 1000
# One row per block, 64 threads of two eight-lane fragments each.
_LANES = {
    "block_sizes": [1, 1024],
    "num_threads": [0, 64],
    "cute_vector_widths": [1, 8],
}


def _peer_args(write_peer: bool, *, device: str = "cpu") -> tuple[Any, ...]:
    return (
        torch.zeros(_ROWS, _WIDTH, dtype=torch.bfloat16, device=device),
        torch.zeros(_WIDTH, dtype=torch.bfloat16, device=device),
        torch.zeros(_ROWS, dtype=torch.int64, device=device),
        torch.full([1], _ROWS, dtype=torch.int32, device=device),
        write_peer,
    )


def _peer_code(write_peer: bool, **extra: object) -> str:
    bound = cpu_bind(_peer_rows, _peer_args(write_peer))
    return bound.to_code(
        bound.config_spec.normalized_config(helion.Config.from_dict(_LANES | extra))
    )


_DEVICE_ROW = "cute.make_ptr(cutlass.BFloat16, cutlass.Int64("


def _element_accesses(code: str, access: str) -> int:
    """The element loads (``.load()``) or stores (``.store(``) through a
    device pointer in ``code``."""
    return sum(
        line.lstrip().startswith((f"value = ({_DEVICE_ROW}", f"({_DEVICE_ROW}"))
        and access in line
        for line in code.splitlines()
    )


def test_a_gather_loads_packets_through_its_device_address() -> None:
    code = _peer_code(False, **{_KNOB: True})
    # One 16-byte packet per fragment, stored as one packet.
    assert code.count(f"cute.arch.load({_DEVICE_ROW}") == 1
    assert code.count("_cute_store_u16_vec(dense.iterator") == 1
    guard = next(line for line in code.splitlines() if ") % 16 == 0" in line)
    assert guard.lstrip().startswith("if ")
    # One 16-byte packet loaded before its store: no distance to check.
    assert ".toint()" not in code
    # The scalar loop is the other arm.
    assert _element_accesses(code, ".load()") == 1


def test_a_gather_bound_as_a_gb300_takes_the_same_packets() -> None:
    # The module binds as a B200 (``cpu_bind``).  The packets are no fact of
    # that model: the gather bound, normalized and rendered as a GB300 is the
    # same code.
    with patch_target_facts(GB300):
        bound = _peer_rows._bind_isolated(_peer_args(False))
        spec = bound.config_spec
        code = bound.to_code(
            spec.normalized_config(helion.Config.from_dict(_LANES | {_KNOB: True}))
        )
    assert spec.target_device_capability == GB300.capability
    assert spec.num_sm == GB300.num_sm
    assert f"cute.arch.load({_DEVICE_ROW}" in code
    assert code == _peer_code(False, **{_KNOB: True})


def test_a_scatter_stores_packets_through_its_device_address() -> None:
    code = _peer_code(True, **{_KNOB: True})
    assert code.count(f"_cute_store_u16_vec({_DEVICE_ROW}") == 1
    assert ") % 16 == 0" in code
    assert _element_accesses(code, ".store(") == 1


def test_a_scatter_of_rows_off_the_boundary_takes_no_realigned_load() -> None:
    # Rows of 1001 elements are no multiple of the packet apart.  With
    # ``cute_realign_packet_loads`` such a row would be loaded as it lies,
    # off its packets, where it ran the element loop; the packet stored
    # through the device address names no tensor argument, so nothing
    # proves it apart from the kernel's tensors and the kernel is the one
    # the config generates without the knob.
    width = _WIDTH + 1
    bound = cpu_bind(
        _peer_rows,
        (
            torch.zeros(_ROWS, width, dtype=torch.bfloat16),
            torch.zeros(width, dtype=torch.bfloat16),
            *_peer_args(True)[2:],
        ),
    )

    def code(**knobs: object) -> str:
        config = helion.Config.from_dict(_LANES | {_KNOB: True} | knobs)
        return bound.to_code(bound.config_spec.normalized_config(config))

    guarded = code()
    assert "_cute_realigned_packet_load(" not in guarded
    assert ".toint()" not in guarded
    assert code(cute_realign_packet_loads=True) == guarded


@pytest.mark.parametrize("write_peer", [False, True])
def test_a_config_without_the_knob_renders_element_accesses(write_peer: bool) -> None:
    code = _peer_code(write_peer)
    assert f"cute.arch.load({_DEVICE_ROW}" not in code
    assert f"_cute_store_u16_vec({_DEVICE_ROW}" not in code
    assert ".toint()" not in code
    assert _element_accesses(code, ".store(" if write_peer else ".load()") == 1
    assert code == _peer_code(write_peer, **{_KNOB: False})


def test_a_row_of_bytes_has_no_site() -> None:
    # The lanes pack 16- and 32-bit elements: a gather of int8 rows has no
    # access for the knob, which changes nothing for it.
    args = (
        torch.zeros(_ROWS, _WIDTH, dtype=torch.int8),
        torch.zeros(_WIDTH, dtype=torch.int8),
        torch.zeros(_ROWS, dtype=torch.int64),
        torch.full([1], _ROWS, dtype=torch.int32),
        False,
    )
    bound = cpu_bind(_peer_rows, args)
    assert not bound.config_spec.cute_pointer_packet_sites
    assert bound.config_spec.cute_pointer_packet_itemsize == 0
    codes = [
        bound.to_code(
            bound.config_spec.normalized_config(
                helion.Config.from_dict(_LANES | {_KNOB: knob})
            )
        )
        for knob in (False, True)
    ]
    assert codes[0] == codes[1]
    assert "cute.arch.load(" not in codes[1]


def _words(dtype: str, load: str) -> str:
    """``target[i] = source[i]`` through two device addresses of ``dtype``
    words, by fragments of one packet; ``load`` is what stands around the
    element load."""
    device = _device("{address}").replace("cutlass.Float32", dtype)
    return (
        _HEAD.format(lanes=4)
        + "                value = "
        + load.format(f"({device.format(address='source')}).load()")
        + f" if mask_1 else {dtype}(0)\n"
        "                if mask_1:\n"
        f"                    ({device.format(address='target')}).store({dtype}(value))\n"
    )


@pytest.mark.parametrize("load", ["{}", "cutlass.Int64({})", "cutlass.Uint32({})"])
def test_unsigned_words_stay_scalar(load: str) -> None:
    # A load of unsigned words through a device pointer stays scalar: the
    # lanes of a packet have the element's type, and the DSL reads an element
    # through the pointer as the signed integer of its width, so a word with
    # its high bit set would be one value in the scalar loop and another in a
    # packet.  The pass asks the pointer's type alone: what stands around the
    # load (nothing, a widening, a conversion) does not make the fragment a
    # packet.
    _tree, changed = rewrite(_words("cutlass.Uint32", load), device_pointers=True)
    assert changed == 0


def test_signed_words_move_in_packets_as_they_are_loaded() -> None:
    # The rule reads the pointer's type: an int32 word has the type the DSL
    # reads, with or without a conversion around it.
    _tree, changed = rewrite(_words("cutlass.Int32", "{}"), device_pointers=True)
    assert changed == 1


def test_a_store_of_unsigned_words_takes_packets() -> None:
    # The rule for unsigned words is one for loads.  A store reads nothing
    # through its pointer: words loaded from an ordinary tensor and stored
    # through a device pointer to unsigned words take packets, whose lanes
    # are the operands of the element stores, bit for bit.
    words = "cute.make_ptr(cutlass.Uint32, cutlass.Int64(target), "
    target = _device("target").replace("cutlass.Float32", "cutlass.Uint32")
    operand = "cutlass.Uint32(value)"
    scatter = (
        _HEAD.format(lanes=4)
        + _LOAD.format(_OUT)
        + "                if mask_1:\n"
        + f"                    ({target}).store({operand})\n"
    )
    (arms,) = [
        node
        for node in ast.walk(_packets(scatter))
        if isinstance(node, ast.If) and node.orelse
    ]
    fast = "\n".join(ast.unparse(statement) for statement in arms.body)
    assert fast.count(f"_cute_store_u32_vec({words}") == 1
    assert f"_helion_affine_store.append({operand}.bitcast(cutlass.Uint32))" in fast
    # The scalar loop is the other arm.
    scalar = "\n".join(ast.unparse(statement) for statement in arms.orelse)
    assert "_cute_store_u32_vec(" not in scalar
    assert scalar.count(f"({words}") == 1 and f".store({operand})" in scalar


def test_a_scatter_into_unsigned_words_stores_packets() -> None:
    # ... and in a kernel: rows of int32 elements scattered into the uint32
    # words of a stack tensor.  Eight 32-bit lanes are two 16-byte packets,
    # each lane the operand of the element store.
    args = (
        torch.zeros(_ROWS, _WIDTH, dtype=torch.int32),
        torch.zeros(_WIDTH, dtype=torch.uint32),
        torch.zeros(_ROWS, dtype=torch.int64),
        torch.full([1], _ROWS, dtype=torch.int32),
        True,
    )
    bound = cpu_bind(_peer_rows, args)
    code = bound.to_code(
        bound.config_spec.normalized_config(
            helion.Config.from_dict(_LANES | {_KNOB: True})
        )
    )
    words = "cute.make_ptr(cutlass.Uint32, cutlass.Int64("
    assert code.count(f"_cute_store_u32_vec({words}") == 2
    stores = [
        line.strip()
        for line in code.splitlines()
        if line.lstrip().startswith(f"({words}")
    ]
    assert len(stores) == 1
    operand = stores[0].rsplit(".store(", 1)[1][:-1]
    assert f"_helion_affine_store.append({operand}.bitcast(cutlass.Uint32))" in code


def test_the_knob_is_a_boolean() -> None:
    bound = cpu_bind(_peer_rows, _peer_args(False))
    spec = bound.config_spec
    base = spec.default_config().config | _LANES
    with pytest.raises(exc.InvalidConfig, match=f"{_KNOB} must be a boolean"):
        spec.normalize(helion.Config.from_dict(base | {_KNOB: 1}))
    for value in (False, True):
        normalized = spec.normalized_config(
            helion.Config.from_dict(base | {_KNOB: value})
        )
        assert normalized.config[_KNOB] is value
    assert _KNOB not in spec.normalized_config(helion.Config.from_dict(base)).config


@pytest.mark.parametrize(
    "sites,widths,expected",
    [
        (True, [1, 8], True),
        (True, [4], True),
        (True, [1, 1], False),
        (True, None, False),
        (False, [1, 8], False),
    ],
)
def test_decoded_configs_take_the_knob_with_lanes_to_move(
    sites: bool, widths: object, expected: bool
) -> None:
    spec = SimpleNamespace(cute_pointer_packet_sites=sites)
    config: dict[str, object] = {}
    if widths is not None:
        config["cute_vector_widths"] = widths
    before = dict(config)
    open_pointer_packets(spec, config)  # type: ignore[arg-type]
    assert config == before | ({_KNOB: True} if expected else {})


def test_search_configs_open_pointer_packets() -> None:
    bound = cpu_bind(_peer_rows, _peer_args(False))
    spec = bound.config_spec
    assert spec.cute_pointer_packet_sites
    with bound.env:
        generation = ConfigGeneration(spec)
        saved = spec.normalized_config(helion.Config.from_dict(_LANES))
        # A saved config normalizes to itself: no knob appears.
        assert _KNOB not in saved.config
        # Through the search's flat layout it takes the packets.
        flat = generation.flatten(saved)
        decoded = generation.unflatten(flat)
        assert decoded.config[_KNOB] is True
        # The flat layout does not hold the knob, and the round trip is stable.
        assert _KNOB not in spec._flat_fields()
        assert generation.flatten(decoded) == flat
        # A config without vector lanes decodes without it.
        scalar = spec.normalized_config(
            helion.Config.from_dict(_LANES | {"cute_vector_widths": [1, 1]})
        )
        assert _KNOB not in generation.unflatten(generation.flatten(scalar)).config
    # The search times the packets; the saved config keeps its code.
    assert f"cute.arch.load({_DEVICE_ROW}" in bound.to_code(decoded)
    assert f"cute.arch.load({_DEVICE_ROW}" not in bound.to_code(saved)


def test_register_run_without_vector_lanes_drops_the_pointer_packet_knob() -> None:
    bound = cpu_bind(_peer_rows, _peer_args(False))
    spec = bound.config_spec
    with bound.env:
        generation = ConfigGeneration(spec)
        saved = spec.normalized_config(
            helion.Config.from_dict(_LANES | {"num_threads": [0, 1]})
        )
        flat = generation.flatten(saved)
        assert generation.unflatten(flat).config[_KNOB] is True
        # The search decodes widths first. A one-thread register run then
        # normalizes the last vector width to one.
        spec.cute_register_run_blocks[1] = 1
        scalar = generation.unflatten(flat)
        assert scalar.config["cute_vector_widths"] == [1, 1]
        assert _KNOB not in scalar.config
        assert generation.unflatten(generation.flatten(scalar)) == scalar
        explicit_off = spec.normalized_config(
            helion.Config.from_dict(saved.config | {_KNOB: False})
        )
        assert explicit_off.config[_KNOB] is False
        pinned = helion.Config.from_dict(scalar.config | {_KNOB: True})
        assert spec.normalized_config(pinned) == scalar
    assert bound.to_code(pinned) == bound.to_code(scalar)


class _Lanes(enum.IntEnum):
    EIGHT = 8


@pytest.mark.parametrize(
    "overrides,widths,expected",
    [
        # Lanes an override gives: every candidate takes the packets ...
        ({}, [1, 8], True),
        # ... in every spelling ``normalize`` takes for the widths: a tuple,
        # a nesting, and a scalar (one entry: the first block's lanes).
        ({"cute_vector_widths": (1, 8)}, [1, 8], True),
        ({"cute_vector_widths": [1, [8]]}, [1, 8], True),
        ({"cute_vector_widths": 8}, [8, 1], True),
        # ... and with an entry the lane loops read as an ``int``.
        ({"cute_vector_widths": [1, _Lanes.EIGHT]}, [1, 8], True),
        # Lanes an override takes away: none does.
        ({"cute_vector_widths": [1, 1]}, [1, 1], None),
        ({"cute_vector_widths": 1}, [1, 1], None),
        # A knob the overrides name stays as they set it.
        ({_KNOB: False}, [1, 8], False),
    ],
    ids=[
        "lanes",
        "tuple",
        "nested",
        "scalar",
        "int-subclass",
        "no-lanes",
        "scalar-1",
        "named",
    ],
)
def test_overridden_widths_decide_the_knob_of_every_candidate(
    overrides: dict[str, object], widths: list[int], expected: bool | None
) -> None:
    # A search with ``autotune_config_overrides`` decodes a candidate and
    # lays the overrides over it, as their author spelled them: the knob
    # follows the lanes the candidate runs with, not the sampled ones the
    # override replaced, so the default candidate (sampled without lanes)
    # and one sampled with them are the same config, and so are the
    # candidates of an override that spells the same widths another way.
    bound = cpu_bind(_peer_rows, _peer_args(False))
    spec = bound.config_spec
    fixed = _LANES | overrides
    with bound.env:
        plain = ConfigGeneration(spec)
        sampled = [
            plain.flatten(
                spec.normalized_config(
                    helion.Config.from_dict(_LANES | {"cute_vector_widths": lanes})
                )
            )
            for lanes in ([1, 1], [1, 8])
        ]
        generation = spec.create_config_generation(overrides=fixed)
        decoded = [
            generation.unflatten(flat) for flat in (generation.default_flat(), *sampled)
        ]
        listed = spec.create_config_generation(
            overrides=fixed | {"cute_vector_widths": widths}
        )
        reference = listed.unflatten(listed.default_flat())
    for config in decoded:
        assert config.config["cute_vector_widths"] == widths
        assert config.config.get(_KNOB) is expected
        assert config == reference


def _row_args(kernel: Any, rows: int, width: int) -> tuple[Any, ...]:
    template = torch.zeros(width, dtype=torch.bfloat16)
    table = torch.zeros(rows, dtype=torch.int64)
    count = torch.full([1], rows, dtype=torch.int32)
    if kernel is _relay_rows:
        return (template, table, table.clone(), count)
    dense = torch.zeros(rows, width, dtype=torch.bfloat16)
    return (
        (dense, template, table)
        if kernel is _every_row
        else (dense, template, table, count)
    )


@pytest.mark.usefixtures("seeds_by_structure")
@pytest.mark.parametrize(
    "kernel,rows,seen",
    [
        (_row_tiles, 24, 2),
        # More rows than a tile has columns: the table of one 8-byte address
        # a row is then an operand as large as the tile.
        (_row_tiles, 4096, 8),
        # No tensor of the kernel's own along the row: a one-byte element.
        (_relay_rows, 24, 1),
        (_relay_rows, 4096, 8),
    ],
)
def test_seeds_size_their_packets_by_the_rows_at_device_addresses(
    kernel: Any, rows: int, seen: int
) -> None:
    """The seeds of a kernel that moves rows at device addresses take the
    16-byte packets of those rows' element (eight bf16 lanes) whatever the
    kernel's own tensors hold: the facts built from them see a one-byte
    element where the kernel has no tensor along the row, and the 8-byte
    addresses where the rows outnumber a tile's columns, which sized the
    packets of such a kernel at 32 and at 4 bytes."""
    bound = cpu_bind(kernel, _row_args(kernel, rows, 512))
    spec = bound.config_spec
    assert spec.cute_pointer_packet_sites
    assert spec.cute_pointer_packet_itemsize == torch.bfloat16.itemsize
    assert spec.pointwise_facts[0].storage_itemsize == seen
    seeds = spec.compiler_seed_configs
    primary = dict(seeds[0].config)
    assert set(primary.pop("load_eviction_policies")) == {"l2_last"}
    assert primary == {
        "block_sizes": [512],
        "num_threads": [64],
        "cute_vector_widths": [1, 8],
    }
    # ... and every other seed is that tile or its half-width twin.
    assert {tuple(seed.config["cute_vector_widths"]) for seed in seeds} == {
        (1, 8),
        (1, 4),
    }


def _one_packet_tiles(spec: Any) -> dict[tuple[int, int], list[bool]]:
    """(columns, threads) of every seed with one eight-lane packet a thread on
    fewer columns than the primary's 4,096, without the bounds proof: whether
    each such seed carries eviction hints, in seed order."""
    tiles: dict[tuple[int, int], list[bool]] = {}
    for seed in spec.compiler_seed_configs:
        config = seed.config
        block, threads = config["block_sizes"][-1], config["num_threads"][-1]
        if (
            block == 8 * threads
            and block < 4096
            and config["cute_vector_widths"][-1] == 8
            and not config.get("cute_proven_bounds")
        ):
            tiles.setdefault((block, threads), []).append(
                bool(config.get("load_eviction_policies"))
            )
    return tiles


def test_one_packet_tiles_of_rows_at_device_addresses_come_without_hints() -> None:
    """The one-packet tiles copy the primary's eviction hints. Where the
    kernel reads rows at device addresses (another launch's operands, read
    again by launches the kernel does not see) each full-width one of them
    also comes without, as the primary does; a kernel of its own tensors
    keeps the one hinted tile."""
    rows = cpu_bind(_row_tiles, _row_args(_row_tiles, 24, 4096)).config_spec
    assert _one_packet_tiles(rows) == {
        (1024, 128): [True, False],
        (2048, 256): [True, False],
    }
    x = torch.zeros(24, 4096, dtype=torch.bfloat16)
    own = cpu_bind(_own_rows, (x, torch.zeros_like(x))).config_spec
    assert _one_packet_tiles(own) == {(1024, 128): [True], (2048, 256): [True]}
    # The gather's accesses are masked: the plain one-packet tiles are also
    # seeded under masked packets, between the primary's two tiles and the
    # warp a row, for rows that compute under their masks in every call.
    masked = [
        seed.config
        for seed in rows.compiler_seed_configs
        if seed.config.get("cute_masked_packets")
    ]
    assert [(c["block_sizes"][-1], c["num_threads"][-1]) for c in masked] == [
        (4096, 256),
        (4096, 128),
        (1024, 128),
        (2048, 256),
        (4096, 32),
    ]
    assert all(
        c["cute_proven_bounds"] is True and "load_eviction_policies" not in c
        for c in masked
    )


def test_masked_device_accesses_are_a_fact_of_the_kernel() -> None:
    masked = cpu_bind(_row_tiles, _row_args(_row_tiles, 24, 512)).config_spec
    assert masked.cute_pointer_packet_sites and masked.cute_masked_packet_sites
    plain = cpu_bind(_every_row, _row_args(_every_row, 24, 512)).config_spec
    assert plain.cute_pointer_packet_sites and not plain.cute_masked_packet_sites
    assert plain.cute_pointer_packet_itemsize == torch.bfloat16.itemsize
    assert not any(
        "cute_masked_packets" in seed.config for seed in plain.compiler_seed_configs
    )


def test_a_kernel_without_a_stack_tensor_has_no_sites() -> None:
    x = torch.zeros(_ROWS, _WIDTH)
    bound = cpu_bind(_add_rows, (x, x, x))
    spec = bound.config_spec
    assert not spec.cute_pointer_packet_sites
    assert spec.cute_pointer_packet_itemsize == 0
    assert not spec.cute_masked_packet_sites
    with bound.env:
        generation = ConfigGeneration(spec)
        config = spec.normalized_config(helion.Config.from_dict(_LANES))
        decoded = generation.unflatten(generation.flatten(config))
    assert _KNOB not in decoded.config
    # ... and the knob, named by hand, changes nothing.
    assert bound.to_code(config) == bound.to_code(
        spec.normalized_config(helion.Config.from_dict(_LANES | {_KNOB: True}))
    )


def _specialized_peer_rows(
    dense: torch.Tensor,
    template: torch.Tensor,
    ptrs: torch.Tensor,
    count: torch.Tensor,
) -> None:
    # The gather of ``_peer_rows`` with the strides of its rows specialized,
    # so that their unit stride is proven in a kernel without static shapes
    # too: lanes are packets only along a proven unit stride, and the knob
    # stays off in such a kernel all the same.
    hl.specialize(dense.stride(1))
    hl.specialize(template.stride(0))
    for r, d in hl.tile([dense.size(0), dense.size(1)]):
        live = r.index < count[0]
        addr = hl.load(ptrs, [r], extra_mask=live)
        valid = live & (addr != 0)
        peer = hl.stacktensor_like(template, addr.to(torch.uint64))
        value = hl.load(peer, [d], extra_mask=valid[:, None])
        hl.store(dense, [r, d], value, extra_mask=live[:, None])


@pytest.mark.parametrize("static_shapes", [True, False])
def test_the_knob_acts_in_a_kernel_with_static_shapes_only(
    static_shapes: bool,
) -> None:
    # A kernel without static shapes keeps the configs and the code it had
    # before the knob: no site, no knob on a config the search decodes, and
    # element accesses under a config that names it.  The same function with
    # static shapes takes the packets, so its lanes are ones the knob moves.
    kernel = helion.kernel(
        _specialized_peer_rows, static_shapes=static_shapes, **_KERNEL
    )
    bound = cpu_bind(kernel, _peer_args(False)[:-1])
    spec = bound.config_spec
    assert spec.cute_pointer_packet_sites == static_shapes
    # (the rows are bf16: two bytes an element, and none without a site)
    assert spec.cute_pointer_packet_itemsize == (2 if static_shapes else 0)
    with bound.env:
        generation = ConfigGeneration(spec)
        config = spec.normalized_config(helion.Config.from_dict(_LANES))
        decoded = generation.unflatten(generation.flatten(config))
    assert (_KNOB in decoded.config) == static_shapes
    named = bound.to_code(
        spec.normalized_config(helion.Config.from_dict(_LANES | {_KNOB: True}))
    )
    assert (f"cute.arch.load({_DEVICE_ROW}" in named) == static_shapes
    if not static_shapes:
        assert named == bound.to_code(config)


@pytest.mark.parametrize("case", ["gather", "scatter"])
def test_the_knob_changes_nothing_under_64_bit_indices(case: str) -> None:
    # The pass takes a pointer offset of the 32-bit index type only
    # (``affine_vector_io._i32_offset``), so a kernel with 64-bit indices
    # keeps the configs and the code it had before the knob: no site, no
    # knob on a config the search decodes, and under a config that names it
    # (which is accepted) the element accesses of one that does not.  The
    # module's kernels name the 32-bit index type and take the packets named
    # here (test_a_gather_loads_packets_through_its_device_address,
    # test_a_scatter_stores_packets_through_its_device_address).
    function, arguments, packet = {
        "gather": (
            _peer_rows,
            _peer_args(False),
            f"cute.arch.load({_DEVICE_ROW}",
        ),
        "scatter": (
            _peer_rows,
            _peer_args(True),
            f"_cute_store_u16_vec({_DEVICE_ROW}",
        ),
    }[case]
    kernel = helion.kernel(
        function.fn,
        static_shapes=True,
        **(_KERNEL | {"index_dtype": torch.int64}),
    )
    bound = cpu_bind(kernel, arguments)
    spec = bound.config_spec
    assert not spec.cute_pointer_packet_sites
    assert spec.cute_pointer_packet_itemsize == 0
    with bound.env:
        generation = ConfigGeneration(spec)
        config = spec.normalized_config(helion.Config.from_dict(_LANES))
        decoded = generation.unflatten(generation.flatten(config))
        seeds = [seed for _flat, seed in generation.seed_flat_config_pairs()]
    assert _KNOB not in decoded.config
    assert seeds and all(_KNOB not in seed.config for seed in seeds)
    named = spec.normalized_config(helion.Config.from_dict(_LANES | {_KNOB: True}))
    assert named.config[_KNOB] is True
    code = bound.to_code(named)
    assert packet not in code
    assert code == bound.to_code(config)


# -- GPU numerics --------------------------------------------------------------

# Where each row starts, in elements past a packet boundary: on one, one
# element past one, half a packet past one.  Row 5 has a null address and
# the last row is past the count.
_SKEWS = (0, 1, 4, 0, 1, 0, 4, 0)


def _peers() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A pool of bfloat16 elements the rows' addresses point into, those
    addresses (row 5's is null), and the pool elements of every row."""
    pool = torch.zeros(_ROWS * 1024 + 8, dtype=torch.bfloat16, device=DEVICE)
    assert pool.data_ptr() % 16 == 0
    starts = torch.tensor(
        [row * 1024 + skew for row, skew in enumerate(_SKEWS)], device=DEVICE
    )
    ptrs = pool.data_ptr() + pool.element_size() * starts
    ptrs[5] = 0
    return pool, ptrs, starts[:, None] + torch.arange(_WIDTH, device=DEVICE)[None, :]


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("write_peer", [False, True])
def test_packets_through_device_addresses_match_the_element_loop(
    write_peer: bool,
) -> None:
    # One launch per configuration, with rows at every skew: those on a
    # packet boundary take the packets, those one element or half a packet
    # past one the scalar loop.  The rows past the count are left alone
    # either way; the live row with a null address is not scattered, and
    # gathers zeros.
    dense, template, _ptrs, count, _write = _peer_args(write_peer, device=DEVICE)
    count[0] = _ROWS - 1
    results = []
    for knob in (False, True):
        pool, ptrs, elements = _peers()
        generator = torch.Generator(device=DEVICE).manual_seed(0)
        values = torch.randn(_ROWS, _WIDTH, device=DEVICE, generator=generator).to(
            torch.bfloat16
        )
        filler = torch.full_like(values, -7.0)
        if write_peer:
            dense.copy_(values)
            pool[elements] = filler
        else:
            pool[elements] = values
            dense.copy_(filler)
        bound = _peer_rows.bind((dense, template, ptrs, count, write_peer))
        config = bound.config_spec.normalized_config(
            helion.Config.from_dict(_LANES | {_KNOB: knob})
        )
        bound.compile_config(config)(dense, template, ptrs, count, write_peer)
        torch.cuda.synchronize()
        moved = torch.ones(_ROWS, dtype=torch.bool, device=DEVICE)
        moved[5] = moved[_ROWS - 1] = False
        expected = torch.where(moved[:, None], values, filler)
        if write_peer:
            assert torch.equal(pool[elements], expected)
            assert torch.equal(dense, values)
        else:
            expected[5] = 0
            assert torch.equal(dense, expected)
            assert torch.equal(pool[elements], values)
        # Nothing outside the rows is written.
        outside = pool.clone()
        outside[elements] = 0
        assert not outside.any()
        results.append((dense.clone(), pool.clone()))
    assert torch.equal(results[0][0], results[1][0])
    assert torch.equal(results[0][1], results[1][1])


# Rows of 1001 elements: row r starts r elements past a packet boundary.
# Where a row is scattered onto its own elements, in elements from its
# first: the packet boundaries next to rows 1, 3 and 5, so that the packet
# stored there meets the row's fragment by part of a packet.
_OWN_ROW_SHIFTS = {1: 7, 3: 5, 5: -5}
# The rows scattered to a pool of their own, and where (row 7 is past the
# count).  Rows 2 and 4 have a null address and take what their neighbours
# store past their own ends.
_POOL_ROWS = {0: 0, 6: 1024, 7: 2048}


@pytest.mark.cuda
@skipIfNotCUDA()
def test_a_scatter_onto_its_own_realigned_rows_matches_the_element_loop() -> None:
    # ``cute_realign_packet_loads`` beside the knob: a loop that stores
    # through a device address takes no realigned load, so a row off the
    # packet boundary keeps the element loop, which loads what its earlier
    # lanes stored; the rows in the pool take packets.
    width = _WIDTH + 1
    chunk = _LANES["block_sizes"][1] // _LANES["num_threads"][1]
    generator = torch.Generator().manual_seed(0)
    values = torch.randn(_ROWS, width, generator=generator).to(torch.bfloat16)
    # A thread moves ``chunk`` elements in order and stores into those of the
    # thread beside it.  Those elements hold what it stores there, so the
    # rows are the element loop's however the threads interleave.
    heads = torch.arange(chunk, width)
    for row, shift in _OWN_ROW_SHIFTS.items():
        head = heads[heads % chunk < abs(shift)]
        if shift > 0:
            values[row, head] = values[row, head % shift]
        else:
            values[row, head + shift] = values[row, head]
    expected = values.clone().flatten()
    for row, shift in _OWN_ROW_SHIFTS.items():
        for column in range(width):
            expected[row * width + shift + column] = expected[row * width + column]
    expected = expected.view(_ROWS, width)
    assert not torch.equal(expected[1], values[1])
    expected_pool = torch.full([3 * 1024], -7.0, dtype=torch.bfloat16)
    for row in (0, 6):
        expected_pool[_POOL_ROWS[row] :][:width] = values[row]
    for knobs in ({}, {_KNOB: True, "cute_realign_packet_loads": True}):
        dense = values.to(DEVICE)
        pool = torch.full_like(expected_pool, -7.0, device=DEVICE)
        assert dense.data_ptr() % 16 == 0 and pool.data_ptr() % 16 == 0
        ptrs = torch.zeros(_ROWS, dtype=torch.int64, device=DEVICE)
        for row, shift in _OWN_ROW_SHIFTS.items():
            ptrs[row] = dense.data_ptr() + 2 * (row * width + shift)
        for row, start in _POOL_ROWS.items():
            ptrs[row] = pool.data_ptr() + 2 * start
        count = torch.full([1], _ROWS - 1, dtype=torch.int32, device=DEVICE)
        template = torch.zeros(width, dtype=torch.bfloat16, device=DEVICE)
        args = (dense, template, ptrs, count, True)
        bound = _peer_rows.bind(args)
        config = bound.config_spec.normalized_config(
            helion.Config.from_dict(_LANES | knobs)
        )
        if knobs:
            code = bound.to_code(config)
            assert "_cute_realigned_packet_load(" not in code
            assert f"_cute_store_u16_vec({_DEVICE_ROW}" in code
        bound.compile_config(config)(*args)
        torch.cuda.synchronize()
        assert torch.equal(dense.cpu(), expected)
        assert torch.equal(pool.cpu(), expected_pool)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_a_relay_between_device_addresses_moves_the_rows_of_its_seeds() -> None:
    # 4096 rows of 512 from one pool to another, a row in seven without a
    # source and the rows past the count left alone, through the candidates
    # a search makes of the primary seed and of the seeds whose packets take
    # their masks.
    rows, width = 4096, 512
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    source = torch.randn(rows, width, device=DEVICE, generator=generator)
    source = source.to(torch.bfloat16)
    target = torch.empty_like(source)
    index = torch.arange(rows, device=DEVICE)
    sources = source.data_ptr() + 2 * width * index
    sources = torch.where(index % 7 == 3, torch.zeros_like(sources), sources)
    targets = target.data_ptr() + 2 * width * index
    count = torch.full([1], rows - 5, dtype=torch.int32, device=DEVICE)
    template = torch.zeros(width, dtype=torch.bfloat16, device=DEVICE)
    expected = source.clone()
    expected[index % 7 == 3] = -7.0
    expected[rows - 5 :] = -7.0
    args = (template, sources, targets, count)
    bound = _relay_rows.bind(args)
    spec = bound.config_spec
    generation = spec.create_config_generation()
    seeds = spec.compiler_seed_configs
    masked = [seed for seed in seeds if seed.config.get("cute_masked_packets")]
    assert len(masked) == 3
    for seed in (seeds[0], *masked):
        assert seed.config["cute_vector_widths"] == [1, 8]
        target.fill_(-7.0)
        bound.compile_config(generation.unflatten(generation.flatten(seed)))(*args)
        torch.cuda.synchronize()
        assert torch.equal(target.view(torch.int16), expected.view(torch.int16))
