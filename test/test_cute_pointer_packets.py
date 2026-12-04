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


@pytest.mark.parametrize(
    "loads", [_DIVIDED_ADDRESS, _DIVIDED_INDEX], ids=["address", "index"]
)
def test_the_masks_of_a_loop_with_a_device_pointer_stand_before_its_pointers(
    loads: str,
) -> None:
    # Loads of tensors under such masks each take a packet under its own
    # mask, and the fast arm evaluates their pointers whether the mask
    # holds or not.  Each of these loops has a pointer that is a value only
    # where its mask holds: at a ``target`` of zero it divides by zero.  In
    # a loop with a device pointer every mask is a guard of the fast arm,
    # in front of every pointer, so nothing divides; these masks exclude
    # each other, so no fragment takes the arm.
    kernel = _HEAD.format(lanes=8) + loads + _STORE.format(_OUT, "first + second")
    tree = _packets(kernel)
    for target in (0, 1):
        expected, _before = _run(ast.parse(kernel), 64, target, 16)
        actual, after = _run(tree, 64, target, 16)
        assert actual == expected
        assert after["vector_loads"] == after["vector_stores"] == 0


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
    base = spec.default_config().config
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


def test_a_kernel_without_a_stack_tensor_has_no_sites() -> None:
    x = torch.zeros(_ROWS, _WIDTH)
    bound = cpu_bind(_add_rows, (x, x, x))
    spec = bound.config_spec
    assert not spec.cute_pointer_packet_sites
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
