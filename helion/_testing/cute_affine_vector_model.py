"""A pointer model for the affine lane vectorizer's tests.

``rewrite`` runs ``affine_vector_io._Vectorizer`` over the lane loops of a
kernel written as generated CuTe source (``SOURCE``: four fp32 lanes loaded,
scaled and stored under a tail mask), and ``execute`` runs the result on
Python lists behind ``Pointer`` objects that count scalar and packet loads
and stores, so a test compares the stored values and the access counts of
the rewritten loop with the original's.  ``Float32``, ``Uint32``, ``Tensor``,
``vector_load`` and ``vector_store`` stand in for the DSL's types and packet
helpers; the tests of other lane passes build their own namespaces from
them.
"""

from __future__ import annotations

import ast
import operator
import struct
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any

from .._compiler.cute.affine_vector_io import _register_tensor_accesses
from .._compiler.cute.affine_vector_io import _Vectorizer
from .._compiler.cute.affine_vector_io import integer_element_load_names
from .._compiler.cute.lane_memory_order import MemoryFacts
from .binding_state import with_binding_state

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Mapping
    from collections.abc import Sequence

    from .._compiler.cute.cache_policy_loads import CachePolicy
    from .._compiler.cute.state import UnevenTile


def vectorizer_env(*, pointwise: bool = False) -> SimpleNamespace:
    """Model the vectorizer's src and out as independent fp32 allocations."""
    return with_binding_state(
        SimpleNamespace(
            input_sources={},
            tensor_storage_is_compiler_allocated=lambda tensor: True,
            backend=SimpleNamespace(dtype_str=lambda dtype: "cutlass.Float32"),
            config_spec=SimpleNamespace(pointwise_facts=pointwise),
        )
    )


class Float32(float):
    def bitcast(self, target: type) -> Uint32:
        assert target is Uint32
        return Uint32(struct.unpack("I", struct.pack("f", self))[0])


class Uint32(int):
    mlir_type: str

    def bitcast(self, target: type) -> Float32:
        assert target is Float32
        return Float32(struct.unpack("f", struct.pack("I", self))[0])


class Pointer:
    def __init__(
        self, values: list[float], stats: dict[str, int], offset: int = 0
    ) -> None:
        self.values = values
        self.offset = offset
        self.stats = stats

    def __add__(self, offset: int) -> Pointer:
        # Pointer arithmetic is 64-bit: a (modelled) Int32 offset is
        # sign-extended and no longer wraps once it is added.
        return Pointer(self.values, self.stats, self.offset + int(offset))

    def load(self) -> Float32:
        assert 0 <= self.offset < len(self.values)
        self.stats["scalar_loads"] += 1
        return Float32(self.values[self.offset])

    def store(self, value: float) -> None:
        assert 0 <= self.offset < len(self.values)
        self.stats["scalar_stores"] += 1
        self.values[self.offset] = float(value)

    def toint(self) -> int:
        # The address in bytes, for pointers into one list of fp32 elements
        # (the memory a device pointer's tests address).
        return 4 * self.offset


class Tensor(SimpleNamespace):
    def __getitem__(self, index: int) -> Float32:
        return (self.iterator + index).load()


def vector_load(
    pointer: Pointer, vector_type: tuple[list[int], object]
) -> list[Uint32]:
    pointer.stats["vector_loads"] += 1
    width = vector_type[0][0]
    assert pointer.offset >= 0 and pointer.offset + width <= len(pointer.values)
    # A packet is loaded from its own boundary only.
    assert pointer.offset % width == 0
    return [
        Float32(value).bitcast(Uint32)
        for value in pointer.values[pointer.offset : pointer.offset + width]
    ]


def predicated_vector_load(
    pointer: Pointer, predicate: object, vector_type: tuple[list[int], object]
) -> list[Uint32]:
    """The predicated packet loads (``_cute_load_v16b_if`` and its widths):
    the packet where ``predicate`` holds, and zeros without touching memory,
    wherever the pointer is, where it does not."""
    if predicate:
        return vector_load(pointer, vector_type)
    pointer.stats["predicated_off"] = pointer.stats.get("predicated_off", 0) + 1
    return [Uint32(0)] * vector_type[0][0]


def realigned_vector_load(
    pointer: Pointer, shift: int, lanes: int, carrier: type
) -> list[Uint32]:
    """``realigned_packet_load``: the ``lanes`` elements at ``pointer``, which
    is ``shift`` elements past a packet boundary, from the two packets on
    their own boundaries that cover them (the first one again where
    ``shift`` is zero)."""
    assert carrier is Uint32 and 0 <= shift < lanes
    aligned = pointer + -shift
    packets = [
        *vector_load(aligned, ([lanes], carrier)),
        *vector_load(aligned + (lanes if shift else 0), ([lanes], carrier)),
    ]
    return packets[shift : shift + lanes]


def vector_store(pointer: Pointer, values: Sequence[Uint32]) -> None:
    pointer.stats["vector_stores"] += 1
    assert pointer.offset >= 0 and pointer.offset + len(values) <= len(pointer.values)
    # ... and stored to it: what a store tier's guard has to establish.
    assert pointer.offset % len(values) == 0
    for index, value in enumerate(values):
        pointer.values[pointer.offset + index] = float(value.bitcast(Float32))


# Model the generated Int32 coordinates explicitly; unknown scalar arithmetic
# is tested separately and must not inherit an integer type from Python inputs.
SOURCE = """
def kernel(src, out, start, length):
    for tile_offset_1 in range(0, cutlass.Int32(length), 16):
        for lane_1 in range(4):
            lane_base_1 = cutlass.Int32(tile_offset_1) + cutlass.Int32(lane_1) * 4
            for vec_lane_1 in cutlass.range_constexpr(4):
                indices_1 = lane_base_1 + cutlass.Int32(vec_lane_1)
                mask_1 = indices_1 < cutlass.Int32(length)
                address = cutlass.Int32(start) + indices_1
                value = (src.iterator + cutlass.Int32(address) * cutlass.Int32(src.layout.stride[0])).load() if mask_1 else cutlass.Float32(0)
                result = value * 1.25 + 2
                if mask_1:
                    (out.iterator + cutlass.Int32(address) * cutlass.Int32(out.layout.stride[0])).store(cutlass.Float32(result))
"""


def rewrite(
    source: str | ast.Module,
    *,
    aligned: bool = True,
    disjoint: bool = True,
    integer_tensors: frozenset[str] = frozenset(),
    strides: dict[tuple[str, int], int] | None = None,
    builtin_abs: bool = True,
    store_tiers: bool = False,
    register_tensors: bool = False,
    device_pointers: bool = False,
    inline_asm: bool = False,
    masked_packets: bool = False,
    integer_parameters: frozenset[str] = frozenset(),
    renames: dict[str, str] | None = None,
    packet_policies: Mapping[str, CachePolicy | None] | None = None,
    fixed_bases: bool = True,
    rounded_products: bool = False,
    uneven_tiles: Mapping[str, UnevenTile] | None = None,
    extents: dict[str, int] | None = None,
    other_tensors: frozenset[str] = frozenset(),
    memory: MemoryFacts | None = None,
    merged_flat: bool = False,
    divided: dict[int, ast.For] | None = None,
    joined: Mapping[int, ast.For | None] | None = None,
    unversioned_aot: bool = False,
    fold_sites: Mapping[str, Collection[str]] | None = None,
) -> tuple[ast.Module, int]:
    """``integer_parameters``: the kernel's parameters that hold integers
    (the device function's integer arguments); ``renames``: its rename
    groups, each name to the one its group becomes; ``packet_policies``: the
    hint the packets of a tensor take; ``fixed_bases``: every launch has the
    tensors at the residues of the trace; ``rounded_products``: a loop with
    ``mul.rn`` takes packets; ``uneven_tiles``: the tiles that their lanes do
    not divide, by lane variable; ``extents``: the elements of each
    tensor with a static layout, which turns ``cute_realign_packet_loads``
    on; ``other_tensors``: tensor arguments of the kernel beside ``src``,
    ``out`` and the integer tensors, none of them proven apart from
    another; ``memory``: the kernel's facts where they are not those;
    ``merged_flat``: ``cute_merged_flat_packets``; ``divided``: the copy
    tried where a loop of ``source`` (a tree) declines, by the loop's
    ``id``; ``joined``: the ``id`` of each copy whose coordinates that knob
    joined, with the copy of its loop that only divides (or None);
    ``unversioned_aot``: whether an unversioned AOT bundle may hold the
    code."""
    tree = ast.parse(source) if isinstance(source, str) else source
    function = tree.body[0]
    assert isinstance(function, ast.FunctionDef)
    # The model's buffers are flat tensors. Explicit multidimensional
    # stride fixtures also provide their highest modeled axis.
    tensor_ranks = dict.fromkeys({"src", "out", *integer_tensors}, 1)
    for name, axis in strides or {}:
        tensor_ranks[name] = max(tensor_ranks.get(name, 0), axis + 1)
    proven = {frozenset(("src", "out"))} if disjoint else set()
    rewriter = _Vectorizer(
        function.body,
        tensor_ranks=tensor_ranks,
        strides=strides if strides is not None else {("src", 0): 1, ("out", 0): 1},
        alignments={"src": 16 if aligned else 1, "out": 16},
        dtypes={"src": "cutlass.Float32", "out": "cutlass.Float32"},
        disjoint=proven,
        constexpr={},
        parameter_names=frozenset(arg.arg for arg in function.args.args),
        non_integer_constexprs=frozenset(
            arg.arg
            for arg in function.args.args
            if arg.annotation is not None
            and ast.unparse(arg.annotation) == "cutlass.Constexpr"
        ),
        integer_parameters=integer_parameters,
        integer_tensors=integer_tensors,
        unshadowed_abs=builtin_abs
        and all(arg.arg != "abs" for arg in function.args.args),
        store_tiers=store_tiers,
        # vectorize_affine_tile_lanes's facts about the kernel's register
        # tensors (cute.make_rmem_tensor bound once, parameters counted).
        register_accesses=_register_tensor_accesses(
            function.body, (arg.arg for arg in function.args.args)
        )
        if register_tensors
        else frozenset(),
        device_pointers=device_pointers,
        inline_asm=inline_asm,
        masked_packets=masked_packets,
        renames=renames,
        packet_policies=packet_policies,
        integer_loads=integer_element_load_names(
            function.body, (arg.arg for arg in function.args.args), renames
        ),
        fixed_bases=fixed_bases,
        rounded_products=rounded_products,
        uneven_tiles=uneven_tiles,
        extents=extents,
        memory=memory
        or MemoryFacts(
            tensors=frozenset({"src", "out", *integer_tensors, *other_tensors}),
            disjoint=proven,
            written=frozenset(),
        ),
        merged_flat=merged_flat,
        divided=divided,
        joined=joined,
        unversioned_aot=unversioned_aot,
        fold_sites=fold_sites,
    )
    function.body = rewriter.body(function.body)
    return ast.fix_missing_locations(tree), rewriter.changed


def execute(
    tree: ast.Module,
    start: int,
    length: int,
    *,
    int32: Callable[..., Any] = int,
    int64: Callable[..., Any] = int,
    extra_args: tuple[object, ...] = (),
    out_stride: tuple[int, ...] = (1,),
    extra_globals: dict[str, object] | None = None,
) -> tuple[list[float], dict[str, int]]:
    stats = dict.fromkeys(
        ("scalar_loads", "scalar_stores", "vector_loads", "vector_stores"), 0
    )
    data = [float(value) for value in range(80)]
    output = [-123.0] * 80
    src = Tensor(iterator=Pointer(data, stats), layout=SimpleNamespace(stride=(1,)))
    out = Tensor(
        iterator=Pointer(output, stats), layout=SimpleNamespace(stride=out_stride)
    )
    namespace: dict[str, Any] = {
        "cutlass": SimpleNamespace(
            Int32=int32,
            Int64=int64,
            Float32=Float32,
            Uint32=Uint32,
            Boolean=bool,
            range_constexpr=range,
        ),
        "cute": SimpleNamespace(
            arch=SimpleNamespace(load=vector_load),
            make_rmem_tensor=lambda size, dtype: [None] * size,
        ),
        "ir": SimpleNamespace(
            VectorType=SimpleNamespace(get=lambda shape, dtype: (shape, dtype))
        ),
        "_cute_store_u32_vec": vector_store,
        # The printer's integer remainder (integer_helpers.python_mod): the
        # floor remainder, Python's own.
        "_cute_python_mod": operator.mod,
        **(extra_globals or {}),
    }
    Uint32.mlir_type = "i32"
    exec(compile(tree, "<affine-lane-check>", "exec"), namespace)
    namespace["kernel"](src, out, start, length, *extra_args)
    return output, stats
