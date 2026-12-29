"""CPU semantics and bound-admission checks for signed byte transport."""

from __future__ import annotations

import struct
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
from torch._dynamo.source import LocalSource

import helion
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute.emitters.lane_packets import _cute_unroll_vec_extract
from helion._compiler.cute.emitters.lane_packets import _cute_unroll_vec_load_expr
from helion._compiler.cute.emitters.lane_packets import masked_packet_load_expr
from helion._compiler.cute.memory_ops import (
    _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY,
)
from helion._compiler.cute.memory_ops import _cute_tile_packet_is_aligned
from helion._compiler.cute.memory_ops import (
    register_persistent_vec_alignment_specializations,
)
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing.binding_state import with_binding_state
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
import helion.language as hl

pytestmark = pytest.mark.cpu_only


class _Int8(int):
    pass


class _Uint8(int):
    byte_width = 1

    def bitcast(self, target: type[_Int8]) -> _Int8:
        assert target is _Int8
        return _Int8(struct.unpack("b", struct.pack("B", self))[0])


class _Uint16(int):
    byte_width = 2


class _Uint32(int):
    byte_width = 4
    # ``ir.VectorType.get([N], cutlass.Uint32.mlir_type)`` names the element.
    mlir_type = "Uint32"


class _Uint64(int):
    byte_width = 8


def _transport(
    values: bytes, dtype: torch.dtype, *, predicate: bool | None = None
) -> tuple[list[int], list[int]]:
    """The bytes that the lanes of one packet of ``values`` extract, and the
    addresses that its load reads: a packed integer, or the 32-bit words of
    a 16-byte packet, which loads under ``predicate`` when one is given."""
    reads = []

    def words(pointer: int, vector_type: tuple[int, str]) -> list[_Uint32]:
        count, element = vector_type
        assert pointer == 0 and element == "Uint32" and 4 * count == len(values)
        reads.extend(range(pointer, pointer + 4 * count))
        return [
            _Uint32(int.from_bytes(values[4 * word : 4 * word + 4], "little"))
            for word in range(count)
        ]

    def load(pointer: int, load_type: object) -> object:
        if isinstance(load_type, tuple):
            return words(pointer, load_type)
        assert isinstance(load_type, type)
        width = load_type.byte_width
        assert pointer == 0 and width == len(values)
        reads.extend(range(pointer, pointer + width))
        return load_type(int.from_bytes(values[pointer : pointer + width], "little"))

    def load_if(pointer: int, guard: bool, vector_type: tuple[int, str]) -> object:
        # ``masked_packet_load``: the packet, or zeros and no read.
        return words(pointer, vector_type) if guard else [_Uint32(0)] * vector_type[0]

    namespace = {
        "__builtins__": {},
        "pointer": 0,
        "guard": predicate,
        "cutlass": SimpleNamespace(
            Int8=_Int8,
            Uint8=_Uint8,
            Uint16=_Uint16,
            Uint32=_Uint32,
            Uint64=_Uint64,
        ),
        "cute": SimpleNamespace(arch=SimpleNamespace(load=load)),
        "ir": SimpleNamespace(
            VectorType=SimpleNamespace(get=lambda dims, element: (dims[0], element))
        ),
        "_cute_load_v16b_if": load_if,
    }
    load_expr = (
        _cute_unroll_vec_load_expr("pointer", dtype, len(values))
        if predicate is None
        else masked_packet_load_expr("pointer", "guard", dtype, len(values), "")
    )
    namespace["packet"] = eval(load_expr, namespace)
    actual = [
        eval(
            _cute_unroll_vec_extract("packet", str(lane), dtype, len(values)),
            namespace,
        )
        for lane in range(len(values))
    ]
    return actual, reads


@pytest.mark.parametrize("width", (2, 4, 8, 16))
def test_all_byte_values_in_every_lane_preserve_signed_nibbles(width: int) -> None:
    # Every lane visits all 256 bit patterns; lanes also differ within a packet.
    for phase in range(256):
        packet = bytes((phase + 73 * lane) % 256 for lane in range(width))
        actual, reads = _transport(packet, torch.int8)
        expected = torch.tensor(list(packet), dtype=torch.uint8).view(torch.int8)
        assert all(type(value) is _Int8 for value in actual)
        assert actual == expected.tolist()
        assert reads == list(range(width))
        # Independent signed-int8 shifts are the original packed-nibble oracle.
        low = ((expected << 4) >> 4).to(torch.bfloat16)
        high = (expected >> 4).to(torch.bfloat16)
        decoded = torch.tensor(
            [
                [(value & 15) - (16 if (value & 15) >= 8 else 0), value >> 4]
                for value in actual
            ],
            dtype=torch.bfloat16,
        )
        assert torch.equal(decoded, torch.stack((low, high), dim=1))


def test_unsigned_extraction_would_fail_negative_high_nibbles() -> None:
    packet = bytes((0x80, 0x8F, 0xF0, 0xFF, 0x00, 0x7F, 0x08, 0x88))
    signed, _reads = _transport(packet, torch.int8)
    unsigned, _reads = _transport(packet, torch.float8_e4m3fn)
    assert unsigned == list(packet)
    assert [value >> 4 for value in signed] == [-8, -8, -1, -1, 0, 7, 0, -8]
    assert [value >> 4 for value in unsigned] != [value >> 4 for value in signed]


@pytest.mark.parametrize("width", (2, 4, 8, 16))
def test_existing_fp8_transport_keeps_exact_unsigned_payload(width: int) -> None:
    for phase in range(256):
        packet = bytes((phase + 29 * lane) % 256 for lane in range(width))
        actual, reads = _transport(packet, torch.float8_e4m3fn)
        assert all(type(value) is _Uint8 for value in actual)
        assert actual == list(packet)
        assert reads == list(range(width))


def test_sixteen_bytes_load_as_four_words() -> None:
    """No packed integer holds 16 bytes: the packet is a vector of four
    32-bit words (one 16-byte load), and under a guard one predicated load
    that reads nothing and leaves zero bytes where the guard fails."""
    assert (
        _cute_unroll_vec_load_expr("pointer", torch.int8, 16)
        == "cute.arch.load(pointer, ir.VectorType.get([4], cutlass.Uint32.mlir_type))"
    )
    assert _cute_unroll_vec_load_expr("pointer", torch.int8, 8) == (
        "cute.arch.load(pointer, cutlass.Uint64)"
    )
    assert masked_packet_load_expr("pointer", "guard", torch.bool, 16, "") == (
        "_cute_load_v16b_if(pointer, guard, "
        "ir.VectorType.get([4], cutlass.Uint32.mlir_type))"
    )
    packet = bytes(range(0x80, 0x90))
    expected = torch.tensor(list(packet), dtype=torch.uint8).view(torch.int8).tolist()
    assert _transport(packet, torch.int8, predicate=True) == (
        expected,
        list(range(16)),
    )
    assert _transport(packet, torch.int8, predicate=False) == ([0] * 16, [])


class _BindingFacts:
    def __init__(self, tensor: torch.Tensor) -> None:
        self.tensor = tensor
        self.input_sources = [tensor]
        self.source = LocalSource("argument")
        self.config_spec = SimpleNamespace(
            target_device_capability=None, unversioned_aot_code=False
        )
        # The binding's own launches: dispatch checks every bound residue.
        with_binding_state(self)
        self.runtime_input_specializations: dict[str, Any] = {}
        self.bound_runtime_input_specialization_results: dict[str, Any] = {}

    def tensor_input_source(self, tensor: torch.Tensor) -> object:
        return self.source if tensor is self.tensor else None

    def tensor_alignment_owner(
        self, tensor: torch.Tensor, *, symbolic_sizes: bool = False
    ) -> tuple[object, int] | None:
        source = self.tensor_input_source(tensor)
        return None if source is None else (source, 0)

    traced_tensor_alignment_owner = tensor_alignment_owner

    def tensor_storage_is_compiler_allocated(self, tensor: torch.Tensor) -> bool:
        return False

    def register_runtime_input_specialization(self, key: str, value: Any) -> None:
        self.runtime_input_specializations[key] = value

    def snapshot(self) -> None:
        register_persistent_vec_alignment_specializations(self)
        for key, specialization in self.runtime_input_specializations.items():
            self.bound_runtime_input_specialization_results[key] = (
                specialization.classifier((self.tensor,))
            )


def _view(offset: int, outer_stride: int, lane_stride: int = 1) -> torch.Tensor:
    storage = torch.empty(
        offset + 2 * outer_stride + 16 * lane_stride, dtype=torch.int8
    )
    assert storage.data_ptr() % 16 == 0
    return storage.as_strided((3, 16), (outer_stride, lane_stride), offset)


@pytest.mark.parametrize(
    ("width", "offset", "stride"),
    (
        (2, 0, 128),
        (2, 2, 130),
        (4, 0, 128),
        (4, 4, 132),
        (8, 0, 128),
        (8, 8, 136),
        (16, 0, 128),
        (16, 16, 144),
    ),
)
def test_bound_residues_admit_exact_packet_alignment(
    width: int, offset: int, stride: int
) -> None:
    tensor = _view(offset, stride)
    env = _BindingFacts(tensor)
    env.snapshot()
    assert _cute_tile_packet_is_aligned(env, tensor, 1, width, flat=False)


@pytest.mark.parametrize(
    ("width", "offset", "stride", "lane_stride"),
    (
        (8, 1, 128, 1),
        (8, 4, 128, 1),
        (4, 2, 132, 1),
        (8, 0, 129, 1),
        (8, 0, 132, 1),
        (4, 0, 130, 1),
        (2, 0, 129, 1),
        (8, 0, 128, 2),
        (1, 0, 128, 1),
        (16, 8, 128, 1),
        (16, 0, 136, 1),
        (16, 0, 128, 2),
    ),
)
def test_unproved_alignment_and_unsupported_widths_decline(
    width: int, offset: int, stride: int, lane_stride: int
) -> None:
    tensor = _view(offset, stride, lane_stride)
    env = _BindingFacts(tensor)
    env.snapshot()
    assert not _cute_tile_packet_is_aligned(env, tensor, 1, width, flat=False)


def test_an_unversioned_aot_bundle_takes_no_word_packet() -> None:
    # Such a bundle launches a binding's code for inputs at any base
    # residue.  A lane of 16 bytes loaded a byte at a time before the word
    # packet, at any address, and keeps doing so there; the packed integers
    # of the narrower widths are what they were.
    tensor = _view(0, 128)
    env = _BindingFacts(tensor)
    env.snapshot()
    assert _cute_tile_packet_is_aligned(env, tensor, 1, 16, flat=False)
    env.config_spec.unversioned_aot_code = True
    assert not _cute_tile_packet_is_aligned(env, tensor, 1, 16, flat=False)
    assert _cute_tile_packet_is_aligned(env, tensor, 1, 8, flat=False)
    # A stage of that kernel is held with it: its own config spec does not
    # say so, the kernel's does, whose environment waits for the stage's.
    stage = _BindingFacts(tensor)
    stage.snapshot()
    assert _cute_tile_packet_is_aligned(stage, tensor, 1, 16, flat=False)
    with patch.object(CompileEnvironment, "owners", return_value=(env,)):
        assert not _cute_tile_packet_is_aligned(stage, tensor, 1, 16, flat=False)
        assert _cute_tile_packet_is_aligned(stage, tensor, 1, 8, flat=False)


@pytest.mark.parametrize(
    ("offset", "stride", "aligned"),
    ((0, 129, True), (0, 130, True), (8, 129, True), (4, 128, False), (1, 128, False)),
)
def test_flat_packets_need_only_the_base(
    offset: int, stride: int, aligned: bool
) -> None:
    # A flat packet addresses a contiguous cover of the tile, so only the
    # base residue decides; the outer stride is not part of its address.
    tensor = _view(offset, stride)
    env = _BindingFacts(tensor)
    env.snapshot()
    assert _cute_tile_packet_is_aligned(env, tensor, 1, 8, flat=True) is aligned


@pytest.mark.parametrize("missing", ("source", "registration", "snapshot", "entry"))
def test_missing_bound_proof_declines(missing: str) -> None:
    tensor = _view(0, 128)
    env = _BindingFacts(tensor)
    env.snapshot()
    if missing == "source":
        env.source = LocalSource("other_argument")
    elif missing == "registration":
        env.runtime_input_specializations.clear()
    elif missing == "snapshot":
        env.bound_runtime_input_specialization_results.clear()
    else:
        env.bound_runtime_input_specialization_results[
            _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY
        ] = (None,)
    assert not _cute_tile_packet_is_aligned(env, tensor, 1, 8, flat=False)


@pytest.mark.parametrize(
    ("dtype", "registered"),
    (
        (torch.int8, True),
        (torch.float8_e4m3fn, True),
        (torch.float16, True),
        (torch.bfloat16, True),
        (torch.float32, True),
        (torch.int16, True),
        (torch.int32, True),
        # Byte-packed storage: the literal-offset load merge reads the same
        # base-alignment fact (``literal_offset_loads``).
        (torch.uint8, True),
        (torch.float4_e2m1fn_x2, True),
        # Bool rows load as byte packets (``_CUTE_VECTOR_UNROLL_BYTE_DTYPES``)
        # and int64/float64 stores flush 16/32-byte packets (``_cute_store_u64_vec``).
        (torch.bool, True),
        (torch.int64, True),
        (torch.float64, True),
        (torch.complex64, False),
    ),
)
def test_alignment_cache_registration_dtype_boundary(
    dtype: torch.dtype, registered: bool
) -> None:
    tensor = torch.empty((3, 16), dtype=dtype)
    env = _BindingFacts(tensor)
    env.snapshot()
    assert bool(env.runtime_input_specializations) is registered


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _high_nibble_to_bf16(packed: torch.Tensor) -> torch.Tensor:
    out = torch.empty(packed.shape, dtype=torch.bfloat16, device=packed.device)
    for tile in hl.tile(packed.numel()):
        out[tile] = (packed[tile] >> 4).to(torch.bfloat16)
    return out


@pytest.mark.parametrize("enabled", [False, True])
def test_grid_lane_flush_uses_packet_from_deferred_hoist(enabled: bool) -> None:
    """Grid-owned hoists and flushes are emitted when the root body is wrapped.

    The flush must still find the packet its hoist records at that later point,
    with both operations proven to share the original lowering scope.
    """
    config = helion.Config(
        block_sizes=[1024],
        num_threads=[128],
        cute_vector_widths=[8],
        cute_lane_layouts=["blocked"],
        cute_signed_bitfield_bf16=enabled,
    )
    with mock_cuda_unavailable():
        code = cpu_bind(
            _high_nibble_to_bf16, (torch.empty(4096, dtype=torch.int8),)
        ).to_code(config)
    assert ("_cute_signed_bitfield_to_bf16_packed(" in code) is enabled
    assert ("_tile_store_vals_0_0 = []" in code) is not enabled


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _high_nibble_to_bf16_row(packed: torch.Tensor) -> torch.Tensor:
    """``_high_nibble_to_bf16`` into a one-row output: the store has its lane
    coordinate second, the load has only the one."""
    out = torch.empty([1, packed.numel()], dtype=torch.bfloat16, device=packed.device)
    for tile in hl.tile(packed.numel()):
        out[0, tile] = (packed[tile] >> 4).to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _first_column_high_nibble_to_bf16_row(packed: torch.Tensor) -> torch.Tensor:
    """The same of the first column of a column-major ``packed``: the load
    has its lane coordinate first, the store second."""
    n = packed.size(0)
    out = torch.empty([1, n], dtype=torch.bfloat16, device=packed.device)
    for tile in hl.tile(n):
        out[0, tile] = (packed[tile, 0] >> 4).to(torch.bfloat16)
    return out


def _packet_flush_config() -> helion.Config:
    return helion.Config(
        block_sizes=[1024],
        num_threads=[128],
        cute_vector_widths=[8],
        cute_lane_layouts=["blocked"],
        cute_signed_bitfield_bf16=True,
    )


def test_sm107_signed_field_is_an_optional_eight_lane_seed() -> None:
    args = (torch.empty(4096, dtype=torch.int8),)
    with mock_cuda_unavailable():
        bound = cpu_bind(_high_nibble_to_bf16, args, capability=(10, 7))
        spec = bound.config_spec
        key = "cute_signed_bitfield_bf16"
        assert not spec.default_config().get(key)
        assert not spec.autotune_reference_config().get(key)
        seeds = [seed for seed in spec.compiler_seed_configs if seed.get(key)]
        assert seeds and all(seed.get("cute_vector_widths") == [8] for seed in seeds)
        assert "_cute_signed_bitfield_to_bf16_packed(" in bound.to_code(seeds[0])
        other = cpu_bind(_high_nibble_to_bf16, args, capability=(10, 3))
        assert not other.config_spec.cute_signed_bitfield_bf16_available


# A load whose lane coordinate is not at the store's position, 1: its only
# coordinate, or the first of a column-major view (the shape is transposed).
_OTHER_LANE_POSITIONS = [
    pytest.param(_high_nibble_to_bf16_row, (4096,), False, id="rank_1_load"),
    pytest.param(
        _first_column_high_nibble_to_bf16_row,
        (4, 4096),
        True,
        id="column_major_load",
    ),
]


@pytest.mark.parametrize(("kernel", "shape", "transposed"), _OTHER_LANE_POSITIONS)
def test_deferred_hoist_records_the_lane_position_of_its_own_load(
    kernel: helion.Kernel, shape: tuple[int, ...], transposed: bool
) -> None:
    """The grid emits the hoist after the store was admitted too, when the lane
    context holds the store's lane position.

    The packet's record takes the position of its own load
    (``signed_bitfield.record_signed_byte_packet``) and the flush finds the
    packet through the store's own.  The record used to read the context's
    position: past the one coordinate of the rank-1 load, which raised, and
    at the constant coordinate of the column-major load, which is no store's
    lane coordinate, so that store converted each lane on its own.
    """
    packed = torch.empty(shape, dtype=torch.int8)
    if transposed:
        packed = packed.t()
    with mock_cuda_unavailable():
        code = cpu_bind(kernel, (packed,)).to_code(_packet_flush_config())
    assert (
        "_cute_store_u16_vec(out.iterator"
        " + cutlass.Int32(0) * cutlass.Int32(out.layout.stride[0])"
        " + cutlass.Int32(lane_base_0) * cutlass.Int32(out.layout.stride[1]),"
        " _cute_signed_bitfield_to_bf16_packed("
    ) in code


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(("kernel", "shape", "transposed"), _OTHER_LANE_POSITIONS)
def test_packet_flush_of_a_load_at_another_lane_position_matches_reference(
    kernel: helion.Kernel, shape: tuple[int, ...], transposed: bool
) -> None:
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 7)):
        pytest.skip("signed-byte BF16 packets are restricted to sm_100a and sm_107a")
    # The flush converts the load's whole packet: its lanes are the store's.
    packed = torch.randint(-128, 128, shape, dtype=torch.int8, device=DEVICE)
    if transposed:
        packed = packed.t()
    config = _packet_flush_config()
    bound = kernel.bind((packed,))
    code = bound.to_code(config)
    assert "_cute_signed_bitfield_to_bf16_packed(" in code, code
    out = bound.compile_config(config)(packed)
    expected = (packed.reshape(4096, -1)[:, 0] >> 4).to(torch.bfloat16)
    torch.testing.assert_close(out[0], expected, rtol=0, atol=0)
