"""The CuTe backend's torch -> CUTLASS dtype table, declared once.

``CUTLASS_DTYPE_NAME`` is the spelling generated code gives a register
value of each torch dtype (``CuteBackend.dtype_str`` agrees on every dtype
both know).  ``CUTLASS_POINTER_DTYPE_NAME`` is the element type the launcher
builds a global-memory pointer with; it differs on two dtypes.  CuTe has no
i1 global-memory tensors and torch stores a bool in one byte, so bool tensor
pointers travel as ``Uint8`` and the load lowering converts nonzero bytes
back to ``cutlass.Boolean`` registers.  ``uint64`` pointers travel as
``Int64``, as they always have (the stack tensors' pointer tables are such
tensors), while a ``uint64`` value is a ``cutlass.Uint64`` register: CuTe
rebuilds what any integer pointer reads as a signed Numeric, so the load
lowering casts the read of an unsigned tensor back to its dtype
(``cute_unsigned_read``), and a store takes the
unsigned value as it is.  (A signed register compares, divides, shifts
right, converts to a float and sorts a value of 2**63 and above as a
negative number.)  Both tables agree that the packed ``float4_e2m1fn_x2``
shell dtype is raw byte storage.

The tables hold names, not ``cutlass`` objects, so importing this module
never needs the CuTe DSL; ``cutlass_pointer_dtype`` resolves the object
lazily.  The Helion-free standalone launcher carries a frozen copy of the
pointer table keyed by ``str(dtype)``
(``helion/runtime/cute/standalone_launcher.py``); a test keeps the two equal.

``promotion_operand`` and ``narrow_common_dtype`` say which dtype torch
computes a binary op in, for the fused-body emitters that must round operands
to a 16-bit common dtype as torch does, and ``round_scalar`` rounds a Python
scalar to a dtype at codegen time (``math_templates.float_literal`` spells
such a value in generated source).
"""

from __future__ import annotations

import re
import struct

import torch
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.fx import Node

from ... import exc

CUTLASS_DTYPE_NAME: dict[torch.dtype, str] = {
    torch.float16: "cutlass.Float16",
    torch.float32: "cutlass.Float32",
    torch.float64: "cutlass.Float64",
    torch.bfloat16: "cutlass.BFloat16",
    torch.float8_e4m3fn: "cutlass.Float8E4M3FN",
    torch.float8_e5m2: "cutlass.Float8E5M2",
    torch.float8_e8m0fnu: "cutlass.Float8E8M0FNU",
    torch.float4_e2m1fn_x2: "cutlass.Uint8",
    torch.bool: "cutlass.Boolean",
    torch.int8: "cutlass.Int8",
    torch.int16: "cutlass.Int16",
    torch.int32: "cutlass.Int32",
    torch.int64: "cutlass.Int64",
    torch.uint8: "cutlass.Uint8",
    torch.uint32: "cutlass.Uint32",
    torch.uint64: "cutlass.Uint64",
}

CUTLASS_POINTER_DTYPE_NAME: dict[torch.dtype, str] = {
    **CUTLASS_DTYPE_NAME,
    torch.bool: "cutlass.Uint8",
    torch.uint64: "cutlass.Int64",
}

# The unsigned element types of the table above.  The DSL types a read
# through a pointer to one, from global or from shared memory, as the signed
# integer of its width.
CUTLASS_UNSIGNED_DTYPE_NAMES = ("cutlass.Uint8", "cutlass.Uint32")


def _spelled_kind(name: str) -> tuple[str, int]:
    """The kind and the width in bits of a scalar type as generated code
    spells it."""
    match = re.fullmatch(r"cutlass\.(Boolean|Int|Uint|B?Float)(\d*)\w*", name)
    assert match is not None, name
    kind = {"Boolean": "bool", "Int": "int", "Uint": "uint"}.get(match[1], "float")
    return kind, int(match[2] or 1)


def _own_kind(dtype: torch.dtype) -> tuple[str, int]:
    """The kind and the width in bits of a torch dtype."""
    if dtype is torch.bool:
        return "bool", 1
    if dtype.is_floating_point:
        return "float", 8 * dtype.itemsize
    return ("int" if dtype.is_signed else "uint"), 8 * dtype.itemsize


# The dtypes of the table above that generated code spells as another type
# than their own, by its sign, its width or its kind: the packed
# ``float4_e2m1fn_x2`` is its raw byte.  What generated code computes from
# a value of one, it computes in the spelled type.
CUTLASS_RESPELLED_DTYPES = frozenset(
    dtype
    for dtype, name in CUTLASS_DTYPE_NAME.items()
    if _own_kind(dtype) != _spelled_kind(name)
)

# The integer and boolean scalar types as generated code spells them: every
# type above that is not a float, and the unsigned 16-bit carrier no torch
# dtype maps to.
CUTLASS_INTEGER_TYPE_NAMES = frozenset(
    f"cutlass.{name}"
    for name in (
        "Boolean",
        "Int8",
        "Int16",
        "Int32",
        "Int64",
        "Uint8",
        "Uint16",
        "Uint32",
        "Uint64",
    )
)

# The unsigned ones: an element read through a pointer comes back as the
# signed type of the same width (``cute_unsigned_buffer_read``).
CUTLASS_UNSIGNED_TYPE_NAMES = frozenset(
    f"cutlass.Uint{bits}" for bits in (8, 16, 32, 64)
)


# The signed integer dtypes that are narrower than an unsigned type
# (``cute_cast_text``); every source is one for ``cutlass.Uint64``.
_NARROWER_SIGNED: dict[str, tuple[torch.dtype, ...]] = {
    "cutlass.Uint16": (torch.int8,),
    "cutlass.Uint32": (torch.int8, torch.int16),
}


def cute_cast_text(
    value: str, type_name: str, source: torch.dtype | None = None
) -> str:
    """``value``, the text of a scalar, converted to ``type_name`` (the
    spelling of a ``cutlass`` type); ``source`` is the value's torch dtype
    where the caller knows it.

    The DSL zero-extends a signed integer that it widens to an unsigned
    type (its ``int_to_int``): ``cutlass.Uint64`` of an ``Int32`` that holds
    -5 (a value of the device loop such as ``tile.begin - 5``, an element of
    an int32 tensor) is 4294967291, and ``cutlass.Uint32`` of an ``Int8``
    that holds -5 is 251.  torch converts the value, to ``2**64 - 5`` and
    to ``2**32 - 5``.  Every other integer conversion of the DSL is torch's
    (the same width, an unsigned source, a wider source).  So a signed
    integer that is narrower than an unsigned target is converted through
    the signed type of the target's width, which sign-extends it, and the
    unsigned type keeps its bits:

    - to ``cutlass.Uint64`` whatever the source: ``cutlass.Int64`` holds
      every narrower unsigned value as well, and its bits are the ones the
      conversion had while a uint64 value was an ``Int64`` register;
    - to ``cutlass.Uint32`` and ``cutlass.Uint16`` when ``source`` is a
      narrower signed integer (int8 or int16; int8).  Any other conversion
      to them keeps the direct text, and so does one of a value whose dtype
      the caller does not know: it can be a float, and one of 2**31 or
      more is a uint32 value that ``cutlass.Int32`` does not hold.

    A value that is known to be a float converts directly for that reason:
    one of 2**63 or more is a uint64 value, which ``cutlass.Int64`` does
    not hold."""
    if source is not None and source.is_floating_point:
        return f"{type_name}({value})"
    if type_name == "cutlass.Uint64":
        return f"cutlass.Uint64(cutlass.Int64({value}))"
    if source in _NARROWER_SIGNED.get(type_name, ()):
        signed = type_name.replace("Uint", "Int")
        return f"{type_name}({signed}({value}))"
    return f"{type_name}({value})"


def cute_unsigned_buffer_read(read: str, element_type: str) -> str:
    """``read``, the text of one element read of a tensor or buffer whose
    elements are ``element_type`` (the spelling of a ``cutlass`` type), cast
    to that type when it is an unsigned one, and as it is otherwise.

    CuTe takes the element type of a pointer, and of a tensor made over one
    (``cute.make_tensor(pointer, layout)``: every global-memory tensor of a
    kernel and every shared-memory buffer), from the signless MLIR integer,
    as a signed Numeric.  ``cute_unsigned_read`` is this function for a
    tensor's torch dtype."""
    if element_type not in CUTLASS_UNSIGNED_TYPE_NAMES:
        return read
    return f"{element_type}({read})"


def cute_unsigned_read(read: str, dtype: torch.dtype) -> str:
    """``read``, the text of one element read of a tensor of ``dtype``
    (``(pointer).load()`` or ``tensor[...]``), as a value of that dtype.

    The read of an unsigned integer tensor is cast back to its dtype
    (``cute_unsigned_buffer_read`` says why) before a masked zero joins it
    (the DSL refuses a join of ``Int32`` and ``Uint32``), before a compare
    or an extremum takes its predicate from it, and before a conversion
    extends its high bit.  Signed, bool and float reads are returned as they
    are, but for the packed ``float4_e2m1fn_x2``: its bytes are ``Uint8``
    values to the backend (``CUTLASS_DTYPE_NAME``), and a copy of them (a
    row through a loaded index, a stack tensor's element, a gather) joins
    its masked zero as a ``Uint8`` read does.  What would compute with those
    bytes is refused before it reads any
    (``packed_values.refuse_packed_operations``).
    (Register tensors, warp shuffles and atomics keep an unsigned type.)"""
    if dtype.is_floating_point and dtype is not torch.float4_e2m1fn_x2:
        return read
    return cute_unsigned_buffer_read(read, CUTLASS_DTYPE_NAME.get(dtype, ""))


_CUTLASS_POINTER_DTYPES: dict[torch.dtype, object] | None = None


def masked_select_dtype(dtype: torch.dtype) -> torch.dtype:
    """CuTe cannot select between float8 scalars; FP32 represents each operand exactly."""
    return torch.float32 if dtype.is_floating_point and dtype.itemsize == 1 else dtype


def cutlass_pointer_dtype(dtype: torch.dtype) -> object:
    """The ``cutlass`` element type of a global-memory pointer to ``dtype``."""
    global _CUTLASS_POINTER_DTYPES
    mapping = _CUTLASS_POINTER_DTYPES
    if mapping is None:
        import cutlass

        mapping = {
            dtype: getattr(cutlass, name.removeprefix("cutlass."))
            for dtype, name in CUTLASS_POINTER_DTYPE_NAME.items()
        }
        _CUTLASS_POINTER_DTYPES = mapping
    cutlass_dtype = mapping.get(dtype)
    if cutlass_dtype is None:
        raise exc.BackendUnsupported("cute", f"dtype: {dtype}")
    return cutlass_dtype


def promotion_operand(arg: object) -> torch.Tensor | bool | int | float | None:
    """``arg``, an FX node or a Python value, as ``torch.result_type`` sees
    it: the node's tensor, or a number (a symbolic scalar counts as one of
    its category); None for anything else, such as a list of dims."""
    value = arg.meta.get("val") if isinstance(arg, Node) else arg
    if isinstance(value, (torch.Tensor, bool, int, float)):
        return value
    if isinstance(value, torch.SymBool):
        return True
    if isinstance(value, torch.SymInt):
        return 1
    if isinstance(value, torch.SymFloat):
        return 1.0
    return None


def narrow_common_dtype(lhs: object, rhs: object) -> torch.dtype | None:
    """The 16-bit float dtype torch computes a binary op of ``lhs`` and ``rhs``
    (FX nodes or Python values) in, else None (another dtype, or arguments
    that are not a tensor beside a tensor or number).  Torch converts a
    tensor operand of another dtype to it first (a 0-d fp32 tensor beside
    bf16), and a compare converts a Python scalar too (``bf16 > 0.3`` tests
    against ``bf16(0.3)``)."""
    a = promotion_operand(lhs)
    b = promotion_operand(rhs)
    if (
        a is None
        or b is None
        or not (isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor))
    ):
        return None
    common = torch.result_type(a, b)
    return common if common in (torch.float16, torch.bfloat16) else None


def past_a_double(value: object) -> bool:
    """Whether ``value`` is an int that an integer scalar holds (an int64
    or a uint64) and a double does not."""
    return type(value) is int and -(2**63) <= value < 2**64 and float(value) != value


def round_scalar(value: float, dtype: torch.dtype) -> float:
    """``value`` rounded to ``dtype`` at codegen time, to nearest even as the
    device conversion rounds (inf past the type's range).  The tensor is a
    real CPU one even while a kernel binds, under fake-tensor mode and a
    meta default device, where its ``item()`` would be an unbacked symbol
    or fail.

    An int is converted as eager converts an integer scalar: read as an
    int64, or as a uint64 past it, converted in fp32 (in fp64 for fp64) and
    from there to the dtype.  From its double it can round another way:
    2**62 + 2**38 + 1 is 2**62 + 2**39 in fp32, where its double, 2**62 +
    2**38, lies in the middle of two fp32 values and rounds to 2**62; and
    2**30 + 2**22 + 1, which a double holds, is in fp32 the middle of two
    bf16 values."""
    with unset_fake_temporarily():
        if type(value) is int and -(2**63) <= value < 2**64:
            integers = torch.int64 if value < 2**63 else torch.uint64
            computed_in = torch.float64 if dtype == torch.float64 else torch.float32
            scalar = torch.tensor(value, dtype=integers, device="cpu").to(computed_in)
            return float(scalar.to(dtype).item())
        return float(torch.tensor(float(value), dtype=dtype, device="cpu").item())


def sum_in(a: float, b: float, dtype: torch.dtype) -> float:
    """``a + b`` of two numbers that ``dtype`` holds, rounded once, in
    ``dtype``, as a device adds two of its values: the sum of their doubles,
    rounded again to fp32, can be another number.  On a real CPU tensor, as
    ``round_scalar`` converts."""
    with unset_fake_temporarily():
        left = torch.tensor(a, dtype=dtype, device="cpu")
        return float((left + torch.tensor(b, dtype=dtype, device="cpu")).item())


def constant_bits(value: float, dtype: str) -> int:
    """The bits, an int32, of the fp32 number that ``value`` is once it is
    rounded to the float dtype ``torch.<dtype>`` (``round_scalar``).

    Generated kernels call this while they are traced, with a constant of
    the config: a ``cutlass.Constexpr`` parameter is a Python number then
    (``handler_ops.config_constant_in_dtype``).  Every value of fp16, bf16
    and fp32 is an fp32 number."""
    held = round_scalar(value, getattr(torch, dtype))
    (bits,) = struct.unpack("<i", struct.pack("<f", held))
    return bits
