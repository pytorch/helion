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

import ast
import re
import struct

import torch
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.fx import Node

from ... import exc
from ..dtype_utils import WIDE_INTEGERS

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


# The one-byte float dtypes whose values convert through their fp32 value
# (``_from_fp8_text``).
FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
# The float types that the DSL converts a value of one of them to as eager
# does, where it holds the value as its dtype.
_WIDER_FLOAT_TYPE_NAMES = frozenset(
    {"cutlass.Float16", "cutlass.BFloat16", "cutlass.Float32", "cutlass.Float64"}
)
# The float dtypes whose values convert to uint8 through int64, as eager
# converts them (``cute_cast_text``), and those that float32 holds.
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_FLOAT32_AND_NARROWER = _FLOAT_DTYPES[:3]

# The text of a value that costs nothing to read again: a variable, or an element of a
# register tensor.
_READ_AGAIN = re.compile(r"[A-Za-z_]\w*(\[\d+\])?")


def cast_operand_text(value: ast.AST) -> str:
    """``value`` as ``cute_cast_text`` takes it: by its own text where it can be read
    again, and as ``{value}``, a placeholder of ``expr_from_string``, elsewhere."""
    text = ast.unparse(value)
    return text if _READ_AGAIN.fullmatch(text) else "{value}"


def _float_to_uint8_text(value: str) -> str:
    """``value``, a float16, bfloat16 or float32 variable, converted to uint8 as through
    int64 (``cute_cast_text``), without a 64-bit conversion, which few units run: a
    kernel that writes bytes as fast as it loads floats waits for them.

    A number below 2**31 in magnitude has the same low byte as an int32.  From there on
    float32 numbers are multiples of 256, so the byte is 0; the conversion to int64
    saturates from 2**63 on, at a number whose low byte is 255.  (That of a NaN is 0.)

    The value is read in both arms of a condition, so it can be no expression that
    every thread has to compute, such as a sum over a warp."""
    number = f"cutlass.Float32({value})"
    low = f"cutlass.Uint8(cutlass.Int32({number}))"
    past = f"cutlass.Uint8(255) if {number} >= {2.0**63} else cutlass.Uint8(0)"
    return f"({low} if cute.math.abs({number}) < {2.0**31} else ({past}))"


def _from_fp8_text(value: str, type_name: str, source: torch.dtype, byte: bool) -> str:
    """``value``, the text of a ``float8_e4m3fn`` or ``float8_e5m2`` scalar,
    converted to ``type_name``, another type than its own, through its fp32
    value, which holds every value of both dtypes exactly.

    The DSL's ``cutlass.<Type>(value)`` is that conversion in one case: a
    value that the DSL holds as its dtype (every ``float8_e5m2`` value; a
    ``float8_e4m3fn`` one in a register program, a fragment or a tensor that
    the DSL indexes) to a wider float.  To a bool, to an integer or to the
    other of the two dtypes neither the DSL nor NVVM converts such a value:
    the kernel did not compile.  And a thread that loads a ``float8_e4m3fn``
    element itself holds its byte (the DSL has no scalar load of the dtype:
    ``memory_ops._cute_scalar_storage_dtype``), of which the DSL's conversion
    took the number: 0.001953125, the byte 0x01, became 1, as an integer and
    as a float.  ``byte`` says that ``value`` can be such a byte: the fp32
    value is then ``_cute_fp8e4m3fn_to_float32``'s, which decodes a byte and
    converts a value of the dtype as the DSL does.

    The fp32 value converts as a float32 value does (``cute_cast_text``: to
    uint8 through int64).  ``value`` holds what a tensor of its dtype
    holds: a number that the kernel writes for the dtype, which the DSL
    keeps as a Python double and passes on to a conversion, is written as
    the dtype holds it (``handler_ops.fill_literal_in_dtype``), and one
    that the kernel converts to the dtype is emitted
    (``handler_ops.number_to_fp8_expr``)."""
    if byte and source is torch.float8_e4m3fn:
        as_float32 = f"_cute_fp8e4m3fn_to_float32({value})"
    else:
        if type_name in _WIDER_FLOAT_TYPE_NAMES:
            return f"{type_name}({value})"
        as_float32 = f"cutlass.Float32({value})"
    if type_name == "cutlass.Float32":
        return as_float32
    if type_name in _FP8_TYPE_NAMES:
        # The other of the two dtypes: no value of one is a tie of the
        # other's, or past it where eager has an infinity.
        return f"{type_name}({as_float32})"
    return cute_cast_text(as_float32, type_name, torch.float32)


_FP8_TYPE_NAMES = frozenset(CUTLASS_DTYPE_NAME[dtype] for dtype in FP8_DTYPES)


def _fp64_rounded_to_odd_text(value: str) -> str:
    """The fp32 value from which a ``float8_e4m3fn`` or ``float8_e5m2`` type
    rounds the float64 ``value`` as eager rounds it: once.

    The DSL converts a float64 value to an fp8 type through fp32.  Rounded
    to the nearest fp32 value first, a value beside a tie of two fp8 values
    becomes the tie, and is then rounded to the even neighbour whichever
    side it was on: -431.99999999999994 became -448.0 as a
    ``float8_e4m3fn``, and is -416.0 in eager.  Eager rounds the value to
    odd instead (``round_to_odd_float`` of its ``TypeCast.h``): the fp32
    value toward zero, with its last bit set when ``value`` is not that
    value.  fp32 has more than two bits beyond either fp8 dtype's, so one
    rounding of that value is the rounding of ``value``.  The bits of a
    float count up with its magnitude under either sign.

    The nearest fp32 value is read back from its bits: the DSL holds a
    number that the kernel writes as a Python double until it emits IR
    (``cutlass.Float32(value)`` of a float64 literal is that literal), and
    a bitcast emits it."""
    bits = f"cutlass.Float32({value}).bitcast(cutlass.Int32)"
    back = f"cutlass.Float64({bits}.bitcast(cutlass.Float32))"
    past = f"cutlass.Int32(abs({back}) > abs({value}))"
    inexact = f"cutlass.Int32({back} != {value})"
    return f"(({bits} - {past}) | {inexact}).bitcast(cutlass.Float32)"


_E5M2_INFINITY_FROM = 61440


def e5m2_with_infinity_text(value: str, converted: str, signed: bool = True) -> str:
    """``converted``, the text of ``value`` converted to ``float8_e5m2``
    through fp32, with the infinity that eager has for a value of 61440 or
    more in magnitude: 61440 is halfway between 57344, the dtype's largest
    finite value, and 65536, the value that the next exponent would hold.
    ``signed``: ``value`` can be negative.

    The instruction that converts the fp32 value
    (``cvt.rn.satfinite.e5m2x2.f32``) saturates at 57344, for an infinity
    as well, where the DSL's own conversion of a number that the kernel
    writes is the infinity: so the infinity is a constant of the dtype, and
    no conversion of one.  A NaN is no such value and takes the conversion.

    Four conversions take the select, each new text for its kernels: a
    float64 value's, which is rounded to odd first; an integer's in a
    lowering that asks ``cute_cast_text`` (a register program), which did
    not compile; that of a number that the kernel converts, once it is
    emitted in its own float type (``handler_ops.number_to_fp8_expr``); and
    that of an operand that a folded matmul reads again
    (``matmul_utils._cute_fold_element``).
    The others keep the DSL's conversion, which saturates for a value that
    the kernel loads or computes: the packed fp8 stores read its text
    (KNOWN_GAPS.md, ``cute-conversions-of-fp8-tensors``)."""
    positive = f"cutlass.Float8E5M2(float('inf')) if {value} >= {_E5M2_INFINITY_FROM}"
    if not signed:
        return f"({positive} else {converted})"
    negative = f"cutlass.Float8E5M2(float('-inf')) if {value} <= -{_E5M2_INFINITY_FROM}"
    return f"({positive} else ({negative} else {converted}))"


def _integer_as_float32_text(value: str) -> str:
    """The fp32 value of the integer or bool ``value`` on its way to an
    8-bit float or bf16.

    The DSL converts an integer to a float with one ``sitofp`` / ``uitofp``,
    and MLIR folds the conversion to the 8-bit float that follows into it,
    which the NVVM backend does not compile for a bool or an Int32 and
    lowers as a reinterpretation of the bits for an 8-bit integer.  Adding
    0.0 where the integer becomes a float stops the fold; it is exact (an
    integer's float is never -0.0). For bf16 the fold would skip eager's
    rounding to fp32 above 2**24. The pointwise lowering has written the
    same text (``handler_ops.integer_to_float_expr``); a register program
    and a fragment ask ``cute_cast_text``."""
    return f"(cutlass.Float32({value}) + cutlass.Float32(0.0))"


def cute_cast_text(
    value: str,
    type_name: str,
    source: torch.dtype | None = None,
    *,
    byte: bool = False,
) -> str:
    """``value``, the text of a scalar, converted to ``type_name`` (the
    spelling of a ``cutlass`` type); ``source`` is the value's torch dtype
    where the caller knows it, and ``byte`` whether a ``float8_e4m3fn``
    ``value`` can be the byte of an element that a thread loaded (the
    pointwise lowering's values, as opposed to a register program's, a
    fragment's and an indexed tensor's).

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
    not hold.  To ``cutlass.Uint8`` alone a float16, bfloat16, float32 or
    float64 value goes through ``cutlass.Int64``: eager converts a float
    to uint8 through int64 and keeps the low byte (the
    ``static_cast_with_inter_type<uint8_t, src_t>`` of torch's
    ``TypeCast.h``), so -1.0 is 255 and 65536.0 is 0, where the DSL's
    conversion is 0 for a value of -1 or less and 255 for one of 65536 or
    more.  (32-bit conversions find the byte of a variable that float32
    holds: ``_float_to_uint8_text``.)  A ``float8_e4m3fn`` or ``float8_e5m2`` value is not such a
    float to the DSL: it converts through its fp32 value
    (``_from_fp8_text``), to every type but its own and
    ``cutlass.Float8E8M0FNU``, which nothing computes with.  Nor does a
    float64 value convert directly to one of those two dtypes' types: the
    DSL would round it twice (``_fp64_rounded_to_odd_text``; to
    ``float8_e5m2``, ``e5m2_with_infinity_text``).  An integer or a bool
    reaches either type through fp32 with 0.0 added
    (``_integer_as_float32_text``), and ``float8_e5m2`` with the infinity
    that eager has from 61440 on.

    Wide integers also reach ``cutlass.BFloat16`` through fp32. Replayed
    conversions (e.g. a serial scan) see only one step at a time, so keep
    the rounding on a separate conversion to fp32 or fp64 too. The
    pointwise lowering can see the consumers and omit an unnecessary add
    (``integer_to_float_expr``)."""
    if (
        source in FP8_DTYPES
        and type_name != CUTLASS_DTYPE_NAME[source]
        and type_name != "cutlass.Float8E8M0FNU"
    ):
        return _from_fp8_text(value, type_name, source, byte)
    if source in WIDE_INTEGERS:
        if type_name == "cutlass.BFloat16":
            return f"{type_name}({_integer_as_float32_text(value)})"
        if type_name == "cutlass.Float32":
            return _integer_as_float32_text(value)
        if type_name == "cutlass.Float64":
            return f"({type_name}({value}) + {type_name}(0.0))"
    if type_name in _FP8_TYPE_NAMES:
        if source is not None and not source.is_floating_point:
            converted = f"{type_name}({_integer_as_float32_text(value)})"
            if type_name == "cutlass.Float8E5M2" and source in WIDE_INTEGERS:
                return e5m2_with_infinity_text(value, converted, source.is_signed)
            return converted
        if source is torch.float64:
            converted = f"{type_name}({_fp64_rounded_to_odd_text(value)})"
            if type_name == "cutlass.Float8E5M2":
                return e5m2_with_infinity_text(value, converted)
            return converted
        return f"{type_name}({value})"
    if source in _FLOAT_DTYPES and type_name == "cutlass.Uint8":
        if source in _FLOAT32_AND_NARROWER and _READ_AGAIN.fullmatch(value):
            return _float_to_uint8_text(value)
        return f"cutlass.Uint8(cutlass.Int64({value}))"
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
