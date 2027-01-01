from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch._inductor.runtime import triton_helpers
import triton
import triton.language as tl

if TYPE_CHECKING:
    from triton.language.semantic import TritonSemantic

__all__ = [
    "integer_full",
    "max_propagate_nan",
    "max_with_index",
    "maximum_with_index",
    "min_propagate_nan",
    "min_with_index",
    "minimum_with_index",
    "triton_wait_signal",
]


@tl.core.builtin
def device_error(
    message: tl.constexpr, _semantic: TritonSemantic | None = None
) -> None:
    # A failed precondition must stop the program even with TRITON_DEBUG off.
    assert _semantic is not None
    _semantic.builder.create_assert(
        _semantic.to_tensor(False).handle, tl.constexpr(message).value
    )


@triton.jit  # Keep the conversion in sync with gluon_ops._integer_full.
def integer_full(
    shape: tl.constexpr, value: tl.tensor, dtype: tl.constexpr
) -> tl.tensor:
    # tl.full forwards a constexpr directly to the integer constant builder,
    # which rejects Python floats. Convert before materializing a tensor so a
    # float64 Python value is not rounded to float32, or a large int to float64.
    # Runtime scalar tensors retain tl.full's ordinary device cast.
    # Triton's isinstance unwraps constexprs before checking the Python type.
    if not isinstance(value, tl.tensor):
        if dtype == tl.int1:
            converted = value != 0
        else:
            converted = int(value)
    else:
        converted = value
    return tl.full(shape, converted, dtype)


@triton.jit
def _maximum_propagate_nan(a: tl.tensor, b: tl.tensor) -> tl.tensor:
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _minimum_propagate_nan(a: tl.tensor, b: tl.tensor) -> tl.tensor:
    return tl.minimum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _promote_to_32_bits(x: tl.tensor) -> tl.tensor:
    # As tl.max/tl.min do: the combine's operands and result share one type,
    # and tl.maximum computes bf16 in fp32.
    if tl.constexpr(x.dtype.primitive_bitwidth) < tl.constexpr(32):
        if tl.constexpr(x.dtype.is_floating()):
            x = x.to(tl.float32)
        else:
            x = x.to(tl.int32)
    return x


@triton.jit
def max_propagate_nan(x: tl.tensor, dim: tl.constexpr) -> tl.tensor:
    """``tl.max`` that returns NaN when any element is NaN, as ``torch.amax`` does.

    Each combine step is one ``max.NaN``; Inductor's ``triton_helpers.max2``
    spends four or five compares and selects on it.
    """
    return tl.reduce(_promote_to_32_bits(x), dim, _maximum_propagate_nan)  # pyrefly: ignore [bad-return]


@triton.jit
def min_propagate_nan(x: tl.tensor, dim: tl.constexpr) -> tl.tensor:
    """``tl.min`` that returns NaN when any element is NaN, as ``torch.amin`` does."""
    return tl.reduce(_promote_to_32_bits(x), dim, _minimum_propagate_nan)  # pyrefly: ignore [bad-return]


# The argreduce helpers below are Inductor's, which compiled Triton runs as
# they are written.  Triton's CPU interpreter runs some of their operations
# otherwise: it holds a bfloat16 element as its 16-bit storage word, which
# the helpers compared as an unsigned integer; it evaluates the ``not
# b_isnan`` of a rolled update as Python's ``not`` of the whole block, which
# is False for a block of more than one element; and it compares floats
# through numpy, which takes a subnormal for a zero on a host that flushes
# denormals (``torch.set_flush_denormal``).  There the helpers compare a
# bfloat16, fp32 or float64 value by an order key made with integer
# operations, and the update keeps a NaN that its accumulator holds;
# compiled, that branch is pruned and they are Inductor's.


@triton.constexpr_function
def _interpreted(value: object) -> bool:
    # A tensor of the interpreter holds its elements in its handle; a
    # compiled tensor's handle is an IR value.
    return hasattr(value, "handle") and hasattr(value.handle, "data")


@triton.jit
def _float32_of(value: tl.tensor) -> tl.tensor:
    # A bfloat16 storage word in the high half of an fp32 word is the
    # element's value, a subnormal's too (the interpreter's conversion to
    # fp32 is wrong for subnormals).
    if value.dtype == tl.bfloat16:
        return (value.to(tl.uint16, bitcast=True).to(tl.uint32) << 16).to(
            tl.float32, bitcast=True
        )
    return value.to(tl.float32)


@triton.jit
def _keyed(value: tl.tensor, maximum: tl.constexpr) -> tl.tensor:
    # A bfloat16, fp32 or float64 value as an int64 of the sign and
    # magnitude of its word (the fp32 word of a bfloat16 or fp32 value), in
    # the order of the values: -0.0 and 0.0 are 0 and no key is subnormal.
    # A NaN is the largest int64 where the reduction is a maximum
    # (``maximum``) and the smallest where it is a minimum, so that a NaN
    # comes first, and of NaNs the lower index.  Other values stay as they
    # are.  The keys are integers alone: a float number here would read the
    # name ``float`` in the module of a copy (``_copied_argreduce_helpers``),
    # where a kernel can take it.
    if value.dtype == tl.bfloat16 or value.dtype == tl.float32:
        word = _float32_of(value).to(tl.uint32, bitcast=True)
        magnitude = (word & 0x7FFFFFFF).to(tl.int64)
        key = tl.where((word >> 31) != 0, -magnitude, magnitude)
        nan = magnitude > 0x7F800000
    elif value.dtype == tl.float64:
        word = value.to(tl.uint64, bitcast=True)
        magnitude = (word & 0x7FFFFFFFFFFFFFFF).to(tl.int64)
        key = tl.where((word >> 63) != 0, -magnitude, magnitude)
        nan = magnitude > 0x7FF0000000000000
    else:
        return value
    if maximum:
        return tl.where(nan, 0x7FFFFFFFFFFFFFFF, key)
    return tl.where(nan, -0x7FFFFFFFFFFFFFFF - 1, key)


@triton.jit
def _interpreted_update(
    a_value: tl.tensor,
    a_index: tl.tensor,
    b_value: tl.tensor,
    b_index: tl.tensor,
    maximum: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor]:
    # Inductor's update on the keys of the accumulator, fp32 for a 16-bit or
    # fp32 operand, and of ``b`` converted to it, whose NaN is the
    # reduction's extreme (``_keyed``): the NaN tests of Inductor's update,
    # whose ``not`` the interpreter evaluates as Python's, are not needed.
    if a_value.dtype == tl.float32:
        b_value = _float32_of(b_value)
    a_key = _keyed(a_value, maximum)
    b_key = _keyed(b_value, maximum)
    if maximum:
        mask = a_key > b_key
    else:
        mask = a_key < b_key
    mask |= (a_key == b_key) & (a_index < b_index)
    return tl.where(mask, a_value, b_value), tl.where(mask, a_index, b_index)


@triton.jit
def max_with_index(
    value: tl.tensor, index: tl.tensor, dim: tl.constexpr
) -> tuple[tl.tensor, tl.tensor]:
    """Inductor's ``triton_helpers.max_with_index``, a persistent argmax: the
    first maximum, or the first NaN, and its index.  In the interpreter the
    maximum of a bfloat16, fp32 or float64 ``value`` comes back as its key."""
    if _interpreted(value):
        value = _keyed(value, tl.constexpr(True))
    return triton_helpers.max_with_index(value, index, dim)


@triton.jit
def min_with_index(
    value: tl.tensor, index: tl.tensor, dim: tl.constexpr
) -> tuple[tl.tensor, tl.tensor]:
    """Inductor's ``triton_helpers.min_with_index`` (``max_with_index``)."""
    if _interpreted(value):
        value = _keyed(value, tl.constexpr(False))
    return triton_helpers.min_with_index(value, index, dim)


@triton.jit
def maximum_with_index(
    a_value: tl.tensor, a_index: tl.tensor, b_value: tl.tensor, b_index: tl.tensor
) -> tuple[tl.tensor, tl.tensor]:
    """Inductor's ``triton_helpers.maximum_with_index``, the update of a
    rolled argmax: of the accumulator ``a`` and the chunk ``b``, lane by
    lane, the maximum, the NaN, or of equals the lower index."""
    if _interpreted(b_value):
        return _interpreted_update(
            a_value, a_index, b_value, b_index, tl.constexpr(True)
        )
    return triton_helpers.maximum_with_index(a_value, a_index, b_value, b_index)


@triton.jit
def minimum_with_index(
    a_value: tl.tensor, a_index: tl.tensor, b_value: tl.tensor, b_index: tl.tensor
) -> tuple[tl.tensor, tl.tensor]:
    """Inductor's ``triton_helpers.minimum_with_index``
    (``maximum_with_index``)."""
    if _interpreted(b_value):
        return _interpreted_update(
            a_value, a_index, b_value, b_index, tl.constexpr(False)
        )
    return triton_helpers.minimum_with_index(a_value, a_index, b_value, b_index)


if torch.version.hip is not None:
    TRITON_WAIT_SIGNAL_IMPL = "rocm_no_inline_asm"

    @triton.jit
    def triton_wait_signal(
        addr: tl.tensor,
        expect: tl.constexpr,
        update: tl.constexpr,
        sem: tl.constexpr,
        scope: tl.constexpr,
        op: tl.constexpr,
        skip_sync: tl.constexpr,
        # pyrefly: ignore [bad-function-definition]
        sync_before: tl.constexpr = False,
    ) -> None:
        """
        ROCm-safe variant of wait signal without CUDA inline asm barriers.
        """
        tl.static_assert(
            # pyrefly: ignore [missing-attribute]
            addr.type.is_ptr(),
            "Barrier address must be a scalar pointer. ",
        )
        tl.static_assert(
            (sem == "acquire" or sem == "relaxed") or sem == "release",
            "Invalid memory semantic. options: 'acquire', 'relaxed', 'release'. ",
        )
        tl.static_assert(
            scope == "gpu" or scope == "sys", "Invalid scope. options: 'gpu', 'sys'. "
        )
        tl.static_assert(
            op == "ld" or op == "atomic_cas",
            "Invalid op. options: 'ld', 'atomic_cas'. ",
        )

        if sync_before:
            tl.debug_barrier()

        if op == "ld":
            while tl.atomic_add(addr, 0, sem=sem, scope=scope) != expect:
                pass
        elif op == "atomic_cas":
            while tl.atomic_cas(addr, expect, update, sem=sem, scope=scope) != expect:
                pass
        else:
            raise NotImplementedError(
                f"Unsupported op '{op}' for wait signal on gmem barrier. "
            )

        if not skip_sync:
            tl.debug_barrier()
else:
    TRITON_WAIT_SIGNAL_IMPL = "cuda_inline_asm"

    @triton.jit
    def triton_wait_signal(
        addr: tl.tensor,
        expect: tl.constexpr,
        update: tl.constexpr,
        sem: tl.constexpr,
        scope: tl.constexpr,
        op: tl.constexpr,
        skip_sync: tl.constexpr,
        # pyrefly: ignore [bad-function-definition]
        sync_before: tl.constexpr = False,
    ) -> None:
        """
        Wait for a global memory barrier to reach the expected value.
        """
        tl.static_assert(
            # pyrefly: ignore [missing-attribute]
            addr.type.is_ptr(),
            "Barrier address must be a scalar pointer. ",
        )

        tl.static_assert(
            (sem == "acquire" or sem == "relaxed") or sem == "release",
            "Invalid memory semantic. options: 'acquire', 'relaxed', 'release'. ",
        )
        tl.static_assert(
            scope == "gpu" or scope == "sys", "Invalid scope. options: 'gpu', 'sys'. "
        )
        tl.static_assert(
            op == "ld" or op == "atomic_cas",
            "Invalid op. options: 'ld', 'atomic_cas'. ",
        )

        if sync_before:
            tl.inline_asm_elementwise(
                "bar.sync 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1
            )

        if op == "ld":
            while tl.atomic_add(addr, 0, sem=sem, scope=scope) != expect:
                pass
        elif op == "atomic_cas":
            while tl.atomic_cas(addr, expect, update, sem=sem, scope=scope) != expect:
                pass
        else:
            raise NotImplementedError(
                f"Unsupported op '{op}' for wait signal on gmem barrier. "
            )

        if not skip_sync:
            tl.inline_asm_elementwise(
                "bar.sync 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1
            )
