"""Pallas-backend codegen for the atomic ops defined in ``helion.language.atomic_ops``.

Backend-specific codegen bodies live here (not in the backend-neutral language
module).  Importing this module runs the ``@_decorators.codegen(op, "pallas")``
registrations; ``atomic_ops`` imports it at the bottom so registration keeps the
same eager timing as before.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ... import exc
from ...language import _decorators
from ...language.atomic_ops import _to_ast_values
from ...language.atomic_ops import atomic_add
from ...language.atomic_ops import atomic_and
from ...language.atomic_ops import atomic_cas
from ...language.atomic_ops import atomic_max
from ...language.atomic_ops import atomic_min
from ...language.atomic_ops import atomic_or
from ...language.atomic_ops import atomic_xchg
from ...language.atomic_ops import atomic_xor
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..host_function import HostFunction

if TYPE_CHECKING:
    import ast

    from ..inductor_lowering import CodegenState


def _pallas_atomic_load_prev(
    state: CodegenState,
) -> tuple[str, str, str]:
    """Load previous value for a Pallas atomic op.

    On TPU, each kernel instance has exclusive access to its tile, so
    atomics are implemented as regular load-compute-store sequences.

    Returns (tensor_name, index_str, prev_var_name).
    """
    from . import codegen as pallas_codegen

    target = state.proxy_arg(0)
    index = state.proxy_arg(1)
    assert isinstance(target, torch.Tensor)
    assert isinstance(index, (list, tuple))

    host_function = HostFunction.current()
    if target not in host_function.tensor_to_origin:
        raise exc.AtomicOnDeviceTensor("pallas atomic")

    name = pallas_codegen.vmem_name(
        state, state.device_function.pallas_tensor_ref_name(target)
    )
    index_str, _ = pallas_codegen.index_str(state, index, target)

    prev_var = state.device_function.new_var("_prev", dce=True)
    state.codegen.add_statement(
        statement_from_string(f"{prev_var} = {name}[{index_str}]")
    )
    return name, index_str, prev_var  # pyrefly: ignore[bad-return]


def _tensor_operand_in_target_dtype(
    target: torch.Tensor,
    value: ast.AST,
    value_arg: torch.Tensor,
    *,
    summed: bool,
) -> ast.AST:
    """A tensor operand of an atomic, cast to the target's dtype before the
    operation, as reference mode casts it (``operand.to(dtype=target.dtype)``)
    and as Triton's and CuTe's code does.  A float tensor added to an integer
    tensor is truncated first (-3 + 2.75 is -1 and not the truncated -0.25).
    The maximum of the uint8 element 1 and the int32 operand -2 is 254, the
    operand as a uint8, and not the 1 of the two as int32.  The expected
    tensor of a compare-and-swap is compared as the elements' dtype has it:
    1.5 expects the int32 element 1, and the int32 300 the int8 element 44.

    Left as it is: an operand of the target's dtype, and the operand of a sum
    into a floating-point target (``summed``), where the sum is made in the
    wider dtype and rounded once by ``atomic_add``'s cast (a float32
    accumulator into a bfloat16 ref), which is no less accurate than rounding
    the operand first.  Reference mode rounds it first: a float16 element of
    -2048 and a float32 operand of 2049 give it 0 and the sum here 1.

    A float tensor goes into an int8 or a uint8 tensor through int32, as
    PyTorch takes it through int64: -2.0 is the uint8 254 and 300.0 the int8
    44, where XLA's direct conversion saturates them (0 and 127).  A float32
    of magnitude 2**31 or more is a multiple of 256, so its int64 has no low
    bits, and PyTorch gives an infinity and a NaN 0 as well: such an operand
    is 0 here, where the int32 would saturate."""
    dtype = target.dtype
    if value_arg.dtype == dtype or (summed and dtype.is_floating_point):
        return value
    backend = CompileEnvironment.current().backend
    if dtype in (torch.int8, torch.uint8) and value_arg.dtype.is_floating_point:
        whole = backend.cast_expr("{value}", backend.dtype_str(torch.int32))
        held = f"jnp.where(jnp.abs({{value}}) < 2147483648.0, {whole}, 0)"
        return expr_from_string(
            backend.cast_expr(held, backend.dtype_str(dtype)), value=value
        )
    return expr_from_string(
        backend.cast_expr("{value}", backend.dtype_str(dtype)), value=value
    )


def _clamp_atomic_value(
    state: CodegenState,
    value_index: int,
    ref_name: str,
    *,
    stored: bool = False,
    summed: bool = False,
    compared: bool = False,
) -> ast.AST:
    """Slice an atomic value operand to the clamped store ref.

    The RMW reads ``_prev`` and stores directly to the (possibly clamped) ref,
    both dim-shaped, but the loaded value operand is padded to block shape by
    ``load_expr``.  Slice it back to match, mirroring ``sliced_value_for_store``
    on the normal store path.  A no-op when the ref is not clamped.  The
    operand also loses the unit axes of the subscript's ``None`` entries
    first, which the ref does not have.

    A scalar operand is taken in the tensor's dtype, as reference mode takes
    it (``torch.as_tensor(operand, dtype=target.dtype)``): a ref takes its
    own dtype only, and the operation is the tensor's (a float added to an
    integer tensor is truncated before the sum, not after it).  A float for
    an integer tensor is converted only where that conversion is known to
    take it, and refused where it would be stored otherwise
    (``codegen.float_number_is_converted``).  ``stored``
    and ``compared`` say that nothing brings a scalar to that dtype but this
    conversion (the new value of an exchange, which the ref takes as it is;
    the expected value of a compare-and-swap, which is compared with the
    elements).  Every other scalar meets the previous value first, so one
    that JAX's promotion of the two takes in the tensor's dtype anyway is
    left as it is (``scalar_in_tensor_dtype``).

    A tensor operand of another dtype is cast to the tensor's dtype first
    too, in every atomic and for the expected value of a compare-and-swap as
    for its new one (``_tensor_operand_in_target_dtype``; ``summed`` is the
    operand of ``atomic_add``, whose sum into a floating-point tensor is the
    one exception).
    """
    from . import codegen as pallas_codegen

    target = state.proxy_arg(0)
    index = state.proxy_arg(1)
    assert isinstance(target, torch.Tensor)
    assert isinstance(index, (list, tuple))
    value_arg = state.proxy_arg(value_index)
    value_ast = _to_ast_values([state.ast_args[value_index]])[0]
    if isinstance(value_arg, torch.Tensor):
        value_ast = _tensor_operand_in_target_dtype(
            target, value_ast, value_arg, summed=summed
        )
    else:
        if pallas_codegen.float_number_is_converted(
            target,
            value_arg,
            stored_as_float=not (summed or compared),
            use="an atomic's operand on",
        ):
            value_ast = pallas_codegen.scalar_in_tensor_dtype(
                target, value_ast, value_arg, promoted=not (stored or compared)
            )
    value_ast = pallas_codegen.broadcast_value_for_store(
        state, target, index, value_ast, state.proxy_arg(value_index)
    )
    parts, none_dims = pallas_codegen.index_parts(state, list(index), target)
    if none_dims:
        pallas_codegen.note_new_axis_write(state, target)
    value_ast = pallas_codegen.without_unit_axes(value_ast, none_dims)
    return pallas_codegen.sliced_value_for_store(
        state, target, list(index), parts, value_ast, ref_name=ref_name
    )


def _pallas_atomic_result(state: CodegenState, prev_var: str, ref_name: str) -> ast.AST:
    """Expose the previous value with the same shape as an ordinary load.

    Keep the short previous value for the RMW itself; only its returned value
    needs padding to compose with block-shaped expressions.
    """
    from . import codegen as pallas_codegen

    target = state.proxy_arg(0)
    index = state.proxy_arg(1)
    assert isinstance(target, torch.Tensor)
    assert isinstance(index, (list, tuple))
    parts, none_dims = pallas_codegen.index_parts(state, list(index), target)
    padded = pallas_codegen._padded_value_for_load(
        state, target, list(index), parts, expr_from_string(prev_var), ref_name=ref_name
    )
    return pallas_codegen.with_unit_axes(padded, none_dims)


def _combination(
    state: CodegenState,
    form: str,
    prev_var: str,
    *,
    widen: bool = True,
    ordered: bool = False,
) -> tuple[str, bool]:
    """``form`` (``{prev} + {value}``, ``jnp.maximum({prev}, {value})``) of
    the previous value and the operand, ``{value}`` left for the operand,
    and whether its sides were widened.

    A TPU has no arithmetic on int8 and uint8 lanes: Mosaic refuses an 8-bit
    ``arith.addi`` ("Only vector<i16> and vector<i32> are supported") and
    does not legalize ``arith.maxui`` or ``arith.maxsi``.  So for an int8 or
    a uint8 tensor both sides are widened to int32 and the caller narrows the
    result back to the tensor's dtype: the elements of the 8-bit operation (a
    sum wraps as it does in 8 bits; the uint8 element 1 and the int32 operand
    -2, cast to the uint8 254, give 254).  A written int is cast to the
    tensor's dtype first, as JAX's promotion of the two and reference mode
    take it: 300 is the int8 44, and -1 the uint8 255.  ``widen`` is false
    for an operand that stays a float (a written float that the dtype does
    not hold, in a sum): that sum is made in float.

    Both sides are widened from the elements' unsigned bits (``extui``), an
    int8 through uint8: MLIR's canonicalization folds a maximum or a
    minimum of two sign extensions back into an 8-bit one (``maxsi`` on
    ``vector<...xi8>``, which a TPU refuses), and not one of zero
    extensions.  An ``ordered`` operation (the maximum and the minimum) of
    int8 values flips their sign bits on both sides and in the result, so
    that the unsigned order of the bits is the signed order of the values.
    """
    target = state.proxy_arg(0)
    value_arg = state.proxy_arg(2)
    assert isinstance(target, torch.Tensor)
    if not widen or target.dtype not in (torch.int8, torch.uint8):
        return form.format(prev=prev_var, value="{value}"), False
    backend = CompileEnvironment.current().backend
    wide = backend.dtype_str(torch.int32)
    bits = backend.dtype_str(torch.uint8)
    prev, value = prev_var, "{value}"
    if isinstance(value_arg, int) and not isinstance(value_arg, bool):
        value = backend.cast_expr(value, backend.dtype_str(target.dtype))
    if target.dtype == torch.int8:
        prev, value = backend.cast_expr(prev, bits), backend.cast_expr(value, bits)
    prev, value = backend.cast_expr(prev, wide), backend.cast_expr(value, wide)
    if ordered and target.dtype == torch.int8:
        return form.format(
            prev=f"({prev} ^ 128)", value=f"({value} ^ 128)"
        ) + " ^ 128", True
    return form.format(prev=prev, value=value), True


def _pallas_atomic_combined(
    state: CodegenState, form: str, *, ordered: bool = False
) -> ast.AST:
    """An extremum or a bitwise atomic: ``form`` of the previous value and
    the operand (``_combination``), in the tensor's dtype."""
    name, index_str, prev_var = _pallas_atomic_load_prev(state)
    value_ast = _clamp_atomic_value(state, 2, name)
    combined, widened = _combination(state, form, prev_var, ordered=ordered)
    if widened:
        backend = CompileEnvironment.current().backend
        target = state.proxy_arg(0)
        assert isinstance(target, torch.Tensor)
        combined = backend.cast_expr(combined, backend.dtype_str(target.dtype))
    state.codegen.add_statement(
        statement_from_string(f"{name}[{index_str}] = {combined}", value=value_ast)
    )
    return _pallas_atomic_result(state, prev_var, name)


@_decorators.codegen(atomic_add, "pallas")
def _(state: CodegenState) -> ast.AST:
    from . import codegen as pallas_codegen

    name, index_str, prev_var = _pallas_atomic_load_prev(state)
    value_ast = _clamp_atomic_value(state, 2, name, summed=True)
    target = state.proxy_arg(0)
    value_arg = state.proxy_arg(2)
    assert isinstance(target, torch.Tensor)
    backend = CompileEnvironment.current().backend
    target_dtype = backend.dtype_str(target.dtype)
    # A written float that the dtype does not hold stays a float in the sum
    # (``float_number_is_converted``, the question ``_clamp_atomic_value``
    # asked), and the sum is made in float.
    stays_a_float = not isinstance(
        value_arg, torch.Tensor
    ) and not pallas_codegen.float_number_is_converted(
        target, value_arg, stored_as_float=False, use="an atomic's operand on"
    )
    # Cast the sum to the target dtype so the store doesn't fail when a
    # float tensor operand is wider than a float target (e.g. float32
    # accumulator into bfloat16 ref): that sum is rounded once, here.
    total, _ = _combination(
        state, "{prev} + {value}", prev_var, widen=not stays_a_float
    )
    cast = backend.cast_expr(total, target_dtype)
    state.codegen.add_statement(
        statement_from_string(f"{name}[{index_str}] = {cast}", value=value_ast)
    )
    return _pallas_atomic_result(state, prev_var, name)


@_decorators.codegen(atomic_xchg, "pallas")
def _(state: CodegenState) -> ast.AST:
    name, index_str, prev_var = _pallas_atomic_load_prev(state)
    value_ast = _clamp_atomic_value(state, 2, name, stored=True)
    state.codegen.add_statement(
        statement_from_string(f"{name}[{index_str}] = {{value}}", value=value_ast)
    )
    return _pallas_atomic_result(state, prev_var, name)


@_decorators.codegen(atomic_and, "pallas")
def _(state: CodegenState) -> ast.AST:
    return _pallas_atomic_combined(state, "{prev} & {value}")


@_decorators.codegen(atomic_or, "pallas")
def _(state: CodegenState) -> ast.AST:
    return _pallas_atomic_combined(state, "{prev} | {value}")


@_decorators.codegen(atomic_xor, "pallas")
def _(state: CodegenState) -> ast.AST:
    return _pallas_atomic_combined(state, "{prev} ^ {value}")


@_decorators.codegen(atomic_max, "pallas")
def _(state: CodegenState) -> ast.AST:
    return _pallas_atomic_combined(state, "jnp.maximum({prev}, {value})", ordered=True)


@_decorators.codegen(atomic_min, "pallas")
def _(state: CodegenState) -> ast.AST:
    return _pallas_atomic_combined(state, "jnp.minimum({prev}, {value})", ordered=True)


@_decorators.codegen(atomic_cas, "pallas")
def _(state: CodegenState) -> ast.AST:
    from . import codegen as pallas_codegen

    target = state.proxy_arg(0)
    index = state.proxy_arg(1)
    assert isinstance(target, torch.Tensor)
    assert isinstance(index, (list, tuple))

    host_function = HostFunction.current()
    if target not in host_function.tensor_to_origin:
        raise exc.AtomicOnDeviceTensor("pallas atomic_cas")

    name = pallas_codegen.vmem_name(
        state, state.device_function.pallas_tensor_ref_name(target)
    )
    index_str, _ = pallas_codegen.index_str(state, index, target)

    prev_var = state.device_function.new_var("_prev", dce=True)
    state.codegen.add_statement(
        statement_from_string(f"{prev_var} = {name}[{index_str}]")
    )

    exp_ast = _clamp_atomic_value(state, 2, name, compared=True)
    val_ast = _clamp_atomic_value(state, 3, name)
    state.codegen.add_statement(
        statement_from_string(
            f"{name}[{index_str}] = jnp.where({prev_var} == {{exp}}, {{val}}, {prev_var})",
            exp=exp_ast,
            val=val_ast,
        )
    )
    return _pallas_atomic_result(state, prev_var, name)
