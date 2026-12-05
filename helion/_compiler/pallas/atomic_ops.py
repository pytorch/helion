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
    """A tensor operand that an atomic takes in the target's dtype: the
    operand of ``atomic_add``, which reference mode converts before the sum
    (``value.to(dtype=target.dtype)``: a float tensor added to an integer
    tensor is truncated first, -3 + 2.75 is -1 and not the truncated -0.25),
    and the new value of an exchange and of a compare-and-swap, which the ref
    takes in its own dtype only.

    Left as it is: an operand of the target's dtype, and the operand of a sum
    into a floating-point target (``summed``), where the sum is made in the
    wider dtype and rounded once by ``atomic_add``'s cast (a float32
    accumulator into a bfloat16 ref), which is no less accurate than rounding
    the operand first."""
    dtype = target.dtype
    if value_arg.dtype == dtype or (summed and dtype.is_floating_point):
        return value
    backend = CompileEnvironment.current().backend
    return expr_from_string(
        backend.cast_expr("{value}", backend.dtype_str(dtype)), value=value
    )


def _combined_in_target_dtype(state: CodegenState, combined: str) -> str:
    """The text of an extremum or a bitwise atomic's result, ``combined``, in
    the target's dtype.  With a tensor operand of another dtype reference
    mode combines the two in the dtype they promote to and stores the result
    (the maximum of the uint8 element 1 and the int32 operand -2 is 1; with
    the operand converted first it would be 254), so the result is converted,
    not the operand."""
    target = state.proxy_arg(0)
    value_arg = state.proxy_arg(2)
    assert isinstance(target, torch.Tensor)
    if not isinstance(value_arg, torch.Tensor) or value_arg.dtype == target.dtype:
        return combined
    backend = CompileEnvironment.current().backend
    return backend.cast_expr(combined, backend.dtype_str(target.dtype))


def _clamp_atomic_value(
    state: CodegenState,
    value_index: int,
    ref_name: str,
    *,
    stored: bool = False,
    summed: bool = False,
    compared: bool = False,
    combined: bool = False,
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

    A tensor operand of another dtype follows reference mode operand by
    operand.  It is converted where reference mode converts it or the ref
    takes it (``_tensor_operand_in_target_dtype``; ``summed`` is the operand
    of ``atomic_add``).  It keeps its dtype where reference mode combines it
    with the elements in the dtype the two promote to: the ``compared``
    expected value of a compare-and-swap (1.5 equals no int32 element), and
    the ``combined`` operand of an extremum or a bitwise atomic, whose result
    the lowering converts (``_combined_in_target_dtype``).
    """
    from . import codegen as pallas_codegen

    target = state.proxy_arg(0)
    index = state.proxy_arg(1)
    assert isinstance(target, torch.Tensor)
    assert isinstance(index, (list, tuple))
    # The value is used as it stands.
    state.refuse_unloaded_host_operands(state.proxy_arg(value_index))
    value_arg = state.proxy_arg(value_index)
    value_ast = _to_ast_values([state.ast_args[value_index]])[0]
    if isinstance(value_arg, torch.Tensor):
        if not (compared or combined):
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


@_decorators.codegen(atomic_add, "pallas")
def _(state: CodegenState) -> ast.AST:
    name, index_str, prev_var = _pallas_atomic_load_prev(state)
    value_ast = _clamp_atomic_value(state, 2, name, summed=True)
    target = state.proxy_arg(0)
    assert isinstance(target, torch.Tensor)
    backend = CompileEnvironment.current().backend
    target_dtype = backend.dtype_str(target.dtype)
    # Cast the sum to the target dtype so the store doesn't fail when a
    # float tensor operand is wider than a float target (e.g. float32
    # accumulator into bfloat16 ref): that sum is rounded once, here.
    cast = backend.cast_expr(f"{prev_var} + {{value}}", target_dtype)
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
    name, index_str, prev_var = _pallas_atomic_load_prev(state)
    value_ast = _clamp_atomic_value(state, 2, name, combined=True)
    state.codegen.add_statement(
        statement_from_string(
            f"{name}[{index_str}] = "
            + _combined_in_target_dtype(state, f"{prev_var} & {{value}}"),
            value=value_ast,
        )
    )
    return _pallas_atomic_result(state, prev_var, name)


@_decorators.codegen(atomic_or, "pallas")
def _(state: CodegenState) -> ast.AST:
    name, index_str, prev_var = _pallas_atomic_load_prev(state)
    value_ast = _clamp_atomic_value(state, 2, name, combined=True)
    state.codegen.add_statement(
        statement_from_string(
            f"{name}[{index_str}] = "
            + _combined_in_target_dtype(state, f"{prev_var} | {{value}}"),
            value=value_ast,
        )
    )
    return _pallas_atomic_result(state, prev_var, name)


@_decorators.codegen(atomic_xor, "pallas")
def _(state: CodegenState) -> ast.AST:
    name, index_str, prev_var = _pallas_atomic_load_prev(state)
    value_ast = _clamp_atomic_value(state, 2, name, combined=True)
    state.codegen.add_statement(
        statement_from_string(
            f"{name}[{index_str}] = "
            + _combined_in_target_dtype(state, f"{prev_var} ^ {{value}}"),
            value=value_ast,
        )
    )
    return _pallas_atomic_result(state, prev_var, name)


@_decorators.codegen(atomic_max, "pallas")
def _(state: CodegenState) -> ast.AST:
    name, index_str, prev_var = _pallas_atomic_load_prev(state)
    value_ast = _clamp_atomic_value(state, 2, name, combined=True)
    state.codegen.add_statement(
        statement_from_string(
            f"{name}[{index_str}] = "
            + _combined_in_target_dtype(state, f"jnp.maximum({prev_var}, {{value}})"),
            value=value_ast,
        )
    )
    return _pallas_atomic_result(state, prev_var, name)


@_decorators.codegen(atomic_min, "pallas")
def _(state: CodegenState) -> ast.AST:
    name, index_str, prev_var = _pallas_atomic_load_prev(state)
    value_ast = _clamp_atomic_value(state, 2, name, combined=True)
    state.codegen.add_statement(
        statement_from_string(
            f"{name}[{index_str}] = "
            + _combined_in_target_dtype(state, f"jnp.minimum({prev_var}, {{value}})"),
            value=value_ast,
        )
    )
    return _pallas_atomic_result(state, prev_var, name)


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
