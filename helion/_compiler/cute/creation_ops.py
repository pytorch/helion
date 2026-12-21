"""CuTe-backend codegen for ops defined in ``helion.language.creation_ops``.

Backend-specific codegen bodies live here (not in the backend-neutral language
module); ``_codegen_modules`` imports this module so its
``@_decorators.codegen(op, "cute")`` registrations run.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ...language import _decorators
from ...language.creation_ops import full

if TYPE_CHECKING:
    import ast

    from ..inductor_lowering import CodegenState


@_decorators.codegen(full, "cute")
def _full_codegen_cute(state: CodegenState) -> ast.AST:
    """``hl.full`` with one element per thread: its value, converted as the
    pointwise lowering converts it where that is not the DSL's own
    conversion: an integer or a bool to the float dtype
    (``integer_to_float_expr``), where MLIR could fold an 8-bit float
    conversion into the integer's; a constant of the config or a literal to
    a 16-bit float or to fp32, or a literal to an 8-bit float, which the
    fill holds as a tensor of its dtype does (``converted_scalar``,
    ``fill_literal_in_dtype``); and to an
    unsigned dtype by what the value is (``conversion_by_source_expr``),
    where the DSL would zero-extend a narrower signed integer.  An unsigned
    member word enters the conversion in its declared width
    (``unsigned_word_numeric_expr``)."""
    from ..compile_environment import CompileEnvironment
    from .handler_ops import conversion_by_source_expr
    from .handler_ops import converted_scalar
    from .handler_ops import fill_literal_in_dtype
    from .handler_ops import keeps_the_dsls_doubles
    from .handler_ops import scalar_value_dtype
    from .handler_ops import unsigned_word_numeric_expr

    fake_value = state.fake_value
    value = state.proxy_arg(1)
    if isinstance(fake_value, torch.Tensor):
        if isinstance(value, (int, float, bool)):
            # A fill of an expression with a reciprocal root of a number in
            # a power keeps its double.
            kept = keeps_the_dsls_doubles(state.fx_node, state.device_function)
            converted = None if kept else fill_literal_in_dtype(value, fake_value.dtype)
            if converted is not None:
                return converted
        else:
            source = scalar_value_dtype(value)
            original = state.ast_arg(1)
            numeric = unsigned_word_numeric_expr(
                original, source, state.device_function
            )
            converted = converted_scalar(
                numeric,
                fake_value.dtype,
                source,
                state.device_function,
                fill=True,
                node=state.fx_node,
            )
            if converted is None:
                # An integer that becomes a float is converted above, and
                # every other conversion that depends on its source here
                # (to an unsigned dtype, of an fp8 element, of a float to
                # uint8, of a float64 to an fp8 dtype): no value takes both.  The
                # element is a value of the pointwise lowering: a
                # ``float8_e4m3fn`` one can be a loaded byte.
                converted = conversion_by_source_expr(
                    numeric, fake_value.dtype, source, byte=True
                )
            if converted is not None:
                return converted
            if numeric is not original:
                return CompileEnvironment.current().backend.cast_ast(
                    numeric, fake_value.dtype
                )
    return full._codegen["common"](state)  # pyrefly: ignore[missing-attribute]
