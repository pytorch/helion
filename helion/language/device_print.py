from __future__ import annotations

import builtins
from typing import TYPE_CHECKING

from torch.fx import has_side_effect

from .. import exc
from . import _decorators

if TYPE_CHECKING:
    from .._compiler.type_info import TypeInfo
    from .._compiler.variable_origin import Origin


@has_side_effect
@_decorators.device_func_replacement(builtins.print)
@_decorators.api(is_device_only=False)
def device_print(prefix: str, *values: object) -> None:
    """
    Print values from device code.

    Args:
        prefix: A string known at compile time identifying the print statement.
        values: Runtime tensor values, such as ``x[tile]``.

    Returns:
        None

    Raises:
        helion.exc.TypeInferenceError: When compiling a kernel, the call does
            not match the signature, the prefix is not a string known at compile
            time, or a value is not a runtime tensor.
    """
    raise exc.NotInsideKernel


@_decorators.register_fake(device_print)
def _(*values: object, sep: str = " ", end: str = "\n") -> None:
    return None


@_decorators.type_propagation(device_print)
def _(*args: object, origin: Origin, **kwargs: object) -> TypeInfo:
    from .._compiler.type_info import LiteralType
    from .._compiler.type_info import NoType
    from .._compiler.type_info import TensorType

    assert _decorators.is_api_func(device_print)
    try:
        bound = device_print._signature.bind(*args, **kwargs)
    except TypeError as error:
        if not args and "prefix" not in kwargs:
            raise exc.TypeInferenceError(
                "print() requires at least one argument (prefix)"
            ) from None
        raise exc.TypeInferenceError(f"print(): {error}") from None

    prefix = bound.arguments["prefix"]
    if not (isinstance(prefix, LiteralType) and isinstance(prefix.value, str)):
        raise exc.TypeInferenceError(
            f"First argument to print() must be a string prefix, got {prefix}"
        )

    for index, value in enumerate(bound.arguments.get("values", ()), 1):
        if not isinstance(value, TensorType):
            raise exc.TypeInferenceError(
                "print() only supports runtime tensor values. "
                f"Argument {index} is {value}, not a tensor. "
                "Compile-time values like tensor shapes are not supported yet."
            )

    return NoType(origin)


@_decorators.ref(device_print)
def _(prefix: str, values: tuple[object, ...]) -> None:
    print(prefix, *values)
