"""Control-flow join helper for CuTe codegen.

Called during ``@cute.kernel`` tracing (plain Python), so no ``@cute.jit``
wrapper is needed.
"""

from __future__ import annotations

import cutlass

from ... import exc


def join_cast(value: object, like: object, *, exact: bool = False) -> object:
    """Give ``value`` the numeric type ``like`` has.

    CuTe DSL requires a variable reassigned inside a dynamic ``if`` to keep
    the type it had before the ``if``.  That type is only known while
    tracing: emitted values keep their DSL type (fp32 math on 16-bit
    tensors, index math on Int64 shape arguments), which can differ from the
    FX dtype.

    ``exact`` is for a float of the kernel (a Python float there, not a
    tensor's element): the cast may widen it and may not round it.  A float
    with an int mixed in is a Float64 to the DSL (``k + 0.0``), one of
    float arguments is a Float32.  A branch or a loop that binds a Float64
    to a variable which is a Float32 ahead of it has no type for the
    variable that holds both values as they are, and is refused.
    """
    if isinstance(like, cutlass.Numeric):
        if (
            exact
            and isinstance(like, cutlass.Float32)
            and isinstance(value, cutlass.Float64)
        ):
            raise exc.BackendUnsupported(
                "cute",
                "a float that a branch or a loop binds to a Float64 value (an "
                "int is mixed in) where the variable is a Float32 ahead of "
                "it or in the other branch: the DSL keeps one type for the "
                "variable, which would round the value to a Float32",
            )
        return type(like)(value)
    return value
